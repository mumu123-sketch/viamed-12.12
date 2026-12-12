"""Index ED source records and candidate ECG matches for the frozen cohort."""

import csv
import gzip
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime


ED_DIR = 'mimic-iv-ed-2.2/ed'
ECG_DIR = 'mimic-iv-ecg-1.0'
MEASURES = ('temperature', 'heartrate', 'resprate', 'o2sat', 'sbp', 'dbp', 'pain')
PATTERNS = {
    'dyspnea': r'shortness of breath|short of breath|dyspn[oea]*a|difficulty breathing|breathing difficult(?:y|ies)|sob',
    'abdominal_pain': r'abdominal pain|abd[.]? pain|abdomen pain|stomach pain|belly pain',
    'fever_chills': r'fever(?:s)?|febrile|chills|rigors',
    'palpitations': r'palpitations?|heart racing|rapid heart rate|irregular heart(?: rate|beat)',
    'syncope_dizziness': r'syncope|presyncope|near syncope|fainting|fainted|dizzy|dizziness|lightheaded(?:ness)?|vertigo',
    'nausea_vomiting_diarrhea': r'nausea|vomiting|vomit|diarrh(?:ea|oea)|emesis',
    'gi_bleed': r'gi bleed(?:ing)?|gastrointestinal bleed(?:ing)?|rectal bleed(?:ing)?|melena|hematemesis|hematochezia|blood(?:y)? (?:in )?stool|black stools',
    'urinary_flank': r'dysuria|hematuria|flank pain|urinary retention|urinary tract infection|uti|painful urination',
    'glucose_complaint': r'hyperglyc(?:emia|aemia)|hypoglyc(?:emia|aemia)|(?:high|low) blood sugar|(?:high|low) glucose',
    'headache': r'headache(?:s)?|migraine(?:s)?|head pain',
    'neurologic_mental': r'stroke|facial droop|slurred speech|altered mental status|confusion|unresponsive|seizure(?:s)?|focal weakness',
    'fall_trauma': r'fall(?:s|en)?|fell|trauma|head injury|head strike|motor vehicle (?:accident|collision)',
    'cough': r'cough|coughing',
    'generalized_weakness': r'generalized weakness|weakness|fatigue|malaise',
    'blood_pressure': r'hypertension|hypotension|(?:high|low) blood pressure|elevated blood pressure',
    'back_pain': r'back pain|lower back pain|low back pain|lumbago',
    'skin_allergy': r'rash|allergic reaction|hives|urticaria|cellulitis',
    'behavioral_substance': r'suicidal(?: ideation)?|intentional overdose|overdose|intoxication|withdrawal',
}


def source_rows(path):
    opening = gzip.open if path.suffix == '.gz' else open
    with opening(path, 'rt', encoding='utf-8', newline='') as source:
        yield from enumerate(csv.DictReader(source), 1)


def parse_time(value):
    if not value or len(value) < 19:
        return None
    try:
        time = datetime.fromisoformat(value)
    except ValueError:
        return None
    return time if time.tzinfo is None else None


def numeric_fields(row, names):
    fields = {}
    for key in names:
        try:
            value = float(row[key])
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            fields[key] = value
    return fields


class Sidecar:
    def __init__(self, stream):
        self.stream = stream
        self.counts = Counter()
        self.encounters = defaultdict(set)
        self.patients = defaultdict(set)

    def write(self, item, path, row_number, time, kind, payload):
        encounter, patient, role = item[:3]
        line = {'encounter_key': encounter, 'patient_key': patient, 'role': role,
                'source': path, 'source_row': row_number,
                'recorded_at': time.isoformat(' ') if time is not None else None,
                'record_type': kind, **payload}
        self.stream.write(json.dumps(line, ensure_ascii=False, separators=(',', ':')) + '\n')
        self.counts[role] += 1
        self.encounters[role].add(encounter)
        self.patients[role].add(patient)

    def summary(self):
        return {role: {'records': self.counts[role], 'encounters': len(self.encounters[role]),
                       'patients': len(self.patients[role])} for role in ('train', 'valid')}


def build_ed(data_root, out_root, index, chest_regex):
    assert all(item[2] in ('train', 'valid') for item in index.values())
    intervals = {stay: (parse_time(item[5]), parse_time(item[6])) for stay, item in index.items()}
    assert all(start is not None and end is not None and start < end for start, end in intervals.values())
    matchers = {key: re.compile(r'\b(?:' + p + r')\b', re.I) for key, p in PATTERNS.items()}
    matchers['chest_pain'] = re.compile(chest_regex)
    summary = {}
    group_visits = defaultdict(set)
    group_patients = defaultdict(set)
    seen_triage = Counter()
    sources = (
        ('triage', 'ed_triage', 'triage_context_untimed'),
        ('vitalsign', 'ed_vitalsign', 'charted_vital_observation'),
        ('medrecon', 'ed_medrecon', 'medication_reconciliation_record'),
        ('pyxis', 'ed_pyxis', 'medication_dispensing_log'),
    )
    for name, output, kind in sources:
        path = f'{ED_DIR}/{name}.csv.gz'
        skipped = Counter()
        with gzip.open(out_root / f'{output}.jsonl.gz', 'xt', encoding='utf-8', compresslevel=3) as stream:
            sidecar = Sidecar(stream)
            for n, row in source_rows(data_root / path):
                stay = row['stay_id']
                item = index.get(stay)
                if item is None:
                    continue
                if item[3] != row['subject_id']:
                    skipped['patient_mismatch'] += 1
                    continue
                if name == 'triage':
                    time = None
                    seen_triage[stay] += 1
                    text = ' '.join(unicodedata.normalize('NFKC', row['chiefcomplaint'] or '').lower().split())
                    groups = [g for g, rx in matchers.items() if rx.search(text)] or ['unclassified']
                    payload = {'groups': groups, 'values': numeric_fields(row, (*MEASURES, 'acuity'))}
                    for group in groups:
                        k = (item[2], group)
                        group_visits[k].add(item[0])
                        group_patients[k].add(item[1])
                else:
                    time = parse_time(row['charttime'])
                    start, end = intervals[stay]
                    if time is None or not start <= time < end:
                        skipped['missing_or_outside_episode_time'] += 1
                        continue
                    if name == 'vitalsign':
                        values = numeric_fields(row, MEASURES)
                        if row['rhythm']:
                            values['rhythm'] = row['rhythm']
                        if not values:
                            skipped['no_observation_value'] += 1
                            continue
                        payload = {'values': values}
                    else:
                        fields = ('name', 'gsn', 'ndc', 'etccode') if name == 'medrecon' else ('name', 'gsn')
                        payload = {'values': {f: row[f] for f in fields if row[f]}}
                sidecar.write(item, path, n, time, kind, payload)
            summary[output] = {'roles': sidecar.summary(), 'skipped_selected_rows': dict(skipped)}
    summary['triage_groups'] = {
        role: {g: {'encounters': len(group_visits[role, g]), 'patients': len(group_patients[role, g])}
               for g in (*matchers, 'unclassified')} for role in ('train', 'valid')}
    summary['triage_multiple_source_rows'] = sum(count > 1 for count in seen_triage.values())
    summary['ecg_machine'] = build_ecg(data_root, out_root, index, intervals)
    return summary


def build_ecg(data_root, out_root, index, intervals):
    windows = defaultdict(list)
    for stay, item in index.items():
        windows[item[3]].append((*intervals[stay], item))
    list_path = f'{ECG_DIR}/record_list.csv'
    measure_path = f'{ECG_DIR}/machine_measurements.csv'
    records = {}
    seen = set()
    repeated = set()
    skipped = Counter()
    for n, row in source_rows(data_root / list_path):
        patient_windows = windows.get(row['subject_id'])
        if patient_windows is None:
            continue
        key = (row['subject_id'], row['study_id'])
        if key in seen:
            repeated.add(key)
            continue
        seen.add(key)
        time = parse_time(row['ecg_time'])
        if not row['study_id'] or time is None:
            skipped['missing_study_or_machine_time'] += 1
            continue
        hits = [item for start, end, item in patient_windows if start <= time < end]
        if len(hits) != 1:
            skipped['not_unique_ed_time_candidate'] += 1
            continue
        records[key] = (hits[0], time, n)
    for key in repeated:
        records.pop(key, None)
    skipped['duplicate_selected_study'] = len(repeated)
    fields = ('rr_interval', 'p_onset', 'p_end', 'qrs_onset', 'qrs_end',
              't_end', 'p_axis', 'qrs_axis', 't_axis')
    path = out_root / 'ecg_machine.jsonl.gz'
    with gzip.open(path, 'xt', encoding='utf-8', compresslevel=3) as stream:
        sidecar = Sidecar(stream)
        for n, row in source_rows(data_root / measure_path):
            record = records.get((row['subject_id'], row['study_id']))
            if record is None:
                continue
            item, time, index_row = record
            if time != parse_time(row['ecg_time']):
                skipped['machine_clock_mismatch_between_sources'] += 1
                continue
            payload = {'values': numeric_fields(row, fields),
                       'index_source': list_path, 'index_source_row': index_row,
                       'candidate_only_unaligned_machine_clock': True}
            sidecar.write(item, measure_path, n, time, 'ecg_machine_acquisition_candidate', payload)
        return {'roles': sidecar.summary(), 'skipped_selected_rows': dict(skipped),
                'confirmed_report_availability': False}
