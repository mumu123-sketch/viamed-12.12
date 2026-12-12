"""Freeze one patient split across ED, hospital and ICU source indexes."""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys


SPLIT_FOR_ROLE = {'train': 'train', 'new_development': 'valid', 'new_reserved': 'test'}
SOURCES = {
    'ed': ('mimic-iv-ed-2.2/ed/edstays.csv.gz', 'stay_id', 'intime', 'outtime'),
    'hospital': ('mimic-iv-3.1/hosp/admissions.csv.gz', 'hadm_id', 'admittime', 'dischtime'),
    'icu': ('mimic-iv-3.1/icu/icustays.csv.gz', 'stay_id', 'intime', 'outtime'),
}


def csv_rows(path):
    with gzip.open(path, 'rt', newline='') as reader:
        yield from csv.DictReader(reader)


def atom_json(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('x') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    tmp.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def encounter_key(domain, source_id):
    return hashlib.sha256(f'viamed_multisource_v1:{domain}:{source_id}'.encode()).hexdigest()


def patient_index(root):
    sys.path.insert(0, str(root / 'scripts'))
    import build_viamed_expanded_dynamic_cohort_v1 as prior

    assigned, previously_used = prior.roles()
    data = root / 'data'
    ages = {r['subject_id']: (int(r['anchor_age']), int(r['anchor_year'])) for r in
            csv_rows(data/'mimic-iv-3.1/hosp/patients.csv.gz') if r['anchor_age'] and r['anchor_year']}
    return prior, assigned, previously_used, ages


def build_cohort(root, release):
    prior, assigned, previously_used, ages = patient_index(root)
    data = root/'data'
    release.mkdir(mode=0o700)
    bindings = release/'private_bindings'
    bindings.mkdir(mode=0o700)
    people = defaultdict(set)
    counts = {split: Counter() for split in ('train', 'valid', 'test')}
    skips = Counter()
    protected = set()
    opens = {}
    try:
        for split in counts:
            (release/split).mkdir(mode=0o700)
            opens[split] = gzip.open(release/f'{split}/encounters.jsonl.gz', 'xt', compresslevel=1)
        for domain, (path, id_field, start_field, end_field) in SOURCES.items():
            seen = set()
            with gzip.open(bindings/f'{domain}.csv.gz', 'xt', newline='', compresslevel=1) as handle:
                writer = csv.writer(handle)
                for row in csv_rows(data/path):
                    sid, pid = row[id_field], row['subject_id']
                    begin, end = row[start_field], row[end_field]
                    if not (sid and pid in ages and begin and end and begin < end and
                            ages[pid][0] + int(begin[:4]) - ages[pid][1] >= 18):
                        skips[f'{domain}:invalid_or_nonadult'] += 1
                        continue
                    assert sid not in seen, f'Duplicate {domain} source encounter'
                    seen.add(sid)
                    # Historical locked split takes first priority across all modules.
                    if prior.bucket('patient_binding_v1', pid) >= 90:
                        protected.add(prior.key(pid))
                        skips[f'{domain}:legacy_locked'] += 1
                        continue
                    role = prior.role_for(pid, assigned, previously_used)
                    split = SPLIT_FOR_ROLE.get(role)
                    if split is None:
                        protected.add(prior.key(pid))
                        skips[f'{domain}:historical_role'] += 1
                        continue
                    key = encounter_key(domain, sid)
                    patient = prior.key(pid)
                    people[split].add(patient)
                    counts[split][domain] += 1
                    # Observed boundaries and raw linkage identifiers are internal only.
                    opens[split].write(json.dumps(dict(encounter_key=key, patient_key=patient,
                                                     domain=domain, split=split), separators=(',', ':'))+'\n')
                    if split != 'test':
                        writer.writerow((sid, key, patient, split, pid, row.get('hadm_id', ''), begin, end))
    finally:
        for handle in opens.values():
            handle.close()
    splits = list(counts)
    assert all(people[s] for s in splits)
    assert all(not people[a] & people[b] for i, a in enumerate(splits) for b in splits[i+1:])
    assert all(not people[s] & protected for s in splits)
    outputs = {}
    for split in splits:
        path = release/split/'patients.jsonl.gz'
        with gzip.open(path, 'xt', compresslevel=1) as handle:
            for key in sorted(people[split]):
                handle.write(json.dumps(dict(patient_key=key, split=split), separators=(',', ':'))+'\n')
        outputs[split] = dict(patients=len(people[split]), encounters_by_domain=dict(counts[split]),
                              patients_sha256=sha(path), encounters_sha256=sha(release/split/'encounters.jsonl.gz'))
    atom_json(release/'split_manifest.json', dict(status='FROZEN_DISJOINT', split_unit='patient_global',
              policy='existing trusted train roles; new patients hash 70/15/15; historical eval and locked roles excluded',
              test_visibility='identities only; no test clinical evidence in build bindings',
              outputs=outputs, excluded_encounters=dict(skips), intersections={
                  'train_valid': 0, 'train_test': 0, 'valid_test': 0, 'any_legacy_protected': 0}))
    return outputs


def read_index(release, domain):
    with gzip.open(release/'private_bindings'/f'{domain}.csv.gz', 'rt', newline='') as stream:
        return {row[0]: tuple(row[1:]) for row in csv.reader(stream)}


if __name__ == '__main__':
    root = Path(sys.argv[1]).resolve()
    print(json.dumps(build_cohort(root, root/'processed/viamed_multisource_reassessment_v1')))
