"""Materialize evidence for the frozen test role in a private, data-only run."""
import argparse
from collections import Counter
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import unicodedata


def import_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_binding(root, source, original, cohort):
    import pandas as pd

    manifest_path = source / 'split_manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    assert manifest['status'] == 'FROZEN_DISJOINT' and not any(manifest['intersections'].values())
    case_path = source / 'test/encounters.jsonl.gz'
    patient_path = source / 'test/patients.jsonl.gz'
    metadata = manifest['outputs']['test']
    assert original.sha(case_path) == metadata['encounters_sha256']
    assert original.sha(patient_path) == metadata['patients_sha256']

    patients = set()
    for row in original.rows(patient_path):
        assert row['split'] == 'test' and row['patient_key'] not in patients
        patients.add(row['patient_key'])
    wanted = {domain: {} for domain in cohort.SOURCES}
    for row in original.rows(case_path):
        cases = wanted[row['domain']]
        assert row['split'] == 'test' and row['patient_key'] in patients
        assert row['encounter_key'] not in cases
        cases[row['encounter_key']] = row['patient_key']
    assert len(patients) == metadata['patients']
    assert {domain: len(cases) for domain, cases in wanted.items()} == metadata['encounters_by_domain']

    bindings = []
    for domain, (filename, id_field, start_field, end_field) in cohort.SOURCES.items():
        remaining = wanted[domain].copy()
        for row in cohort.csv_rows(root / 'data' / filename):
            case = cohort.encounter_key(domain, row[id_field])
            if case not in remaining:
                continue
            assert row[start_field] and row[start_field] < row[end_field]
            # Frozen patient key convention in build_viamed_expanded_dynamic_cohort_v1.key.
            subject = row['subject_id']
            patient = hashlib.sha256(f'event_rollout_confirmation_v1:{subject}'.encode()).hexdigest()
            assert patient == remaining.pop(case)
            bindings.append((row[id_field], case, patient, 'test', subject, row.get('hadm_id', ''),
                             row[start_field], row[end_field], domain))
        assert not remaining, f'{domain}: {len(remaining)} frozen cases could not be bound'
    frame = pd.DataFrame.from_records(bindings, columns=[
        'sid', 'case', 'patient', 'role', 'subject', 'hadm', 'start', 'end', 'domain',
    ])
    assert len(frame) == sum(metadata['encounters_by_domain'].values()) and patients == set(frame.patient)
    return frame, manifest_path, metadata


def ed_inputs(root, workspace, binding, pairs, ed):
    """Create just the ED sidecars consumed by the original vital-view worker."""
    selected = binding[(binding.domain == 'ed') & binding['case'].isin(pairs)]
    index = selected.set_index('sid').to_dict('index')
    sidecars = workspace / 'processed/viamed_multisource_reassessment_v1/evidence/ed'
    sidecars.mkdir(parents=True, mode=0o700)
    config = json.loads((root / '2/configs/clinical_trajectory_patient_binding_v1.json').read_text(encoding='utf-8'))
    matchers = {group: re.compile(r'\b(?:' + pattern + r')\b', re.I)
                for group, pattern in ed.PATTERNS.items()}
    matchers['chest_pain'] = re.compile(config['cohort']['normalized_regex'])
    intervals = {stay: (ed.parse_time(row['start']), ed.parse_time(row['end'])) for stay, row in index.items()}
    for table, record_type in [('triage', 'triage_context_untimed'), ('vitalsign', 'charted_vital_observation')]:
        filename = f'{ed.ED_DIR}/{table}.csv.gz'
        with gzip.open(sidecars / f'ed_{table}.jsonl.gz', 'xt', encoding='utf-8', compresslevel=1) as stream:
            writer = ed.Sidecar(stream)
            for ordinal, row in ed.source_rows(root / 'data' / filename):
                stay = row['stay_id']
                encounter = index.get(stay)
                if encounter is None or encounter['subject'] != row['subject_id']:
                    continue
                if table == 'triage':
                    text = ' '.join(unicodedata.normalize('NFKC', row['chiefcomplaint'] or '').lower().split())
                    groups = [group for group, matcher in matchers.items() if matcher.search(text)]
                    observed, payload = None, {'groups': groups or ['unclassified']}
                else:
                    observed = ed.parse_time(row['charttime'])
                    start, end = intervals[stay]
                    if observed is None or not start <= observed < end:
                        continue
                    values = ed.numeric_fields(row, ed.MEASURES)
                    if row['rhythm']:
                        values['rhythm'] = row['rhythm']
                    if not values:
                        continue
                    payload = {'values': values}
                keys = (encounter['case'], encounter['patient'], 'test')
                writer.write(keys, filename, ordinal, observed, record_type, payload)


def build(root, output):
    # The workspace stores clinical evidence. Keep the entire materialization private.
    os.umask(0o077)
    output.mkdir(mode=0o700)
    upstream = root / 'processed/viamed_multisource_reassessment_v1'
    original_dir = root / 'scripts/viamed_crosscomplaint_original_recipe_v1'
    upstream_dir = root / 'scripts/viamed_multisource_reassessment_v1'
    sys.path.insert(0, str(original_dir))
    original = import_source('_viamed_test_original_build', original_dir / 'build.py')
    cohort = import_source('_viamed_test_frozen_cohort', upstream_dir / 'cohort.py')
    ed = import_source('_viamed_test_frozen_ed', upstream_dir / 'ed.py')
    binding, manifest_path, metadata = test_binding(root, upstream, original, cohort)
    print(json.dumps({'stage': 'test_binding_complete', 'encounters': len(binding)}), flush=True)
    pairs, scan = original.lab_pairs(root, output, binding)
    workspace = output / 'private_workspace'
    workspace.mkdir(mode=0o700)
    (workspace / 'data').symlink_to(root / 'data', target_is_directory=True)
    ed_inputs(root, workspace, binding, pairs, ed)
    views, groups, ecg = original.vital_views(workspace, output, binding, pairs)

    cases_path = output / 'test_cases.jsonl.gz'
    membership = binding.set_index('case').to_dict('index')
    by_domain, patients = Counter(), set()
    with gzip.open(cases_path, 'xt', encoding='utf-8', compresslevel=1) as cases:
        for key in sorted(pairs):
            item = membership[key]
            assert item['role'] == 'test'
            case = dict(case_id=key, patient_key=item['patient'], split='test', domain=item['domain'],
                        groups=groups.get(key, ['not_ed_or_unclassified']), labs=pairs[key], views=views[key],
                        ecg=ecg[key][:1])
            cases.write(json.dumps(case, separators=(',', ':'), ensure_ascii=False, allow_nan=False) + '\n')
            by_domain[item['domain']] += 1
            patients.add(item['patient'])
    assert patients and sum(by_domain.values()) == len(pairs)
    receipt = dict(
        stage='TEST_EVIDENCE_READY', split='test', frozen_cohort_manifest_sha256=original.sha(manifest_path),
        original_test_role=metadata, candidate_rows=len(pairs), candidate_patients=len(patients),
        by_domain=dict(by_domain), lab_scan=scan, cases_sha256=original.sha(cases_path),
        original_build_sha256=original.sha(original_dir / 'build.py'),
        test_model_evaluation_run=False, test_training_used=False,
    )
    original.save(output / 'receipt.json', receipt)
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    build(args.root.resolve(), args.output.resolve())
