"""Build auditable independent evidence layers without model-side effects."""
from collections import defaultdict
import json
import os
from pathlib import Path
import sys
import time

from catalog import source_catalog
from cohort import atom_json, read_index, sha


def lookup_for(admissions, ed):
    ed_by_patient = defaultdict(list)
    for case in ed.values():
        ed_by_patient[case[3]].append(case)

    def lookup(subject_id, admission_id, at):
        hospital = admissions.get(admission_id) if admission_id else None
        if admission_id and (hospital is None or hospital[3] != subject_id):
            return None
        ed_matches = [case[0] for case in ed_by_patient.get(subject_id, ())
                      if (not admission_id or case[4] == admission_id) and case[5] <= at <= case[6]]
        if len(ed_matches) == 1:
            return ed_matches[0]
        if ed_matches:
            return None
        if hospital is not None and hospital[5] <= at <= hospital[6]:
            return hospital[0]
        return None

    return lookup


def catalog(root, release):
    report = source_catalog(root/'data')
    assert report['table_count'] == 49
    report['splits'] = 'split_manifest.json'
    report['scoring'] = 'existing chest-pain task only; other evidence layers require task definitions'
    atom_json(release/'source_catalog.json', report)
    prior = root/'2/processed/viamed_evidence_transition_rl_v1/attempt02'
    frozen = json.loads((prior/'release.json').read_text())
    assert sha(prior/'tasks.jsonl.gz') == frozen['task_sha256']
    assert sha(prior/'train.jsonl') == frozen['train_sha256']
    return dict(table_count=report['table_count'], scoring_reference={
        'tasks': str(prior/'tasks.jsonl.gz'), 'sft_candidates': str(prior/'train.jsonl'),
        'role_mapping': {'train': 'train', 'new_development': 'valid'},
        'sft_reference_filter': {'kind': 'reference'},
        'tasks_sha256': frozen['task_sha256'], 'training_source_sha256': frozen['train_sha256']})


def run(root, stage, source=None):
    from ed import build_ed
    from hospital import build_hospital
    from icu import build_icu

    release = root/'processed/viamed_multisource_reassessment_v1'
    data = root/'data'
    split = json.loads((release/'split_manifest.json').read_text())
    assert split['status'] == 'FROZEN_DISJOINT' and not any(split['intersections'].values())
    stage_id = stage if source is None else f'{stage}_{source}'
    statuses = release/'status'
    statuses.mkdir(exist_ok=True, mode=0o700)
    status_path = statuses/f'{stage_id}.json'
    assert not status_path.exists()
    started = time.time()
    atom_json(status_path, dict(phase='RUNNING', pid=os.getpid(), started_unix=started))
    try:
        if stage == 'catalog':
            result = catalog(root, release)
        elif stage == 'ed':
            destination = release/'evidence/ed'
            destination.mkdir(parents=True, mode=0o700)
            binding = root/'2/configs/clinical_trajectory_patient_binding_v1.json'
            regex = json.loads(binding.read_text())['cohort']['normalized_regex']
            result = build_ed(data, destination, read_index(release, 'ed'), regex)
        elif stage == 'icu':
            destination = release/'evidence/icu'
            destination.mkdir(parents=True, mode=0o700)
            result = build_icu(data, destination, read_index(release, 'icu'))
        elif stage == 'hospital':
            lookup = lookup_for(read_index(release, 'hospital'), read_index(release, 'ed'))
            result = build_hospital(data, release/'evidence/hospital', lookup, sources=[source])
        else:
            raise ValueError(stage)
        atom_json(status_path, dict(phase='COMPLETE', result=result, seconds=time.time()-started))
    except BaseException as error:
        atom_json(status_path, dict(phase='FAILED', error=repr(error), seconds=time.time()-started))
        raise


if __name__ == '__main__':
    run(Path(sys.argv[1]).resolve(), *sys.argv[2:])
