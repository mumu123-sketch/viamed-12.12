"""Release patient-disjoint, evidence-qualified splits at the original SFT budget."""
from collections import Counter, defaultdict, deque
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys


NAME = 'viamed_crosscomplaint_evidence_subset_v1'
PARENT = 'viamed_crosscomplaint_original_recipe_v1'
FULL = 'viamed_multisource_reassessment_v1'
SALT = 'viamed-crosscomplaint-evidence-subset-v1'
DOMAINS = ('ed', 'hospital', 'icu')
VITAL_FIELDS = ('heartrate', 'resprate', 'sbp')
SFT_ROWS_PER_DOMAIN = 12320
SFT_SELECT_CASES = dict(ed=32, hospital=32, icu=31)
RL_DEV_CASES = dict.fromkeys(DOMAINS, 100)
TEST_CASES = dict.fromkeys(DOMAINS, 100)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def records(path):
    with gzip.open(path, 'rt', encoding='utf-8') as handle:
        for line in handle:
            yield json.loads(line)


def compact(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def write_records(path, values):
    with path.open('xb') as file, gzip.GzipFile(fileobj=file, mode='wb', mtime=0, compresslevel=2) as handle:
        for value in values:
            handle.write((compact(value) + '\n').encode('utf-8'))


def write_receipt(path, value):
    temp = path.with_suffix('.tmp')
    with temp.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
    temp.replace(path)


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def reference_supported(row):
    value, lower, upper = row['value'], row['lower'], row['upper']
    if not finite(value) or not (finite(lower) or finite(upper)):
        return False
    if any(x is not None and not finite(x) for x in (lower, upper)):
        return False
    if lower is not None and upper is not None and lower > upper:
        return False
    expected = (lower is not None and value < lower) or (upper is not None and value > upper)
    return row['out_of_reference'] is expected


def eligibility(case):
    first, repeat = case['labs']
    if not first['item'] or not first['unit'].strip() or not first['fluid'].strip():
        return 'unresolved_laboratory_identity'
    if first['item'] != repeat['item'] or first['fluid'] != repeat['fluid'] or first['unit'].strip() != repeat['unit'].strip():
        return 'incomparable_laboratory_pair'
    if not (first['observed'] <= first['available'] < repeat['available']
            and first['observed'] < repeat['observed'] <= repeat['available']):
        return 'unresolved_laboratory_order'
    if not (reference_supported(first) and reference_supported(repeat)):
        return 'unresolved_laboratory_reference'
    view = case['views'][1]['vitals']
    snapshot = view['latest']
    visible = snapshot['values'] if snapshot is not None else {}
    supported = any(finite(visible.get(field)) or finite(view['observed_red'].get(field, {}).get('value'))
                    for field in VITAL_FIELDS)
    return 'eligible' if supported else 'no_independent_visible_vital_evidence'


def stratum(case):
    first, repeat = case['labs']
    lab = f"{int(first['out_of_reference'])}{int(repeat['out_of_reference'])}"
    return case['views'][1]['vital_category'], lab


def rank(case):
    return hashlib.sha256(f"{SALT}:{case['patient_key']}:{case['case_id']}".encode()).digest()


def distribute(values):
    """Cycle across the observed reference-status and vital-evidence strata."""
    strata = defaultdict(list)
    for case in values:
        strata[stratum(case)].append(case)
    pending = deque(deque(sorted(bucket, key=rank)) for _, bucket in sorted(strata.items()))
    while pending:
        current = pending.popleft()
        yield current.popleft()
        if current:
            pending.append(current)


def domain_order(values):
    iterators = {name: iter(distribute(values[name])) for name in DOMAINS}
    while iterators:
        for domain in tuple(iterators):
            case = next(iterators[domain], None)
            if case is None:
                del iterators[domain]
            else:
                yield domain, case


def collect(path, expected_split, allowed):
    pool = defaultdict(list)
    counts = Counter()
    cases = set()
    for case in records(path):
        assert case['split'] == expected_split and case['patient_key'] in allowed
        assert case['domain'] in DOMAINS and case['case_id'] not in cases
        cases.add(case['case_id'])
        reason = eligibility(case)
        counts[reason] += 1
        counts[f"{case['domain']}:{reason}"] += 1
        if reason == 'eligible':
            pool[case['domain']].append(case)
    return pool, dict(counts)


def eval_subset(pool, targets):
    counts = Counter()
    patient_keys = set()
    selected = []
    for domain, case in domain_order(pool):
        if counts[domain] == targets[domain] or case['patient_key'] in patient_keys:
            continue
        counts[domain] += 1
        patient_keys.add(case['patient_key'])
        selected.append(case)
        if len(selected) == sum(targets.values()):
            break
    if dict(counts) != targets:
        raise ValueError(f'Insufficient eligible patients for fixed validation/test quotas: {dict(counts)}')
    return selected


def training_subset(pool, examples):
    counts = Counter()
    patient_keys = set()
    selected = []
    material = []
    seen = {}
    for domain, case in domain_order(pool):
        room = SFT_ROWS_PER_DOMAIN - counts[domain]
        if not room or case['patient_key'] in patient_keys:
            continue
        new = []
        for row in examples(case):
            fingerprint = hashlib.sha256(compact(row['model_input']).encode()).digest()
            action = row['target_action']['action_id']
            if fingerprint in seen:
                if seen[fingerprint] != action:
                    raise ValueError('Conflicting target for identical visible prompt')
                continue
            new.append((fingerprint, action, row))
        if not new:
            continue
        chosen = new[:room]
        for fingerprint, action, row in chosen:
            seen[fingerprint] = action
            material.append(dict(row, case_id=case['case_id'], domain=domain))
        counts[domain] += len(chosen)
        patient_keys.add(case['patient_key'])
        selected.append(case)
        if len(material) == SFT_ROWS_PER_DOMAIN * len(DOMAINS):
            break
    assert counts == Counter(dict.fromkeys(DOMAINS, SFT_ROWS_PER_DOMAIN))
    return selected, material


def summary(selected):
    groups = Counter(group for case in selected if case['domain'] == 'ed' for group in case['groups'])
    return dict(cases=len(selected), patients=len({case['patient_key'] for case in selected}),
                domains=dict(Counter(case['domain'] for case in selected)), ed_complaint_groups=dict(groups),
                strata={str(k):v for k, v in sorted(Counter((case['domain'], *stratum(case)) for case in selected).items())})


def patients_from_manifest(full, split, manifest):
    path = full/split/'patients.jsonl.gz'
    assert digest(path) == manifest['outputs'][split]['patients_sha256']
    values = {r['patient_key'] for r in records(path) if r['split'] == split}
    assert len(values) == manifest['outputs'][split]['patients']
    return values


def verify_tasks(env, cases):
    for case in cases:
        for branch, sequence, begin in env.branches(case):
            node = env.initial_node()
            for action in sequence:
                node, _ = env.transition(case, node, action)
            if not env.qualified(case, node) or len(sequence) > 24:
                raise ValueError(f'Unsupported completion witness for {branch}')


def prepare(root):
    source = root/'processed'/PARENT
    out = root/'processed'/NAME
    full = root/'processed'/FULL
    parent = json.loads((source/'receipt.json').read_text())
    split_manifest = json.loads((full/'split_manifest.json').read_text())
    assert parent['stage'] == 'DATA_READY' and not parent['test_used']
    assert split_manifest['status'] == 'FROZEN_DISJOINT' and not any(split_manifest['intersections'].values())
    paths = {role: source/f'{role}_cases.jsonl.gz' for role in ('train', 'sft_select', 'rl_dev')}
    assert all(digest(p) == parent['outputs'][p.name] for p in paths.values())
    sys.path.insert(0, str(root/'scripts'/PARENT))
    import env

    allowed = {s: patients_from_manifest(full, s, split_manifest) for s in ('train', 'valid', 'test')}
    train_pool, train_stats = collect(paths['train'], 'train', allowed['train'])
    sel_pool, sel_stats = collect(paths['sft_select'], 'sft_select', allowed['valid'])
    dev_pool, dev_stats = collect(paths['rl_dev'], 'rl_dev', allowed['valid'])
    train, material = training_subset(train_pool, env.examples)
    selection = eval_subset(sel_pool, SFT_SELECT_CASES)
    development = eval_subset(dev_pool, RL_DEV_CASES)
    for cohort in (train, selection, development):
        verify_tasks(env, cohort)
    held_out = {c['patient_key'] for c in selection} | {c['patient_key'] for c in development}
    assert len(held_out) == len(selection) + len(development)
    assert not held_out & {c['patient_key'] for c in train}
    assert not (held_out | {c['patient_key'] for c in train}) & allowed['test']
    source_hashes = dict(parent_receipt=digest(source/'receipt.json'), frozen_splits=digest(full/'split_manifest.json'),
                         selector=digest(Path(__file__)), environment=digest(Path(env.__file__)))
    out.mkdir(mode=0o700)
    for split in ('train', 'valid', 'test'):
        (out/split).mkdir(mode=0o700)
    outputs = {
        'train/cases.jsonl.gz': train,
        'train/sft_train.jsonl.gz': material,
        'valid/sft_select_cases.jsonl.gz': selection,
        'valid/rl_dev_cases.jsonl.gz': development,
    }
    for name, values in outputs.items():
        write_records(out/name, values)
    result = dict(stage='TRAIN_VALID_READY_TEST_RESERVED', source_hashes=source_hashes,
                  train=summary(train), sft_select=summary(selection), rl_dev=summary(development),
                  scanned=dict(train=train_stats, sft_select=sel_stats, rl_dev=dev_stats),
                  train_rows=len(material), updates=len(material)//8,
                  supervision_branches=dict(Counter(x['branch'] for x in material)),
                  test=dict(status='EXPECTED_FROM_FROZEN_TEST_ROLE', original_patients=len(allowed['test']), targets=TEST_CASES),
                  original_role_overlap=0, test_evaluated=False,
                  outputs={name:digest(out/name) for name in outputs})
    write_receipt(out/'train_valid_receipt.json', result)
    print(compact(dict(stage=result['stage'], train_rows=result['train_rows'],
                       train=summary(train)['domains'], sft_select=len(selection), rl_dev=len(development))), flush=True)


def finalize(root, test_source):
    out = root/'processed'/NAME
    full = root/'processed'/FULL
    prior = json.loads((out/'train_valid_receipt.json').read_text())
    source_receipt = json.loads((test_source/'receipt.json').read_text())
    assert source_receipt['stage'] == 'TEST_EVIDENCE_READY'
    assert source_receipt['cases_sha256'] == digest(test_source/'test_cases.jsonl.gz')
    assert not source_receipt['test_model_evaluation_run'] and not source_receipt['test_training_used']
    test_manifest = json.loads((full/'split_manifest.json').read_text())
    assert digest(full/'split_manifest.json') == prior['source_hashes']['frozen_splits']
    assert source_receipt['frozen_cohort_manifest_sha256'] == prior['source_hashes']['frozen_splits']
    assert digest(Path(__file__)) == prior['source_hashes']['selector']
    assert all(digest(out/p) == h for p,h in prior['outputs'].items())
    allowed = patients_from_manifest(full, 'test', test_manifest)
    test_pool, counts = collect(test_source/'test_cases.jsonl.gz', 'test', allowed)
    selected = eval_subset(test_pool, TEST_CASES)
    seen = set()
    for name in ('train/cases.jsonl.gz', 'valid/sft_select_cases.jsonl.gz', 'valid/rl_dev_cases.jsonl.gz', 'test'):
        examples = selected if name == 'test' else list(records(out/name))
        keys = {c['patient_key'] for c in examples}
        assert len(keys) == len(examples) and not seen & keys
        seen.update(keys)
    sys.path.insert(0, str(root/'scripts'/PARENT))
    import env

    assert digest(Path(env.__file__)) == prior['source_hashes']['environment']
    verify_tasks(env, selected)
    path = out/'test/cases.jsonl.gz'
    write_records(path, selected)
    prior['outputs']['test/cases.jsonl.gz'] = digest(path)
    prior.update(stage='DATASET_COMPLETE', test=summary(selected), test_scanned=counts,
                 test_materialization_sha256=digest(test_source/'receipt.json'), patient_overlap=0)
    write_receipt(out/'receipt.json', prior)
    print(compact(dict(stage=prior['stage'], train_rows=prior['train_rows'], valid=prior['sft_select']['cases']+prior['rl_dev']['cases'],
                       test=len(selected), patient_overlap=0, test_evaluated=False)), flush=True)


if __name__ == '__main__':
    root = Path(sys.argv[1]).resolve()
    if sys.argv[2] == 'prepare':
        prepare(root)
    elif sys.argv[2] == 'finalize':
        finalize(root, Path(sys.argv[3]).resolve())
    else:
        raise ValueError('Expected prepare or finalize')
