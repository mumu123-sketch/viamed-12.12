"""Screen all permitted encounters for recorded, comparable serial laboratory evidence."""
import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import sys
import time

import env


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()


def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    temp.replace(path)


def rows(path):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        for line in f:
            yield json.loads(line)


def rendered_examples(case):
    output = []
    for row in env.examples(case):
        prompt = json.dumps(row['model_input'], sort_keys=True, separators=(',', ':'))
        output.append((hashlib.sha256(prompt.encode()).digest(), row['target_action']['action_id'],
                       json.dumps(row, separators=(',', ':'))))
    return output


def bindings(root):
    import pandas as pd
    frames = []
    for domain in ('ed', 'hospital', 'icu'):
        path = root/'processed/viamed_multisource_reassessment_v1/private_bindings'/f'{domain}.csv.gz'
        frame = pd.read_csv(path, header=None, names=['sid', 'case', 'patient', 'role', 'subject', 'hadm', 'start', 'end'],
                            dtype=str, keep_default_na=False)
        assert set(frame.role) == {'train', 'valid'}
        frame['domain'] = domain
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def lab_pairs(root, out, binding):
    import pandas as pd
    raw = root/'data/mimic-iv-3.1/hosp/labevents.csv.gz'
    dictionary = pd.read_csv(root/'data/mimic-iv-3.1/hosp/d_labitems.csv.gz', dtype=str, keep_default_na=False)
    names = dictionary.set_index('itemid')[['label', 'fluid']].to_dict('index')
    use = ['subject_id', 'hadm_id', 'itemid', 'charttime', 'storetime', 'valuenum', 'valueuom', 'ref_range_lower', 'ref_range_upper']
    linked = binding[binding.hadm != ''].copy()
    linked.rename(columns={'subject': 'subject_id', 'hadm': 'hadm_id'}, inplace=True)
    pending, chosen = defaultdict(dict), {}
    counters = Counter()
    for chunk in pd.read_csv(raw, usecols=use, chunksize=500000, dtype=str, keep_default_na=False):
        counters['source_rows'] += len(chunk)
        num = pd.to_numeric(chunk.valuenum, errors='coerce')
        low = pd.to_numeric(chunk.ref_range_lower, errors='coerce')
        high = pd.to_numeric(chunk.ref_range_upper, errors='coerce')
        good = num.notna() & (low.notna() | high.notna()) & (chunk.valueuom != '')
        good &= ~(low.notna() & high.notna() & (low > high))
        chunk = chunk[good].copy()
        chunk['number'], chunk['low'], chunk['high'] = num[good], low[good], high[good]
        chunk = chunk[(chunk.charttime.str.len() >= 19) & (chunk.storetime.str.len() >= 19)]
        chunk = chunk[chunk.storetime >= chunk.charttime]
        chunk = chunk.merge(linked, on=['subject_id', 'hadm_id'], how='inner')
        chunk = chunk[(chunk.charttime >= chunk.start) & (chunk.storetime < chunk.end)]
        chunk = chunk[~chunk['case'].isin(chosen)]
        columns = ['case', 'itemid', 'valueuom', 'charttime', 'storetime', 'number', 'low', 'high']
        for key, item, unit, observed, ready, value, low, high in chunk[columns].itertuples(index=False, name=None):
            if key in chosen:
                continue
            label = names[item]
            identity = (item, unit.strip(), label['fluid'])
            # Require finite numeric source-supplied bounds, never infer a normal result from absence of a flag.
            if not math.isfinite(value) or not (math.isfinite(low) or math.isfinite(high)):
                continue
            record = dict(item=item, name=label['label'], fluid=label['fluid'], unit=unit,
                          observed=observed, available=ready, value=float(value),
                          lower=float(low) if math.isfinite(low) else None,
                          upper=float(high) if math.isfinite(high) else None,
                          out_of_reference=bool(math.isfinite(low) and value < low or math.isfinite(high) and value > high))
            previous_rows = pending[key].setdefault(identity, [])
            for previous in previous_rows:
                pair = sorted([previous, record], key=lambda r: r['available'])
                if pair[0]['observed'] < pair[1]['observed'] and pair[0]['available'] < pair[1]['available']:
                    chosen[key] = pair
                    pending.pop(key)
                    break
            else:
                previous_rows.append(record)
        if counters['source_rows'] % 5000000 == 0:
            print(json.dumps(dict(stage='laboratory_screen', pairs=len(chosen), **counters)), flush=True)
            save(out/'build_progress.json', dict(stage='laboratory_screen', pairs=len(chosen), **counters))
    save(out/'lab_pairs.json', chosen)
    print(json.dumps(dict(stage='lab_pairs_complete', pairs=len(chosen))), flush=True)
    return chosen, dict(counters)


def vital_views(root, out, binding, pairs):
    import pandas as pd
    selected = binding[binding['case'].isin(pairs)]
    observations = defaultdict(lambda: [defaultdict(lambda:defaultdict(set)), defaultdict(lambda:defaultdict(set))])
    rules = {'heartrate': (40, 131), 'resprate': (8, 25), 'sbp': (90, 220)}
    def take(key, observed, available, values):
        if key not in pairs:
            return
        for phase, result in enumerate(pairs[key]):
            if available >= result['available']:
                continue
            for field, value in values.items():
                if value is not None:
                    observations[key][phase][observed][field].add(value)
    base = root/'processed/viamed_multisource_reassessment_v1/evidence/ed'
    groups = {}
    for row in rows(base/'ed_triage.jsonl.gz'):
        if row['encounter_key'] in pairs:
            groups[row['encounter_key']] = row['groups']
    for row in rows(base/'ed_vitalsign.jsonl.gz'):
        take(row['encounter_key'], row['recorded_at'], row['recorded_at'], {k: v for k, v in row['values'].items() if k in rules})
    chart = root/'data/mimic-iv-3.1/icu/chartevents.csv.gz'
    # The fixed codes describe charted HR, respiratory rate, and non-invasive systolic BP.
    codes = {'220045': 'heartrate', '220210': 'resprate', '220179': 'sbp'}
    target = selected[selected.domain.isin(['hospital', 'icu'])].copy()
    target.rename(columns={'subject': 'subject_id', 'hadm': 'hadm_id'}, inplace=True)
    columns = ['subject_id', 'hadm_id', 'stay_id', 'charttime', 'storetime', 'itemid', 'valuenum']
    count = 0
    for chunk in pd.read_csv(chart, usecols=columns, dtype=str, keep_default_na=False, chunksize=1000000):
        count += len(chunk)
        chunk = chunk[chunk.itemid.isin(codes)].copy()
        chunk['value'] = pd.to_numeric(chunk.valuenum, errors='coerce')
        chunk = chunk[chunk.value.notna() & (chunk.storetime >= chunk.charttime)]
        chunk = chunk.merge(target, on=['subject_id', 'hadm_id'], how='inner')
        chunk = chunk[(chunk.charttime >= chunk.start) & (chunk.storetime < chunk.end)]
        chunk = chunk[(chunk.domain != 'icu') | (chunk.stay_id == chunk.sid)]
        for key, observed, available, item, value in chunk[['case', 'charttime', 'storetime', 'itemid', 'value']].itertuples(index=False, name=None):
            if math.isfinite(value):
                take(key, observed, available, {codes[item]: float(value)})
        if count % 10000000 == 0:
            print(json.dumps(dict(stage='icu_vital_screen', rows=count)), flush=True)
    ecg = defaultdict(list)
    # Acquisition metadata is linked by patient and unique ED encounter window.
    windows = defaultdict(list)
    for entry in selected[selected.domain == 'ed'].to_dict('records'):
        windows[entry['subject']].append(entry)
    with (root/'data/mimic-iv-ecg-1.0/record_list.csv').open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            clock = row['ecg_time']
            matches = [v for v in windows.get(row['subject_id'], ()) if v['start'] <= clock < v['end']]
            if len(matches) == 1 and clock < pairs[matches[0]['case']][1]['available']:
                ecg[matches[0]['case']].append(dict(acquired=True, interpretation='unavailable'))
    views = {}
    for key in pairs:
        views[key] = []
        for phase in (0, 1):
            snap, triggers = None, {}
            for clock, fields in sorted(observations[key][phase].items()):
                vals = {f:next(iter(v)) if len(v) == 1 else None for f,v in fields.items()}
                snap = dict(values=vals)
                for field,(low,high) in rules.items():
                    value = vals.get(field)
                    if value is not None and (value <= low or value >= high):
                        triggers.setdefault(field, dict(value=value))
            category = ('red' if triggers else 'no_observed_red' if snap and all(snap['values'].get(k) is not None for k in rules) else 'unknown')
            views[key].append(dict(vital_category=category, vitals=dict(latest=snap, observed_red=triggers)))
    save(out/'vital_context_cache.json',dict(views=views,groups=groups,ecg=ecg))
    return views, groups, ecg


def main(root):
    out = root/'processed/viamed_crosscomplaint_original_recipe_v1'
    out.mkdir(mode=0o700, exist_ok=True)
    assert not (out/'receipt.json').exists()
    binding = bindings(root)
    if (out/'lab_pairs.json').exists():
        pairs = json.loads((out/'lab_pairs.json').read_text())
        scan = json.loads((out/'lab_pair_cache_receipt.json').read_text())
        assert sha(out/'lab_pairs.json') == scan['sha256']
    else:
        pairs, scan = lab_pairs(root, out, binding)
    if (out/'vital_context_cache.json').exists():
        cached = json.loads((out/'vital_context_cache.json').read_text())
        views, groups, ecg = cached['views'],cached['groups'],defaultdict(list,cached['ecg'])
    else:
        views, groups, ecg = vital_views(root, out, binding, pairs)
    membership = binding.set_index('case').to_dict('index')
    counts, patients = Counter(), defaultdict(set)
    handles = {s: gzip.open(out/f'{s}_cases.jsonl.gz', 'xt', compresslevel=1) for s in ('train', 'sft_select', 'rl_dev')}
    total = 0
    seen = {}
    try:
        for key in sorted(pairs):
            item = membership[key]
            role = item['role']
            if role == 'valid':
                role = 'sft_select' if int(hashlib.sha256(('sft-select:'+item['patient']).encode()).hexdigest()[:8], 16) % 2 == 0 else 'rl_dev'
            case = dict(case_id=key, patient_key=item['patient'], split=role, domain=item['domain'],
                        groups=groups.get(key, ['not_ed_or_unclassified']), labs=pairs[key], views=views[key], ecg=ecg[key][:1])
            handles[role].write(json.dumps(case, separators=(',', ':'))+'\n')
            counts[f'{role}:cases'] += 1
            counts[f'{role}:domain:{item["domain"]}'] += 1
            for group in case['groups']:
                counts[f'{role}:group:{group}'] += 1
            patients[role].add(item['patient'])
    finally:
        for f in handles.values():
            f.close()
    print(json.dumps(dict(stage='CASE_FILES_COMPLETE',counts=dict(counts))),flush=True)
    signatures = set()
    def unique_cases():
        for case in rows(out/'train_cases.jsonl.gz'):
            # This only skips full cases whose every visible state and label is
            # identical. All episode files remain complete for rollout evaluation.
            semantic = dict(labs=[{k:v for k,v in r.items() if k not in ('item','observed','available')} for r in case['labs']],
                            views=case['views'],ecg=case['ecg'])
            signature = hashlib.sha256(json.dumps(semantic,sort_keys=True,separators=(',',':')).encode()).digest()
            if signature in signatures:
                counts['duplicate_semantic_sft_case_removed'] += 1
                continue
            signatures.add(signature)
            yield case
    import multiprocessing
    with multiprocessing.Pool(4) as pool, gzip.open(out/'sft_train.jsonl.gz', 'xt', compresslevel=1) as examples:
        for case_number, generated in enumerate(pool.imap(rendered_examples,unique_cases(),chunksize=8),1):
            for key_hash,action,serialized in generated:
                    assert key_hash not in seen or seen[key_hash] == action
                    if key_hash in seen:
                        counts['duplicate_sft_prompt_removed'] += 1
                        continue
                    seen[key_hash] = action
                    examples.write(serialized+'\n')
                    total += 1
            if total and total % 50000 < 100:
                print(json.dumps(dict(stage='materialize', rows=total, processed_train_cases=case_number)), flush=True)
    assert all(patients.values()) and not (patients['train'] & patients['sft_select'] or patients['train'] & patients['rl_dev'] or patients['sft_select'] & patients['rl_dev'])
    receipt = dict(stage='DATA_READY', all_eligible_encounters_used=True, counts=dict(counts),
                   patients={k:len(v) for k,v in patients.items()}, train_rows=total,
                   optimizer_updates=math.ceil(total/8), scan=scan, test_used=False,
                   outputs={p.name:sha(p) for p in out.glob('*.jsonl.gz')})
    save(out/'receipt.json', receipt)
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
