"""Frozen development recovery evaluation of the selected, unchanged shared SFT."""
from collections import Counter, defaultdict
import fcntl
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/home/liuyuli/code-ty/6')
RECIPE = ROOT/'scripts/viamed_crosscomplaint_original_recipe_v1'
sys.path.insert(0, str(RECIPE))
from build import rows, save, sha
import env

OUT = ROOT/'outputs/viamed_crosscomplaint_evidence_subset_recovery_eval_v1'
DATA = ROOT/'processed/viamed_crosscomplaint_evidence_subset_v1'
SFT = ROOT/'outputs/viamed_crosscomplaint_evidence_subset_sft_v1'
ORIGINAL = ROOT/'2/reproducibility/viamed_91_93_v1/frozen/6/2/scripts/run_viamed_fresh_sft_composite_recovery_rl_pilot_v6.py'
CFG = dict(max_policy_steps=24, max_new_tokens=8, batch_size=16, max_sequence_tokens=2048,
           do_sample=False, controller=False, min_free_mib=16384, excluded_gpus=['0', '6'])


def tasks(cases):
    result, excluded = [], Counter()
    for case in cases:
        assert case['split'] == 'rl_dev'
        result.append(dict(case_id=case['case_id'], family='clean', branch='clean', prefix=[]))
        for branch, sequence, begin in env.branches(case)[1:]:
            result.append(dict(case_id=case['case_id'], family='simple_recovery',
                               branch=branch, prefix=sequence[:begin]))
        # Original composite start: repeat ordered but hidden, one wrong initial assessment.
        wrong = 'A09' if case['labs'][0]['out_of_reference'] else 'A08'
        if wrong == env.expected(case):
            excluded['not_a_correction'] += 1
            continue
        canonical = env.canonical(case)
        prefix = canonical[:canonical.index('A02') + 1] + [wrong]
        result.append(dict(case_id=case['case_id'], family='composite_recovery',
                           branch='assessment_correction', prefix=prefix))
    # Evaluate the requested composite family first; preserve deterministic within-family order.
    order = {'composite_recovery': 0, 'simple_recovery': 1, 'clean': 2}
    result.sort(key=lambda row: order[row['family']])
    return result, dict(excluded)


def replay(case, prefix):
    node = env.initial_node()
    for action in prefix:
        node, _ = env.transition(case, node, action)
    return node


def prepare():
    OUT.mkdir(mode=0o700)
    receipt = json.loads((DATA/'receipt.json').read_text())
    selected = json.loads((SFT/'shared_sft/selected_checkpoint.json').read_text())
    assert receipt['stage'] == 'DATASET_COMPLETE' and receipt['patient_overlap'] == 0
    assert selected['reload_verified'] and selected['reloaded_action_traces_identical']
    assert not selected['test_used'] and not receipt['test_evaluated']
    dev = DATA/'valid/rl_dev_cases.jsonl.gz'
    assert sha(dev) == receipt['outputs']['valid/rl_dev_cases.jsonl.gz']
    cases = list(rows(dev))
    assert len(cases) == len({c['case_id'] for c in cases}) == len({c['patient_key'] for c in cases}) == 300
    assert Counter(c['domain'] for c in cases) == {'ed': 100, 'hospital': 100, 'icu': 100}
    for name in ('train/cases.jsonl.gz', 'valid/sft_select_cases.jsonl.gz'):
        assert sha(DATA/name) == receipt['outputs'][name]
        assert not {c['patient_key'] for c in cases} & {c['patient_key'] for c in rows(DATA/name)}
    checkpoints = {str(Path(selected['checkpoint'])/name): digest
                   for name, digest in selected['selected_checkpoint_files_sha256'].items()}
    assert all(sha(Path(name)) == digest for name, digest in checkpoints.items())
    dependencies = {str(p): sha(p) for p in (RECIPE/'env.py', RECIPE/'build.py',
                    ROOT/'2/scripts/sft_v2_format.py', ORIGINAL, DATA/'receipt.json',
                    dev, SFT/'shared_sft/selected_checkpoint.json')}
    old_release = json.loads((SFT/'release.json').read_text())
    assert all(dependencies[k] == v for k, v in old_release['dependencies'].items() if k in dependencies)
    entries, excluded = tasks(cases)
    by_case = {c['case_id']: c for c in cases}
    for entry in entries:
        case = by_case[entry['case_id']]
        node = replay(case, entry['prefix'])
        witness = env.completion_actions(case, node)
        assert witness and env.qualified(case, replay(case, entry['prefix'] + list(witness)))
        if entry['family'] == 'composite_recovery':
            assert not node.phase and node.requested and not node.terminal
            assert 'A04' in witness and 'A06' in witness
            before = env.model_input(case, node, entry['prefix'])
            assert len(before['patient_evidence']['laboratory']) == 1
            changed = json.loads(json.dumps(case))
            changed['labs'][1]['value'] = -987654321
            changed['views'][1] = {'hidden_future_probe': True}
            changed['ecg'] = [{'hidden_future_probe': True}]
            assert before == env.model_input(changed, node, entry['prefix'])
    manifest = dict(tasks=entries, excluded_composite=excluded,
                    counts=dict(Counter(row['family'] for row in entries)), patients=300,
                    composite_rule='canonical through A02, opposite of initial reference status; exclude if already final-correct',
                    reference_mapping='source lower/upper laboratory intervals replace chest-only upper troponin bound',
                    test_used=False)
    save(OUT/'task_manifest.json', manifest)
    release = dict(checkpoint=selected['checkpoint'], checkpoint_files=checkpoints,
                   source={str(Path(__file__).resolve()): sha(Path(__file__).resolve())},
                   dependencies=dependencies, manifest_sha256=sha(OUT/'task_manifest.json'), config=CFG,
                   original_constructor=str(ORIGINAL), seed=20261091, test_used=False,
                   mode='unconstrained_greedy_closed_loop', created=time.time())
    save(OUT/'release.json', release)
    save(OUT/'preflight.json', dict(passed=True, counts=manifest['counts'],
         reachable_prefixes=len(entries), future_visibility_checked=True, patient_overlap=0, test_used=False))
    save(OUT/'status.json', dict(stage='PREPARED', counts=manifest['counts'], updated=time.time()))
    print(json.dumps(dict(stage='PREPARED', counts=manifest['counts'], excluded_composite=excluded)), flush=True)


def aggregate(records):
    people = defaultdict(list)
    for row in records:
        people[row['patient_key']].append(row)
    fields = ('qualified_completion', 'repair_selected', 'post_repair_continuation', 'destructive',
              'unqualified_finalize', 'malformed', 'unavailable', 'truncated', 'no_progress_rate', 'action_count')
    return dict(tasks=len(records), patients=len(people), qualified=sum(r['qualified_completion'] for r in records),
                patient_macro={k: sum(sum(r[k] for r in group)/len(group) for group in people.values())/len(people)
                               for k in fields})


def run():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, str(ROOT/'2/scripts'))
    from sft_v2_format import format_prompt
    release = json.loads((OUT/'release.json').read_text())
    for field in ('source', 'dependencies', 'checkpoint_files'):
        assert all(sha(Path(p)) == digest for p, digest in release[field].items())
    assert sha(OUT/'task_manifest.json') == release['manifest_sha256']
    torch.manual_seed(release['seed'])
    manifest = json.loads((OUT/'task_manifest.json').read_text())
    cases = {c['case_id']: c for c in rows(DATA/'valid/rl_dev_cases.jsonl.gz')}
    tokenizer = AutoTokenizer.from_pretrained(release['checkpoint'], local_files_only=True)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokenizer.padding_side = 'left'
    model = AutoModelForCausalLM.from_pretrained(release['checkpoint'], torch_dtype=torch.bfloat16,
              local_files_only=True, low_cpu_mem_usage=True, attn_implementation='sdpa').to('cuda:0')
    model.eval()
    model.config.use_cache = True
    started, records = time.monotonic(), []
    def progress(stage):
        value = dict(stage=stage, pid=os.getpid(), tasks_done=len(records), tasks_total=len(manifest['tasks']),
                     elapsed_seconds=time.monotonic()-started, peak_memory_mib=torch.cuda.max_memory_allocated()/2**20,
                     updated=time.time(), test_used=False,
                     completed_by_family=dict(Counter(r['family'] for r in records)))
        save(OUT/'progress.json', value)
        print(json.dumps(value), flush=True)
    progress('MODEL_LOADED')
    with gzip.open(OUT/'traces.jsonl.gz', 'xt', compresslevel=1) as trace:
        for begin in range(0, len(manifest['tasks']), CFG['batch_size']):
            group = manifest['tasks'][begin:begin+CFG['batch_size']]
            states = [dict(entry=e, case=cases[e['case_id']], node=replay(cases[e['case_id']], e['prefix']),
                           history=list(e['prefix']), generated=[], done=False, malformed=False, unavailable=False,
                           no_progress=0, steps=[], repair_selected=False, post_repair_continuation=False) for e in group]
            for step in range(1, CFG['max_policy_steps']+1):
                active = [s for s in states if not s['done']]
                if not active:
                    break
                prompts = [format_prompt(env.model_input(s['case'], s['node'], s['history'])) for s in active]
                tokens = tokenizer(prompts, add_special_tokens=False, padding=True, return_tensors='pt').to('cuda:0')
                assert tokens.input_ids.shape[1]+CFG['max_new_tokens'] <= CFG['max_sequence_tokens']
                with torch.inference_mode():
                    result = model.generate(**tokens, do_sample=False, max_new_tokens=CFG['max_new_tokens'],
                                            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
                texts = tokenizer.batch_decode(result[:, tokens.input_ids.shape[1]:], skip_special_tokens=True)
                for s, text in zip(active, texts):
                    action = text.strip()
                    s['history'].append(action)
                    s['generated'].append(action)
                    if action not in env.actions(s['node']):
                        s['done'] = True
                        s['malformed'] = action not in env.CATALOG
                        s['unavailable'] = not s['malformed']
                        s['steps'].append(dict(action=action, executed=False))
                        continue
                    was_repaired = s['repair_selected']
                    s['node'], meta = env.transition(s['case'], s['node'], action)
                    s['no_progress'] += not meta['progress']
                    s['done'] = bool(s['node'].terminal)
                    branch = s['entry']['branch']
                    repaired = (s['node'].assessment == env.expected(s['case']) if branch == 'assessment_correction'
                                else s['node'].disposition == env.disposition(s['case']) and s['node'].assessment_before_disposition
                                if branch == 'disposition_correction' else env.ready_to_finalize(s['case'], s['node'])
                                if branch == 'omitted_evidence_completion' else False)
                    s['repair_selected'] |= repaired
                    s['post_repair_continuation'] |= was_repaired and meta['progress']
                    s['steps'].append(dict(action=action, executed=True, progress=meta['progress'], destroying=meta['destroying']))
            for s in states:
                node = s['node']
                row = dict(**s['entry'], patient_key=s['case']['patient_key'], domain=s['case']['domain'],
                           qualified_completion=env.qualified(s['case'], node), destructive=node.terminal == 'premature',
                           unqualified_finalize=node.terminal == 'premature' and s['generated'][-1] == 'A13',
                           malformed=s['malformed'], unavailable=s['unavailable'], truncated=not s['done'],
                           no_progress_rate=s['no_progress']/max(1,len(s['generated'])), action_count=len(s['generated']),
                           repair_selected=s['repair_selected'], post_repair_continuation=s['post_repair_continuation'],
                           first_irreversible_step=next((i+1 for i,t in enumerate(s['steps']) if t.get('destroying')), None),
                           actions=s['generated'], steps=s['steps'], test_used=False)
                records.append(row)
                trace.write(json.dumps(row)+'\n')
            trace.flush()
            progress('EVALUATING')
            families = sorted({r['family'] for r in records})
            save(OUT/'partial_results.json', {f: aggregate([r for r in records if r['family']==f]) for f in families})
    assert len(records) == len(manifest['tasks'])
    result = dict(stage='COMPLETE', release_sha256=sha(OUT/'release.json'), trace_sha256=sha(OUT/'traces.jsonl.gz'),
                  by_family={f: aggregate([r for r in records if r['family']==f]) for f in manifest['counts']},
                  by_branch={b: aggregate([r for r in records if r['family']=='simple_recovery' and r['branch']==b])
                             for b in sorted({r['branch'] for r in records if r['family']=='simple_recovery'})},
                  by_domain={d: {f: aggregate([r for r in records if r['domain']==d and r['family']==f])
                                  for f in manifest['counts'] if any(r['domain']==d and r['family']==f for r in records)}
                             for d in ('ed','hospital','icu')}, test_used=False)
    save(OUT/'results.json', result)
    progress('COMPLETE')


def cards():
    data = subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'], text=True)
    return {i: dict(uuid=u, free=int(f)) for line in data.splitlines()
            for i,u,f in [[v.strip() for v in line.split(',')]] if i not in CFG['excluded_gpus']}


def queue():
    lease = (OUT/'controller.lock').open('a')
    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert not (OUT/'traces.jsonl.gz').exists(), 'An existing attempt must be preserved'
    previous = {}
    while True:
        current = cards()
        for card in sorted(current, key=lambda c: -current[c]['free']):
            now = current[card]
            if card not in previous or previous[card]['uuid'] != now['uuid'] or min(previous[card]['free'],now['free']) < CFG['min_free_mib']:
                continue
            gpu = (ROOT/f'2/outputs/gpu_locks/gpu_{card}.lock').open('a')
            try:
                fcntl.flock(gpu, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                gpu.close()
                continue
            latest = cards()[card]
            if latest['uuid'] != now['uuid'] or latest['free'] < CFG['min_free_mib']:
                gpu.close()
                continue
            settings = dict(os.environ, CUDA_VISIBLE_DEVICES=now['uuid'], TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='8')
            with (OUT/'worker.log').open('x') as log:
                worker = subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve()),'run'],
                     env=settings, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, pass_fds=(gpu.fileno(),))
                while worker.poll() is None:
                    p=OUT/'progress.json'
                    progress=json.loads(p.read_text()) if p.exists() else dict(stage='STARTING')
                    save(OUT/'status.json',dict(progress, controller_pid=os.getpid(), worker_pid=worker.pid,
                         gpu=card, free_mib_at_admission=latest['free'], updated=time.time()))
                    time.sleep(10)
                save(OUT/'status.json',dict(stage='COMPLETE' if worker.returncode==0 else 'FAILED',
                     controller_pid=os.getpid(), worker_pid=worker.pid, gpu=card, returncode=worker.returncode, updated=time.time()))
            gpu.close()
            return
        previous = current
        save(OUT/'status.json',dict(stage='WAITING_GPU',controller_pid=os.getpid(), min_free_mib=CFG['min_free_mib'],
             excluded_gpus=CFG['excluded_gpus'], updated=time.time()))
        time.sleep(15)


if __name__ == '__main__':
    try:
        {'prepare':prepare,'run':run,'queue':queue}[sys.argv[1]]()
    except Exception as error:
        if OUT.exists():
            save(OUT/f'failure_{sys.argv[1]}.json',dict(error=repr(error), pid=os.getpid(), updated=time.time()))
        raise

