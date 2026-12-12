"""Same frozen development tasks, FP32 RL weights with BF16 inference."""
from collections import Counter, defaultdict
import gzip
import json
import os
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import ROOT, OUT as CAMPAIGN, rows, save, sha, env, base, checked_release
replay=base.replay
from action_policy import choose
DATA = ROOT/'processed/viamed_crosscomplaint_evidence_subset_v1'
CFG = dict(max_policy_steps=24,max_new_tokens=8,batch_size=1,max_sequence_tokens=2048)
LIMIT=int(sys.argv[2])
OUT = CAMPAIGN/sys.argv[1]/f'evaluation-{LIMIT:03d}'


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
    model = AutoModelForCausalLM.from_pretrained(release['checkpoint'], torch_dtype=torch.float32,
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
                assert len(active) == 1
                action, scores = choose(model, tokenizer, tokens.input_ids[0].tolist(), list(env.CATALOG), 'cuda:0')
                texts = [action]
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

if __name__ == '__main__':
    release,digest=checked_release()
    assert LIMIT in (32,128) and sys.argv[1] in release['methods']
    trained=json.loads((CAMPAIGN/sys.argv[1]/f'trained-{LIMIT:03d}.json').read_text())
    assert trained['method']==sys.argv[1] and trained['opportunities']==LIMIT
    assert trained['release_sha256']==digest and trained['training_trace_sha256']==sha(CAMPAIGN/sys.argv[1]/f'training-{LIMIT:03d}.jsonl')
    assert not OUT.exists()
    OUT.mkdir(mode=0o700)
    frozen=dict(release)
    frozen['checkpoint']=trained['checkpoint']
    frozen['checkpoint_files']={str(Path(trained['checkpoint'])/k):v for k,v in trained['files'].items()}
    frozen['campaign_release_sha256']=digest
    frozen['manifest_sha256']=sha(CAMPAIGN/'task_manifest.json')
    (OUT/'task_manifest.json').write_bytes((CAMPAIGN/'task_manifest.json').read_bytes())
    save(OUT/'release.json',frozen)
    run()
