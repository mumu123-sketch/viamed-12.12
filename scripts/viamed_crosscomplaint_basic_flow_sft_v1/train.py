"""One fresh full-parameter SFT epoch using the original target-only CE recipe."""
from array import array
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path('/home/liuyuli/code-ty/6')
sys.path.insert(0, str(ROOT/'scripts/viamed_crosscomplaint_original_recipe_v1'))
from build import save, sha, rows
import env
from target_loss import target_loss


def encode(row, tokenizer, maximum, format_prompt):
    prompt = tokenizer(format_prompt(row['model_input']), add_special_tokens=False)['input_ids']
    target = tokenizer(row['target_action']['action_id'] + tokenizer.eos_token, add_special_tokens=False)['input_ids']
    assert len(target) == 4 and len(prompt) + len(target) <= maximum
    return prompt + target, [-100] * len(prompt) + target


def evaluate(model, tokenizer, cases_path, output, format_prompt):
    from collections import defaultdict, Counter
    import torch
    cfg = dict(max_policy_steps=24, max_new_tokens=8, batch_size=16)
    model.eval()
    model.config.use_cache = True
    totals, people = Counter(), defaultdict(list)
    case_rows = iter(rows(cases_path))
    from itertools import islice
    tokenizer.padding_side = 'left'
    with gzip.open(output.with_suffix('.jsonl.gz'), 'xt', compresslevel=1) as trace:
        while group := list(islice(case_rows, cfg['batch_size'])):
            states = [dict(case=c, node=env.initial_node(), history=[], done=False, malformed=False, unavailable=False, no_progress=0) for c in group]
            for _ in range(cfg['max_policy_steps']):
                active = [s for s in states if not s['done']]
                if not active:
                    break
                prompts = [format_prompt(env.model_input(s['case'], s['node'], s['history'])) for s in active]
                tokens = tokenizer(prompts, add_special_tokens=False, padding=True, return_tensors='pt').to(model.get_input_embeddings().weight.device)
                assert tokens.input_ids.shape[1] + cfg['max_new_tokens'] <= 2048
                with torch.inference_mode():
                    result = model.generate(**tokens, do_sample=False, max_new_tokens=8, pad_token_id=tokenizer.pad_token_id)
                texts = tokenizer.batch_decode(result[:, tokens.input_ids.shape[1]:], skip_special_tokens=True)
                for s, text in zip(active, texts):
                    action = text.strip()
                    s['history'].append(action)
                    if action not in env.actions(s['node']):
                        s['done'] = True
                        s['malformed'] = action not in env.CATALOG
                        s['unavailable'] = not s['malformed']
                        continue
                    s['node'], meta = env.transition(s['case'], s['node'], action)
                    s['no_progress'] += not meta['progress']
                    s['done'] = not env.actions(s['node'])
            for s in states:
                success = env.qualified(s['case'], s['node'])
                n = max(len(s['history']), 1)
                destructive = s['node'].terminal == 'premature'
                unqualified = destructive and s['history'][-1] == 'A13'
                people[s['case']['patient_key']].append([success, destructive, unqualified,
                    s['malformed'], s['unavailable'], s['no_progress']/n, len(s['history'])])
                totals.update(cases=1, qualified=int(success), destructive=int(s['node'].terminal == 'premature'),
                              malformed=int(s['malformed']), unavailable=int(s['unavailable']),
                              no_progress=s['no_progress'], actions=len(s['history']))
                trace.write(json.dumps(dict(case_id=s['case']['case_id'], patient_key=s['case']['patient_key'],
                                            qualified_completion=success, actions=s['history']))+'\n')
    metrics = [sum(sum(r[i] for r in patient)/len(patient) for patient in people.values())/len(people) for i in range(7)]
    macro = metrics[0]
    key = [-round(metrics[0],8)] + [round(v,8) for v in metrics[1:]]
    result = dict(totals, patients=len(people), patient_macro=macro, selection_key=key, test_used=False)
    save(output, result)
    return result


def train(root, out):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, str(root/'2/scripts'))
    from sft_v2_format import format_prompt
    data = root/'processed/viamed_crosscomplaint_basic_flow_sft_v1'
    recipe = json.loads((out/'protocol.json').read_text())
    receipt = json.loads((data/'receipt.json').read_text())
    assert receipt['stage'] == 'DATASET_COMPLETE' and not receipt['test_evaluated']
    assert receipt['patient_overlap'] == 0 and receipt['train_rows'] == 10844 and receipt['updates'] == 1356
    for name in ('train/sft_train.jsonl.gz', 'train/cases.jsonl.gz', 'valid/sft_select_cases.jsonl.gz'):
        assert sha(data/name) == receipt['outputs'][name]
    here = Path(__file__).resolve().parent
    assert all(sha(here/name) == digest for name,digest in recipe['source'].items())
    assert all(sha(Path(name)) == digest for name,digest in recipe['dependencies'].items())
    cfg = recipe['training']
    tokenizer = AutoTokenizer.from_pretrained(recipe['base'], local_files_only=True)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokenizer.padding_side = 'right'
    # Preserve the original seeded permutation with a disk-backed row index.
    material = out/'training_rows.jsonl'
    offsets = array('Q')
    with gzip.open(data/'train/sft_train.jsonl.gz', 'rb') as source, material.open('xb') as dest:
        for line in source:
            offsets.append(dest.tell())
            dest.write(line)
    assert len(offsets) == receipt['train_rows']
    random.Random(cfg['seed']).shuffle(offsets)
    steps = math.ceil(len(offsets)/8)
    targets = [steps]
    assert steps == 1356 and targets == [1356]
    torch.manual_seed(cfg['seed'])
    torch.cuda.manual_seed_all(cfg['seed'])
    model = AutoModelForCausalLM.from_pretrained(recipe['base'], torch_dtype=torch.bfloat16,
                local_files_only=True, low_cpu_mem_usage=True, device_map='balanced',
                max_memory={0:'17GiB', 1:'17GiB'}, attn_implementation='sdpa')
    assert not any(x.device.type != 'cuda' for x in model.parameters())
    assert {str(p.device) for p in model.parameters()} == {'cuda:0', 'cuda:1'}
    assert model.get_input_embeddings().weight.device.index == 0 and model.get_output_embeddings().weight.device.index == 0
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'], foreach=False)
    parameters = list(model.parameters())
    source = material.open('rb')
    started = time.monotonic()
    candidates = []
    print(json.dumps(dict(stage='MODEL_LOADED', parameters=sum(p.numel() for p in parameters), steps=steps,
                          checkpoint_updates=targets, devices=sorted({str(p.device) for p in parameters}))), flush=True)
    save(out/'progress.json', dict(stage='SFT_MODEL_LOADED', optimizer_updates_done=0, optimizer_updates_total=steps, pid=os.getpid()))
    with (out/'training.jsonl').open('x') as log:
        for update, begin in enumerate(range(0, len(offsets), 8), 1):
            model.train()
            model.config.use_cache = False
            tokenizer.padding_side = 'right'
            optimizer.zero_grad(set_to_none=True)
            indices = offsets[begin:begin + 8]
            group_loss = 0.
            for micro in range(0, len(indices), 4):
                block = indices[micro:micro + 4]
                encoded = []
                for offset in block:
                    source.seek(offset)
                    encoded.append(encode(json.loads(source.readline()), tokenizer, 2048, format_prompt))
                width = max(len(ids) for ids, labels in encoded)
                input_ids = [ids + [tokenizer.pad_token_id]*(width-len(ids)) for ids, labels in encoded]
                labels = [v + [-100]*(width-len(v)) for ids, v in encoded]
                masks = [[1]*len(ids) + [0]*(width-len(ids)) for ids, v in encoded]
                device = model.get_input_embeddings().weight.device
                inputs = dict(input_ids=torch.tensor(input_ids, device=device), labels=torch.tensor(labels, device=device),
                              attention_mask=torch.tensor(masks, device=device))
                loss = target_loss(model, inputs)
                assert torch.isfinite(loss)
                (loss*len(block)/len(indices)).backward()
                group_loss += float(loss.detach())*len(block)/len(indices)
                del inputs, loss
            # torch clip_grad_norm_ supports parameters distributed across devices.
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1., foreach=False)
            assert torch.isfinite(norm)
            probes = {}
            if update == 1:
                for p in parameters:
                    if p.ndim == 2 and p.device.index not in probes:
                        probes[p.device.index] = (p,p.detach().clone())
            optimizer.step()
            entry = dict(stage='SFT_RUNNING', optimizer_updates_done=update, optimizer_updates_total=steps,
                         train_rows_seen=min(begin+8, len(offsets)), loss=group_loss, seconds=time.monotonic()-started,
                         pid=os.getpid(), peak_memory_mib={str(i):torch.cuda.max_memory_allocated(i)/2**20 for i in (0,1)})
            if update == 1:
                changed = {str(k):int(torch.count_nonzero(p.detach()!=before)) for k,(p,before) in probes.items()}
                assert all(changed.values()) and norm > 0
                entry['changed_elements'] = changed
                entry['gradient_norm'] = float(norm)
                del probes
            if update == 1 or update % 25 == 0 or update in targets:
                log.write(json.dumps(entry)+'\n')
                log.flush()
                save(out/'progress.json', entry)
                print(json.dumps(entry), flush=True)
            if update in targets:
                optimizer.zero_grad(set_to_none=True)
                dest = out/f'checkpoint-{update:07d}'
                model.save_pretrained(dest, safe_serialization=True)
                tokenizer.save_pretrained(dest)
                score = evaluate(model, tokenizer, data/'valid/sft_select_cases.jsonl.gz', out/f'selection_{update}.json', format_prompt)
                candidates.append(dict(checkpoint=str(dest), update=update, **score))
                save(out/'candidates.json', candidates)
        chosen = min(candidates, key=lambda v:(v['selection_key'],v['update']))
        del model, optimizer
        torch.cuda.empty_cache()
        model = AutoModelForCausalLM.from_pretrained(chosen['checkpoint'],torch_dtype=torch.bfloat16,
                    local_files_only=True,device_map='balanced',max_memory={0:'17GiB',1:'17GiB'},attn_implementation='sdpa')
        check = evaluate(model, tokenizer, data/'valid/sft_select_cases.jsonl.gz',out/'selected_reloaded_clean.json',format_prompt)
        assert check['selection_key'] == chosen['selection_key']
        assert chosen['update'] == 1356
        with gzip.open(out/'selection_1356.jsonl.gz', 'rt') as original_trace, gzip.open(out/'selected_reloaded_clean.jsonl.gz', 'rt') as repeated_trace:
            assert list(original_trace) == list(repeated_trace)
        files = {p.name: sha(p) for p in Path(chosen['checkpoint']).iterdir() if p.is_file()}
        save(out/'selected_checkpoint.json',dict(chosen, stage='SFT_COMPLETE', protocol_sha256=sha(out/'protocol.json'), reload_verified=True, reloaded_action_traces_identical=True, selected_checkpoint_files_sha256=files, test_used=False))
        save(out/'progress.json',dict(stage='SFT_COMPLETE', optimizer_updates_done=steps, optimizer_updates_total=steps))


if __name__ == '__main__':
    root = Path(sys.argv[1])
    out = root/'outputs/viamed_crosscomplaint_basic_flow_sft_v1/shared_sft'
    try:
        train(root, out)
    except Exception as e:
        save(out/'failure.json', dict(error=repr(e), pid=os.getpid(), time=time.time()))
        raise
