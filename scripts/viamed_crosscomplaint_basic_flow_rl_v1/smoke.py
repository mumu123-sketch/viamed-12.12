"""Numerical and maximum-context resource checks, isolated from formal arms."""
import fcntl
import json
import math
import os
import subprocess
import sys
from pathlib import Path

from train import ROOT, OUT, HostAdam, Policy, rows, env, format_prompt, save, sha


def main():
    review=json.loads((OUT/'review.json').read_text())
    assert review['smoke_approved'] and review['release_sha256']==sha(OUT/'release.json')
    release=json.loads((OUT/'release.json').read_text())
    for section in ('source','dependencies','checkpoint_files'):
        assert all(sha(Path(p))==h for p,h in release[section].items())
    card_rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True)
    candidates=[(int(f),i,u) for line in card_rows.splitlines() for i,u,f in [[v.strip() for v in line.split(',')]]
                if i not in ('0','6') and int(f)>=19456]
    assert candidates, 'No GPU for the reviewed smoke'
    leases=[]
    for free,card,uid in sorted(candidates,reverse=True):
        lease=(ROOT/f'2/outputs/gpu_locks/gpu_{card}.lock').open('a')
        try:fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:lease.close();continue
        latest=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True)
        fresh=[v.strip() for line in latest.splitlines() if line.split(',')[0].strip()==card for v in line.split(',')]
        if fresh[1]!=uid or int(fresh[2])<19456:
            lease.close();continue
        free=int(fresh[2]);leases.append(lease);break
    assert leases
    os.environ['CUDA_VISIBLE_DEVICES']=uid
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(1)
    reference=torch.nn.Linear(4,2)
    test=torch.nn.Linear(4,2);test.load_state_dict(reference.state_dict())
    original=torch.optim.AdamW(reference.parameters(),lr=1e-6,weight_decay=.01,foreach=False)
    host=HostAdam(test)
    inputs=torch.randn(3,4)
    for _ in range(3):
        original.zero_grad(set_to_none=True)
        reference(inputs).square().sum().backward()
        torch.nn.utils.clip_grad_norm_(reference.parameters(),1.,foreach=False);original.step()
        test(inputs).square().sum().backward();host.step()
    assert all(torch.equal(a,b) for a,b in zip(reference.parameters(),test.parameters()))
    release=json.loads((OUT/'release.json').read_text())
    assert all(sha(Path(p))==h for p,h in release['source'].items())
    tokenizer=AutoTokenizer.from_pretrained(release['checkpoint'],local_files_only=True)
    tokenizer.pad_token=tokenizer.pad_token or tokenizer.eos_token
    model=AutoModelForCausalLM.from_pretrained(release['checkpoint'],torch_dtype=torch.float32,
              local_files_only=True,low_cpu_mem_usage=True,attn_implementation='sdpa').to('cuda:0').eval()
    optimizer=HostAdam(model);policy=Policy(model,tokenizer)
    case=next(rows(ROOT/'processed/viamed_crosscomplaint_evidence_subset_v1/train/cases.jsonl.gz'))
    node=env.initial_node();history=[]
    while True:
        candidate=history+['A01']
        prompt=format_prompt(env.model_input(case,node,candidate))
        if len(tokenizer(prompt,add_special_tokens=False)['input_ids'])+4>2048:break
        history=candidate
    scored=policy.score(case,node,history)
    action=max(zip(policy.ids,scored['probabilities']),key=lambda v:v[1])[0]
    probability=scored['probabilities'][policy.ids.index(action)]
    probe=next(model.parameters());before=probe.detach().cpu().clone()
    policy.backward_action(scored['prompt'],action,1.,math.log(probability))
    norm=optimizer.step()
    changed=int(torch.count_nonzero(probe.detach().cpu()!=before))
    assert norm>0 and changed>0 and all(p.grad is None for p in model.parameters())
    allocated=torch.cuda.max_memory_allocated()/2**20
    reserved=torch.cuda.max_memory_reserved()/2**20
    save(OUT/'smoke.json',dict(passed=True,release_sha256=sha(OUT/'release.json'),gpu=card,
         cpu_adam_exact_three_steps=True,behavior_actor_logp_matched=True,gradient_norm=norm,
         changed_probe_elements=changed,prompt_tokens=len(tokenizer(scored['prompt'],add_special_tokens=False)['input_ids']),
         max_allocated_mib=allocated,max_reserved_mib=reserved,free_mib_at_admission=free,
         required_free_mib=math.ceil((reserved+768)/256)*256,formal_updates=0))
    print((OUT/'smoke.json').read_text(),flush=True)


if __name__=='__main__':main()
