"""Single-device streamed gradients and the frozen two-device ViaMed execution."""
import gc
import json
import math
from pathlib import Path
import sys
import time

FIXED=Path('/home/liuyuli/code-ty/6/scripts/viamed_single_recovery_credit_v3_balanced')
sys.path.insert(0,str(FIXED))
from experiment import ROOT,OUT,read,save,sha,train,verify
from train_recovery import Policy

engine=train.engine

class StreamedAdam(engine.UpdateAdam):
    """Keep the original host AdamW step, streaming each backward contribution."""
    def __init__(self,model):
        super().__init__(model)
        self.handles=[parameter.register_post_accumulate_grad_hook(self.collect(host))
                      for _,parameter,host in self.pairs]

    @staticmethod
    def collect(host):
        def hook(parameter):
            gradient=parameter.grad.detach().to('cpu')
            if host.grad is None:
                host.grad=gradient
            else:
                host.grad.add_(gradient)
            parameter.grad=None
        return hook

    def step(self):
        import torch
        assert all(parameter.grad is None for _,parameter,_ in self.pairs)
        norm=float(torch.nn.utils.clip_grad_norm_([host for _,_,host in self.pairs],1.,foreach=False))
        assert math.isfinite(norm)
        self.optimizer.step()
        with torch.no_grad():
            for _,parameter,host in self.pairs:
                if host.grad is not None:
                    parameter.copy_(host)
        self.optimizer.zero_grad(set_to_none=True)
        return norm

def load_single(release):
    import torch
    from contextlib import contextmanager,nullcontext
    from torch.utils.checkpoint import checkpoint
    from transformers import AutoModelForCausalLM,AutoTokenizer
    torch.manual_seed(release['seed'])
    torch.cuda.manual_seed_all(release['seed'])
    torch.use_deterministic_algorithms(True)
    tokenizer=AutoTokenizer.from_pretrained(release['checkpoint'],local_files_only=True)
    tokenizer.pad_token=tokenizer.pad_token or tokenizer.eos_token
    model=AutoModelForCausalLM.from_pretrained(release['checkpoint'],torch_dtype=torch.float32,
        local_files_only=True,low_cpu_mem_usage=True,attn_implementation='sdpa',device_map={'':0}).eval()
    assert {str(p.device) for p in model.parameters()}=={'cuda:0'}
    assert model.get_input_embeddings().weight is model.get_output_embeddings().weight
    counts={'actor_token_forwards':0,'forward_block_calls':0,'recompute_block_calls':0,'depth':0}
    @contextmanager
    def recomputing():
        counts['depth']+=1
        try:
            yield
        finally:
            counts['depth']-=1
    for block in model.model.layers:
        original=block.forward
        def wrapped(*args,_original=original,**kwargs):
            def invoke(*a,**k):
                name='recompute_block_calls' if counts['depth'] else 'forward_block_calls'
                counts[name]+=1
                return _original(*a,**k)
            if torch.is_grad_enabled():
                return checkpoint(invoke,*args,use_reentrant=False,
                    context_fn=lambda:(nullcontext(),recomputing()),**kwargs)
            return _original(*args,**kwargs)
        block.forward=wrapped
    return model,tokenizer,counts

def compare_accumulation(device):
    if str(device)=='cpu':
        from unittest.mock import patch
        with patch('torch.cuda.is_available',return_value=False):
            return compare_on_device(device)
    return compare_on_device(device)

def compare_on_device(device):
    """Check repeated gradient accumulation, host AdamW and resume on one device."""
    import copy
    import tempfile
    import torch
    torch.manual_seed(31)
    template=torch.nn.Sequential(torch.nn.Linear(8,12),torch.nn.Tanh(),torch.nn.Linear(12,3)).to(device)
    reference=copy.deepcopy(template)
    streamed=copy.deepcopy(template)
    baseline=engine.UpdateAdam(reference)
    optimizer=StreamedAdam(streamed)
    error=0.
    for step in range(3):
        for coefficient in (.7,-.2,.1,.4):
            inputs=torch.linspace(-1,1,24,device=device).reshape(3,8)
            (coefficient*reference(inputs).square().sum()).backward()
            (coefficient*streamed(inputs).square().sum()).backward()
        for (_,p,_),(_,q,host) in zip(baseline.pairs,optimizer.pairs):
            assert q.grad is None
            error=max(error,float((p.grad.cpu()-host.grad).abs().max()))
        norm1,norm2=baseline.step(),optimizer.step()
        assert math.isclose(norm1,norm2,rel_tol=1e-6,abs_tol=1e-6)
        for p,q in zip(reference.parameters(),streamed.parameters()):
            error=max(error,float((p-q).abs().max()))
    assert error<=1e-6,error
    with tempfile.TemporaryDirectory(prefix='viamed_stream_resume_') as directory:
        path=Path(directory)/'resume.pt'
        optimizer.snapshot(path,3,'CPU_GPU_ACCUMULATION_TEST','viamed')
        restored_model=copy.deepcopy(template)
        restored=StreamedAdam(restored_model)
        assert restored.restore(path,'CPU_GPU_ACCUMULATION_TEST','viamed')==3
        for (_,p,c),(_,q,d) in zip(optimizer.pairs,restored.pairs):
            assert torch.equal(p,q) and torch.equal(c,d)
        for coefficient in (.3,-.15):
            inputs=torch.linspace(-1,1,24,device=device).reshape(3,8)
            (coefficient*streamed(inputs).square().sum()).backward()
            (coefficient*restored_model(inputs).square().sum()).backward()
        optimizer.step()
        restored.step()
        for p,q in zip(streamed.parameters(),restored_model.parameters()):
            assert torch.equal(p,q)
        assert all(p.grad is None for _,p,_ in optimizer.pairs)
    return {'device':str(device),'max_abs_error':error,'updates_compared':3,'snapshot_restore_checked':True}

def memory(devices):
    import torch
    return {'peak_reserved_mib':[torch.cuda.max_memory_reserved(i)/2**20 for i in devices],
            'peak_allocated_mib':[torch.cuda.max_memory_allocated(i)/2**20 for i in devices]}

def run(mode,kind,destination):
    import torch
    release,digest=verify()
    devices=list(range(1 if mode=='single' else 2))
    if kind=='probe':
        accumulation=compare_accumulation('cuda:0')
        gc.collect()
        torch.cuda.empty_cache()
    torch.cuda.init()
    assert torch.cuda.device_count()==len(devices)
    for index in devices:
        torch.cuda.reset_peak_memory_stats(index)
    model,tokenizer,counts=(load_single(release) if mode=='single' else engine.load(release))
    optimizer=(StreamedAdam(model) if mode=='single' else engine.UpdateAdam(model))
    policy=Policy(model,tokenizer,counts)
    cases={case['case_id']:case for case in train.rows(train.DATA)}
    schedule=read(OUT/'schedule.json')
    states=read(OUT/'states.json')
    reference=read(OUT/'reference.json')['distributions']
    destination.mkdir(parents=True,exist_ok=True)
    if kind=='probe':
        candidates=[]
        for i,item in enumerate(schedule):
            prompt=train.base.format_prompt(train.env.model_input(cases[item['case_id']],
                train.base.replay(cases[item['case_id']],item['history']),item['history']))
            candidates.append((len(tokenizer(prompt,add_special_tokens=False)['input_ids']),i))
        _,index=max(candidates)
        item=schedule[index]
        started=time.monotonic()
        result=policy.update_with_credit(cases[item['case_id']],item,states[index],reference[index],
            'viamed',index+1,release)
        optimizer.step()
        case=cases[item['case_id']]
        history=item['history']+['A01']*23
        node=train.base.replay(case,history)
        score=policy.score(case,node,history)
        target=max(range(len(policy.ids)),key=lambda i:score['probabilities'][i])
        policy.backward_action(score['prompt'],policy.ids[target],.01,math.log(score['probabilities'][target]))
        optimizer.step()
        for device in devices:
            torch.cuda.synchronize(device)
        save(destination/'memory_profile.json',dict(stage='PASS',mode=mode,
            full_update_measured=True,long_history_extra_actions=23,
            elapsed_seconds=time.monotonic()-started,accumulation_check=accumulation,
            graph_states=len(result['pair_states']),**memory(devices),
            limitation='Representative complete update and late-horizon backward; final full-training peak continues to be logged'))
        return
    trace=destination/'training.jsonl'
    start=optimizer.restore(destination/'resume.pt',digest,'viamed')
    assert 96<=start<=128
    lines=trace.read_text().splitlines()
    assert len(lines)>=start
    assert [json.loads(line)['opportunities_done'] for line in lines[:start]]==list(range(1,start+1))
    if len(lines)>start:
        backup=trace.with_name('training_uncommitted_'+str(time.time_ns())+'.jsonl')
        backup.write_bytes(trace.read_bytes())
        trace.write_text(''.join(line+'\n' for line in lines[:start]))
    save(destination/'recovery_loaded.json',dict(stage='RESUMED',committed_update=start,
        release_sha256=digest,optimizer_restored=True,updated=time.time()))
    with trace.open('a') as log:
        for i in range(start,len(schedule)):
            item=schedule[i]
            began=time.monotonic()
            before_calls,before_tokens=policy.calls,policy.input_tokens
            result=policy.update_with_credit(cases[item['case_id']],item,states[i],reference[i],
                'viamed',i+1,release)
            norm=optimizer.step()
            record=dict(method='viamed',mode=mode,opportunities_done=i+1,total=128,gradient_norm=norm,
                opportunity_seconds=time.monotonic()-began,forward_calls=policy.calls-before_calls,
                input_tokens=policy.input_tokens-before_tokens,**result,**memory(devices))
            log.write(json.dumps(record)+'\n')
            log.flush()
            save(destination/'progress.json',{k:v for k,v in record.items() if k!='sampled_trajectories'})
            if (i+1)%16==0:
                import os
                os.fsync(log.fileno())
                optimizer.snapshot(destination/'resume.pt',i+1,digest,'viamed')
    checkpoint=destination/'checkpoint'
    model.save_pretrained(checkpoint,safe_serialization=True)
    tokenizer.save_pretrained(checkpoint)
    save(destination/'trained.json',dict(stage='TRAINED',method='viamed',mode=mode,seed=release['seed'],
        opportunities=128,release_sha256=digest,training_trace_sha256=sha(trace),checkpoint=str(checkpoint),
        files={p.name:sha(p) for p in checkpoint.iterdir() if p.is_file()},test_used=False))
    save(destination/'memory_profile.json',dict(stage='COMPLETE',mode=mode,**memory(devices)))

if __name__=='__main__':
    import torch
    mode,kind,destination=sys.argv[1],sys.argv[2],Path(sys.argv[3])
    try:
        run(mode,kind,destination)
    except torch.OutOfMemoryError:
        devices=list(range(1 if mode=='single' else 2))
        save(destination/'memory_profile.json',dict(stage='OOM',mode=mode,**memory(devices),
            limitation='Incomplete probe; these counters are partial peaks'))
        raise
