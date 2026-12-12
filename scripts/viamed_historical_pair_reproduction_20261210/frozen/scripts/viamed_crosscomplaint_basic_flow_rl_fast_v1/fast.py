"""Two-device FP32 RL with GPU gradient accumulation and one host step."""
from contextlib import contextmanager, nullcontext
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT=Path('/home/liuyuli/code-ty/6')
OLD=ROOT/'outputs/viamed_crosscomplaint_basic_flow_rl_v1'
HERE=Path(__file__).resolve().parent
OUT=ROOT/'outputs/viamed_crosscomplaint_basic_flow_rl_fast_v1'
spec=importlib.util.spec_from_file_location('frozen_execution',ROOT/'scripts/viamed_crosscomplaint_basic_flow_rl_v1/train.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
env,rows,save,sha=base.env,base.rows,base.save,base.sha


class UpdateAdam:
    def __init__(self,model):
        import torch
        self.pairs=[(name,p,torch.nn.Parameter(p.detach().cpu().clone())) for name,p in model.named_parameters()]
        self.optimizer=torch.optim.AdamW([c for _,_,c in self.pairs],lr=1e-6,weight_decay=.01,foreach=False)

    def step(self):
        import torch
        for _,p,c in self.pairs:
            c.grad=None if p.grad is None else p.grad.detach().cpu()
        norm=float(torch.nn.utils.clip_grad_norm_([c for _,_,c in self.pairs],1.,foreach=False))
        assert math.isfinite(norm)
        self.optimizer.step()
        with torch.no_grad():
            for _,p,c in self.pairs:
                if c.grad is not None:p.copy_(c)
                p.grad=None
        self.optimizer.zero_grad(set_to_none=True)
        return norm

    def snapshot(self,path,opportunity,release_hash,method):
        import torch
        temporary=path.with_suffix('.staging')
        torch.save(dict(model={n:c.detach() for n,_,c in self.pairs},optimizer=self.optimizer.state_dict(),
                        opportunity=opportunity,seed=20261091,method=method,release_sha256=release_hash),temporary)
        with temporary.open('rb') as saved:os.fsync(saved.fileno())
        temporary.replace(path)
        folder=os.open(str(path.parent),os.O_DIRECTORY);os.fsync(folder);os.close(folder)

    def restore(self,path,release_hash,method):
        import torch
        value=torch.load(path,map_location='cpu',weights_only=True)
        assert value['release_sha256']==release_hash and value['seed']==20261091 and value['method']==method
        assert set(value['model'])=={n for n,_,_ in self.pairs}
        with torch.no_grad():
            for name,p,c in self.pairs:c.copy_(value['model'][name]);p.copy_(c)
        self.optimizer.load_state_dict(value['optimizer'])
        return value['opportunity']


def load(release):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from torch.utils.checkpoint import checkpoint
    torch.manual_seed(20261091);torch.cuda.manual_seed_all(20261091);torch.use_deterministic_algorithms(True)
    tokenizer=AutoTokenizer.from_pretrained(release['checkpoint'],local_files_only=True)
    tokenizer.pad_token=tokenizer.pad_token or tokenizer.eos_token
    model=AutoModelForCausalLM.from_pretrained(release['checkpoint'],torch_dtype=torch.float32,
        local_files_only=True,low_cpu_mem_usage=True,attn_implementation='sdpa',device_map='balanced',max_memory={0:'7GiB',1:'9GiB'}).eval()
    assert {str(p.device) for p in model.parameters()}=={'cuda:0','cuda:1'}
    assert model.get_input_embeddings().weight.device.index==0 and model.get_output_embeddings().weight.device.index==0
    assert model.get_input_embeddings().weight is model.get_output_embeddings().weight
    counts={'actor_token_forwards':0,'forward_block_calls':0,'recompute_block_calls':0,'depth':0}
    @contextmanager
    def recomputing():
        counts['depth']+=1
        try:yield
        finally:counts['depth']-=1
    for block in model.model.layers:
        original=block.forward
        def wrapped(*args,_original=original,**kwargs):
            def invoke(*a,**k):
                counts['recompute_block_calls' if counts['depth'] else 'forward_block_calls']+=1
                return _original(*a,**k)
            return checkpoint(invoke,*args,use_reentrant=False,context_fn=lambda:(nullcontext(),recomputing()),**kwargs) if torch.is_grad_enabled() else _original(*args,**kwargs)
        block.forward=wrapped
    return model,tokenizer,counts


class Policy(base.Policy):
    def __init__(self,model,tokenizer,counts):
        super().__init__(model,tokenizer);self.counts=counts

    def backward_action(self,prompt,action,coefficient,expected_logp):
        import torch
        prefix=self.tokenizer(prompt,add_special_tokens=False)['input_ids']
        target=self.tokenizer(action+self.tokenizer.eos_token,add_special_tokens=False)['input_ids']
        assert target[-1]==self.tokenizer.eos_token_id and len(prefix)+len(target)<=2048
        terms=[]
        for i,token in enumerate(target):
            inputs=torch.tensor([prefix+target[:i]],device='cuda:0')
            with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
                self.calls+=1;self.input_tokens+=inputs.numel();self.counts['actor_token_forwards']+=1
                logits=self.model(input_ids=inputs,attention_mask=torch.ones_like(inputs),use_cache=False,logits_to_keep=1).logits[0,-1].double()
            logp=logits.log_softmax(-1)[token];terms.append(float(logp.detach()))
            (coefficient*logp).backward()
            del inputs,logits,logp
        assert math.isclose(math.fsum(terms),expected_logp,rel_tol=1e-6,abs_tol=1e-8)


def run(method,smoke=False):
    import torch
    release=json.loads((OUT/'release.json').read_text());release_hash=sha(OUT/'release.json')
    review=json.loads((OUT/'review.json').read_text())
    assert review['release_sha256']==release_hash and review['smoke_approved' if smoke else 'approved']
    for key in ('source','dependencies','checkpoint_files'):
        assert all(sha(Path(p))==h for p,h in release[key].items())
    model,tokenizer,counts=load(release);optimizer=UpdateAdam(model);policy=Policy(model,tokenizer,counts)
    cases={c['case_id']:c for c in rows(ROOT/'processed/viamed_crosscomplaint_evidence_subset_v1/train/cases.jsonl.gz')}
    schedule=json.loads((OUT/'schedule.json').read_text());assert sha(OUT/'schedule.json')==release['schedule_sha256']
    destination=OUT/('smoke' if smoke else method);destination.mkdir(exist_ok=True)
    start=0
    if (destination/'resume.pt').exists():start=optimizer.restore(destination/'resume.pt',release_hash,method)
    log_path=destination/'training.jsonl'
    if log_path.exists():
        history=log_path.read_text().splitlines()
        retained=history[:start]
        assert [json.loads(line)['opportunities_done'] for line in retained]==list(range(1,start+1))
        (destination/f'trace_before_resume_{time.time_ns()}.jsonl').write_bytes(log_path.read_bytes())
        staging=log_path.with_suffix('.staging')
        with staging.open('w') as stream:
            stream.write(''.join(line+'\n' for line in retained));stream.flush();os.fsync(stream.fileno())
        staging.replace(log_path)
    started=time.monotonic()
    with log_path.open('a') as log:
        opportunities=[5] if smoke else range(start+1,129)
        for opportunity in opportunities:
            item=schedule[opportunity-1];case=cases[item['case_id']];history=item['history']
            began=time.monotonic()
            result=policy.update((case,base.replay(case,history),history,item['branch']),method,opportunity)
            gradient_devices=sorted({str(p.device) for p in model.parameters() if p.grad is not None})
            norm=optimizer.step()
            entry=dict(method=method,opportunities_done=opportunity,gradient_norm=norm,**result,
                       seconds=time.monotonic()-started,opportunity_seconds=time.monotonic()-began,
                       peak_allocated_mib=[torch.cuda.max_memory_allocated(i)/2**20 for i in (0,1)],
                       peak_reserved_mib=[torch.cuda.max_memory_reserved(i)/2**20 for i in (0,1)],
                       forward_calls=policy.calls,input_tokens=policy.input_tokens,**counts)
            if smoke:
                old=json.loads((OUT/'reference_firstfive.json').read_text())
                reference=next(e for e in old if e['opportunities_done']==5)
                assert all(e['gradient_norm']==0 for e in old if e['opportunities_done']<5)
                assert len([e for e in old if e['opportunities_done']<5])==4
                assert result['sampled_trajectories']==reference['sampled_trajectories']
                assert math.isclose(norm,reference['gradient_norm'],rel_tol=.003,abs_tol=1e-5)
                assert norm>0 and counts['recompute_block_calls']>=counts['actor_token_forwards']*len(model.model.layers)
                assert gradient_devices==['cuda:0','cuda:1']
                assert all(p.grad is None for p in model.parameters())
                checkpoint_began=time.monotonic()
                optimizer.snapshot(destination/'resume.pt',5,release_hash,method)
                assert optimizer.restore(destination/'resume.pt',release_hash,method)==5
                checkpoint_seconds=time.monotonic()-checkpoint_began
                maximum_history=[];node=env.initial_node()
                while len(tokenizer(base.format_prompt(env.model_input(case,node,maximum_history+['A01'])),add_special_tokens=False)['input_ids'])+4<=2048:
                    maximum_history.append('A01')
                scored=policy.score(case,node,maximum_history)
                action=max(zip(policy.ids,scored['probabilities']),key=lambda item:item[1])[0]
                policy.backward_action(scored['prompt'],action,1.,math.log(scored['probabilities'][policy.ids.index(action)]))
                assert {str(p.device) for p in model.parameters() if p.grad is not None}=={'cuda:0','cuda:1'}
                model.zero_grad(set_to_none=True)
                peaks=[torch.cuda.max_memory_reserved(i)/2**20 for i in (0,1)]
                save(destination/'result.json',dict(entry,passed=True,release_sha256=release_hash,
                     checkpoint_seconds=checkpoint_seconds,maximum_reserved_mib=peaks,
                     required_free_mib=[math.ceil((v+768)/256)*256 for v in peaks],
                     reference_seconds=reference['seconds']-next(e['seconds'] for e in old if e['opportunities_done']==4)))
            log.write(json.dumps(entry)+'\n');log.flush();save(destination/'progress.json',entry)
            print(json.dumps({k:v for k,v in entry.items() if k!='sampled_trajectories'}),flush=True)
            if not smoke and (opportunity%16==0 or opportunity==128):
                os.fsync(log.fileno())
                optimizer.snapshot(destination/'resume.pt',opportunity,release_hash,method)
                save(destination/'committed.json',dict(opportunity=opportunity,release_sha256=release_hash))
    if not smoke:
        checkpoint=destination/'checkpoint';model.save_pretrained(checkpoint,safe_serialization=True);tokenizer.save_pretrained(checkpoint)
        save(destination/'trained.json',dict(stage='TRAINED',method=method,seed=20261091,opportunities=128,
            release_sha256=release_hash,training_trace_sha256=sha(destination/'training.jsonl'),checkpoint=str(checkpoint),
            files={p.name:sha(p) for p in checkpoint.iterdir() if p.is_file()},test_used=False))


if __name__=='__main__':run(sys.argv[1],len(sys.argv)>2 and sys.argv[2]=='smoke')
