"""Compare exact masked causal CE forms, then test a disposable B4/acc2 update."""
import json
from pathlib import Path
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import env
from target_loss import target_loss
from train import encode

root=Path(sys.argv[1])
sys.path.insert(0,str(root/'2/scripts'))
from sft_v2_format import format_prompt
base='/home/liuyuli/.cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c'
torch.manual_seed(20261012)
t=AutoTokenizer.from_pretrained(base,local_files_only=True)
t.pad_token=t.pad_token or t.eos_token
m=AutoModelForCausalLM.from_pretrained(base,torch_dtype=torch.bfloat16,local_files_only=True,
        device_map='balanced',max_memory={0:'17GiB',1:'17GiB'},attn_implementation='sdpa')
assert m.get_output_embeddings().weight.device.index==0
m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
m.config.use_cache=False
m.eval()
case=dict(labs=[dict(name='synthetic fixture',fluid='Blood',unit='unit',value=11.,lower=0.,upper=10.,out_of_reference=True)]*2,
          views=[dict(vital_category='unknown',vitals=dict(latest=None,observed_red={}))]*2,ecg=[])
allrows=list(env.examples(case))
encoded=[encode(allrows[i],t,2048,format_prompt) for i in (0,-1)]
width=max(len(a) for a,b in encoded)
x=torch.tensor([a+[t.pad_token_id]*(width-len(a)) for a,b in encoded],device='cuda:0')
y=torch.tensor([b+[-100]*(width-len(b)) for a,b in encoded],device='cuda:0')
mask=torch.tensor([[1]*len(a)+[0]*(width-len(a)) for a,b in encoded],device='cuda:0')
inputs=dict(input_ids=x,labels=y,attention_mask=mask)
names=['model.embed_tokens.weight','model.layers.0.self_attn.q_proj.weight','model.layers.16.self_attn.q_proj.weight','model.layers.35.self_attn.q_proj.weight']
params=dict(m.named_parameters())
dense=m(**inputs).loss
dense.backward()
grads={name:params[name].grad.detach().float().cpu() for name in names}
value=float(dense.detach())
m.zero_grad(set_to_none=True)
del dense
torch.cuda.empty_cache()
sparse=target_loss(m,inputs)
sparse.backward()
torch.testing.assert_close(sparse.detach().cpu(),torch.tensor(value),rtol=2e-3,atol=2e-3)
measures={}
for name in names:
    a=grads[name].reshape(-1).double()
    b=params[name].grad.detach().cpu().reshape(-1).double()
    norm=float(a.norm())
    assert norm>0 and torch.isfinite(b).all()
    relative=float((a-b).norm()/a.norm())
    cosine=float(torch.nn.functional.cosine_similarity(a[None],b[None]))
    assert relative<=.05 and .999<=cosine<=1.000000001
    measures[name]=dict(relative_l2=relative,cosine=cosine)
print(json.dumps(dict(stage='CE_EQUIVALENCE_PASS',dense_loss=value,sparse_loss=float(sparse.detach()),gradients=measures)),flush=True)
m.zero_grad(set_to_none=True)
del grads,sparse,a,b
torch.cuda.empty_cache()
for i in (0,1):torch.cuda.reset_peak_memory_stats(i)
m.train()
opt=torch.optim.AdamW(m.parameters(),lr=2e-5,weight_decay=.01,foreach=False)
ids,labels=encode(allrows[-1],t,2048,format_prompt)
for _ in range(2):
    inputs=dict(input_ids=torch.tensor([ids]*4,device='cuda:0'),labels=torch.tensor([labels]*4,device='cuda:0'))
    inputs['attention_mask']=torch.ones_like(inputs['input_ids'])
    loss=target_loss(m,inputs)
    (loss/2).backward()
norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,foreach=False)
assert torch.isfinite(norm) and norm>0
opt.step()
print(json.dumps(dict(stage='SPARSE_PROBE_PASS',loss=float(loss.detach()),grad_norm=float(norm),tokens=len(ids),
    peak_mib={str(i):torch.cuda.max_memory_allocated(i)/2**20 for i in (0,1)},
    reserved_mib={str(i):torch.cuda.max_memory_reserved(i)/2**20 for i in (0,1)},formal_model_saved=False)),flush=True)
