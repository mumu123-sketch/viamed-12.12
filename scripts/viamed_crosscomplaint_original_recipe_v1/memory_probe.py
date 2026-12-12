"""Disposable implementation probe, with no saved model and no patient inputs."""
import json
from pathlib import Path
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import env

root=Path(sys.argv[1])
sys.path.insert(0,str(root/'2/scripts'))
from sft_v2_format import format_prompt
from train import encode

base='/home/liuyuli/.cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c'
torch.manual_seed(20261012)
tokenizer=AutoTokenizer.from_pretrained(base,local_files_only=True)
tokenizer.pad_token=tokenizer.pad_token or tokenizer.eos_token
model=AutoModelForCausalLM.from_pretrained(base,torch_dtype=torch.bfloat16,local_files_only=True,
        device_map='balanced',max_memory={0:'17GiB',1:'17GiB'},attn_implementation='sdpa')
print(json.dumps(dict(stage='probe_model_loaded',device_map=model.hf_device_map)),flush=True)
assert model.get_input_embeddings().weight.device.index==0 and model.get_output_embeddings().weight.device.index==0
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
model.train()
model.config.use_cache=False
optimizer=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=.01,foreach=False)
case=dict(labs=[dict(name='synthetic fixture',fluid='Blood',unit='unit',value=11.,lower=0.,upper=10.,out_of_reference=True)]*2,
          views=[dict(vital_category='unknown',vitals=dict(latest=None,observed_red={}))]*2,ecg=[])
row=list(env.examples(case))[0]
ids,labels=encode(row,tokenizer,2048,format_prompt)
samples={}
for p in model.parameters():
    device=p.device.index
    if device not in samples and p.ndim==2:
        samples[device]=(p,p.detach().clone())
optimizer.zero_grad(set_to_none=True)
for _ in range(2):
    x=torch.tensor([ids]*4,device=model.get_input_embeddings().weight.device)
    y=torch.tensor([labels]*4,device=x.device)
    loss=model(input_ids=x,attention_mask=torch.ones_like(x),labels=y).loss
    assert torch.isfinite(loss)
    (loss/2).backward()
norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=False)
assert torch.isfinite(norm) and norm>0
optimizer.step()
changed={str(k):int(torch.count_nonzero(p.detach()!=before)) for k,(p,before) in samples.items()}
assert all(changed.values())
print(json.dumps(dict(stage='PROBE_PASS',tokens=len(ids),loss=float(loss.detach()),grad_norm=float(norm),changed_elements=changed,
                     peak_mib={str(i):torch.cuda.max_memory_allocated(i)/2**20 for i in (0,1)},formal_model_saved=False)),flush=True)
