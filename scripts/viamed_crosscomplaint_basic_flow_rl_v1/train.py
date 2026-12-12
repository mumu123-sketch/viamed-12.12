"""Matched FP32 policy updates with host gradients and host AdamW state."""
from collections import defaultdict
import gzip
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path('/home/liuyuli/code-ty/6')
HERE = Path(__file__).resolve().parent
OUT = ROOT/'outputs/viamed_crosscomplaint_basic_flow_rl_v1'
FROZEN = ROOT/'2/reproducibility/viamed_91_93_v1/frozen/6/2/scripts'
sys.path.insert(0, str(ROOT/'scripts/viamed_crosscomplaint_original_recipe_v1'))
from build import rows, save, sha
import env
sys.path.insert(0, str(ROOT/'2/scripts'))
from sft_v2_format import format_prompt


def load_file(name):
    spec = importlib.util.spec_from_file_location(name, FROZEN/(name+'.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


kernel = load_file('viamed_branch_credit_rl_integration_v1')
credit = load_file('viamed_branch_credit_v2')
fis_sampler = load_file('viamed_fis_sampling_v1')


def replay(case, history):
    node = env.initial_node()
    for action in history:
        node, _ = env.transition(case, node, action)
    return node


class HostAdam:
    def __init__(self, model):
        import torch
        self.pairs = [(p, torch.nn.Parameter(p.detach().cpu().clone())) for p in model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW([c for _, c in self.pairs], lr=1e-6, weight_decay=.01, foreach=False)
        self.handles = [p.register_post_accumulate_grad_hook(self.hook(c)) for p, c in self.pairs]

    @staticmethod
    def hook(cpu):
        def collect(parameter):
            gradient = parameter.grad.detach().cpu()
            if cpu.grad is None:
                cpu.grad = gradient
            else:
                cpu.grad.add_(gradient)
            parameter.grad = None
        return collect

    def step(self):
        import torch
        norm = float(torch.nn.utils.clip_grad_norm_([c for _, c in self.pairs], 1., foreach=False))
        assert math.isfinite(norm)
        self.optimizer.step()
        with torch.no_grad():
            for parameter, cpu in self.pairs:
                if cpu.grad is not None:
                    parameter.copy_(cpu)
        self.optimizer.zero_grad(set_to_none=True)
        return norm


class Policy:
    def __init__(self, model, tokenizer):
        self.model, self.tokenizer = model, tokenizer
        self.ids = list(env.CATALOG)
        self.cache = {}
        self.calls = 0
        self.input_tokens = 0

    def backward_action(self, prompt, action, coefficient, expected_logp):
        import torch
        prefix = self.tokenizer(prompt, add_special_tokens=False)['input_ids']
        target = self.tokenizer(action+self.tokenizer.eos_token, add_special_tokens=False)['input_ids']
        assert target[-1] == self.tokenizer.eos_token_id and len(prefix)+len(target) <= 2048
        terms = []
        for index, token in enumerate(target):
            inputs = torch.tensor([prefix+target[:index]], device='cuda:0')
            with torch.autograd.graph.save_on_cpu(pin_memory=False):
                with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
                    self.calls += 1
                    self.input_tokens += inputs.numel()
                    logits = self.model(input_ids=inputs,attention_mask=torch.ones_like(inputs),
                                        use_cache=False,logits_to_keep=1).logits[0,-1].double()
                logp = logits.log_softmax(-1)[token]
                terms.append(float(logp.detach()))
                (coefficient*logp).backward()
            del logp, logits, inputs
        assert math.isclose(math.fsum(terms),expected_logp,rel_tol=1e-6,abs_tol=1e-8)

    def score(self, case, node, history):
        import torch
        prompt = format_prompt(env.model_input(case,node,history))
        if prompt not in self.cache:
            prefix = self.tokenizer(prompt, add_special_tokens=False)['input_ids']
            targets = [self.tokenizer(a+self.tokenizer.eos_token, add_special_tokens=False)['input_ids'] for a in self.ids]
            children = defaultdict(set)
            for target in targets:
                assert len(prefix)+len(target) <= 2048
                for position, token in enumerate(target):
                    children[tuple(target[:position])].add(token)
            conditionals = {}
            for suffix in sorted(children, key=lambda value:(len(value),value)):
                tokens = torch.tensor([prefix+list(suffix)], device='cuda:0')
                with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
                    self.calls += 1
                    self.input_tokens += tokens.numel()
                    logits = self.model(input_ids=tokens,attention_mask=torch.ones_like(tokens),use_cache=False,logits_to_keep=1).logits[0,-1].double()
                    distribution = logits.log_softmax(-1)
                    for token in children[suffix]:
                        conditionals[suffix,token] = float(distribution[token])
            probabilities = [math.exp(math.fsum(conditionals[tuple(t[:i]),token] for i,token in enumerate(t))) for t in targets]
            mass = math.fsum(probabilities)
            assert mass <= 1.000001 and all(math.isfinite(p) for p in probabilities)
            labels, successors = [], []
            for action in self.ids:
                if action not in env.actions(node):
                    labels.append('unavailable');successors.append(None)
                else:
                    successor, meta = env.transition(case,node,action)
                    labels.append('destroying' if meta['destroying'] else 'preserving')
                    successors.append(successor)
            self.cache[prompt] = dict(prompt=prompt, probabilities=probabilities, residual=max(0.,1-mass),
                                      labels=labels, successors=successors)
        return self.cache[prompt]

    def rollout(self, case, node, history, branch, horizon, rng):
        history = list(history)
        decisions, outcome, first = [], 'truncated', None
        for step in range(horizon):
            scored = self.score(case,node,history)
            choice = rng.choices(range(23),weights=scored['probabilities']+[scored['residual']],k=1)[0]
            residual = choice == 22
            action = '__RESIDUAL_OUTPUT__' if residual else self.ids[choice]
            label = 'unscored_output' if residual else scored['labels'][choice]
            probability = scored['residual'] if residual else scored['probabilities'][choice]
            assert probability > 0
            decisions.append(dict(case=case,node=node,history=list(history),prompt=scored['prompt'],action=action,
                                  label=label,old_log_probability=math.log(probability)))
            if residual or label=='unavailable':
                outcome = 'unscored_output' if residual else 'unavailable'
                break
            if label=='destroying' and first is None:
                first = step+1
            node = scored['successors'][choice]
            history.append(action)
            if env.qualified(case,node):outcome='qualified';break
            if node.terminal:outcome='unreachable';break
        return dict(success=outcome=='qualified',outcome=outcome,branch=branch,decisions=decisions,
                    first_irreversible_step=first)

    def backward_catalog(self, scored, coefficients):
        for action, coefficient, probability in zip(self.ids,coefficients,scored['probabilities']):
            if coefficient:
                self.backward_action(scored['prompt'],action,coefficient,math.log(probability))

    def update(self, state, method, opportunity):
        seed = 20261091*10**12 + opportunity*10**8
        case,node,history,branch = state
        self.cache.clear()
        rollouts = [self.rollout(case,node,history,branch,24,random.Random(seed+i)) for i in range(8)]
        selected = (fis_sampler.select_state(rollouts,24,random.Random(seed+17),fis_multiplier=1.)
                    if method=='viamed' else kernel.select_state(rollouts,24,random.Random(seed+17)))
        decision = selected['decision']
        scored = self.score(decision['case'],decision['node'],decision['history'])
        samples, phi = 0, None
        if method=='viamed':
            statuses=[]
            for label,successor in zip(scored['labels'],scored['successors']):
                statuses.append('unavailable' if label=='unavailable' else 'graph_unreachable' if label=='destroying'
                                else 'qualified' if env.qualified(case,successor) else 'continue')
            def continuation(index,rep,remaining):
                return self.rollout(case,scored['successors'][index],decision['history']+[self.ids[index]],branch,
                                    remaining,random.Random(seed+50_000_000+index*1000003+rep))['outcome']
            estimates=credit.estimate(scored['probabilities'],scored['residual'],statuses,continuation,4,selected['remaining_horizon'])
            qs=[v['q'] for v in estimates['branches']]
            samples=sum(v['samples'] for v in estimates['branches']);phi=estimates['phi_policy']
            coefficients=kernel.action_coefficients(scored['probabilities'],qs,scored['labels'],selected['state_weight'],boundary=True)
            self.backward_catalog(scored,coefficients)
        else:
            for rollout,advantage in zip(rollouts,kernel.outcome_advantages(rollouts)):
                if not advantage:continue
                for d in rollout['decisions']:
                    if d['action']=='__RESIDUAL_OUTPUT__':
                        current=self.score(d['case'],d['node'],d['history'])
                        assert math.isclose(math.log(current['residual']),d['old_log_probability'],rel_tol=1e-6,abs_tol=1e-8)
                        self.backward_catalog(current,[advantage*p/(8*current['residual']) for p in current['probabilities']])
                    else:
                        self.backward_action(d['prompt'],d['action'],-advantage/8,d['old_log_probability'])
            if method=='boundary':
                coefficients=kernel.action_coefficients(scored['probabilities'],[0.]*22,scored['labels'],selected['state_weight'],boundary=True)
                self.backward_catalog(scored,coefficients)
        return dict(successful_rollouts=sum(r['success'] for r in rollouts),continuation_samples=samples,phi_policy=phi,
                    selected_step=selected['step'],state_weight=selected['state_weight'],
                    sampled_trajectories=[dict(outcome=r['outcome'],actions=[d['action'] for d in r['decisions']],
                                               first_irreversible_step=r['first_irreversible_step']) for r in rollouts])


def train(method):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    release=json.loads((OUT/'release.json').read_text())
    assert json.loads((OUT/'review.json').read_text())['approved']
    for section in ['source','dependencies','checkpoint_files']:
        assert all(sha(Path(p))==h for p,h in release[section].items())
    assert sha(OUT/'schedule.json')==release['schedule_sha256']
    torch.manual_seed(20261091);torch.cuda.manual_seed_all(20261091)
    torch.use_deterministic_algorithms(True)
    tokenizer=AutoTokenizer.from_pretrained(release['checkpoint'],local_files_only=True)
    tokenizer.pad_token=tokenizer.pad_token or tokenizer.eos_token
    model=AutoModelForCausalLM.from_pretrained(release['checkpoint'],torch_dtype=torch.float32,
              low_cpu_mem_usage=True,local_files_only=True,attn_implementation='sdpa').to('cuda:0').eval()
    optimizer=HostAdam(model);policy=Policy(model,tokenizer)
    cases={c['case_id']:c for c in rows(ROOT/'processed/viamed_crosscomplaint_evidence_subset_v1/train/cases.jsonl.gz')}
    schedule=json.loads((OUT/'schedule.json').read_text())
    destination=OUT/method;started=time.monotonic()
    with (destination/'training.jsonl').open('x') as log:
        for opportunity,entry in enumerate(schedule,1):
            case=cases[entry['case_id']];history=entry['history']
            state=(case,replay(case,history),history,entry['branch'])
            with torch.autograd.graph.save_on_cpu(pin_memory=False):
                result=policy.update(state,method,opportunity)
            norm=optimizer.step()
            record=dict(method=method,opportunities_done=opportunity,total=128,gradient_norm=norm,
                        seconds=time.monotonic()-started,pid=os.getpid(),updated=time.time(),
                        forward_calls=policy.calls,input_tokens=policy.input_tokens,
                        peak_memory_mib=torch.cuda.max_memory_allocated()/2**20,**result)
            log.write(json.dumps(record)+'\n');log.flush()
            save(destination/'progress.json',record)
            print(json.dumps({k:v for k,v in record.items() if k!='sampled_trajectories'}),flush=True)
    checkpoint=destination/'checkpoint'
    model.save_pretrained(checkpoint,safe_serialization=True);tokenizer.save_pretrained(checkpoint)
    save(destination/'trained.json',dict(stage='TRAINED',method=method,seed=20261091,opportunities=128,
         release_sha256=sha(OUT/'release.json'),training_trace_sha256=sha(destination/'training.jsonl'),checkpoint=str(checkpoint),
         files={p.name:sha(p) for p in checkpoint.iterdir() if p.is_file()},test_used=False))


if __name__=='__main__':
    method=sys.argv[1]
    try:train(method)
    except BaseException as error:
        save(OUT/method/'failure.json',dict(error=repr(error),pid=os.getpid(),updated=time.time()))
        raise
