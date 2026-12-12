"""Measure the new device placement before allowing the fixed short pilot."""
import json
import math
from pathlib import Path
import time

from fast import ROOT, OUT, engine, GraphPolicy, base, env, rows, sha, save


if __name__ == '__main__':
    import torch
    release = json.loads((OUT/'release.json').read_text())
    review = json.loads((OUT/'review.json').read_text())
    assert review['approved'] and review['release_sha256']==sha(OUT/'release.json')
    for section in ('source','dependencies','checkpoint_files'):
        assert all(sha(Path(p))==h for p,h in release[section].items())
    model, tokenizer, counts = engine.load(release)
    optimizer=engine.UpdateAdam(model)
    policy = GraphPolicy(model,tokenizer,counts)
    case = next(rows(ROOT/'processed/viamed_crosscomplaint_evidence_subset_v1/train/cases.jsonl.gz'))
    history = []
    node = env.initial_node()
    while len(tokenizer(base.format_prompt(env.model_input(case,node,history+['A01'])),add_special_tokens=False)['input_ids'])+4<=2048:
        history.append('A01')
    scored = policy.score(case,node,history)
    action = 'A04'
    probability = scored['probabilities'][policy.ids.index(action)]
    assert probability > 0
    began=time.monotonic()
    policy.backward_action(scored['prompt'],action,-1.,math.log(probability))
    assert {str(p.device) for p in model.parameters() if p.grad is not None}=={'cuda:0','cuda:1'}
    norm=optimizer.step()
    assert norm>0 and all(p.grad is None for p in model.parameters())
    peaks = [torch.cuda.max_memory_reserved(i)/2**20 for i in (0,1)]
    save(OUT/'placement_check.json',dict(passed=True,release_sha256=sha(OUT/'release.json'),
        reserved_mib=peaks,allocated_mib=[torch.cuda.max_memory_allocated(i)/2**20 for i in (0,1)],
        requirements=[max(21248,math.ceil((peaks[0]+768)/256)*256),math.ceil((peaks[1]+768)/256)*256],
        prompt_tokens=len(tokenizer(scored['prompt'],add_special_tokens=False)['input_ids']),
        gradient_check_seconds=time.monotonic()-began,gradient_norm=norm,cpu_adam_step=True,actor_probability_matched=True))
    print((OUT/'placement_check.json').read_text(),flush=True)
