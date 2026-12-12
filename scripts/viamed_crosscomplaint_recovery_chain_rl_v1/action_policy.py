"""Choose full action sequences without consulting clinical action availability."""
import math


def choose(model, tokenizer, prompt_ids, action_ids, device, batch_size=4):
    import torch
    targets = [tokenizer(a + tokenizer.eos_token, add_special_tokens=False)['input_ids'] for a in action_ids]
    assert len(action_ids) == len(set(action_ids)) == 22
    assert all(t and t[-1] == tokenizer.eos_token_id for t in targets)
    scores = []
    for start in range(0, len(targets), batch_size):
        chunk = targets[start:start + batch_size]
        sequences = [list(prompt_ids) + target[:-1] for target in chunk]
        width = max(map(len, sequences))
        inputs = torch.tensor([[tokenizer.pad_token_id] * (width-len(s)) + s for s in sequences], device=device)
        mask = torch.tensor([[0] * (width-len(s)) + [1] * len(s) for s in sequences], device=device)
        positions = (mask.cumsum(-1)-1).clamp_min(0)
        keep = max(map(len, chunk))
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            logits = model(input_ids=inputs, attention_mask=mask, position_ids=positions,
                           use_cache=False, logits_to_keep=keep).logits
        for row, target in enumerate(chunk):
            logp = logits[row, -len(target):].double().log_softmax(-1)
            indices = torch.tensor(target, device=device)
            score = float(logp.gather(1, indices[:, None]).sum())
            assert math.isfinite(score)
            scores.append(score)
    # Normalization is common to every candidate, so argmax log P equals argmax pi.
    return action_ids[max(range(len(scores)), key=lambda i: (scores[i], -i))], scores
