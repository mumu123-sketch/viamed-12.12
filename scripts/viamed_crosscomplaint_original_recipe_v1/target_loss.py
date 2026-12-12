"""The original causal target-only mean CE without allocating prompt-token logits."""
import torch.nn.functional as F


def target_loss(model, inputs):
    hidden = model.model(input_ids=inputs['input_ids'], attention_mask=inputs['attention_mask'],
                         use_cache=False).last_hidden_state
    targets = inputs['labels'][:, 1:]
    mask = targets.ne(-100)
    head = model.get_output_embeddings()
    selected = hidden[:, :-1, :][mask.to(hidden.device)].to(head.weight.device)
    return F.cross_entropy(head(selected).float(), targets[mask].to(head.weight.device))
