"""CPU regression: full-sequence scoring, left padding, EOS, and unmasked actions."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace
import warnings

import torch

from action_policy import choose


ACTIONS = [f'A{i:02d}' for i in range(1, 14)] + [f'C{i:02d}' for i in range(1, 10)]


class Tokenizer:
    eos_token = '<EOS>'
    eos_token_id = 63
    pad_token_id = 63

    def __init__(self, targets):
        self.targets = targets

    def __call__(self, text, add_special_tokens=False):
        assert not add_special_tokens and text.endswith(self.eos_token)
        return {'input_ids': self.targets[text[:-len(self.eos_token)]]}


class Model:
    def __init__(self, vocabulary, distribution):
        self.vocabulary, self.distribution = vocabulary, distribution
        self.calls = []

    def __call__(self, input_ids, attention_mask, position_ids, use_cache, logits_to_keep):
        assert use_cache is False
        rows, width = input_ids.shape
        assert 0 < logits_to_keep <= width
        result = torch.empty((rows, logits_to_keep, self.vocabulary), dtype=torch.float32)
        for row in range(rows):
            context = []
            for index in range(width):
                if attention_mask[row, index]:
                    context.append(int(input_ids[row, index]))
                    assert int(position_ids[row, index]) == len(context) - 1
                if index >= width - logits_to_keep:
                    result[row, index - width + logits_to_keep] = self.distribution(context)
        self.calls.append((rows, width, logits_to_keep))
        return SimpleNamespace(logits=result)


def serial_scores(tokenizer, prompt, targets, distribution):
    """Independent one-token teacher forcing; no batch padding or logits slicing."""
    scores = []
    for action in targets:
        target = tokenizer(action + tokenizer.eos_token, add_special_tokens=False)['input_ids']
        terms = []
        for index, token in enumerate(target):
            logits = distribution(prompt + target[:index]).double().tolist()
            maximum = max(logits)
            denominator = maximum + math.log(math.fsum(math.exp(x - maximum) for x in logits))
            terms.append(logits[token] - denominator)
        scores.append(math.fsum(terms))
    return scores


def assert_scores(tokenizer, distribution, vocabulary, prompt, batch_sizes):
    expected = serial_scores(tokenizer, prompt, ACTIONS, distribution)
    winner = ACTIONS[max(range(22), key=lambda i: (expected[i], -i))]
    for batch_size in batch_sizes:
        model = Model(vocabulary, distribution)
        actual, scores = choose(model, tokenizer, prompt, ACTIONS, 'cpu', batch_size=batch_size)
        assert actual == winner and len(scores) == 22
        assert max(abs(a - b) for a, b in zip(scores, expected)) < 1e-9
        assert sum(row[0] for row in model.calls) == 22
    return expected


def synthetic():
    prompt = [40, 41, 42]
    targets = {a: [index + 1, 63] for index, a in enumerate(ACTIONS)}
    targets.update(A01=[1, 30, 63], A02=[1, 31, 63], A03=[3, 32, 33, 63])
    tokenizer = Tokenizer(targets)

    def distribution(context):
        key = sum((i + 1) * token for i, token in enumerate(context))
        return torch.tensor([math.sin((token + 1) * (key + 1) * .13) * 3
                             + math.cos((token + 7) * (len(context) + 1) * .07)
                             for token in range(64)], dtype=torch.float32)

    assert_scores(tokenizer, distribution, 64, prompt, [1, 4, 7, 22])

    simple = Tokenizer({a: [index + 1, 63] for index, a in enumerate(ACTIONS)})

    def eos_reversal(context):
        logits = torch.full((64,), -20., dtype=torch.float32)
        if len(context) == len(prompt):
            logits[1], logits[2] = 3., 2.
        elif context[-1] == 1:
            logits[63], logits[62] = -8., 8.
        else:
            logits[63] = 8.
        return logits

    scores = assert_scores(simple, eos_reversal, 64, prompt, [4])
    assert eos_reversal(prompt)[1] > eos_reversal(prompt)[2]
    assert ACTIONS[max(range(22), key=scores.__getitem__)] == 'A02'

    lengths = Tokenizer({a: [index + 1, 63] for index, a in enumerate(ACTIONS)})
    lengths.targets['A02'] = [2, 30, 63]

    def length_reversal(context):
        logits = torch.full((64,), -100., dtype=torch.float32)
        if len(context) == len(prompt):
            logits[1] = logits[2] = 0.
        else:
            good = 30 if context[-1] == 2 else 63
            probability = .9 if context[-1] == 1 else .8
            logits[good], logits[62] = math.log(probability), math.log(1. - probability)
        return logits

    scores = assert_scores(lengths, length_reversal, 64, prompt, [4])
    assert ACTIONS[max(range(22), key=scores.__getitem__)] == 'A01'
    average = [s / len(lengths.targets[a]) for a, s in zip(ACTIONS, scores)]
    assert ACTIONS[max(range(22), key=average.__getitem__)] == 'A02'

    spec = importlib.util.spec_from_file_location('review61_env', Path(__file__).parent.parent /
                                                'viamed_crosscomplaint_original_recipe_v1/env.py')
    env = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(env)
    assert list(env.CATALOG) == ACTIONS
    for desired in ('A04', 'A06', 'A12', 'A13'):
        wanted = ACTIONS.index(desired) + 1

        def force(context):
            logits = torch.full((64,), -20., dtype=torch.float32)
            logits[wanted if len(context) == len(prompt) else 63] = 20.
            return logits

        winner, scores = choose(Model(64, force), simple, prompt, ACTIONS, 'cpu')
        assert winner == desired and len(scores) == 22
        if desired in ('A04', 'A06'):
            assert winner not in env.actions(env.initial_node())
        else:
            node, meta = env.transition({'views': [{}, {}]}, env.initial_node(), winner)
            assert node.terminal == 'premature' and meta['destroying']
    return {'shared_prefix_and_mixed_length': True, 'batch_sizes': [1, 4, 7, 22],
            'eos_changes_winner': True, 'sum_not_mean': True,
            'unavailable_and_destructive_actions_can_win': True}


def real_tokenizer(checkpoint):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    targets = [tokenizer(a + tokenizer.eos_token, add_special_tokens=False)['input_ids'] for a in ACTIONS]
    assert len({tuple(t) for t in targets}) == 22
    assert all(t[-1] == tokenizer.eos_token_id and len(t) <= 8 for t in targets)
    assert all(tokenizer.decode(t[:-1], skip_special_tokens=False) == a for a, t in zip(ACTIONS, targets))
    vocabulary = max(tokenizer.get_vocab().values()) + 1
    prompt = tokenizer('Review recorded evidence.\nAction:', add_special_tokens=False)['input_ids']
    base = torch.arange(vocabulary, dtype=torch.float32)

    def distribution(context):
        key = sum((i + 1) * token for i, token in enumerate(context)) % 7919
        return torch.sin(base * .017 + key * .013) * 3. + torch.cos(base * .031 + len(context))

    assert_scores(tokenizer, distribution, vocabulary, prompt, [4])
    return {'checkpoint': str(checkpoint), 'targets': dict(zip(ACTIONS, targets)),
            'vocabulary': vocabulary, 'serial_probability_recalculation': True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint')
    args = parser.parse_args()
    torch.set_num_threads(2)
    # choose uses CUDA autocast for the production GPU. CPU toy logits stay FP32.
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message="User provided device_type of 'cuda'.*")
        result = {'synthetic': synthetic()}
        if args.checkpoint:
            result['real_tokenizer'] = real_tokenizer(args.checkpoint)
    print(json.dumps({'status': 'PASS', **result}, sort_keys=True))


if __name__ == '__main__':
    main()
