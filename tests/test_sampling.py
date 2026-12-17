from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from spkd.data import tasks
from spkd.evaluate import legal_paths
from spkd.metrics import strict_counts
from spkd.model import AdapterModel
from spkd.trace_sampling import (MIN_TOKENS, collect, encode_prompt, history_indices,
                                 sample_bank, trace_history)
from spkd.train import label_bank, schedule


def test_clinc_order_a_full_stream():
    seeds = [
        591666249925164925, 516666440123272189, 385320621720955010, 909022220545203352,
        1004283043773158522, 979228865546699344, 207357997258025786, 494491293001886278,
        700309053618889386, 514768483846671013, 214116151973860077, 332822914060708799,
        1090638987908212499, 613420743183222857,
    ]
    for task, key in zip(tasks("clinc")[1:], seeds, strict=True):
        gen = torch.Generator().manual_seed(key)
        expected = torch.cat([torch.randperm(1000, generator=gen) for _ in range(8)]).view(500, 16)
        ids = list(schedule(task.name, "clinc", 53, task.train, task.steps))
        assert torch.equal(torch.tensor(ids).view(500, 16), expected)


@pytest.mark.parametrize("order,seed", [("A", 53), ("A", 2027), ("A", 2029), ("B", 2027)])
def test_trace_epoch_wrap(order, seed):
    for task in tasks("trace", order):
        ids = list(schedule(task.name, "trace", seed, task.train, task.steps))
        assert len(ids) == task.steps * 16
        for pos in range(0, len(ids), 1008):
            epoch = ids[pos:pos + 1008]
            assert sorted(epoch[:1000]) == list(range(1000))
            assert epoch[1000:] == epoch[:8]
            if pos:
                assert epoch != ids[pos - 1008:pos]


def test_validity_is_separate_from_training_support():
    spec = tasks("clinc")
    codes = {y: (i + 1, 0) for i, y in enumerate(y for t in spec for y in t.labels)}
    model = SimpleNamespace(eos=0, target=lambda y, trace: codes[y])
    for stage in (5, 10, 15):
        full, seen = [legal_paths(model, spec, stage, spec[0], "clinc", mode)
                      for mode in ("all", "seen")]
        assert len(full) == 150 and len(seen) == stage * 10
        tests = [(1, 0), (150, 0), (2,), (0,)]
        a, b = [strict_counts(tests, [(1, 0)] * 4, legal, 0) for legal in (full, seen)]
        assert a["correct"] == b["correct"] == 1
        assert a["invalid"] == 2
        assert b["invalid"] == (2 if stage == 15 else 3)
        assert legal_paths(model, spec, stage, spec[0], "long", "all") == seen


def test_trace_with_replacement_and_balanced_tasks():
    draws = list(history_indices([3, 3, 32], 53, 3))
    assert draws[:16] == [(0, 2), (2, 28), (0, 0), (1, 0), (1, 2), (1, 2), (1, 1), (0, 0),
                          (0, 1), (2, 18), (0, 0), (2, 14), (2, 15), (2, 7), (1, 2), (0, 0)]
    assert Counter(h for h, _ in draws) == {0: 16, 1: 16, 2: 16}


class Chars:
    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def decode(self, ids, **kwargs):
        return "".join(chr(i) for i in ids if i)


class Generator:
    tokenizer = Chars()
    device = torch.device("cpu")
    eos = 0

    def __init__(self):
        self.calls = []

    def encode(self, prompt, text, trace):
        return encode_prompt(self.tokenizer, prompt, text)

    def target(self, y, trace):
        return (ord(y), 0)

    def generate(self, prompts, limit, sample, min_new_tokens):
        assert len(prompts) == 8 and sample and limit == 128
        self.calls.append((self.tokenizer.decode(prompts[0]), min_new_tokens))
        if len(self.calls) == 1:
            rows = ["one", " one ", "N/A", "", "None available", "two", "two", "three"]
        else:
            rows = [str(8 * len(self.calls) + i) for i in range(8)]
        for text in rows:
            yield tuple(map(ord, text)) + (0,)


def test_trace_prompt_retains_recent_text():
    tok = Chars()
    assert tok.decode(encode_prompt(tok, "a{text}b", "  c\n")) == "a  c\nb"
    text = "x" * 1100 + "end"
    ids = encode_prompt(tok, "head{text}tail", text)
    assert tok.decode(ids) == "head" + text[-1016:] + "tail"


def test_trace_cues_and_distinct_paths():
    spec = tasks("trace")
    state = torch.random.get_rng_state()
    for i, task in enumerate(spec[2:], 3):
        model = Generator()
        bank = sample_bank(model, task, 53, i)
        assert len(bank.paths) == 32
        assert all(minimum == MIN_TOKENS[task.name] for _, minimum in model.calls)
        assert model.tokenizer.decode(bank.prompt_ids) == model.calls[-1][0]
        if task.name == "Py150":
            assert model.calls[1][0] == model.calls[0][0] + "\nCode:"
            assert model.tokenizer.decode(bank.paths[0]) == "16"
        else:
            assert [model.tokenizer.decode(x) for x in bank.paths[:3]] == ["one", "two", "three"]
        if task.name == "MeetingBank":
            assert model.calls[0][0].endswith("Summary: Summary:")
            banks = [label_bank(model, t, True) for t in spec[:2]] + [bank]
            for b, path, support in trace_history(banks, 53, 1):
                assert (support is None) == b.synthetic
                assert path in b.paths
    assert torch.equal(state, torch.random.get_rng_state())


def test_trace_minimum_and_draw_cap():
    model = Generator()
    model.generate = lambda *a, **kw: [(0,)] * 8
    with pytest.raises(RuntimeError, match="512"):
        collect(model, tasks("trace")[2])


def test_generate_sampling_parameters():
    model = object.__new__(AdapterModel)
    model.device, model.seq2seq, model.pad, model.eos = torch.device("cpu"), False, 0, 0
    observed = []

    def generate(input_ids, attention_mask, generation_config):
        observed.append(generation_config)
        return torch.cat([input_ids, torch.tensor([[7, 0, 8]])], dim=1)

    model.net = SimpleNamespace(eval=lambda: None, generate=generate, config=SimpleNamespace())
    assert list(model.generate([[1]], 128, sample=True, min_new_tokens=8)) == [(7, 0)]
    cfg = observed[0]
    assert (cfg.temperature, cfg.top_p, cfg.repetition_penalty, cfg.min_new_tokens) == (0.8, 0.9, 1.1, 8)
    assert list(model.generate([[1]], 11)) == [(7, 0)]
    assert not observed[1].do_sample and observed[1].max_new_tokens == 11


def test_training_routes_static_text_and_frozen_prompts(monkeypatch):
    from spkd import train
    from spkd.stream import Bank, Task

    model = Generator()
    model.student = model.snapshot = lambda: None
    parameter = torch.nn.Parameter(torch.ones(1))
    model.weights = lambda: {"b": parameter}
    static = Bank("C-STANCE", "old:{text}", ((11, 0),))
    generated = Bank("Py150", "unused:{text}", ((12, 0),), True, (42, 44))
    task = Task("ScienceQA", "new:{text}", (), 1, 32, 16, 16)
    rows = [[str(i), "x"] for i in range(16)]

    def inspect(model, optimizer, current, views, **kwargs):
        assert kwargs == {"objective": "spkd", "beta": 0.5, "micro": 2}
        for (query, _), (source, target, support) in zip(current, views, strict=True):
            if support is None:
                assert (source, target) == ([42, 44], (12, 0))
            else:
                raw = model.tokenizer.decode(query).split(":")[1]
                assert model.tokenizer.decode(source) == "old:" + raw
                assert (support, target) == ([11], (11, 0))
        return len(views)

    monkeypatch.setattr(train, "step", inspect)
    assert train.fit_task(model, task, rows, [static, generated], None, "trace", 53, "spkd") == 16
