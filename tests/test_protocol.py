import pytest

from spkd.data import tasks
from spkd.metrics import strict_counts, trace
from spkd.stream import Bank, history
from spkd.train import sample_bank


def test_orders_and_budgets():
    a, b = tasks("clinc"), tasks("clinc", "B")
    assert len(a) == len(b) == 15 and a != b
    vocab = [y for t in a for y in t.labels]
    assert len(set(vocab)) == 150 and sorted(vocab) == sorted(y for t in b for y in t.labels)
    assert sum(len(y.encode()) for y in vocab) == 1768
    for stream, updates, count in [("standard", 3000, 38000), ("long", 9000, 69844),
                                   ("clinc", 7500, 4500), ("trace", 2520, 7794)]:
        seq = tasks(stream)
        assert sum(t.steps for t in seq) == updates
        assert sum(t.test for t in seq) == count
    assert tasks("trace", "B") == list(reversed(tasks("trace")))


def test_new_classes_expand_support_but_never_enter_replay():
    a = Bank("T01", "one", ((1, 0), (2, 0)))
    b = Bank("T02", "one", ((3, 0),))
    c = Bank("T03", "two", ((4, 0),))
    rows = list(history([a], b, 10, shared=True))
    assert {y for _, y, _ in rows} == set(a.paths)
    assert all(s == [1, 2, 3] for _, _, s in rows)
    rows = list(history([a, c], b, 10, shared=False))
    assert [p for p, _, _ in rows] == ["one", "two"] * 5
    assert all(s == ([1, 2, 3] if p == "one" else [4]) for p, _, s in rows)


def test_strict_eos():
    legal = {(3, 1), (4, 1)}
    scores = strict_counts([(3, 1), (3,), (4, 1), (1,)], [(3, 1)] * 4, legal, 1)
    assert scores == dict(count=4, correct=1, invalid=2, em=25.0)


def test_trace_protocol():
    order = [t.name for t in tasks("trace")]
    result = trace(order, dict.fromkeys(order[:-1], 0.6), dict.fromkeys(order, 0.5))
    assert result["op"] == 50 and result["bwt"] == pytest.approx(-10)
    with pytest.raises(ValueError):
        trace(order, {}, {})
    import torch

    class Fake:
        device = torch.device("cpu")
        eos = 1
        draw = 0

        def encode(self, prompt, text, trace):
            assert text == "" and trace
            return [4]

        @property
        def tokenizer(self):
            return self

        def decode(self, ids, **kwargs):
            return str(ids[0])

        def generate(self, prompts, limit, sample, min_new_tokens):
            assert min_new_tokens == 24
            assert limit == 128 and sample
            for _ in prompts:
                self.draw += 1
                yield (self.draw + 1,) * 128
    bank = sample_bank(Fake(), tasks("trace")[-1], 53, 8)
    assert len(bank.paths) == 32 and bank.synthetic
    assert all(len(p) == 128 and p[-1] != 1 for p in bank.paths)


def test_wrapped_generation_input():
    from spkd.data import trace_rows
    original = [{"prompt": "Read\nhello\nAnswer", "answer": "A"}]
    assert list(trace_rows(original, "Read\n{text}\nAnswer")) == [["hello", "A"]]
    with pytest.raises(ValueError):
        list(trace_rows(original, "Different\n{text}\nAnswer"))


def test_trace_scales_and_empty_outputs():
    from spkd.trace_score import score
    examples = [("a", "A"), ("b", "B")]
    def accuracy(pred, gold):
        return {"accuracy": sum(p[0] == g[0] for p, g in zip(pred, gold)) / 2}
    assert score("ScienceQA", examples, ["", "B"], accuracy) == 0.5
    assert score("Py150", examples, ["", ""], lambda p, g: {"similarity": 22}) == 0.22
    assert score("20Minuten", examples, ["", ""], lambda s, p, g: {"sari": ({"sari": 51},)}) == 0.51

    def rouge(pred, gold):
        if "" in pred:
            raise ValueError("Hypothesis is empty")
        return {"rouge-L": 0.4}
    assert score("MeetingBank", examples, ["", "B"], rouge) == 0.2


def test_canonical_prompt():
    assert len(tasks("clinc")[0].prompt.encode()) == 78


def test_meetingbank_empty_transcript_is_part_of_the_test_set():
    from dataclasses import replace
    from spkd.data import validate
    task = replace(tasks("trace")[2], test=110, train=110)
    rows = [["transcript", "summary"] for _ in range(109)] + [["", "summary"]]
    assert len(validate(rows, task, "test")) == 110
    with pytest.raises(ValueError):
        validate(rows, task, "train")
    rows[0][0] = ""
    with pytest.raises(ValueError):
        validate(rows, task, "test")


def test_trace_split_checks_and_template_reconstruction(tmp_path, monkeypatch):
    from spkd import data
    from spkd.stream import Task
    from spkd.data import write, read

    root = tmp_path / "source"
    (root / "Demo").mkdir(parents=True)
    task = Task("Demo", "Read {text}?", ("A", "B"), 1, 11, 2, 2)
    monkeypatch.setattr(data, "tasks", lambda *args: [task])
    cfg = tmp_path / "config"
    cfg.mkdir()
    monkeypatch.setattr(data, "CONFIG", cfg)
    write(cfg / "classification.json", {"tasks": {}})
    for split, label in [("train", "A"), ("test", "B")]:
        path = root / "Demo" / (split + ".json")
        write(path, [{"prompt": "Read SAME?", "answer": label},
                     {"prompt": "Read " + split + "?", "answer": "A"}])
    out = tmp_path / "prepared"
    result = data.prepare("trace", root, out)
    assert result == {"count": 2, "seen_text": 1, "seen_text_and_label": 0}
    assert "test" not in read(out / "train/manifest.json")
    x, y = read(out / "test/Demo.json")[0]
    assert task.prompt.replace("{text}", x) == "Read SAME?" and y == "B"
    manifest = read(out / "test/manifest.json")
    prepared = out / "test/Demo.json"
    prepared.write_text('[["x","A"],["y","B"]]')
    with pytest.raises(ValueError, match="Prepared data changed"):
        read(prepared, manifest["files"]["Demo"])
    (root / "Demo/test.json").write_text("[]")
    with pytest.raises(ValueError, match="Wrong test count"):
        data.prepare("trace", root, tmp_path / "modified")
