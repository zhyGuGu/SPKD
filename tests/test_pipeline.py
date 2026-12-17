import pytest
import torch
from transformers import (LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM,
                          Qwen3Config, Qwen3ForCausalLM, T5Config, T5ForConditionalGeneration)

from spkd.data import Task, file_id, read, write
from spkd.evaluate import evaluate
from spkd.model import AdapterModel
from spkd.train import train


class ToyTokenizer:
    eos_token_id = 1
    pad_token_id = 0

    def encode(self, text, add_special_tokens=False, **kwargs):
        return [ord(c) % 28 + 2 for c in text] + ([1] if add_special_tokens else [])


def tiny(family):
    torch.random.default_generator.manual_seed(17)
    if family == "t5":
        base = T5ForConditionalGeneration(T5Config(vocab_size=32, d_model=16, d_kv=8, d_ff=24,
                                                  num_layers=1, num_heads=2, decoder_start_token_id=0))
    else:
        cls, cfg = {"qwen2": (Qwen2ForCausalLM, Qwen2Config),
                    "qwen3": (Qwen3ForCausalLM, Qwen3Config),
                    "llama": (LlamaForCausalLM, LlamaConfig)}[family]
        base = cls(cfg(vocab_size=32, hidden_size=16, intermediate_size=32, num_attention_heads=2,
                       num_key_value_heads=2, head_dim=8, num_hidden_layers=1))
    return AdapterModel(base, ToyTokenizer())


@pytest.mark.parametrize("family", ["qwen2", "qwen3", "llama", "t5"])
def test_teacher_is_constant(family):
    model = tiny(family)
    examples = [([2, 3], (4, 1)), ([5], (6, 3, 1))]
    model.snapshot()
    with model.previous():
        assert not any(p.requires_grad for p in model.net.parameters())
        before, gold = model.sites(examples)
    assert gold.tolist() == [4, 1, 6, 3, 1]
    logits, _ = model.sites(examples)
    assert torch.equal(logits, before)
    logits.square().mean().backward()
    with torch.no_grad():
        for p in model.weights().values():
            assert p.grad is not None and p.grad.isfinite().all()
            p.add_(p.grad, alpha=-0.1)
    with model.previous():
        after, _ = model.sites(examples)
    assert torch.equal(before, after) and not torch.equal(model.sites(examples)[0], after)
    assert len(list(model.generate([[2, 3], [5]], 4))) == 2


def test_separate_train_and_test_and_reuse(tmp_path):
    model = tiny("qwen2")
    seq = [Task("T01", "{text}?", ("a", "b"), 2, 5, 16, 2),
           Task("T02", "{text}?", ("c", "d"), 2, 5, 16, 2)]
    data = tmp_path / "inputs"
    (data / "train").mkdir(parents=True)
    files = {}
    for task in seq:
        path = data / "train" / (task.name + ".json")
        write(path, [["foo", task.labels[i % 2]] for i in range(16)])
        files[task.name] = file_id(path)
    write(data / "train/manifest.json", dict(stream="clinc", order="A", files=files))
    k1, out = tmp_path / "initial", tmp_path / "next"
    train(model, seq, "clinc", "A", data, k1, 53, "seq", stop=1)
    (data / "train/T01.json").unlink()

    old = {key: p.clone() for key, p in model.weights().items()}
    train(model, seq, "clinc", "A", data, out, 53, "spkd", k1=k1, freeze_a=True)
    assert (out / "K01.safetensors").read_bytes() == (k1 / "K01.safetensors").read_bytes()
    assert all(torch.equal(old[k], p) for k, p in model.weights().items() if "lora_A" in k)
    assert any(not torch.equal(old[k], p) for k, p in model.weights().items() if "lora_B" in k)
    with pytest.raises(FileExistsError):
        train(model, seq, "clinc", "A", data, out, 53, "seq")
    with pytest.raises(ValueError):
        train(model, seq, "clinc", "A", data, tmp_path / "wrong", 1024, "spkd", k1=k1)
    (data / "test").mkdir()
    for task in seq:
        write(data / "test" / (task.name + ".json"), [["bar", y] for y in task.labels])
    checks = {f.stem: file_id(f) for f in (data / "test").glob("*.json")}
    write(data / "test" / "manifest.json", dict(stream="clinc", order="A", files=checks))
    evaluate(tiny("qwen2"), seq, out, data, 2, tmp_path / "eval")
    (data / "test/T01.json").write_text("[]")
    with pytest.raises(ValueError):
        evaluate(tiny("qwen2"), seq, out, data, 2, tmp_path / "wrongtest")
    assert len(read(tmp_path / "eval/scores.json")["tasks"]) == 2
    assert not torch.cuda.is_initialized()


def test_legacy_k1_dictionary(tmp_path):
    from spkd.checkpoint import load_first

    task = Task("T01", "{text}", ("x",), 500, 11, 1000, 300)
    model = tiny("qwen2")
    weights = {k: torch.full_like(p, 0.25) for k, p in model.weights().items()}
    file = tmp_path / "endpoint.pt"
    state = {"identity": {"stage": "K1", "name": "Qwen_CLINC150_K1", "steps": 500,
                          "parent": None}, "adapter": weights}
    torch.save(state, file)
    load_first(model, file, None, task, "clinc", "A", 53)
    assert all(torch.equal(weights[k], p) for k, p in model.weights().items())
    with pytest.raises(ValueError, match="order or seed"):
        load_first(model, file, None, task, "clinc", "A", 1024)
    state["identity"]["stage"] = "K2"
    torch.save(state, file)
    with pytest.raises(ValueError, match="first-task"):
        load_first(model, file, None, task, "clinc", "A", 53)
    torch.save(weights, file)
    load_first(model, file, None, task, "clinc", "A", 53)
    weights[next(iter(weights))].fill_(0.5)
    weights[next(reversed(weights))].fill_(float("nan"))
    torch.save(weights, file)
    with pytest.raises(ValueError, match="tensor"):
        load_first(model, file, None, task, "clinc", "A", 53)
    assert all((p == 0.25).all() for p in model.weights().values())


def test_clinc_evaluate_default_and_seen(tmp_path):
    from spkd.stream import digest

    model = tiny("qwen2")
    seq = [Task(f"T{i:02d}", "{text}", (y,), 1, 4, 16, 1)
           for i, y in enumerate("ab", 1)]
    write(tmp_path / "run.json", dict(base=model.fingerprint, stream="clinc", order="A",
                                      tasks=digest([t.__dict__ for t in seq])))
    path = tmp_path / "K01.safetensors"
    model.save(path)
    write(tmp_path / "K01.json", dict(stage=1, file_id=file_id(path)))
    (tmp_path / "test").mkdir()
    first = tmp_path / "test/T01.json"
    write(first, [["hello", "a"]])
    write(tmp_path / "test/manifest.json", dict(stream="clinc", order="A", files={"T01": file_id(first)}))
    model.generate = lambda inputs, limit: [model.target("b")]
    for mode, options, inv in [("all", {}, 0), ("seen", {"clinc_inv": "seen"}, 1)]:
        output = tmp_path / mode
        evaluate(model, seq, tmp_path, tmp_path, 1, output, **options)
        record = read(output / "scores.json")
        assert record["macro_em"] == 0 and record["total_inv"] == inv
        assert record["clinc_inv"] == mode
