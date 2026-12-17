import math

import torch
from torch.nn.functional import cross_entropy

from .checkpoint import load_first
from .data import file_id, read, validate, write
from .loss import distill
from .stream import SAMPLING, Bank, digest, history, permutations
from .trace_sampling import epochs, sample_bank, trace_history


def label_bank(model, task, trace):
    if not task.labels:
        return None
    paths = tuple(model.target(label, trace=trace) for label in task.labels)
    if any(path[-1] != model.eos or len(path) > task.limit for path in paths):
        raise ValueError("Label exceeds the natural EOS decoding limit")
    return Bank(task.name, task.prompt, paths)


def schedule(name, stream, seed, size, steps):
    if stream == "trace":
        return epochs(name, seed, size, steps)
    group = "classification" if stream in ("standard", "long") else stream
    task_seed = SAMPLING["shuffle"][group].get(str(seed), {}).get(name)
    if task_seed is None:
        task_seed = int(digest(stream, name, seed)[:15], 16)
    return permutations(size, steps * 16, task_seed)


def step(model, optimizer, batch, views, *, objective, beta, micro):
    if len(batch) != 16 or (views and len(views) != len(batch)) or 16 % micro:
        raise ValueError("Each logical update needs sixteen examples")
    optimizer.zero_grad(set_to_none=True)
    ntokens = sum(len(y) for _, y in batch)
    ce = kd = 0.0
    for j in range(0, len(batch), micro):
        logits, gold = model.sites(batch[j:j + micro])
        term = cross_entropy(logits.float(), gold, reduction="sum") / ntokens
        term.backward()
        ce += term.detach().item()
        del logits, term
    for j in range(0, len(views), micro):
        block = views[j:j + micro]
        paths = [(x, y) for x, y, _ in block]
        with model.previous():
            teacher, _ = model.sites(paths)
        student, _ = model.sites(paths)
        term = beta * distill(teacher, student, [len(y) for _, y in paths],
                              [support for _, _, support in block],
                              objective=objective, batch_size=len(batch))
        term.backward()
        kd += term.detach().item()
        del teacher, student, term
    if not math.isfinite(ce + kd):
        raise FloatingPointError("Nonfinite loss")
    norm = torch.nn.utils.clip_grad_norm_(
        [p for p in model.weights().values() if p.requires_grad], 1.0, error_if_nonfinite=True)
    optimizer.step()
    return {"ce": ce, "kd": kd, "gradient_norm": norm.item()}


def fit_task(model, task, rows, banks, bank, stream, seed, objective):
    trace = stream == "trace"
    warmup = 500 if stream in ("long", "standard") else 150
    model.student()
    params = [p for p in model.weights().values() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-4, betas=(0.9, 0.999), eps=1e-8,
                                  weight_decay=0.01, foreach=False, fused=False)
    order = schedule(task.name, stream, seed, len(rows), task.steps)
    use_kd = bool(banks) and objective != "seq"
    if use_kd:
        model.snapshot()
        rotation = (trace_history(banks, seed, task.steps) if trace else
                    history(banks, bank, 16 * task.steps, shared=stream == "clinc"))
    for i in range(1, task.steps + 1):
        current, views = [], []
        for _ in range(16):
            x, label = rows[next(order)]
            ids = model.encode(task.prompt, x, trace=trace)
            current.append((ids, model.target(label, trace=trace)))
            if use_kd:
                item, path, support = next(rotation)
                if trace:
                    source = (list(item.prompt_ids) if item.synthetic else
                              model.encode(item.prompt, x, trace=True))
                else:
                    source = ids if stream == "clinc" else model.encode(item, x)
                views.append((source, path, support))
        optimizer.param_groups[0]["lr"] = 1e-4 * min(1.0, i / warmup)
        stats = step(model, optimizer, current, views, objective=objective,
                     beta=0.50 if trace else 0.10, micro=2 if trace else 4)
        if i == 1 or i % 50 == 0 or i == task.steps:
            print(task.name, i, stats, flush=True)
    return stats


def train(model, tasks, stream, order, data, out, seed, objective, freeze_a=False, k1=None, stop=0):
    manifest = read(data / "train" / "manifest.json")
    if (manifest["stream"], manifest["order"]) != (stream, order):
        raise ValueError("Stream mismatch")
    if stream == "trace" and manifest.get("format") != "trace-body-v2":
        raise ValueError("Prepare TRACE again to preserve the original carrier text")
    if not 0 <= stop <= len(tasks):
        raise ValueError("Invalid stopping stage")
    out.mkdir(parents=True, exist_ok=False)
    trace = stream == "trace"
    banks = []
    first = tasks[0]
    identity = digest(stream, order, seed, first.__dict__, manifest["files"][first.name],
                      model.fingerprint, model.eos, model.net.config.vocab_size)
    write(out / "run.json", dict(stream=stream, order=order, seed=seed, objective=objective,
                                 source=manifest.get("source", "canonical"),
                                 freeze_a=freeze_a, base=model.fingerprint, tasks=digest([t.__dict__ for t in tasks])))
    for i, task in enumerate(tasks[:stop or len(tasks)], 1):
        bank = label_bank(model, task, trace)
        model.freeze_a = freeze_a and i > 1
        if i == 1 and k1:
            stats = load_first(model, k1, identity, first, stream, order, seed)
        else:
            rows = validate(read(data / "train" / (task.name + ".json"),
                                 manifest["files"][task.name]), task, "train")
            stats = fit_task(model, task, rows, banks, bank, stream, seed, objective)
            del rows
        path = out / f"K{i:02d}.safetensors"
        model.save(path)
        write(path.with_suffix(".json"), dict(stage=i, name=task.name, identity=identity,
                                              file_id=file_id(path), last=stats))
        if objective != "seq" and (i < (stop or len(tasks)) or i == len(tasks)):
            if trace and not bank:
                bank = sample_bank(model, task, seed, i)
                write(out / f"K{i:02d}.bank.json", dict(task=task.name, prompt_ids=bank.prompt_ids,
                                                       paths=bank.paths))
            if i < len(tasks):
                banks.append(bank)
