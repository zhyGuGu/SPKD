import random
import re
from functools import lru_cache

import torch

from .data import CONFIG, read
from .stream import Bank, SAMPLING, digest

MIN_TOKENS = {"MeetingBank": 24, "Py150": 8, "ScienceQA": 24,
              "NumGLUE-cm": 1, "NumGLUE-ds": 1, "20Minuten": 24}
SAMPLING_OPTIONS = dict(temperature=0.8, top_p=0.9, repetition_penalty=1.1)
BAD_PREFIX = re.compile(r"^(?:none|n\s*/\s*a)\b", re.I)


def epochs(name, seed, size, steps):
    if size < 1:
        raise ValueError("Empty TRACE task")
    seeds = SAMPLING["shuffle"]["trace"].get(str(seed), {}).get(name, [])
    batches = (size + 15) // 16
    for epoch in range((steps + batches - 1) // batches):
        key = seeds[epoch] if epoch < len(seeds) else int(digest("trace", seed, name, epoch)[:15], 16)
        order = list(range(size))
        random.Random(key).shuffle(order)
        for i in range(16 * min(batches, steps - epoch * batches)):
            yield order[i % size]


@lru_cache(maxsize=1)
def draw_seeds():
    return read(CONFIG / "trace_draws.json")


def history_indices(sizes, seed, steps):
    """Rotate task counts, shuffle slots and sample a path with replacement in each slot."""
    if not sizes or min(sizes) < 1:
        raise ValueError("No historical prototypes")
    stage = len(sizes) + 1
    seeds = draw_seeds().get(str(seed), {}).get(str(stage), [])
    for step in range(steps):
        key = seeds[step] if step < len(seeds) else int(digest("views", seed, stage, step)[:15], 16)
        rng = random.Random(key)
        tasks = [(step * 16 + i) % len(sizes) for i in range(16)]
        rng.shuffle(tasks)
        for h in tasks:
            yield h, rng.randrange(sizes[h])


def trace_history(banks, seed, steps):
    support = [None if b.synthetic else sorted({y[0] for y in b.paths}) for b in banks]
    for h, i in history_indices([len(b.paths) for b in banks], seed, steps):
        bank = banks[h]
        yield bank, bank.paths[i], support[h]


def encode_prompt(tokenizer, prompt, text):
    prefix, suffix = prompt.split("{text}")

    def encode(x):
        return tokenizer.encode(x, add_special_tokens=False, verbose=False)

    full = encode(prefix + text + suffix)
    if len(full) <= 1024:
        return full
    head, tail = encode(prefix), encode(suffix)
    room = 1024 - len(head) - len(tail)
    if room < 1:
        raise ValueError("TRACE instruction exceeds token budget")
    return head + encode(text)[-room:] + tail


def collect(model, task):
    tokenizer = model.tokenizer
    empty = model.encode(task.prompt, "", trace=True)

    def with_cue(cue):
        text = tokenizer.decode(empty, clean_up_tokenization_spaces=False)
        ids = tokenizer.encode(text + cue, add_special_tokens=False)
        if not 0 < len(ids) <= 1024:
            raise ValueError("Invalid prototype prompt")
        return ids

    prompt = with_cue(" Summary:") if task.name == "MeetingBank" else empty
    fallback = False
    paths, texts = {}, set()
    for _ in range(64):
        draws = list(model.generate([prompt] * 8, 128, sample=True, min_new_tokens=MIN_TOKENS[task.name]))
        if len(draws) != 8:
            raise RuntimeError("Expected eight TRACE draws")
        for seq in draws:
            tokens = tuple(seq)
            text = tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            key = " ".join(text.split())
            if not key or all(t == model.eos for t in tokens) or BAD_PREFIX.match(key):
                if task.name == "Py150" and not fallback:
                    prompt = with_cue("\nCode:")
                    fallback = True
                    paths.clear()
                    texts.clear()
                    break
                continue
            if tokens in paths or key in texts:
                continue
            texts.add(key)
            paths[tokens] = None
            if len(paths) == 32:
                break
        if len(paths) == 32:
            break
    if len(paths) < 8:
        raise RuntimeError("Fewer than eight unique generated paths after 512 draws")
    return Bank(task.name, task.prompt, tuple(paths), synthetic=True, prompt_ids=tuple(prompt))


def sample_bank(model, task, seed, stage):
    key = SAMPLING["banks"].get(str(seed), {}).get(str(stage))
    if key is None:
        key = int(digest("bank", seed, stage)[:15], 16)
    devices = [model.device] if model.device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(key)
        if devices:
            torch.cuda.manual_seed(key)
        return collect(model, task)
