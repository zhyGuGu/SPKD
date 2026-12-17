from dataclasses import dataclass
from hashlib import blake2b
from pathlib import Path
import json
import math

import torch


def digest(*parts):
    raw = json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode()
    return blake2b(raw, digest_size=16).hexdigest()


def permutations(count, size, seed):
    if count <= 0 or size < 0:
        raise ValueError("Cannot sample from an empty pool")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    for start in range(0, size, count):
        yield from torch.randperm(count, generator=generator).tolist()[:size - start]


SAMPLING = json.loads((Path(__file__).resolve().parents[1] / "configs/sampling.json").read_bytes())


def cycle(key, count, size):
    seed = SAMPLING["rotation"].get(key)
    if seed is None:
        seed = int(digest(key)[:15], 16)
    return permutations(count, size, seed)


@dataclass(frozen=True)
class Task:
    name: str
    prompt: str
    labels: tuple[str, ...]
    steps: int
    limit: int
    train: int
    test: int

    def __post_init__(self):
        if self.prompt.count("{text}") != 1 or len(set(self.labels)) != len(self.labels):
            raise ValueError("Invalid task specification")
        if not self.name.replace("-", "").isalnum() or min(self.steps, self.limit, self.train, self.test) < 1:
            raise ValueError("Invalid task name or dimensions")


@dataclass(frozen=True)
class Bank:
    name: str
    prompt: str
    paths: tuple[tuple[int, ...], ...]
    synthetic: bool = False
    prompt_ids: tuple[int, ...] = ()

    def __post_init__(self):
        if not self.paths or not all(self.paths) or len(set(self.paths)) != len(self.paths):
            raise ValueError("Expected distinct nonempty output paths")


def supports(banks):
    seen = {}
    for bank in banks:
        if not bank.synthetic:
            seen.setdefault(bank.prompt, set()).update(row[0] for row in bank.paths)
    return {key: sorted(ids) for key, ids in seen.items()}


def history(banks, current, size, *, shared):
    if not banks:
        raise ValueError("No previous tasks")
    known = supports([*banks, current] if current else banks)
    if shared:
        if not current or any(b.prompt != current.prompt for b in banks):
            raise ValueError("A shared stream needs one common prompt")
        paths = [row for bank in banks for row in bank.paths]
        for i in cycle("CLINC150/" + current.name, len(paths), size):
            yield current.prompt, paths[i], known[current.prompt]
    else:
        per_task = math.ceil(size / len(banks))
        orders = [cycle(b.name, len(b.paths), per_task) for b in banks]
        for i in range(size):
            j = i % len(banks)
            bank = banks[j]
            yield bank.prompt, bank.paths[next(orders[j])], None if bank.synthetic else known[bank.prompt]
