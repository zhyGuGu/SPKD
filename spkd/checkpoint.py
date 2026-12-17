import hashlib
from pathlib import Path

import torch

from .data import file_id, read

CLINC_SEEDS = {"Qwen_CLINC150_K1": 53, "C16-K1": 2027, "T22-K1": 1024}


def read_legacy(path, stream, order, seed, steps):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not state:
        raise ValueError("Expected a first-task adapter dictionary")
    if "adapter" not in state:
        if not all(isinstance(v, torch.Tensor) for v in state.values()):
            raise ValueError("Expected a tensor dictionary")
        return state

    info = state.get("identity", state)
    if not isinstance(info, dict):
        raise ValueError("Invalid checkpoint metadata")
    if (info.get("stage") not in ("K1", 1) or info.get("parent") is not None
            or info.get("steps", steps) != steps):
        raise ValueError("Expected a first-task endpoint")
    expected = CLINC_SEEDS.get(info.get("name"))
    if expected is not None and (stream, order, seed) != ("clinc", "A", expected):
        raise ValueError("Wrong CLINC150 order or seed")
    for field, value in (("seed", seed), ("order", order), ("stream", stream)):
        if field in info and info[field] != value:
            raise ValueError(f"Wrong first-task {field}")

    weights = state["adapter"]
    if not isinstance(weights, dict) or not weights or not all(
            isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in weights.items()):
        raise ValueError("Expected named adapter tensors")
    for field, expected in state.items():
        if not field.startswith("adapter_"):
            continue
        algorithm = field.removeprefix("adapter_")
        if algorithm not in hashlib.algorithms_guaranteed or not algorithm.startswith("sha"):
            raise ValueError("Unknown adapter digest")
        h = hashlib.new(algorithm)
        if h.digest_size != 32:
            raise ValueError("Unexpected adapter digest size")
        for name, tensor in sorted(weights.items()):
            h.update(name.encode())
            h.update(tensor.detach().contiguous().numpy().tobytes())
        if h.hexdigest() != expected:
            raise ValueError("Adapter content mismatch")
    return weights


def load_first(model, path, identity, task, stream, order, seed):
    path = Path(path)
    if path.name == "K01.safetensors" and path.is_file():
        path = path.parent
    if path.is_dir():
        binding = read(path / "K01.json")
        file = path / "K01.safetensors"
        if binding["identity"] != identity or file_id(file) != binding["file_id"]:
            raise ValueError("Shared K1 identity or content mismatch")
        model.load(file)
        return {"shared": True}
    if path.suffix != ".pt":
        raise ValueError("Supply a K01 directory or a first-task .pt file")
    model.load_weights(read_legacy(path, stream, order, seed, task.steps))
    return {"shared": True, "legacy_file_id": file_id(path)}
