from itertools import accumulate
from math import isfinite
from typing import Sequence

import torch
from torch import Tensor

# First-position rule, first temperature, continuation temperature.
OBJECTIVES = {
    "spkd": ("lock", 1, 4),
    "unikd": ("full", 1, 1),
    "split_temp": ("full", 1, 4),
    "sym_lock": ("symmetric", 1, 4),
    "no_lock": ("none", 1, 4),
    "no_lock_1": ("none", 1, 1),
    "spkd_1": ("lock", 1, 1),
    "spkd_2": ("lock", 1, 2),
    "unikd_4": ("full", 4, 4),
}


def forward_kl(teacher: Tensor, student: Tensor, temperature: float) -> Tensor:
    if temperature <= 0 or not isfinite(temperature) or teacher.shape != student.shape:
        raise ValueError("Expected matching logits and a finite positive temperature")
    t = (teacher.detach().double() / temperature).log_softmax(-1)
    s = (student.double() / temperature).log_softmax(-1)
    kl = (t.exp() * (t - s)).sum(-1) * temperature**2
    # A newly copied adapter should give exactly zero gradient.
    return torch.where((t == s).all(-1), 0.0, kl)


def nucleus(logits: Tensor, mass: float = 0.90) -> Tensor:
    if logits.ndim != 1 or not 0 < mass <= 1:
        raise ValueError("Expected one row and mass in (0, 1]")
    p, idx = logits.detach().double().softmax(-1).sort(descending=True, stable=True)
    end = torch.searchsorted(p.cumsum(0), mass).item() + 1
    return idx[:end]


def support_loss(teacher: Tensor, student: Tensor, support, *, symmetric=False) -> Tensor:
    if teacher.shape != student.shape or student.ndim != 1:
        raise ValueError("Expected two vocabulary vectors")
    idx = torch.as_tensor(support, device=student.device, dtype=torch.long).unique()
    if not len(idx) or idx.ndim != 1 or bool(((idx < 0) | (idx >= student.numel())).any()):
        raise ValueError("Invalid token support")
    if len(idx) == student.numel():
        return student.double().sum() * 0
    mask = torch.zeros_like(student, dtype=torch.bool)
    mask[idx] = True

    def binary(z):
        z = z.double()
        return torch.stack((z[mask].logsumexp(0), z[~mask].logsumexp(0)))

    t, s = binary(teacher.detach()), binary(student)
    active = (s[0] - s[1]) < (t[0] - t[1])
    kl = forward_kl(t, s, 1)
    return kl if symmetric else torch.where(active, kl, 0.0)


def distill(teacher: Tensor, student: Tensor, lengths: Sequence[int], supports,
            *, objective="spkd", batch_size=None) -> Tensor:
    """Use the full batch size when accumulating gradients across microbatches."""
    if (teacher.shape != student.shape or student.ndim != 2 or not lengths
            or min(lengths) < 1 or sum(lengths) != len(student)
            or len(lengths) != len(supports)):
        raise ValueError("Inconsistent packed path dimensions")
    n = len(lengths) if batch_size is None else batch_size
    if n < len(lengths):
        raise ValueError("Logical batch is smaller than this microbatch")
    rule, tau, temp = OBJECTIVES[objective]
    starts = list(accumulate([0, *lengths[:-1]]))
    rest = torch.ones(len(student), dtype=torch.bool, device=student.device)
    rest[starts] = False
    inv = student.new_tensor([1 / length for length in lengths], dtype=torch.float64)
    continuation = forward_kl(teacher[rest], student[rest], temp)
    weights = student.new_tensor([1 / length for length in lengths for _ in range(length - 1)],
                                 dtype=torch.float64)
    result = (continuation * weights).sum()
    if rule == "full":
        result = result + (forward_kl(teacher[starts], student[starts], tau) * inv).sum()
    elif rule != "none":
        root = []
        for i, support in zip(starts, supports):
            if support is None:
                support = nucleus(teacher[i])
            root.append(support_loss(teacher[i], student[i], support, symmetric=rule == "symmetric"))
        result = result + (torch.stack(root) * inv).sum()
    return result / n
