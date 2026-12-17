import math

import pytest
import torch

from spkd import OBJECTIVES, distill, forward_kl, nucleus, support_loss


def logits():
    g = torch.Generator(device="cpu").manual_seed(91)
    return [torch.randn(7, 11, dtype=torch.double, generator=g, requires_grad=True) for _ in range(2)]


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_copied_adapter_is_stationary(objective):
    t, _ = logits()
    s = t.detach().clone().requires_grad_()
    loss = distill(t, s, [2, 1, 4], [[1], [2, 3], None], objective=objective)
    loss.backward()
    assert loss.item() == 0 and torch.count_nonzero(s.grad) == 0 and t.grad is None


def test_projected_gradient_and_extreme_logits():
    p = torch.tensor([0.2, 0.6, 0.2], dtype=torch.double)
    q = torch.tensor([0.25, 0.25, 0.5], dtype=torch.double)
    z = q.log().requires_grad_()
    loss = support_loss(p.log(), z, [0, 1, 1])
    loss.backward()
    expected = torch.tensor([0.4, 0.4, 0.2], dtype=torch.double)
    torch.testing.assert_close(z.grad, q - expected)
    assert loss.item() == pytest.approx(0.8 * math.log(1.6) + 0.2 * math.log(0.4))
    assert support_loss(q.log(), p.log(), [0, 1]) == 0
    assert support_loss(q.log(), p.log(), [0, 1], symmetric=True) > 0
    assert support_loss(p.log(), z, [0, 1, 2]) == 0
    extreme = torch.tensor([-2000., 2000.], requires_grad=True)
    value = support_loss(-extreme, extreme, [0])
    value.backward()
    assert torch.isfinite(value) and torch.isfinite(extreme.grad).all()


def test_tempered_kl_and_path_weight_against_direct_formula():
    t, s = logits()
    supports = [[2, 3], [1]]
    actual = 0.10 * distill(t, s, [2, 5], supports, batch_size=16)
    expected = 0
    for i, n, valid in [(0, 2, supports[0]), (2, 5, supports[1])]:
        p = t[i].softmax(-1)[valid].sum()
        q = s[i].softmax(-1)[valid].sum()
        total = p * (p / q).log() + (1-p) * ((1-p)/(1-q)).log() if q < p else 0
        for j in range(i+1, i+n):
            a, b = (t[j]/4).softmax(-1), (s[j]/4).softmax(-1)
            total = total + 16 * (a * (a / b).log()).sum()
        expected = expected + 0.10 * total / (16 * n)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, s)[0], torch.autograd.grad(expected, s)[0])
    uniform = distill(t, s, [2, 5], supports, objective="unikd")
    kl = forward_kl(t, s, 1)
    torch.testing.assert_close(uniform, (kl[:2].mean() + kl[2:].mean()) / 2)
    assert not torch.isclose(uniform, kl.mean())
    term = distill(t, s, [2, 5], supports, objective="no_lock")
    term.backward()
    assert torch.count_nonzero(s.grad[[0, 2]]) == 0
    assert all(float(row.norm()) > 0 for row in s.grad[[1, 6]])


def test_nucleus_and_invalid_inputs():
    assert nucleus(torch.tensor([0.5, 0.35, 0.15]).log(), 0.8).tolist() == [0, 1]
    t, s = logits()
    with pytest.raises(ValueError):
        distill(t, s, [1], [None])
    with pytest.raises(ValueError):
        support_loss(t[0], s[0], [])
