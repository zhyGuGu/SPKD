import torch

from .loss import distill, support_loss


def demo():
    teacher = torch.tensor([[0.6, 0.2, 0.1, 0.1], [0.2, 0.3, 0.1, 0.4]], dtype=torch.double).log()
    print("Teacher mass 0.80 on valid starts. The second position predicts EOS.")
    for start in ([0.2, 0.6, 0.1, 0.1], [0.3, 0.2, 0.3, 0.2], [0.2, 0.7, 0.05, 0.05]):
        student = torch.tensor([start, [0.4, 0.2, 0.1, 0.3]], dtype=torch.double).log().requires_grad_()
        lock = support_loss(teacher[0], student[0], [0, 1])
        print(f"Student mass {sum(start[:2]):.2f}    lock {lock.item():.6f}")
        for objective in ("unikd", "spkd"):
            loss = distill(teacher, student, [2], [[0, 1]], objective=objective)
            grad, = torch.autograd.grad(loss, student)
            print(f"  {objective:6}   loss {loss.item():.6f}    first |g| {grad[0].norm():.6f}"
                  f"    EOS |g| {grad[1].norm():.6f}")


if __name__ == "__main__":
    demo()
