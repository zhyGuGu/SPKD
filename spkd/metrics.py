from math import isfinite
from statistics import mean


def strict_counts(predictions, targets, legal, eos):
    hits = invalid = n = 0
    for pred, gold in zip(predictions, targets, strict=True):
        n += 1
        if not gold or gold[-1] != eos or tuple(gold) not in legal:
            raise ValueError("Gold outside task inventory")
        valid = bool(pred) and pred[-1] == eos and tuple(pred) in legal
        hits += int(valid and tuple(pred) == tuple(gold))
        invalid += int(not valid)
    if not n:
        raise ValueError("No evaluation examples")
    return dict(count=n, correct=hits, invalid=invalid, em=100 * hits / n)


def classification(scores):
    return dict(tasks=scores, macro_em=mean(t["em"] for t in scores.values()),
                total_inv=sum(t["invalid"] for t in scores.values()))


def trace(order, acquired, final):
    if len(set(order)) != 8 or len(order) != 8 or set(final) != set(order) or set(acquired) != set(order[:-1]):
        raise ValueError("Expected all eight endpoints and seven earlier acquisition scores")
    if not all(isfinite(x) and 0 <= x <= 1 for x in [*acquired.values(), *final.values()]):
        raise ValueError("Pass task scores as fractions")
    closed = {"C-STANCE", "FOMC", "ScienceQA"}
    if not closed <= set(order):
        raise ValueError("Missing closed tasks")
    return dict(op=100 * mean(final.values()),
                bwt=100 * mean(final[k] - acquired[k] for k in order[:-1]),
                acq_old=100 * mean(acquired.values()),
                ap_old=100 * mean(final[k] for k in order[:-1]),
                closed=100 * mean(final[k] for k in order if k in closed),
                open=100 * mean(final[k] for k in order if k not in closed))
