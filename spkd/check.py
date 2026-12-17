from argparse import ArgumentParser
from collections import Counter

from .data import tasks
from .stream import Bank, history


def check(tokenizer):
    eos = tokenizer.eos_token_id
    if eos != 151643:
        raise ValueError("Expected the Qwen2.5 base tokenizer")
    banks, seen = [], set()
    total = 0
    for task in tasks("clinc"):
        labels = []
        for label in task.labels:
            text = " " + label
            ids = tokenizer.encode(text, add_special_tokens=False)
            if (not ids or eos in ids or len(ids) + 1 > task.limit or
                    tokenizer.decode(ids, clean_up_tokenization_spaces=False) != text):
                raise ValueError(f"Invalid tokenization for {label}")
            labels.append((*ids, eos))
        current = Bank(task.name, task.prompt, tuple(labels))
        if seen.intersection(labels):
            raise ValueError(f"Repeated intent in {task.name}")
        if banks:
            size = task.steps * 16
            counts = Counter(y for _, y, _ in history(banks, current, size, shared=True))
            if (set(counts) != seen or sum(counts.values()) != size or
                    max(counts.values()) - min(counts.values()) > 1):
                raise ValueError(f"Unbalanced label rotation in {task.name}")
            total += size
        banks.append(current)
        seen.update(labels)
    print(f"{len(seen)} labels, {total:,} paths including EOS.")


if __name__ == "__main__":
    from transformers import AutoTokenizer

    parser = ArgumentParser(description="Check CLINC150 labels and rotation for Qwen2.5-3B.")
    parser.add_argument("tokenizer")
    check(AutoTokenizer.from_pretrained(parser.parse_args().tokenizer, local_files_only=True,
                                        trust_remote_code=False))
