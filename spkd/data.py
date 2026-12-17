import argparse
from collections import Counter
from hashlib import blake2b
import json
from pathlib import Path
import unicodedata

from .stream import Task

CONFIG = Path(__file__).resolve().parents[1] / "configs"
STREAMS = ("clinc", "standard", "long", "trace")


def file_id(path):
    return blake2b(Path(path).read_bytes(), digest_size=16).hexdigest()


def read(path, expected=None):
    raw = Path(path).read_bytes()
    if expected and blake2b(raw, digest_size=16).hexdigest() != expected:
        raise ValueError(f"Prepared data changed in {Path(path).name}")
    return json.loads(raw)


def write(path, data):
    with Path(path).open("x", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, allow_nan=False, indent=2)
        file.write("\n")


def tasks(stream, order="A", prompts=None):
    prompt = read(prompts or CONFIG / "prompts.json")
    if stream == "clinc":
        groups = read(CONFIG / "clinc150.json")[order]
        return [Task(f"T{i:02d}", prompt["clinc"], tuple(labels), 500, 11, 1000, 300)
                for i, labels in enumerate(groups, 1)]
    if stream == "trace":
        spec = read(CONFIG / "trace.json")
        if order == "B":
            spec.reverse()
        return [Task(name, prompt[name], tuple("ABC") if name in ("C-STANCE", "FOMC") else (),
                     63 * epochs, limit, 1000, count)
                for name, count, epochs, limit, metric in spec]
    if order != "A":
        raise ValueError("Only the paper's primary order is defined for this stream")
    spec = read(CONFIG / "classification.json")
    output = []
    for name in spec[stream]:
        row = spec["tasks"][name]
        labels = tuple(row["labels"])
        group = "topic" if name in {"agnews", "dbpedia", "yahoo"} else "sentiment"
        header = prompt[name] if name in prompt else prompt[group]
        body = "paragraph: {text}" if name not in prompt else "{text}"
        template = header + "\nOption: " + ", ".join(labels) + " \n" + body + "\nAnswer:"
        output.append(Task(name, template, labels, 600, 11, row["train"], row["test"]))
    return output


def validate(rows, task, split):
    if len(rows) != getattr(task, split):
        raise ValueError(f"Wrong {split} count for {task.name}")
    for index, row in enumerate(rows):
        # MeetingBank test row 109 has an empty transcript.
        allow_empty = task.name == "MeetingBank" and split == "test" and index == 109
        if (not isinstance(row, list) or len(row) != 2
                or not all(isinstance(x, str) for x in row)
                or (not row[0].strip() and not allow_empty) or not row[1].strip()
                or (task.labels and row[1] not in task.labels)):
            raise ValueError(f"Unexpected example format or label in {task.name}")
    return rows


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def trace_rows(items, template):
    before, after = template.split("{text}")
    for row in items:
        if isinstance(row, list):
            yield row
            continue
        if not {"prompt", "answer"} <= set(row):
            raise ValueError("Expected prompt and answer fields")
        text = row["prompt"]
        if not text.startswith(before) or not text.endswith(after):
            raise ValueError("TRACE source template mismatch. Supply the exact wrapping strings")
        yield [text[len(before):len(text) - len(after)], row["answer"]]


def prepare(stream, source, output, order="A", wrappers=None):
    output.mkdir(parents=True, exist_ok=False)
    specs = tasks(stream, order)
    raw = read(source) if stream == "clinc" else None
    if wrappers and stream != "trace":
        raise ValueError("Source templates only apply to TRACE")
    templates = read(wrappers) if wrappers else {}
    exclusions = read(CONFIG / "exclude_test.json") if stream in ("standard", "long") else {}
    registry = read(CONFIG / "classification.json")["tasks"]
    train_texts, train_pairs = set(), set()
    report = {"stream": stream, "order": order, "train": {}, "test": {}}
    if stream == "trace":
        report["source"] = "custom" if wrappers else "TRACE-1000"
    for split in ("train", "test"):
        (output / split).mkdir()
        for task in specs:
            if stream == "clinc":
                rows = [[x, y.replace("_", " ")] for x, y in raw[split]
                        if y.replace("_", " ") in task.labels]
                expected = 100 if split == "train" else 30
                if Counter(y for x, y in rows) != Counter({v: expected for v in task.labels}):
                    raise ValueError("CLINC150 class counts disagree with the protocol")
            elif stream == "trace":
                items = read(source / task.name / (split + ".json"))
                wrapper = templates[task.name] if wrappers else task.prompt
                rows = list(trace_rows(items, wrapper))
            else:
                record = registry[task.name]
                items = read(source / record["folder"] / (split + ".json"))
                ids = list(range(len(items)))
                if split == "test":
                    excluded = set(exclusions.get(task.name, []))
                    if not excluded.issubset(range(len(items))):
                        raise ValueError(f"Invalid test indices for {task.name}")
                    ids = [i for i in ids if i not in excluded]
                rows = [[items[i]["sentence"], items[i]["label"]] for i in ids]
            validate(rows, task, split)
            if split == "train":
                train_texts.update(normalized(x) for x, _ in rows)
                train_pairs.update((normalized(x), y) for x, y in rows)
            else:
                report["test"][task.name] = {
                    "count": len(rows),
                    "seen_text": sum(normalized(x) in train_texts for x, _ in rows),
                    "seen_text_and_label": sum((normalized(x), y) in train_pairs for x, y in rows),
                }
            path = output / split / (task.name + ".json")
            write(path, rows)
            if split == "train":
                report["train"][task.name] = file_id(path)
    write(output / "audit.json", report)
    test_manifest = {"stream": stream, "order": order}
    train_manifest = {"stream": stream, "order": order, "files": report["train"],
                      "source": report.get("source", "canonical")}
    if stream == "trace":
        train_manifest["format"] = test_manifest["format"] = "trace-body-v2"
        test_manifest["source"] = report["source"]
        test_manifest["wrappers"] = {t.name: templates[t.name] if wrappers else t.prompt for t in specs}
    test_manifest["files"] = {t.name: file_id(output / "test" / (t.name + ".json")) for t in specs}
    write(output / "test" / "manifest.json", test_manifest)

    write(output / "train" / "manifest.json", train_manifest)
    return {key: sum(t[key] for t in report["test"].values()) for key in next(iter(report["test"].values()))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare train and test splits.")
    parser.add_argument("stream", choices=STREAMS)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--order", choices=("A", "B"), default="A")
    parser.add_argument("--wrappers", type=Path,
                        help="JSON file with custom TRACE prompt templates.")
    args = parser.parse_args()
    print(prepare(args.stream, args.source, args.out, args.order, args.wrappers))
