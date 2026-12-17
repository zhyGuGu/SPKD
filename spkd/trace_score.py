from argparse import ArgumentParser
from importlib import import_module
from pathlib import Path

from .data import read, tasks, write, validate
from .metrics import trace


MODULES = {
    "C-STANCE": "CStance", "FOMC": "FOMC", "MeetingBank": "MeetingBank",
    "Py150": "Py150", "ScienceQA": "ScienceQA", "NumGLUE-cm": "NumGLUE_cm",
    "NumGLUE-ds": "NumGLUE_ds", "20Minuten": "20Minuten",
}


def score(task, examples, predictions, evaluator):
    if len(examples) != len(predictions) or not examples:
        raise ValueError("Incomplete predictions")
    texts, answers = map(list, zip(*examples))
    if task == "ScienceQA":
        predictions = [x or "\x01" for x in predictions]
        answers = [x or "\x02" for x in answers]
    if task == "20Minuten":
        return evaluator(texts, predictions, answers)["sari"][0]["sari"] / 100
    if task == "MeetingBank":
        try:
            return evaluator(predictions, answers)["rouge-L"]
        except ValueError as exc:
            if " is empty" not in str(exc):
                raise
        total = 0.0
        for pred, gold in zip(predictions, answers):
            try:
                total += evaluator([pred], [gold])["rouge-L"]
            except ValueError as exc:
                if " is empty" not in str(exc):
                    raise
        return total / len(predictions)
    marks = evaluator(predictions, answers)
    return marks["similarity"] / 100 if task == "Py150" else marks["accuracy"]


def collect(data, predictions, output):
    manifest = read(data / "test" / "manifest.json")
    if manifest["stream"] != "trace":
        raise ValueError("Expected TRACE")
    ordered = tasks("trace", manifest["order"])
    acquired, final = {}, {}
    for k, task in enumerate(ordered, 1):
        name = task.name
        evaluator = import_module("evaluations.eval_" + MODULES[name]).eval
        examples = validate(read(data / "test" / (name + ".json"), manifest["files"][name]),
                            task, "test")
        if name == "20Minuten":
            # SARI scores the original full source prompt, including its wrapper.
            wrapper = manifest["wrappers"][name]
            examples = [(wrapper.replace("{text}", text), y) for text, y in examples]
        for stage, scores in ([(k, acquired)] if k < 8 else []) + [(8, final)]:
            folder = predictions / f"trace-eval-{stage}"
            pred = read(folder / (name + ".json"))
            scores[name] = score(name, examples, pred, evaluator)
    results = dict(order=[t.name for t in ordered], acquired=acquired, final=final)
    print(trace(**results))
    write(output, results)


if __name__ == "__main__":
    parser = ArgumentParser(description="Score predictions with the TRACE evaluators.")
    for field in ("data", "predictions", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    collect(args.data, args.predictions, args.out)
