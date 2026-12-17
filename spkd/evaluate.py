from .data import file_id, read, validate, write
from .metrics import classification, strict_counts
from .stream import digest
from .train import label_bank


def legal_paths(model, tasks, stage, task, stream, clinc_inv):
    if clinc_inv not in ("all", "seen"):
        raise ValueError("Expected all or seen")
    inventory = tasks if stream == "clinc" and clinc_inv == "all" else tasks[:stage]
    return {path for t in inventory if t.prompt == task.prompt for path in label_bank(model, t, False).paths}


def evaluate(model, tasks, run, data, stage, out, batch_size=4, clinc_inv="all"):
    config = read(run / "run.json")
    if config["base"] != model.fingerprint:
        raise ValueError("Backbone or tokenizer mismatch")
    if config["tasks"] != digest([t.__dict__ for t in tasks]):
        raise ValueError("Check task order and prompt templates")
    if not 1 <= stage <= len(tasks) or batch_size < 1:
        raise ValueError("Invalid evaluation stage or batch size")
    path = run / f"K{stage:02d}.safetensors"
    metadata = read(path.with_suffix(".json"))
    if metadata["stage"] != stage or metadata["file_id"] != file_id(path):
        raise ValueError("Invalid checkpoint")
    model.load(path)
    trace = config["stream"] == "trace"
    report = read(data / "test" / "manifest.json")
    if trace and report.get("format") != "trace-body-v2":
        raise ValueError("Prepare TRACE again to preserve the original carrier text")
    if trace and report["source"] != config["source"]:
        raise ValueError("Mismatched TRACE sources")
    if any(report[k] != config[k] for k in ("order", "stream")):
        raise ValueError("Evaluation split mismatch")
    out.mkdir(parents=True, exist_ok=False)
    seen = tasks[:stage]
    scores = {}
    for task in seen:
        if trace and stage < len(tasks) and task != seen[-1]:
            continue
        rows = validate(read(data / "test" / (task.name + ".json"),
                             report["files"][task.name]), task, "test")
        outputs = []
        for j in range(0, len(rows), batch_size):
            ids = [model.encode(task.prompt, x, trace=trace) for x, _ in rows[j:j + batch_size]]
            outputs.extend(model.generate(ids, task.limit))
        if len(outputs) != len(rows):
            raise ValueError("Wrong prediction count")
        if trace:
            predictions = [model.tokenizer.decode(o, skip_special_tokens=True,
                                                   clean_up_tokenization_spaces=False) for o in outputs]
            write(out / (task.name + ".json"), predictions)
        else:
            legal = legal_paths(model, tasks, stage, task, config["stream"], clinc_inv)
            targets = [model.target(label) for _, label in rows]
            scores[task.name] = strict_counts(outputs, targets, legal, model.eos)
    if not trace:
        result = classification(scores)
        if config["stream"] == "clinc":
            result["clinc_inv"] = clinc_inv
        write(out / "scores.json", result)
        print(result)
