"""Run Diamond Challenge #1 on local checkpoints and reviewed utterances."""

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
import statistics
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "text" / "routing"
OUTCOMES = {"CONVERSATION", "UNSUPPORTED", "CLARIFY"}
METHODS = ("distilbert", "minilm", "edge", "edge_examples")


@dataclass(frozen=True)
class Decision:
    handlers: frozenset[str]
    outcome: str

    @classmethod
    def from_labels(cls, labels):
        labels = frozenset(labels)
        return cls(labels - OUTCOMES, next(iter(labels & OUTCOMES), "ROUTE"))

    def as_json(self):
        return sorted(self.handlers) if self.outcome == "ROUTE" else self.outcome


@dataclass(frozen=True)
class Case:
    id: str
    text: str
    expected: Decision


def read_json(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def load_data(normalize):
    routes = read_json("routes.json")
    outcomes = read_json("outcomes.json")
    notes = read_json("notes_search.json")
    definitions = routes + outcomes + [notes]
    ids = [item["id"] for item in definitions]
    legacy = set((DATA.parent / "labels.txt").read_text(encoding="utf-8").split()) - {"NONE"}
    if (
        len(set(ids)) != len(ids)
        or {item["id"] for item in routes} != legacy
        or {item["id"] for item in outcomes} != OUTCOMES
        or notes["id"] != "NOTES_SEARCH"
    ):
        raise ValueError("Route catalog does not match the current handlers and benchmark outcomes")
    seen_texts = set()
    seen_ids = set()

    def check_text(text):
        key = normalize(text)
        if not key or key in seen_texts:
            raise ValueError(f"Empty or repeated utterance across data splits: {text!r}")
        seen_texts.add(key)

    for item in definitions:
        if not item["description"].strip():
            raise ValueError(f"Missing description: {item['id']}")
        for example in item.get("examples", []):
            check_text(example)

    def read_cases(name, allowed):
        cases = []
        with (DATA / name).open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file, delimiter="\t"):
                check_text(row["text"])
                labels = row["expected"].split(",")
                if (
                    row["id"] in seen_ids or len(set(labels)) != len(labels)
                    or set(labels) - allowed or (set(labels) & OUTCOMES and len(labels) != 1)
                ):
                    raise ValueError(f"Invalid gold row: {row}")
                if name == "notes_test.tsv" and notes["id"] not in labels:
                    raise ValueError(f"Missing notes target: {row}")
                seen_ids.add(row["id"])
                cases.append(Case(row["id"], row["text"], Decision.from_labels(labels)))
        return cases

    base = set(ids) - {notes["id"]}
    calibration = read_cases("calibration.tsv", base)
    test = read_cases("test.tsv", base)
    notes_test = read_cases("notes_test.tsv", set(ids))
    supervised_examples = {
        normalize(text)
        for split in ("train", "val")
        for file in (DATA.parent / split).glob("*.txt")
        for text in file.read_text(encoding="utf-8").splitlines()
    }
    overlaps = [case.id for case in test + notes_test if normalize(case.text) in supervised_examples]
    if overlaps:
        raise ValueError(f"Test cases overlap DistilBERT training or validation data: {overlaps}")
    return routes + outcomes, notes, calibration, test, notes_test


def decide(scores, threshold):
    eligible = {label: score for label, score in scores.items() if score >= threshold}
    if not eligible:
        return Decision(frozenset(), "ABSTAIN")
    best = max(eligible, key=eligible.get)
    if best in OUTCOMES:
        return Decision.from_labels([best])
    return Decision.from_labels(eligible.keys() - OUTCOMES)


def calibrate(score, cases, stateful):
    scored = [(case.expected, score(case.text)) for case in cases]

    def rank(threshold):
        exact = state_extras = extras = 0
        for gold, scores in scored:
            predicted = decide(scores, threshold)
            extra = predicted.handlers - gold.handlers
            exact += predicted == gold
            state_extras += len(extra & stateful)
            extras += len(extra)
        return exact, -state_extras, -extras, threshold

    return max((step / 20 for step in range(1, 21)), key=rank)


def evaluate(predict, cases, stateful, sync):
    # Exclude model loading, index construction, calibration, and first call.
    predict(cases[0].text)
    rows = []
    for case in cases:
        sync()
        start = perf_counter()
        predicted, scores = predict(case.text)
        sync()
        elapsed = (perf_counter() - start) * 1000
        gold = case.expected
        extra = predicted.handlers - gold.handlers
        rows.append({
            "id": case.id, "text": case.text, "expected": gold.as_json(),
            "predicted": predicted.as_json(), "scores": scores,
            "handler_set_match": predicted.handlers == gold.handlers,
            "decision_match": predicted == gold,
            "extra": sorted(extra), "missed": sorted(gold.handlers - predicted.handlers),
            "extra_stateful": sorted(extra & stateful), "ms": elapsed,
        })
    return rows


def summarize(rows):
    latency = [r["ms"] for r in rows]
    return {
        "cases": len(rows),
        "exact_handler_sets": sum(r["handler_set_match"] for r in rows),
        "exact_decisions": sum(r["decision_match"] for r in rows),
        "extra": sum(len(r["extra"]) for r in rows),
        "missed": sum(len(r["missed"]) for r in rows),
        "extra_stateful": dict(Counter(label for r in rows for label in r["extra_stateful"])),
        "outcomes": {
            outcome: dict(Counter(
                r["predicted"] if isinstance(r["predicted"], str) else "ROUTE"
                for r in rows if r["expected"] == outcome
            )) for outcome in sorted(OUTCOMES)
        },
        "median_ms": round(statistics.median(latency), 2),
        "p95_ms": round(statistics.quantiles(latency, n=100, method="inclusive")[94], 2),
    }


def run_method(build, confidence_floor, catalog, notes, calibration, test, notes_test, stateful, sync):
    baseline = confidence_floor is not None
    before = build(catalog)
    threshold = confidence_floor if baseline else calibrate(before, calibration, stateful)
    after = before if baseline else build(catalog + [notes])

    def evaluate_phase(score, cases):
        def predict(text):
            scored = score(text)
            if baseline:
                label, confidence = next(iter(scored.items()))
                decision = (
                    Decision(frozenset(), "LEGACY_NONE") if label == "NONE"
                    else Decision(frozenset(), "ABSTAIN") if confidence < threshold
                    else Decision.from_labels([label])
                )
            else:
                decision = decide(scored, threshold)
            return decision, scored

        rows = evaluate(predict, cases, stateful, sync)
        single = [r for r in rows if isinstance(r["expected"], list) and len(r["expected"]) == 1]
        compound = [r for r in rows if isinstance(r["expected"], list) and len(r["expected"]) > 1]
        no_handler = [r for r in rows if isinstance(r["expected"], str)]
        phase = {
            "all": summarize(rows),
            "groups": {
                name: summarize(group) for name, group in (
                    ("single", single), ("compound", compound), ("no_handler", no_handler)
                ) if len(group) >= 2
            },
            "rows": rows,
        }
        if baseline:
            phase["raw_top1_single_matches"] = sum(list(r["scores"]) == r["expected"] for r in single)
        return phase

    existing_before = evaluate_phase(before, test)
    existing_after = evaluate_phase(after, test)
    notes_before = evaluate_phase(before, notes_test)
    notes_after = evaluate_phase(after, notes_test)
    pairs = list(zip(existing_before["rows"], existing_after["rows"]))
    return {
        "threshold": threshold,
        "existing_before": existing_before, "existing_after": existing_after,
        "notes_before": notes_before, "notes_after": notes_after,
        "changed_existing": [new["id"] for old, new in pairs if old["predicted"] != new["predicted"]],
        "regressed_existing": [new["id"] for old, new in pairs if old["decision_match"] and not new["decision_match"]],
        "notes_steals": [r["id"] for r in existing_after["rows"] if "NOTES_SEARCH" in r["extra"]],
        "notes_detected": sum("NOTES_SEARCH" not in r["missed"] for r in notes_after["rows"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minilm", type=Path, help="local all-MiniLM-L6-v2 snapshot")
    parser.add_argument("--edge", type=Path, help="local GLiClass v4 Edge snapshot")
    parser.add_argument("--method", choices=METHODS, action="append", help="default: all four")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--json", type=Path, help="write metrics, scores and predictions")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", JANET_NO_DOWNLOAD="1")
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(ROOT / "src"))
    from intent.normalize import normalize

    catalog, notes, calibration, test, notes_test = load_data(normalize)
    print(f"Reviewed utterances: {len(calibration)} calibration, {len(test)} existing test, {len(notes_test)} notes test.", flush=True)
    if args.validate_only:
        return 0

    import torch
    import transformers

    torch.set_num_threads(args.threads)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    sync = torch.cuda.synchronize if args.device == "cuda" else lambda: None
    stateful = {item["id"] for item in catalog if item.get("can_change_state")}
    report = {"device": args.device, "threads": args.threads, "torch": torch.__version__,
              "transformers": transformers.__version__, "methods": {}, "unavailable": {}}
    if args.device == "cuda":
        report["gpu"] = torch.cuda.get_device_name()
    for method in dict.fromkeys(args.method or METHODS):
        print(f"Running {method}...", flush=True)
        try:
            build = model_builder(method, args)
            confidence_floor = None
            if method == "distilbert":
                from intent.intent import CONF_THRESHOLD

                confidence_floor = CONF_THRESHOLD
            result = run_method(
                build, confidence_floor, catalog, notes, calibration, test, notes_test, stateful, sync
            )
            report["methods"][method] = result
            for phase in ("existing_before", "existing_after", "notes_after"):
                summary = result[phase]["all"]
                print(f"  {phase}: {json.dumps(summary)}", flush=True)
            del build
        except (ImportError, OSError, RuntimeError) as error:
            report["unavailable"][method] = f"{type(error).__name__}: {error}"
            print(f"  Unavailable: {error}", file=sys.stderr, flush=True)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return int(bool(report["unavailable"]))


def model_builder(method, args):
    if method == "distilbert":
        from intent.classifier import predict
        from intent.normalize import normalize

        def score(text):
            label, confidence = predict(normalize(text))
            return {label: confidence}

        return lambda _: score

    from routing_models import EdgeClassifier, ExampleIndex, SentenceEncoder

    required = []
    if method != "edge":
        required.append((args.minilm, "--minilm"))
    if method != "minilm":
        required.append((args.edge, "--edge"))
    for path, flag in required:
        if path is None or not (path / "model.safetensors").is_file():
            raise FileNotFoundError(f"{flag} must point to a local snapshot with model.safetensors")
    encoder = SentenceEncoder(args.minilm, args.device) if method != "edge" else None
    if method == "minilm":
        return lambda definitions: ExampleIndex(encoder, definitions).scores
    edge = EdgeClassifier(args.edge, args.device)
    if method == "edge_examples":
        return lambda definitions: edge.scorer(definitions, ExampleIndex(encoder, definitions))
    return edge.scorer


if __name__ == "__main__":
    sys.exit(main())
