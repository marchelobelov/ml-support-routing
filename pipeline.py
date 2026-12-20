"""Run one stage at a time, or run the same stages through the Airflow DAG."""

import argparse
import csv
import hashlib
import json
import platform
import shutil
import subprocess
import tempfile
from importlib.metadata import version
from pathlib import Path

import joblib
import sklearn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from model import LABELS, SEED, build_model, clean_text

ROOT = Path(__file__).resolve().parent
TRAIN = ROOT / "data/train.csv"
EVAL = ROOT / "eval/mixed_cases.jsonl"
EVAL_SNAPSHOT = "cases.jsonl"
STATE = ROOT / ".state"
MIN_ACCURACY = 0.70
VARIANTS = ("baseline", "candidate", "complaint", "rejected")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        json.dump(value, file, ensure_ascii=False, indent=2)
        file.write("\n")
    Path(file.name).replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare(work, variant):
    work.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    # Snapshot inputs so downstream stages read the same files after a retry.
    shutil.copyfile(TRAIN, work / TRAIN.name)
    shutil.copyfile(EVAL, work / EVAL_SNAPSHOT)
    write_json(work / "inputs.json", {
        "variant": variant,
        "seed": SEED,
        "git_commit": commit or None,
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "dependencies": {name: version(name) for name in ("numpy", "scipy", "joblib")},
        "code_sha256": {name: digest(ROOT / name) for name in ("model.py", "pipeline.py")},
        "train_sha256": digest(work / TRAIN.name),
        "eval_name": EVAL.name,
        "eval_sha256": digest(work / EVAL_SNAPSHOT),
    })


def evaluate(work, track=False):
    inputs = read_json(work / "inputs.json")
    with (work / TRAIN.name).open(encoding="utf-8", newline="") as file:
        train = list(csv.DictReader(file))
    model = build_model(inputs["variant"]).fit(
        [clean_text(row["text"]) for row in train], [row["label"] for row in train]
    )
    joblib.dump(model, work / "model.joblib")

    rows = []
    for line in (work / EVAL_SNAPSHOT).read_text(encoding="utf-8").splitlines():
        case = json.loads(line)
        try:
            text = clean_text(case["text"])
        except ValueError:
            if case["expected"] != "invalid":
                raise
            actual = "invalid"
        else:
            actual = str(model.predict([text])[0])
        rows.append({**case, "actual": actual, "correct": actual == case["expected"]})

    valid = [row for row in rows if row["expected"] != "invalid"]
    expected = [row["expected"] for row in valid]
    actual = [row["actual"] for row in valid]
    slices = {}
    for row in valid:
        group = slices.setdefault(row["category"], {"correct": 0, "total": 0})
        group["total"] += 1
        group["correct"] += row["correct"]
    report = {
        **inputs,
        "model_sha256": digest(work / "model.joblib"),
        "accuracy": accuracy_score(expected, actual),
        "macro_f1": f1_score(expected, actual, labels=LABELS, average="macro"),
        "invalid_passed": all(row["correct"] for row in rows if row["expected"] == "invalid"),
        "labels": LABELS,
        "confusion_matrix": confusion_matrix(expected, actual, labels=LABELS).tolist(),
        "by_category": slices,
        "cases": rows,
    }
    write_json(work / "evaluation.json", report)
    if track:
        from tracking import track_evaluation

        report["run_id"] = track_evaluation(work, model, report)
        write_json(work / "evaluation.json", report)
    print(f'{inputs["variant"]}: accuracy={report["accuracy"]:.3f}, macro-F1={report["macro_f1"]:.3f}')
    return report


def validate(work):
    report = read_json(work / "evaluation.json")
    inputs = read_json(work / "inputs.json")
    if any(report[key] != value for key, value in inputs.items()):
        raise ValueError("Inputs changed after evaluation")
    if inputs["train_sha256"] != digest(work / TRAIN.name) or inputs["eval_sha256"] != digest(work / EVAL_SNAPSHOT):
        raise ValueError("Training or evaluation snapshot changed after preparation")
    if report["model_sha256"] != digest(work / "model.joblib"):
        raise ValueError("Evaluated model differs from the current artifact")
    if report["accuracy"] < MIN_ACCURACY or not report["invalid_passed"]:
        raise ValueError(f'Quality gate rejected {report["variant"]} (accuracy={report["accuracy"]:.3f}, '
                         f'minimum={MIN_ACCURACY:.2f}, invalid_passed={report["invalid_passed"]})')
    print(f'Quality gate passed for {report["variant"]}')


def publish(work):
    validate(work)
    report = read_json(work / "evaluation.json")
    run_key = report.get("run_id") or report["model_sha256"][:12]
    version = f'{report["variant"]}-{run_key}'
    releases = STATE / "releases"
    releases.mkdir(parents=True, exist_ok=True)
    target = releases / version
    if not target.exists():
        manifest = {"version": version, **{key: report[key] for key in (
            "variant", "model_sha256", "git_commit", "train_sha256", "eval_sha256"
        )}, "run_id": report.get("run_id")}
        if manifest["run_id"]:
            from tracking import register_release

            manifest["registry_version"] = register_release(manifest["run_id"])
        with tempfile.TemporaryDirectory(dir=releases) as temp:
            bundle = Path(temp) / "bundle"
            bundle.mkdir()
            shutil.copyfile(work / "model.joblib", bundle / "model.joblib")
            manifest_path = bundle / "manifest.json"
            write_json(manifest_path, manifest)
            # The release is mounted read-only by a container running under a different UID.
            manifest_path.chmod(0o644)
            bundle.rename(target)
    else:
        (target / "manifest.json").chmod(0o644)
    print(version)
    return version


def activate(version):
    if Path(version).name != version or version in ("", ".", ".."):
        raise ValueError("Expected a release name")
    release = STATE / "releases" / version
    manifest = read_json(release / "manifest.json")
    if manifest["version"] != version or manifest["model_sha256"] != digest(release / "model.joblib"):
        raise ValueError("Invalid release bundle")
    write_json(STATE / "releases/current", {"version": version})
    print(f"Active release: {version}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "evaluate", "validate", "publish", "run", "activate"))
    parser.add_argument("--variant", choices=VARIANTS, default="complaint")
    parser.add_argument("--work", type=Path)
    parser.add_argument("--track", action="store_true")
    parser.add_argument("--release")
    args = parser.parse_args()
    work = args.work or STATE / "work" / args.variant
    if args.stage == "activate":
        if not args.release:
            parser.error("--release is required for activation")
        activate(args.release)
        return
    try:
        if args.stage in ("prepare", "run"):
            prepare(work, args.variant)
        if args.stage in ("evaluate", "run"):
            evaluate(work, args.track)
        if args.stage == "validate":
            validate(work)
        if args.stage in ("publish", "run"):
            publish(work)
    except ValueError as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
