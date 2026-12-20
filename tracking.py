"""Local experiment tracking and Model Registry backed by SQLite."""

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from pipeline import ROOT, STATE

EXPERIMENT = "support-routing"
REGISTERED_MODEL = "support-router"


def configure():
    STATE.mkdir(parents=True, exist_ok=True)
    uri = f"sqlite:///{STATE / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)


def track_evaluation(work, model, report):
    configure()
    experiment = mlflow.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(STATE / "mlflow-artifacts").as_uri())
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=report["variant"]) as run:
        mlflow.log_params({
            "variant": report["variant"],
            "seed": report["seed"],
            "python": report["python"],
            "sklearn": report["sklearn"],
            **report["dependencies"],
            "command": f'python pipeline.py evaluate --variant {report["variant"]} --track',
            **model.get_params(deep=True),
        })
        mlflow.set_tags({
            "git_commit": report["git_commit"] or "uncommitted",
            "train_sha256": report["train_sha256"],
            "eval_sha256": report["eval_sha256"],
            "model_sha256": report["model_sha256"],
        })
        mlflow.log_metrics({
            "accuracy": report["accuracy"],
            "macro_f1": report["macro_f1"],
            "invalid_passed": int(report["invalid_passed"]),
            **{
                f"accuracy_{category}": group["correct"] / group["total"]
                for category, group in report["by_category"].items()
            },
        })
        mlflow.log_artifact(str(work / "evaluation.json"))
        example = ["Где сейчас посылка?"]
        mlflow.sklearn.log_model(
            model, name="model",
            signature=infer_signature(example, model.predict(example)),
            code_paths=[str(ROOT / "model.py")],
            # The service consumes the native sklearn flavor.
            pyfunc_predict_fn="",
            serialization_format="pickle",
            pip_requirements=[
                f'scikit-learn=={report["sklearn"]}',
                *(f"{name}=={value}" for name, value in report["dependencies"].items()),
            ],
        )
        return run.info.run_id


def register_release(run_id):
    configure()
    client = MlflowClient()
    for version in client.search_model_versions(f"name = '{REGISTERED_MODEL}'"):
        if version.run_id == run_id:
            return version.version
    return mlflow.register_model(f"runs:/{run_id}/model", REGISTERED_MODEL).version
