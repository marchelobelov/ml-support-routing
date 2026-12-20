"""Manual DAG. The Airflow environment invokes the project's own Python."""

import os
import subprocess
from pathlib import Path

import pendulum
from airflow.decorators import dag, task
from airflow.operators.python import get_current_context

ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(os.environ.get("PROJECT_PYTHON", ROOT / ".venv/bin/python")).absolute()


def run_stage(stage, work, *options):
    subprocess.run(
        [str(PYTHON), str(ROOT / "pipeline.py"), stage, "--work", work, *options],
        cwd=ROOT, check=True,
    )


@dag(dag_id="support_routing", schedule=None, catchup=False, max_active_runs=1,
     start_date=pendulum.datetime(2025, 1, 1, tz="UTC"))
def support_routing():
    @task
    def prepare():
        dag_run = get_current_context()["dag_run"]
        work = str(ROOT / ".state" / "airflow-runs" / str(dag_run.id))
        run_stage("prepare", work, "--variant", dag_run.conf.get("variant", "complaint"))
        return work

    @task
    def evaluate(work):
        run_stage("evaluate", work, "--track")
        return work

    @task
    def validate(work):
        run_stage("validate", work)
        return work

    @task
    def publish(work):
        run_stage("publish", work)

    publish(validate(evaluate(prepare())))


support_routing()
