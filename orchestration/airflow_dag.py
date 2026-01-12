from airflow import DAG
from airflow.operators.bash import BashOperator
from datetime import datetime

with DAG(
    dag_id="predictive_maintenance_pipeline",
    start_date=datetime(2024, 1, 1),
    schedule="@daily",
    catchup=False,
    tags=["mlops", "predictive-maintenance"]
) as dag:

    prepare = BashOperator(
        task_id="prepare_data",
        bash_command="python pipelines/prepare_data.py"
    )

    features = BashOperator(
        task_id="feature_engineering",
        bash_command="python pipelines/feature_engineering.py"
    )

    split = BashOperator(
        task_id="split_data",
        bash_command="python pipelines/split_data.py"
    )

    train_xgb = BashOperator(
        task_id="train_xgb",
        bash_command="python pipelines/train_xgb.py"
    )

    train_cnn = BashOperator(
        task_id="train_cnn",
        bash_command="python pipelines/train_cnn.py"
    )

    infer = BashOperator(
        task_id="inference",
        bash_command="python pipelines/infer_batch.py"
    )

    prepare >> features >> split >> [train_xgb, train_cnn] >> infer
