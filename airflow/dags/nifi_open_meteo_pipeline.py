"""Dynamic NiFi Bronze processing. Import/parse performs no external I/O."""
from datetime import datetime, timedelta, timezone

from airflow.sdk import dag, task
from airflow.timetables.trigger import CronTriggerTimetable

POOL = "nifi_spark_serial"


@dag(dag_id="nifi_open_meteo_pipeline", start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
     schedule=CronTriggerTimetable("*/15 * * * *", timezone="UTC"),
     is_paused_upon_creation=True, catchup=False, max_active_runs=1,
     default_args={"retries": 0, "execution_timeout": timedelta(minutes=25)},
     tags=["tlcn", "nifi", "production-mvp"])
def nifi_open_meteo_pipeline():
    @task(pool=POOL)
    def preflight():
        from ingestion.nifi.airflow_tasks import invoke
        return invoke("preflight")

    @task(pool=POOL)
    def select_or_discover():
        from ingestion.nifi.airflow_tasks import invoke
        return invoke("select")

    @task.branch()
    def route_batch(picked):
        from ingestion.nifi.airflow_tasks import route
        return route(picked)

    @task(pool=POOL)
    def silver_apply(picked):
        from ingestion.nifi.airflow_tasks import invoke
        return invoke("silver", selection=picked["selection"])

    @task(pool=POOL, trigger_rule="none_failed_min_one_success")
    def gold_apply(picked):
        from ingestion.nifi.airflow_tasks import invoke
        return invoke("gold", selection=picked["selection"])

    @task(pool=POOL, trigger_rule="none_failed_min_one_success")
    def complete_batch(picked):
        from ingestion.nifi.airflow_tasks import invoke
        return invoke("complete", selection=picked["selection"])

    @task()
    def no_input(picked):
        return {"outcome": picked["outcome"], "spark_applications": 0}

    @task(pool=POOL, trigger_rule="all_done")
    def final_status(picked):
        from ingestion.nifi.airflow_tasks import finish
        return finish(picked)

    ready = preflight()
    picked = select_or_discover()
    branch = route_batch(picked)
    silver = silver_apply(picked)
    gold = gold_apply(picked)
    completed = complete_batch(picked)
    empty = no_input(picked)
    final = final_status(picked)
    ready >> picked >> branch
    branch >> [silver, gold, completed, empty]
    silver >> gold >> completed
    [ready, picked, branch, silver, gold, completed, empty] >> final


nifi_open_meteo_pipeline()
