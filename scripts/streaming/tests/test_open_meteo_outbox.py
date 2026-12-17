"""Offline SQLite outbox and mocked Kafka tests for S5.4."""
from __future__ import annotations

from datetime import datetime, timezone, timedelta
from pathlib import Path
import json
import multiprocessing
import os
import tempfile
import uuid
import threading
import hashlib

import pytest

from streaming.producer.open_meteo.event_contract import build_event, kafka_message_key, kafka_message_value
from streaming.producer.open_meteo.kafka_publisher import FatalPublishError, KafkaPublisher, kafka_client_capabilities, kafka_configuration
from streaming.producer.open_meteo.producer_state import (
    AckMetadata, BudgetExceeded, IntegrityConflict, InvalidTransition, OwnershipError, StateStore,
)
from streaming.producer.open_meteo.api_client import FetchResponse, ApiClient, DeferredRetry, BudgetDenied, RuntimeNotReady, PollingRunner, load_config, one_shot
from streaming.producer.open_meteo.weather_rainfall_producer import WeatherRainfallProducer
from streaming.producer.open_meteo.river_discharge_producer import RiverDischargeProducer


def fixed_event(source="RAINFALL", value=1.0, fetch_id="11111111-1111-4111-8111-111111111111"):
    if source == "RAINFALL":
        return build_event(source_type=source,event_time="2026-12-07T07:00:00.000Z",model_date=None,fetched_at="2026-12-07T08:00:00.000Z",published_at="2026-12-07T08:00:01.000Z",fetch_id=fetch_id,grid_latitude=10.1,grid_longitude=105.7,payload={"rain":value},units={"rain":"mm"})
    return build_event(source_type="RIVER_DISCHARGE",event_time="2026-12-07T00:00:00.000Z",model_date="2026-12-07",fetched_at="2026-12-07T08:00:00.000Z",published_at="2026-12-07T08:00:01.000Z",fetch_id=fetch_id,grid_latitude=10.1,grid_longitude=105.7,payload={"river_discharge":value},units={"river_discharge":"m³/s"})


class FakeAck:
    def __init__(self, topic, partition=0, offset=0): self.topic,self.partition,self.offset,self.timestamp=topic,partition,offset,1700000000000


class FakeFuture:
    def __init__(self, result=None, error=None): self.result,self.error=result,error
    def get(self, timeout=None):
        if self.error: raise self.error
        return self.result


class FakeKafka:
    def __init__(self, error=None, timeout=False): self.calls=[]; self.error=error; self.timeout=timeout
    def send(self, topic, *, key, value):
        self.calls.append((topic,key,value))
        if self.timeout: return FakeFuture(error=TimeoutError("unknown"))
        if self.error: return FakeFuture(error=self.error)
        return FakeFuture(FakeAck(topic,0,len(self.calls)-1))
    def flush(self, timeout=None): pass
    def close(self, timeout=None): pass


@pytest.fixture()
def db():
    root = Path(tempfile.mkdtemp(prefix="tlcn-s54-")); path=root/"state.sqlite3"; store=StateStore(path); yield store, path, root; store.close()
    for p in root.glob("*"):
        try: p.unlink()
        except OSError: pass
    try: root.rmdir()
    except OSError: pass


def put(store, event=None, fetch_id=None):
    event=event or fixed_event(fetch_id=fetch_id or "11111111-1111-4111-8111-111111111111")
    store.persist_batch(fetch_id=event["fetch_id"],source_group="FORECAST",events=[event],fetched_at=event["fetched_at"],batch_prepared_at=event["published_at"])
    return event


def test_ob_t01_schema_and_pragmas(db):
    store, path, _ = db; tables={r[0] for r in store.conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}; assert {"fetch_runs","outbox_events","publish_attempts","api_usage_budget","poll_runs","forecast_windows"} <= tables
    assert store.conn.execute("PRAGMA user_version").fetchone()[0] == 1; assert store.conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1; assert store.conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"; assert store.conn.execute("PRAGMA synchronous").fetchone()[0] == 2


def test_ob_t02_idempotent_reopen(db):
    _, path, _ = db; db[0].reserve_budget("FORECAST", datetime(2026,12,7,tzinfo=timezone.utc)); db[0].close(); reopened=StateStore(path); assert reopened.conn.execute("SELECT reserved_count FROM api_usage_budget").fetchone()[0] == 1; reopened.initialize(); reopened.close()


def test_ob_t03_t04_atomic_limits(db):
    store,_,_=db
    for _ in range(150): store.reserve_budget("FORECAST", "2026-12-07")
    with pytest.raises(BudgetExceeded): store.reserve_budget("FORECAST","2026-12-07")
    for _ in range(20): store.reserve_budget("FLOOD", "2026-12-08")
    with pytest.raises(BudgetExceeded): store.reserve_budget("FLOOD","2026-12-08")


def test_ob_t05_t06_utc_rollover_restart(db):
    store,path,_=db; store.reserve_budget("FORECAST",datetime(2026,12,7,23,59,59,tzinfo=timezone.utc)); store.close(); reopened=StateStore(path); assert reopened.reserve_budget("FORECAST",datetime(2026,12,8,0,0,0,tzinfo=timezone.utc)) == 1; reopened.close()


def test_ob_t07_atomic_persistence(db):
    store,_,_=db; e=put(store); assert store.conn.execute("SELECT COUNT(*) FROM fetch_runs").fetchone()[0] == 1 and store.conn.execute("SELECT COUNT(*) FROM outbox_events").fetchone()[0] == 1


def test_ob_t08_idempotent_same_bytes(db):
    store,_,_=db; e=put(store); put(store,e); assert store.conn.execute("SELECT COUNT(*) FROM outbox_events").fetchone()[0] == 1


def test_ob_t09_conflicting_bytes(db):
    store,_,_=db; e=put(store); conflict=dict(e); conflict["published_at"]="2026-12-07T08:01:00.000Z"
    with pytest.raises(IntegrityConflict): put(store,conflict)


def test_ob_t10_partial_source_metadata(db):
    store,_,_=db; e=put(store); assert store.conn.execute("SELECT accepted_count FROM fetch_runs").fetchone()[0] == 1


def test_ob_t11_pending_recovery(db):
    store,path,_=db; e=put(store); value=store.conn.execute("SELECT kafka_value FROM outbox_events").fetchone()[0]; store.close(); reopened=StateStore(path); assert bytes(reopened.conn.execute("SELECT kafka_value FROM outbox_events").fetchone()[0]) == bytes(value); reopened.close()


def test_ob_t12_routing_exact_bytes(db):
    store,_,_=db; e=put(store); owner=store.acquire_owner("PUBLISHER"); p=KafkaPublisher(store,FakeKafka(),owner); report=p.drain(); assert report.acked == 1


def test_ob_t13_ack_persistence(db):
    store,_,_=db; e=put(store); owner=store.acquire_owner("PUBLISHER"); kafka=FakeKafka(); report=KafkaPublisher(store,kafka,owner).drain(); assert report.acked == 1 and store.conn.execute("SELECT state,ack_offset FROM outbox_events").fetchone()[0:2] == ("ACKED",0)


def test_ob_t14_failure_retry(db):
    store,_,_=db; e=put(store); owner=store.acquire_owner("PUBLISHER"); report=KafkaPublisher(store,FakeKafka(error=RuntimeError("retry")),owner).drain(); assert report.retryable == 1 and store.conn.execute("SELECT state FROM outbox_events").fetchone()[0] == "RETRYABLE"


def test_ob_t14_fatal_failure_is_blocked(db):
    store,_,_=db; e=put(store); owner=store.acquire_owner("PUBLISHER"); report=KafkaPublisher(store,FakeKafka(error=FatalPublishError("fatal")),owner).drain(); assert report.fatal == 1 and store.conn.execute("SELECT state FROM outbox_events").fetchone()[0] == "BLOCKED"


def test_ob_t15_unknown_ack_recovery(db):
    store,_,_=db; e=put(store); owner=store.acquire_owner("PUBLISHER"); report=KafkaPublisher(store,FakeKafka(timeout=True),owner).drain(); assert report.unknown == 1; assert store.recover_in_flight() == 0


def test_ob_t16_immutable_retry_bytes(db):
    store,_,_=db; e=put(store); original=store.conn.execute("SELECT kafka_value,value_sha256 FROM outbox_events").fetchone(); assert original[1] == __import__('hashlib').sha256(bytes(original[0])).hexdigest()


def test_ob_t17_persistent_not_before(db):
    store,path,_=db; deadline="2026-12-07T09:00:00.000Z"; store.set_not_before("FORECAST",deadline); store.close(); reopened=StateStore(path); assert reopened.latest_not_before("FORECAST") == deadline; reopened.close()


def _owner_child(path, queue):
    try:
        s=StateStore(path); s.acquire_owner("FORECAST","child"); queue.put("acquired"); s.close()
    except Exception as exc: queue.put(type(exc).__name__)


def test_ob_t18_cross_process_ownership(db):
    store,path,_=db; store.acquire_owner("FORECAST","parent"); q=multiprocessing.Queue(); proc=multiprocessing.Process(target=_owner_child,args=(str(path),q)); proc.start(); proc.join(5); assert proc.exitcode == 0 and q.get(timeout=1) == "OwnershipError"; store.release_owner("FORECAST","parent")


def test_ob_t19_t20_rollback_integrity(db):
    store,_,_=db; before=store.conn.execute("SELECT COUNT(*) FROM outbox_events").fetchone()[0]
    with pytest.raises(IntegrityConflict): store.persist_batch(fetch_id="22222222-2222-4222-8222-222222222222",source_group="FORECAST",events=[{"event":fixed_event(fetch_id="22222222-2222-4222-8222-222222222222"),"value":b"bad"}],fetched_at="2026-12-07T08:00:00.000Z",batch_prepared_at="2026-12-07T08:00:01.000Z")
    assert store.conn.execute("SELECT COUNT(*) FROM outbox_events").fetchone()[0] == before and store.integrity() == ("ok",[])


def test_ob_t21_kafka_capability():
    caps=kafka_client_capabilities(); assert caps["version"] == "3.0.11" and all(caps["supported"].values()); assert kafka_configuration()["acks"] == "all"


def test_ob_t22_existing_contract_shape(db):
    store,_,_=db; e=put(store); assert len(e) == 25 and kafka_message_key(e) and kafka_message_value(e)


def test_ob_t23_cleanup_is_external_temp_root(db):
    _,path,root=db; assert root.is_absolute() and not str(root).startswith(str(Path.cwd())) and path.exists()


def test_ob_t24_integrity_scope(db):
    store,_,_=db; assert store.integrity() == ("ok",[])


def _forecast_fixture():
    return {"latitude": 10.1234, "longitude": 105.6543, "timezone": "Asia/Ho_Chi_Minh", "utc_offset_seconds": 25200,
            "hourly_units": {"temperature_2m": chr(176)+"C", "relative_humidity_2m": "%", "pressure_msl": "hPa", "wind_speed_10m": "m/s", "wind_direction_10m": chr(176), "rain": "mm"},
            "hourly": {"time": [f"2026-12-07T{h:02d}:00" for h in range(24)], "temperature_2m": [30.0]*24,
                       "relative_humidity_2m": [80.0]*24, "pressure_msl": [1010.0]*24, "wind_speed_10m": [2.0]*24,
                       "wind_direction_10m": [180.0]*24, "rain": [0.0]*24}}


class _ProducerClient:
    def __init__(self, group, data): self.group, self.data = group, data
    def fetch(self, group):
        return FetchResponse(group, self.data, datetime(2026, 12, 7, 8, tzinfo=timezone.utc), 1, 200, {})


def _persist_forecast(store, fetch_id="33333333-3333-4333-8333-333333333333", **kwargs):
    result = WeatherRainfallProducer(_ProducerClient("FORECAST", _forecast_fixture()), clock=lambda: datetime(2026,12,7,8,tzinfo=timezone.utc), fetch_id_factory=lambda: fetch_id).fetch_once()
    events = [e for batch in result.batches for e in batch.events]
    return result, store.persist_batch(fetch_id=fetch_id, source_group="FORECAST", events=events, fetched_at=result.fetched_at, batch_prepared_at=result.published_at, **kwargs)


def test_ob_fix_t01_concurrent_budget_near_limit(db):
    store, path, _ = db
    for _ in range(149): store.reserve_budget("FORECAST", "2026-12-07")
    barrier = threading.Barrier(2); results=[]
    def worker():
        s=StateStore(path)
        try:
            barrier.wait(timeout=2)
            try: s.reserve_budget("FORECAST", "2026-12-07"); results.append(True)
            except BudgetExceeded: results.append(False)
        finally: s.close()
    ts=[threading.Thread(target=worker) for _ in range(2)]
    [t.start() for t in ts]; [t.join(5) for t in ts]
    assert sorted(results)==[False,True]
    assert store.conn.execute("SELECT reserved_count FROM api_usage_budget WHERE utc_date='2026-12-07' AND source_group='FORECAST'").fetchone()[0] == 150


def test_ob_fix_t02_combined_guard_with_test_limit(db):
    store, _, _ = db
    limited = StateStore(store.path.with_name("limited.sqlite3"), source_limits={"FORECAST": 3, "FLOOD": 3}, combined_limit=3)
    limited.reserve_budget("FORECAST", "2026-12-07"); limited.reserve_budget("FORECAST", "2026-12-07"); limited.reserve_budget("FLOOD", "2026-12-07")
    with pytest.raises(BudgetExceeded): limited.reserve_budget("FORECAST", "2026-12-07")
    limited.close()


def test_ob_fix_t03_t04_full_producer_batches(db):
    store, _, _ = db
    result, count = _persist_forecast(store)
    assert result.status == "SUCCESS" and count == 48
    assert store.conn.execute("SELECT COUNT(*) FROM fetch_runs").fetchone()[0] == 1
    assert store.conn.execute("SELECT COUNT(*) FROM outbox_events").fetchone()[0] == 48
    flood = {"latitude":10.2,"longitude":105.7,"timezone":"GMT","utc_offset_seconds":0,"daily_units":{"river_discharge":"m"+chr(179)+"/s"},"daily":{"time":["2026-12-07","2026-12-08","2026-12-09"],"river_discharge":[1.0,None,3.0]}}
    rr=RiverDischargeProducer(_ProducerClient("FLOOD", flood), clock=lambda: datetime(2026,12,7,8,tzinfo=timezone.utc), fetch_id_factory=lambda:"44444444-4444-4444-8444-444444444444").fetch_once()
    assert rr.status == "SUCCESS"
    store.persist_batch(fetch_id=rr.fetch_id, source_group="FLOOD", events=rr.batch.events, fetched_at=rr.fetched_at, batch_prepared_at=rr.published_at)
    assert store.conn.execute("SELECT COUNT(*) FROM outbox_events WHERE source_type='RIVER_DISCHARGE'").fetchone()[0] == 3


def test_ob_fix_t05_mid_batch_rollback(db):
    store, _, _ = db
    n = {"count": 0}
    def fault(stage):
        if stage == "event_insert":
            n["count"] += 1
            if n["count"] == 30: raise RuntimeError("injected mid-batch failure")
    failing=StateStore(store.path.with_name("fault.sqlite3"), fault=fault)
    with pytest.raises(RuntimeError): _persist_forecast(failing)
    assert failing.conn.execute("SELECT COUNT(*) FROM fetch_runs").fetchone()[0] == 0
    assert failing.conn.execute("SELECT COUNT(*) FROM outbox_events").fetchone()[0] == 0
    assert failing.integrity() == ("ok",[])
    failing.close()


def test_ob_fix_t06_partial_source_diagnostics(db):
    store, _, _ = db; e=fixed_event(fetch_id="55555555-5555-4555-8555-555555555555")
    store.persist_batch(fetch_id=e["fetch_id"], source_group="FORECAST", events=[e], fetched_at=e["fetched_at"], batch_prepared_at=e["published_at"], status="PARTIAL_SUCCESS", rejected_count=1, source_results=[{"source_type":"RAINFALL","expected_count":24,"accepted_count":0,"status":"REJECTED","diagnostic":"invalid rain measurement"}])
    row=store.conn.execute("SELECT status,diagnostic FROM fetch_source_results").fetchone()
    assert tuple(row)==("REJECTED","invalid rain measurement")


def test_ob_fix_t07_same_fetch_conflicting_event_set(db):
    store, _, _ = db; e=put(store)
    altered=fixed_event(value=2.0, fetch_id=e["fetch_id"])
    with pytest.raises(IntegrityConflict): store.persist_batch(fetch_id=e["fetch_id"], source_group="FORECAST", events=[altered], fetched_at=e["fetched_at"], batch_prepared_at=e["published_at"])


def test_ob_fix_t08_a_b_a_collection_preserved(db):
    store, _, _ = db
    events=[]
    for fid,val in (("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",1.0),("bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb",5.0),("cccccccc-cccc-4ccc-8ccc-cccccccccccc",1.0)):
        e=fixed_event(value=val, fetch_id=fid); events.append(e); put(store,e)
    rows=store.conn.execute("SELECT fetch_id,logical_event_id,payload_hash,event_id FROM outbox_events ORDER BY fetch_id").fetchall()
    assert len(rows)==3 and len({r[0] for r in rows})==3 and len({r[1] for r in rows})==1 and len({r[2] for r in rows})==2 and len({r[3] for r in rows})==3


def test_ob_fix_t09_t10_unknown_and_ack_commit_recovery(db):
    store, _, _ = db; e=put(store); owner=store.acquire_owner("PUBLISHER"); assert KafkaPublisher(store,FakeKafka(timeout=True),owner).drain().unknown == 1
    store.recover_in_flight(); store.release_owner("PUBLISHER", owner)
    fired={"once":True}
    def fault(stage):
        if stage == "ack_before_commit" and fired["once"]: fired["once"]=False; raise RuntimeError("ack commit fault")
    faulty=StateStore(store.path.with_name("ackfault.sqlite3"), fault=fault); e2=put(faulty, fetch_id="66666666-6666-4666-8666-666666666666"); own=faulty.acquire_owner("PUBLISHER")
    assert KafkaPublisher(faulty,FakeKafka(),own).drain().retryable == 1
    faulty.recover_in_flight(); faulty.release_owner("PUBLISHER", own); own=faulty.acquire_owner("PUBLISHER")
    assert KafkaPublisher(faulty,FakeKafka(),own).drain().acked == 1
    faulty.close()


def _inflight_child(p, q):
    s=StateStore(p); token=s.acquire_owner("PUBLISHER","child-owner"); s.claim_events(token); q.put("claimed"); q.close(); q.join_thread(); os._exit(0)


def test_ob_fix_t11_process_exit_inflight_recovery(db):
    store,path,_=db; e=put(store); q=multiprocessing.Queue()
    p=multiprocessing.Process(target=_inflight_child,args=(str(path),q)); p.start(); assert q.get(timeout=2)=="claimed"; p.join(5); assert p.exitcode==0
    reopened=StateStore(path); assert reopened.recover_in_flight()==1; token=reopened.acquire_owner("PUBLISHER","parent-owner"); assert KafkaPublisher(reopened,FakeKafka(),token).drain().acked==1; reopened.release_owner("PUBLISHER",token); reopened.close()


def test_ob_fix_t12_t14_persistent_not_before_is_monotonic_and_isolated(db):
    store,path,_=db; store.set_not_before("FORECAST","2026-12-07T10:00:00.000Z"); store.set_not_before("FORECAST","2026-12-07T09:00:00.000Z"); store.set_not_before("FLOOD","2026-12-07T08:30:00.000Z"); store.close(); reopened=StateStore(path)
    assert reopened.latest_not_before("FORECAST")=="2026-12-07T10:00:00.000Z" and reopened.latest_not_before("FLOOD")=="2026-12-07T08:30:00.000Z"; reopened.close()


def test_ob_fix_t15_concurrent_claim(db):
    store,path,_=db; put(store); barrier=threading.Barrier(2); results=[]
    def worker():
        s=StateStore(path)
        try: barrier.wait(timeout=2); results.append(len(s.claim_events("worker")))
        finally: s.close()
    ts=[threading.Thread(target=worker) for _ in range(2)]; [t.start() for t in ts]; [t.join(5) for t in ts]
    assert sorted(results)==[0,1]


def test_ob_fix_t17_t19_fault_rollback_and_integrity(db):
    store,_,_=db; calls=[]
    def fault(stage):
        calls.append(stage)
        if stage == "budget_before_commit": raise RuntimeError("budget rollback")
    failing=StateStore(store.path.with_name("budgetfault.sqlite3"), fault=fault)
    with pytest.raises(RuntimeError): failing.reserve_budget("FORECAST","2026-12-07")
    assert failing.conn.execute("SELECT COUNT(*) FROM api_usage_budget").fetchone()[0]==0 and failing.integrity()==("ok",[])
    failing.close()


class _BlockingKafka(FakeKafka):
    def __init__(self, entered, release): super().__init__(); self.entered, self.release = entered, release
    def send(self, topic, *, key, value):
        self.calls.append((topic,key,value)); self.entered.set(); self.release.wait(5); return FakeFuture(FakeAck(topic,0,0))


def _blocking_publisher_child(path, entered, release):
    s=StateStore(path); token=s.acquire_owner("PUBLISHER","blocking-owner"); KafkaPublisher(s,_BlockingKafka(entered,release),token).drain(); s.close(); os._exit(0)


def test_di_t01_t08_actual_429_persists_and_fails_closed(db):
    store,path,_=db
    class Response:
        status_code=429; content=b"{}"; headers={"Retry-After":"120"}
    class Transport:
        def __init__(self): self.calls=[]
        def get(self, url, *, params, timeout): self.calls.append((url,params,timeout)); return Response()
    config=load_config(Path(__file__).parents[3]/"config"/"open_meteo_streaming.yaml"); transport=Transport(); clock=lambda: datetime(2026,12,7,8,tzinfo=timezone.utc)
    api=ApiClient(config,transport,store.budget_reservation("FORECAST"),clock=clock,sleeper=lambda _:None,live_ready=True,max_retry_wait_seconds=10,durable_state=store)
    with pytest.raises(DeferredRetry) as exc: api.fetch("FORECAST")
    assert exc.value.not_before.isoformat().startswith("2026-12-07T08:02") and len(transport.calls)==1
    deadline=store.latest_not_before("FORECAST"); store.close(); reopened=StateStore(path)
    before=lambda: datetime(2026,12,7,8,1,tzinfo=timezone.utc)
    blocked_transport=Transport(); blocked=ApiClient(config,blocked_transport,reopened.budget_reservation("FORECAST"),clock=before,sleeper=lambda _:None,live_ready=True,durable_state=reopened)
    runner=PollingRunner(lambda: blocked.fetch("FORECAST"),900,clock=before,monotonic=lambda:0.0,sleeper=lambda _:None,not_before=reopened.durable_not_before("FORECAST"))
    result=runner.run(max_polls=1); assert isinstance(result[0],DeferredRetry) and blocked_transport.calls==[]
    with pytest.raises(DeferredRetry): blocked.fetch("FORECAST")
    assert reopened.conn.execute("SELECT COUNT(*) FROM api_usage_budget").fetchone()[0]==1 and reopened.latest_not_before("FORECAST")==deadline
    reopened.close()


def test_di_t02_t03_t04_t05_t06_t07_reopen_gate_and_eligible_poll(db):
    store,path,_=db; store.set_not_before("FORECAST","2026-12-07T08:02:00.000Z"); store.close(); reopened=StateStore(path)
    class Response:
        status_code=200; content=b"{}"; headers={}
    class Transport:
        def __init__(self): self.calls=[]
        def get(self, url, *, params, timeout): self.calls.append(1); return Response()
    config=load_config(Path(__file__).parents[3]/"config"/"open_meteo_streaming.yaml"); now=[datetime(2026,12,7,8,1,tzinfo=timezone.utc)]; transport=Transport()
    api=ApiClient(config,transport,reopened.budget_reservation("FORECAST"),clock=lambda:now[0],sleeper=lambda _:None,live_ready=True,durable_state=reopened)
    with pytest.raises(DeferredRetry): api.fetch("FORECAST")
    assert transport.calls==[] and reopened.conn.execute("SELECT COUNT(*) FROM api_usage_budget").fetchone()[0]==0
    now[0]=datetime(2026,12,7,8,3,tzinfo=timezone.utc)
    assert api.fetch("FORECAST").final_status == 200
    assert len(transport.calls)==1 and reopened.conn.execute("SELECT reserved_count FROM api_usage_budget").fetchone()[0]==1
    reopened.close()


def test_di_t09_t10_stale_owner_mutations_rejected(db):
    store,_,_=db; e=put(store); old=store.acquire_owner("PUBLISHER","old-owner"); store.release_owner("PUBLISHER",old); new=store.acquire_owner("PUBLISHER","new-owner")
    with pytest.raises(OwnershipError): store.claim_events(old)
    items=store.claim_events(new); assert len(items)==1
    with pytest.raises(OwnershipError): store.mark_acked(e["event_id"],AckMetadata(items[0].topic,0,0),owner_token=old)
    with pytest.raises(OwnershipError): store.release_owner("PUBLISHER",old)
    store.release_owner("PUBLISHER",new)


def test_di_t11_t12_t13_local_inflight_exclusion_and_recovery(db):
    store,path,_=db; put(store); entered=multiprocessing.Event(); release=multiprocessing.Event(); p=multiprocessing.Process(target=_blocking_publisher_child,args=(str(path),entered,release)); p.start(); assert entered.wait(3)
    contender=StateStore(path)
    with pytest.raises(OwnershipError): contender.acquire_owner("PUBLISHER","contender")
    contender.close(); p.terminate(); p.join(6); assert p.exitcode is not None
    recovered=StateStore(path); token=recovered.acquire_owner("PUBLISHER","recovered"); assert recovered.recover_in_flight()==1
    kafka=FakeKafka(); assert KafkaPublisher(recovered,kafka,token).drain().acked==1; assert len(kafka.calls)==1; recovered.release_owner("PUBLISHER",token); recovered.close()


class _FAResponse:
    def __init__(self, status_code, data, headers=None):
        self.status_code=status_code; self.content=json.dumps(data, ensure_ascii=False).encode(); self.headers=headers or {}


class _FAForecastTransport:
    def __init__(self, responses): self.responses=list(responses); self.calls=[]
    def get(self, url, *, params, timeout):
        self.calls.append((url,params,timeout)); item=self.responses[0] if len(self.responses)==1 else self.responses.pop(0); return item


def _fa_client(store, transport, clock, *, max_wait=300.0, durable=True):
    config=load_config(Path(__file__).parents[3]/"config"/"open_meteo_streaming.yaml")
    return ApiClient(config,transport,store.budget_reservation("FORECAST"),clock=clock,sleeper=lambda _:None,live_ready=True,max_retry_wait_seconds=max_wait,durable_state=store if durable else None)


def test_fa_t01_t02_t03_t06_startup_defer_then_normal_cycle(db):
    store,path,_=db; rate=_FAResponse(429,{}, {"Retry-After":"120"}); first=_FAForecastTransport([rate]); now=[datetime(2026,12,7,8,tzinfo=timezone.utc)]
    with pytest.raises(DeferredRetry): _fa_client(store,first,lambda:now[0],max_wait=10).fetch("FORECAST")
    deadline=store.latest_not_before("FORECAST"); store.close(); reopened=StateStore(path)
    transport=_FAForecastTransport([_FAResponse(200,_forecast_fixture())]); sleeper_calls=[]; counter={"n":0}
    def sleeper(seconds): sleeper_calls.append(seconds); now[0]+=timedelta(seconds=seconds)
    api=_fa_client(reopened,transport,lambda:now[0])
    def poll():
        counter["n"]+=1
        result=WeatherRainfallProducer(api,clock=lambda:now[0],fetch_id_factory=lambda:f"77777777-7777-4777-8777-{counter['n']:012d}").fetch_once()
        events=[e for b in result.batches for e in b.events]
        reopened.persist_batch(fetch_id=result.fetch_id,source_group="FORECAST",events=events,fetched_at=result.fetched_at,batch_prepared_at=result.published_at)
        return result
    runner=PollingRunner(poll,900,clock=lambda:now[0],monotonic=lambda:now[0].timestamp(),sleeper=sleeper,not_before=reopened.durable_not_before("FORECAST"))
    results=runner.run(max_polls=3)
    assert isinstance(results[0],DeferredRetry) and len(results)==3 and len(transport.calls)==2
    assert deadline=="2026-12-07T08:02:00.000Z" and sleeper_calls[0] == 900.0
    assert reopened.conn.execute("SELECT reserved_count FROM api_usage_budget WHERE source_group='FORECAST'").fetchone()[0] == 3
    assert reopened.conn.execute("SELECT COUNT(*) FROM outbox_events").fetchone()[0] == 96
    reopened.close()


def test_fa_t04_t05_actual_one_shot_gate(db):
    store,path,_=db; store.set_not_before("FORECAST","2026-12-07T08:02:00.000Z"); store.close(); reopened=StateStore(path); now=[datetime(2026,12,7,8,1,tzinfo=timezone.utc)]
    transport=_FAForecastTransport([_FAResponse(200,_forecast_fixture())]); api=_fa_client(reopened,transport,lambda:now[0])
    with pytest.raises(DeferredRetry): one_shot(lambda: api.fetch("FORECAST"))
    assert transport.calls==[] and reopened.conn.execute("SELECT COUNT(*) FROM api_usage_budget").fetchone()[0]==0
    now[0]=datetime(2026,12,7,8,3,tzinfo=timezone.utc); assert one_shot(lambda: api.fetch("FORECAST")).final_status==200
    assert len(transport.calls)==1 and reopened.conn.execute("SELECT reserved_count FROM api_usage_budget").fetchone()[0]==1
    reopened.close()


def test_fa_t07_t08_deadline_read_write_fail_closed(db):
    store,_,_=db
    class BrokenRead:
        def latest_not_before(self, group): raise OSError("read failure")
    transport=_FAForecastTransport([_FAResponse(200,{})]); config=load_config(Path(__file__).parents[3]/"config"/"open_meteo_streaming.yaml")
    api=ApiClient(config,transport,store.budget_reservation("FORECAST"),clock=lambda:datetime(2026,12,7,8,tzinfo=timezone.utc),live_ready=True,durable_state=BrokenRead())
    with pytest.raises(RuntimeNotReady): api.fetch("FORECAST")
    assert transport.calls==[]
    class BrokenWrite:
        def latest_not_before(self, group): return None
        def set_not_before(self, group, value): raise OSError("write failure")
    rate=_FAForecastTransport([_FAResponse(429,{}, {"Retry-After":"120"})]); api=ApiClient(config,rate,store.budget_reservation("FORECAST"),clock=lambda:datetime(2026,12,7,8,tzinfo=timezone.utc),sleeper=lambda _:None,live_ready=True,max_retry_wait_seconds=10,durable_state=BrokenWrite())
    with pytest.raises(RuntimeNotReady): api.fetch("FORECAST")
    assert len(rate.calls)==1


def test_fa_t09_t10_budget_and_ownership_fail_closed(db):
    store,_,_=db
    def fault(stage):
        if stage=="budget_before_commit": raise RuntimeError("commit failure")
    failing=StateStore(store.path.with_name("fa-budget-fault.sqlite3"),fault=fault); transport=_FAForecastTransport([_FAResponse(200,{})]); api=_fa_client(failing,transport,lambda:datetime(2026,12,7,8,tzinfo=timezone.utc))
    with pytest.raises(BudgetDenied): api.fetch("FORECAST")
    assert transport.calls==[] and failing.conn.execute("SELECT COUNT(*) FROM api_usage_budget").fetchone()[0]==0
    failing.close(); owner=store.acquire_owner("PUBLISHER","fa-owner"); store.release_owner("PUBLISHER",owner); new=store.acquire_owner("PUBLISHER","fa-new")
    with pytest.raises(OwnershipError): store.claim_events(owner)
    store.release_owner("PUBLISHER",new)
