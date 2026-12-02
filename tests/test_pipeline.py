"""Tests: run inside the container with `docker compose run --rm spark pytest -q`.

Unit tests use a tiny in-memory DataFrame; integration tests check the outputs of phases 1 to 3
(they are skipped if a phase has not been run yet).
"""
import json
from datetime import datetime

import pytest

from taxiflow.common import ANALYTICS, PROCESSED, RAW, RAW_CONTRACT, REPORTS, get_spark
from taxiflow.ingest import RULES, check_contract, with_quality_flags
from taxiflow.ml import ALLOWED, FORBIDDEN


@pytest.fixture(scope="session")
def spark():
    s = get_spark("taxiflow-tests")
    yield s
    s.stop()


def make_row(**over):
    base = {"VendorID": 2, "tpep_pickup_datetime": datetime(2024, 3, 5, 8, 0), "tpep_dropoff_datetime": datetime(2024, 3, 5, 8, 20),
            "passenger_count": 1, "trip_distance": 3.0, "RatecodeID": 1, "store_and_fwd_flag": "N", "PULocationID": 161,
            "DOLocationID": 237, "payment_type": 1, "fare_amount": 18.0, "extra": 0.0, "mta_tax": 0.5, "tip_amount": 4.0,
            "tolls_amount": 0.0, "improvement_surcharge": 1.0, "total_amount": 26.0, "congestion_surcharge": 2.5,
            "Airport_fee": 0.0, "source_month": "2024-03"}
    base.update(over)
    return base


def test_quality_rules_flag_the_right_rows(spark):
    rows = [make_row(),                                                            # valid
            make_row(tpep_dropoff_datetime=datetime(2024, 3, 5, 7, 59)),         # negative duration
            make_row(trip_distance=0.0),                                          # bad distance
            make_row(fare_amount=-5.0, total_amount=-3.0),                        # refund
            make_row(tpep_pickup_datetime=datetime(2009, 1, 1, 0, 0), tpep_dropoff_datetime=datetime(2009, 1, 1, 0, 10)),
            make_row(trip_distance=60.0),                                         # 60 miles in 20 min = 180 mph
            make_row(PULocationID=264)]                                           # unknown zone
    df = with_quality_flags(spark.createDataFrame(rows)).toPandas()
    assert df.is_valid.tolist() == [True, False, False, False, False, False, False]
    assert df.q_non_positive_duration[1] and df.q_bad_distance[2] and df.q_bad_fare[3]
    assert df.q_pickup_outside_file_month[4] and df.q_implausible_speed[5] and df.q_unknown_zone[6]
    assert abs(df.duration_min[0] - 20) < 1e-9


def test_every_rule_has_a_flag_column(spark):
    df = with_quality_flags(spark.createDataFrame([make_row()]))
    assert {f"q_{n}" for n, _, _ in RULES} <= set(df.columns)


def test_raw_files_respect_the_contract():
    if not any(RAW.glob("*.parquet")):
        pytest.skip("raw data not downloaded")
    assert all(r["contract_ok"] for r in check_contract())
    assert len(RAW_CONTRACT) == 19


def test_phase1_outputs_are_consistent():
    p = REPORTS / "phase1_quality.json"
    if not p.exists():
        pytest.skip("phase 1 not run")
    r = json.loads(p.read_text())
    assert r["readback_matches"] and r["rows_clean"] < r["rows_raw"]
    assert (PROCESSED / "trips" / "_SUCCESS").exists()


def test_phase2_tables_reconcile_with_sql():
    p = REPORTS / "phase2_etl.json"
    if not p.exists():
        pytest.skip("phase 2 not run")
    r = json.loads(p.read_text())
    assert all(t["match"] and t["readback_rows"] == t["rows_written"] for t in r["tables"].values())
    assert r["daily_trips_sum_equals_total"]
    assert (ANALYTICS / "daily_kpis").exists()


def test_ml_has_no_leaky_features_and_temporal_split():
    assert not set(ALLOWED) & set(FORBIDDEN)
    p = REPORTS / "phase3_ml.json"
    if not p.exists():
        pytest.skip("phase 3 not run")
    assert json.loads(p.read_text())["leakage_audit"]["temporal_order_ok"]
