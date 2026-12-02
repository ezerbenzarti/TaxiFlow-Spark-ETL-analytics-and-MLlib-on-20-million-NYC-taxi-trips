"""Shared settings: Spark session, paths, the raw-data schema contract, timing helper."""
from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
ANALYTICS = ROOT / "data" / "analytics"
REPORTS = ROOT / "reports"
MONTHS = [f"2024-{m:02d}" for m in range(1, 7)]

# Column contract of the TLC Yellow Taxi files (2024), as (name, Arrow type). Ingestion refuses files
# whose columns, order or types differ, instead of silently loading a changed format.
RAW_CONTRACT = [
    ("VendorID", "int32"), ("tpep_pickup_datetime", "timestamp[us]"), ("tpep_dropoff_datetime", "timestamp[us]"),
    ("passenger_count", "int64"), ("trip_distance", "double"), ("RatecodeID", "int64"),
    ("store_and_fwd_flag", "large_string"), ("PULocationID", "int32"), ("DOLocationID", "int32"),
    ("payment_type", "int64"), ("fare_amount", "double"), ("extra", "double"), ("mta_tax", "double"),
    ("tip_amount", "double"), ("tolls_amount", "double"), ("improvement_surcharge", "double"),
    ("total_amount", "double"), ("congestion_surcharge", "double"), ("Airport_fee", "double"),
]

PAYMENT_TYPES = {0: "Flex fare", 1: "Credit card", 2: "Cash", 3: "No charge", 4: "Dispute", 5: "Unknown", 6: "Voided trip"}


def get_spark(app: str):
    from pyspark.sql import SparkSession
    spark = (SparkSession.builder.master(os.environ.get("TAXIFLOW_MASTER", "local[*]")).appName(app)
             .config("spark.driver.memory", os.environ.get("TAXIFLOW_DRIVER_MEMORY", "8g"))
             .config("spark.sql.session.timeZone", "UTC")          # TLC timestamps are local NYC time, stored naive
             .config("spark.sql.shuffle.partitions", "24")
             .config("spark.sql.adaptive.enabled", "true")
             .config("spark.ui.showConsoleProgress", "false")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark


class Timer:
    def __init__(self):
        self.times: dict[str, float] = {}

    @contextmanager
    def __call__(self, name: str):
        t0 = time.perf_counter()
        yield
        self.times[name] = round(time.perf_counter() - t0, 2)


def write_report(name: str, payload: dict) -> Path:
    REPORTS.mkdir(parents=True, exist_ok=True)
    p = REPORTS / f"{name}.json"
    p.write_text(json.dumps(payload, indent=2, default=str, ensure_ascii=False), encoding="utf-8")
    return p
