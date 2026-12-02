"""Phase 4: Spark vs Pandas on the same files and the same aggregation, at increasing sizes.

Job: read 5 columns, keep trips longer than 1 mile, derive fare per mile, then group by pickup
hour and pickup zone (count, mean fare, mean fare per mile, mean distance). Read and processing
are timed separately; 1 warm-up then 3 timed repetitions per engine and size; the engine order
alternates. Both engines run in the same container, on identical Parquet inputs, and their
results are compared before timings are accepted.
"""
from __future__ import annotations

import statistics as st
import time

import pandas as pd
from pyspark.sql import functions as F

from .common import PROCESSED, ROOT, get_spark, write_report

COLS = ["tpep_pickup_datetime", "PULocationID", "trip_distance", "fare_amount", "total_amount"]
SIZES = [1_000_000, 5_000_000, 10_000_000, None]          # None = all clean trips
BENCH = ROOT / "data" / "bench"


def spark_job(spark, path):
    t0 = time.perf_counter()
    df = spark.read.parquet(path).select(*COLS).cache()
    n = df.count()
    t_read = time.perf_counter() - t0
    t0 = time.perf_counter()
    out = (df.filter(F.col("trip_distance") > 1).withColumn("fare_per_mile", F.col("fare_amount") / F.col("trip_distance"))
           .groupBy(F.hour("tpep_pickup_datetime").alias("hour"), "PULocationID")
           .agg(F.count("*").alias("trips"), F.avg("fare_amount").alias("avg_fare"),
                F.avg("fare_per_mile").alias("avg_fare_per_mile"), F.avg("trip_distance").alias("avg_distance"))
           .toPandas())
    t_proc = time.perf_counter() - t0
    df.unpersist()
    return n, t_read, t_proc, out


def pandas_job(path):
    t0 = time.perf_counter()
    df = pd.read_parquet(path, columns=COLS)
    n = len(df)
    t_read = time.perf_counter() - t0
    t0 = time.perf_counter()
    d = df[df.trip_distance > 1].assign(fare_per_mile=lambda x: x.fare_amount / x.trip_distance,
                                        hour=lambda x: x.tpep_pickup_datetime.dt.hour)
    out = (d.groupby(["hour", "PULocationID"]).agg(trips=("fare_amount", "size"), avg_fare=("fare_amount", "mean"),
                                                   avg_fare_per_mile=("fare_per_mile", "mean"), avg_distance=("trip_distance", "mean"))
           .reset_index())
    t_proc = time.perf_counter() - t0
    return n, t_read, t_proc, out


def same(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    k = ["hour", "PULocationID"]
    a, b = a.sort_values(k).reset_index(drop=True), b.sort_values(k).reset_index(drop=True)
    if len(a) != len(b) or not (a.trips.astype(int).values == b.trips.astype(int).values).all():
        return False
    return all(((a[c] - b[c]).abs() <= 1e-9 * a[c].abs().clip(lower=1)).all() for c in ["avg_fare", "avg_fare_per_mile", "avg_distance"])


def main() -> None:
    spark = get_spark("taxiflow-benchmark")
    clean = spark.read.parquet(str(PROCESSED / "trips")).select(*COLS)
    total = clean.count()
    rows, checks = [], {}
    for size in SIZES:
        n_target = size or total
        path = str(BENCH / f"n{n_target}")
        (clean.limit(n_target) if size else clean).coalesce(8).write.mode("overwrite").parquet(path)
        order = ["spark", "pandas"]
        outs = {}
        for rep in range(4):                                   # rep 0 = warm-up
            for engine in (order if rep % 2 == 0 else order[::-1]):
                n, tr, tp, out = spark_job(spark, path) if engine == "spark" else pandas_job(path)
                outs[engine] = out
                if rep > 0:
                    rows.append({"engine": engine, "rows": n, "rep": rep, "read_s": tr, "process_s": tp, "total_s": tr + tp})
        checks[n_target] = same(outs["spark"], outs["pandas"])
        print(f"{n_target:>10,} rows  results identical: {checks[n_target]}")
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "reports" / "phase4_benchmark.csv", index=False)
    summary = (df.groupby(["rows", "engine"])[["read_s", "process_s", "total_s"]].median().round(3)
               .reset_index().to_dict(orient="records"))
    import os
    write_report("phase4_benchmark", {"summary_median_s": summary, "results_identical": {str(k): v for k, v in checks.items()},
                                      "cpu_count": os.cpu_count(), "spark_master": spark.sparkContext.master,
                                      "spark_version": spark.version, "pandas_version": pd.__version__,
                                      "spread": df.groupby(["rows", "engine"]).total_s.agg(lambda s: round(st.pstdev(s), 3)).reset_index().to_dict(orient="records")})
    for r in summary:
        print(r)
    spark.stop()


if __name__ == "__main__":
    main()
