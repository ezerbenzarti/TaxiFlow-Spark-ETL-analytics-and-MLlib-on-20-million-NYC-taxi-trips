"""Phase 1: ingestion, schema contract and data quality.

Reads the six monthly Parquet files, checks each against the schema contract, applies documented
quality rules, and writes:
  data/processed/trips/        clean trips, partitioned by month (Parquet, Snappy)
  data/processed/rejected/     a sample of rejected rows with the rule that rejected them
  reports/phase1_quality.json  counts per rule, null counts, profiling, timings

    python -m taxiflow.ingest            (inside the container: docker compose run --rm spark ...)
"""
from __future__ import annotations

import pyarrow.parquet as pq
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from .common import MONTHS, PROCESSED, RAW, RAW_CONTRACT, Timer, get_spark, write_report

# Quality rules: (name, condition that makes a row INVALID, rationale)
RULES = [
    ("pickup_outside_file_month", "pickup month differs from the file's month", None),
    ("non_positive_duration", "dropoff at or before pickup", None),
    ("duration_over_6h", "trip longer than 6 hours (meter left running)", None),
    ("bad_distance", "distance <= 0 or > 100 miles", None),
    ("bad_fare", "fare <= 0 (refunds, voids) or > 1000 USD", None),
    ("negative_total", "total amount < 0", None),
    ("implausible_speed", "average speed > 80 mph", None),
    ("unknown_zone", "pickup or dropoff zone 264/265 (unknown / outside NYC)", None),
]


def check_contract() -> list[dict]:
    """Compare each raw file's Arrow schema with the contract (names, order and types)."""
    results = []
    for m in MONTHS:
        f = RAW / f"yellow_tripdata_{m}.parquet"
        schema = pq.read_schema(f)
        got = [(fld.name, str(fld.type)) for fld in schema]
        ok = got == RAW_CONTRACT
        results.append({"file": f.name, "rows": pq.ParquetFile(f).metadata.num_rows, "contract_ok": ok,
                        "differences": [] if ok else [g for g in got if g not in RAW_CONTRACT]})
    bad = [r for r in results if not r["contract_ok"]]
    if bad:
        raise SystemExit(f"Schema contract violated: {bad}")
    return results


def load_raw(spark) -> DataFrame:
    frames = []
    for m in MONTHS:
        df = spark.read.parquet(str(RAW / f"yellow_tripdata_{m}.parquet")).withColumn("source_month", F.lit(m))
        frames.append(df)
    out = frames[0]
    for df in frames[1:]:
        out = out.unionByName(df)
    return out


def with_quality_flags(df: DataFrame) -> DataFrame:
    """Add derived columns and one boolean column per quality rule (True = rule violated)."""
    dur = (F.unix_timestamp("tpep_dropoff_datetime") - F.unix_timestamp("tpep_pickup_datetime")) / 60.0
    df = df.withColumn("duration_min", dur)
    df = df.withColumn("speed_mph", F.when(F.col("duration_min") > 0, F.col("trip_distance") / (F.col("duration_min") / 60)))
    cond = {
        "pickup_outside_file_month": F.date_format("tpep_pickup_datetime", "yyyy-MM") != F.col("source_month"),
        "non_positive_duration": F.col("duration_min") <= 0,
        "duration_over_6h": F.col("duration_min") > 360,
        "bad_distance": (F.col("trip_distance") <= 0) | (F.col("trip_distance") > 100),
        "bad_fare": (F.col("fare_amount") <= 0) | (F.col("fare_amount") > 1000),
        "negative_total": F.col("total_amount") < 0,
        "implausible_speed": F.col("speed_mph") > 80,
        "unknown_zone": F.col("PULocationID").isin(264, 265) | F.col("DOLocationID").isin(264, 265),
    }
    for name, c in cond.items():
        df = df.withColumn(f"q_{name}", F.coalesce(c, F.lit(False)))
    flags = [F.col(f"q_{n}") for n, _, _ in RULES]
    invalid = flags[0]
    for f_ in flags[1:]:
        invalid = invalid | f_
    return df.withColumn("is_valid", ~invalid)


def main() -> None:
    t = Timer()
    with t("contract"):
        contract = check_contract()
    spark = get_spark("taxiflow-phase1")
    with t("load_and_flag"):
        raw = with_quality_flags(load_raw(spark)).cache()
        n_raw = raw.count()
    with t("profiling"):
        agg_exprs = [F.sum(F.col(f"q_{n}").cast("int")).alias(n) for n, _, _ in RULES]
        agg_exprs += [F.sum((~F.col("is_valid")).cast("int")).alias("invalid_total")]
        agg_exprs += [F.sum(F.col(c).isNull().cast("int")).alias(f"null_{c}") for c in
                      ["passenger_count", "RatecodeID", "store_and_fwd_flag", "congestion_surcharge", "Airport_fee"]]
        counts = raw.agg(*agg_exprs).first().asDict()
        dup = n_raw - raw.dropDuplicates([c for c, _ in RAW_CONTRACT]).count()
        per_month = {r["source_month"]: {"rows": r["rows"], "valid": r["valid"]} for r in
                     raw.groupBy("source_month").agg(F.count("*").alias("rows"), F.sum(F.col("is_valid").cast("int")).alias("valid")).collect()}
        valid = raw.filter("is_valid")
        stats = valid.select(
            F.expr("percentile_approx(duration_min, array(0.5, 0.95))").alias("dur_p50_p95"),
            F.expr("percentile_approx(trip_distance, array(0.5, 0.95))").alias("dist_p50_p95"),
            F.expr("percentile_approx(fare_amount, array(0.5, 0.95))").alias("fare_p50_p95"),
            F.avg("passenger_count").alias("avg_passengers"),
            F.min("tpep_pickup_datetime").alias("first_pickup"), F.max("tpep_pickup_datetime").alias("last_pickup"),
        ).first().asDict()
        payment = {int(r["payment_type"]): r["count"] for r in valid.groupBy("payment_type").count().collect()}
    with t("write_clean"):
        keep = [c for c, _ in RAW_CONTRACT] + ["duration_min", "speed_mph", "source_month"]
        (valid.select(*keep).dropDuplicates([c for c, _ in RAW_CONTRACT])
         .repartition("source_month").write.mode("overwrite").partitionBy("source_month")
         .parquet(str(PROCESSED / "trips")))
    with t("write_rejected_sample"):
        rule_col = F.coalesce(*[F.when(F.col(f"q_{n}"), F.lit(n)) for n, _, _ in RULES])
        (raw.filter(~F.col("is_valid")).withColumn("rejected_by", rule_col)
         .sample(fraction=0.02, seed=42).drop(*[f"q_{n}" for n, _, _ in RULES], "is_valid")
         .coalesce(1).write.mode("overwrite").parquet(str(PROCESSED / "rejected_sample")))
    with t("readback_check"):
        back = spark.read.parquet(str(PROCESSED / "trips"))
        n_clean = back.count()
    expected_clean = n_raw - counts["invalid_total"] - dup_valid(valid)
    report = {
        "contract": contract, "rows_raw": n_raw, "rows_clean": n_clean, "expected_clean": expected_clean,
        "readback_matches": n_clean == expected_clean,
        "rule_violations": {n: counts[n] for n, _, _ in RULES}, "invalid_total": counts["invalid_total"],
        "rule_descriptions": {n: d for n, d, _ in RULES},
        "exact_duplicates_raw": dup, "nulls": {k: v for k, v in counts.items() if k.startswith("null_")},
        "per_month": per_month, "valid_profile": stats, "payment_types_valid": payment,
        "timings_s": t.times, "spark_version": spark.version,
    }
    p = write_report("phase1_quality", report)
    print(f"raw {n_raw:,} -> clean {n_clean:,} ({n_clean / n_raw:.1%}); report: {p}")
    spark.stop()


def dup_valid(valid: DataFrame) -> int:
    return valid.count() - valid.dropDuplicates([c for c, _ in RAW_CONTRACT]).count()


if __name__ == "__main__":
    main()
