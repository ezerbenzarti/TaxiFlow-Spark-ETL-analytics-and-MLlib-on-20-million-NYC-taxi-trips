"""Phase 2: ETL (enrichment with the zone lookup) and analytics tables.

Every table is computed twice, once with the DataFrame API and once with an independent Spark SQL
query on a temporary view, and the two results are reconciled before writing (exact counts,
floating-point tolerance 1e-6). Outputs: data/analytics/<table>/ (Parquet) and reports/phase2_etl.json.
"""
from __future__ import annotations

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from .common import ANALYTICS, PAYMENT_TYPES, PROCESSED, RAW, Timer, get_spark, write_report

AIRPORTS = {132: "JFK", 138: "LaGuardia", 1: "Newark"}


def enrich(spark) -> DataFrame:
    trips = spark.read.parquet(str(PROCESSED / "trips"))
    zones = spark.read.option("header", True).csv(str(RAW / "taxi_zone_lookup.csv")).select(
        F.col("LocationID").cast("int").alias("LocationID"), "Borough", "Zone")
    pu = zones.select(F.col("LocationID").alias("PULocationID"), F.col("Borough").alias("pu_borough"), F.col("Zone").alias("pu_zone"))
    do = zones.select(F.col("LocationID").alias("DOLocationID"), F.col("Borough").alias("do_borough"), F.col("Zone").alias("do_zone"))
    pay = spark.createDataFrame([(k, v) for k, v in PAYMENT_TYPES.items()], "payment_type long, payment_name string")
    df = (trips.join(F.broadcast(pu), "PULocationID", "left").join(F.broadcast(do), "DOLocationID", "left")
          .join(F.broadcast(pay), "payment_type", "left")
          .withColumn("pickup_date", F.to_date("tpep_pickup_datetime"))
          .withColumn("pickup_hour", F.hour("tpep_pickup_datetime"))
          .withColumn("pickup_dow", F.dayofweek("tpep_pickup_datetime"))          # 1 = Sunday
          .withColumn("is_weekend", F.col("pickup_dow").isin(1, 7))
          # tips are only recorded for card payments (cash tips are not captured by the meter)
          .withColumn("tip_pct", F.when((F.col("payment_type") == 1) & (F.col("fare_amount") > 0),
                                        F.col("tip_amount") / F.col("fare_amount") * 100))
          .withColumn("airport", F.coalesce(*[F.when((F.col("PULocationID") == k) | (F.col("DOLocationID") == k), F.lit(v))
                                              for k, v in AIRPORTS.items()])))
    return df


def tables_df(df: DataFrame) -> dict[str, DataFrame]:
    t = {}
    t["daily_kpis"] = df.groupBy("pickup_date").agg(
        F.count("*").alias("trips"), F.round(F.sum("total_amount"), 2).alias("revenue"),
        F.avg("fare_amount").alias("avg_fare"), F.avg("trip_distance").alias("avg_distance_mi"),
        F.avg("duration_min").alias("avg_duration_min"), F.avg("speed_mph").alias("avg_speed_mph"))
    t["hourly_demand"] = df.groupBy("pickup_dow", "pickup_hour").agg(
        F.count("*").alias("trips"), F.avg("speed_mph").alias("avg_speed_mph"), F.avg("duration_min").alias("avg_duration_min"))
    t["zone_pickups"] = df.groupBy("PULocationID", "pu_borough", "pu_zone").agg(
        F.count("*").alias("trips"), F.round(F.sum("total_amount"), 2).alias("revenue"),
        F.avg("tip_pct").alias("avg_tip_pct"), F.avg("trip_distance").alias("avg_distance_mi"))
    t["borough_flows"] = df.groupBy("pu_borough", "do_borough").agg(
        F.count("*").alias("trips"), F.avg("duration_min").alias("avg_duration_min"), F.avg("total_amount").alias("avg_total"))
    t["payment_tips"] = df.groupBy("payment_name", "pickup_hour").agg(
        F.count("*").alias("trips"), F.avg("tip_pct").alias("avg_tip_pct"), F.avg("total_amount").alias("avg_total"))
    t["airport_trips"] = df.filter(F.col("airport").isNotNull()).groupBy("airport", "source_month").agg(
        F.count("*").alias("trips"), F.avg("total_amount").alias("avg_total"), F.avg("duration_min").alias("avg_duration_min"),
        F.avg("tip_pct").alias("avg_tip_pct"))
    # window function: top 3 pickup zones by revenue in each borough
    w = Window.partitionBy("pu_borough").orderBy(F.desc("revenue"))
    t["top_zones_by_borough"] = t["zone_pickups"].withColumn("rank", F.row_number().over(w)).filter("rank <= 3")
    return t


SQL = {
    "daily_kpis": """SELECT pickup_date, COUNT(*) trips, ROUND(SUM(total_amount),2) revenue, AVG(fare_amount) avg_fare,
        AVG(trip_distance) avg_distance_mi, AVG(duration_min) avg_duration_min, AVG(speed_mph) avg_speed_mph
        FROM trips GROUP BY pickup_date""",
    "hourly_demand": """SELECT pickup_dow, pickup_hour, COUNT(*) trips, AVG(speed_mph) avg_speed_mph,
        AVG(duration_min) avg_duration_min FROM trips GROUP BY pickup_dow, pickup_hour""",
    "zone_pickups": """SELECT PULocationID, pu_borough, pu_zone, COUNT(*) trips, ROUND(SUM(total_amount),2) revenue,
        AVG(tip_pct) avg_tip_pct, AVG(trip_distance) avg_distance_mi FROM trips GROUP BY PULocationID, pu_borough, pu_zone""",
    "borough_flows": """SELECT pu_borough, do_borough, COUNT(*) trips, AVG(duration_min) avg_duration_min,
        AVG(total_amount) avg_total FROM trips GROUP BY pu_borough, do_borough""",
    "payment_tips": """SELECT payment_name, pickup_hour, COUNT(*) trips, AVG(tip_pct) avg_tip_pct, AVG(total_amount) avg_total
        FROM trips GROUP BY payment_name, pickup_hour""",
    "airport_trips": """SELECT airport, source_month, COUNT(*) trips, AVG(total_amount) avg_total,
        AVG(duration_min) avg_duration_min, AVG(tip_pct) avg_tip_pct FROM trips WHERE airport IS NOT NULL
        GROUP BY airport, source_month""",
    "top_zones_by_borough": """SELECT * FROM (SELECT z.*, ROW_NUMBER() OVER (PARTITION BY pu_borough ORDER BY revenue DESC) rank
        FROM (SELECT PULocationID, pu_borough, pu_zone, COUNT(*) trips, ROUND(SUM(total_amount),2) revenue,
        AVG(tip_pct) avg_tip_pct, AVG(trip_distance) avg_distance_mi FROM trips
        GROUP BY PULocationID, pu_borough, pu_zone) z) WHERE rank <= 3""",
}


def reconcile(a: DataFrame, b: DataFrame, tol: float = 1e-6) -> dict:
    """Same rows and same values (numbers within tol) between the DataFrame and SQL versions."""
    pa, pb = a.toPandas(), b.toPandas()
    keys = [c for c in pa.columns if pa[c].dtype == object or "date" in c or c in
            ("pickup_dow", "pickup_hour", "PULocationID", "rank")]
    pa, pb = pa.sort_values(keys).reset_index(drop=True), pb[pa.columns].sort_values(keys).reset_index(drop=True)
    ok = len(pa) == len(pb)
    max_diff = 0.0
    if ok:
        for c in pa.columns:
            if c in keys:
                ok &= bool((pa[c].astype(str) == pb[c].astype(str)).all())
            else:
                d = (pa[c].astype(float) - pb[c].astype(float)).abs().fillna(0).max()
                max_diff = max(max_diff, float(d))
                ok &= d <= tol * max(1.0, float(pa[c].abs().max()))
    return {"rows": len(pa), "match": bool(ok), "max_abs_diff": max_diff}


def main() -> None:
    t = Timer()
    spark = get_spark("taxiflow-phase2")
    with t("enrich"):
        df = enrich(spark).cache()
        n = df.count()
        unmatched = df.filter(F.col("pu_zone").isNull() | F.col("do_zone").isNull()).count()
    df.createOrReplaceTempView("trips")
    report = {"rows_enriched": n, "rows_without_zone": unmatched, "tables": {}}
    for name, frame in tables_df(df).items():
        with t(name):
            frame = frame.cache()
            rows = frame.count()
            check = reconcile(frame, spark.sql(SQL[name]))
            frame.coalesce(1).write.mode("overwrite").parquet(str(ANALYTICS / name))
            back = spark.read.parquet(str(ANALYTICS / name)).count()
        report["tables"][name] = {**check, "rows_written": rows, "readback_rows": back}
        print(f"{name:22s} rows={rows:6d} sql_match={check['match']} readback={back == rows} ({t.times[name]} s)")
    # global consistency: daily trip counts must add up to the enriched total
    total_daily = spark.read.parquet(str(ANALYTICS / "daily_kpis")).agg(F.sum("trips")).first()[0]
    report["daily_trips_sum_equals_total"] = bool(total_daily == n)
    report["timings_s"] = t.times
    write_report("phase2_etl", report)
    print(f"enriched {n:,} trips; all SQL reconciliations OK: {all(v['match'] for v in report['tables'].values())}")
    spark.stop()


if __name__ == "__main__":
    main()
