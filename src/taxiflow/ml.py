"""Phase 3: MLlib, predicting trip duration at pickup time, with a leakage audit.

Use case: give the passenger (or a dispatching system) an expected trip duration when the trip
starts. Only information available at that moment may be used: pickup and dropoff zones (the
destination is given at booking), the planned route distance, time and day, airport, passengers.

Excluded (leakage): dropoff time (defines the label), fare_amount and total_amount (the metered fare
is computed from time and distance), tip, tolls, average speed. A deliberately leaky model is trained
to show the effect.

Split is temporal: January-April = train, May = validation, June = test.
"""
from __future__ import annotations

from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.ml.regression import GBTRegressor, LinearRegression
from pyspark.sql import functions as F

from .common import ROOT, Timer, get_spark, write_report
from .etl import enrich

ALLOWED = ["PULocationID", "DOLocationID", "trip_distance", "pickup_hour", "pickup_dow", "is_weekend_i",
           "is_airport_i", "passenger_count_f"]
FORBIDDEN = ["tpep_dropoff_datetime", "fare_amount", "total_amount", "tip_amount", "tolls_amount", "speed_mph", "duration_min"]
TRAIN_MONTHS, VAL_MONTH, TEST_MONTH = ["2024-01", "2024-02", "2024-03", "2024-04"], "2024-05", "2024-06"


def metrics(pred, label="duration_min", col="prediction") -> dict:
    ev = RegressionEvaluator(labelCol=label, predictionCol=col)
    return {m: round(ev.setMetricName(m).evaluate(pred), 4) for m in ["mae", "rmse", "r2"]}


def main() -> None:
    t = Timer()
    spark = get_spark("taxiflow-phase3")
    with t("prepare"):
        df = (enrich(spark)
              .filter((F.col("duration_min") >= 1) & (F.col("duration_min") <= 180))
              .withColumn("is_weekend_i", F.col("is_weekend").cast("int"))
              .withColumn("is_airport_i", F.col("airport").isNotNull().cast("int"))
              .withColumn("passenger_count_f", F.coalesce(F.col("passenger_count").cast("double"), F.lit(1.0)))
              .withColumn("pu", F.col("PULocationID").cast("string"))
              .withColumn("do", F.col("DOLocationID").cast("string"))
              .select("source_month", "tpep_pickup_datetime", "pu", "do", *ALLOWED, *[c for c in FORBIDDEN if c != "duration_min"], "duration_min"))
        train = df.filter(F.col("source_month").isin(TRAIN_MONTHS)).sample(fraction=0.15, seed=42).cache()
        val = df.filter(F.col("source_month") == VAL_MONTH).sample(fraction=0.10, seed=42).cache()
        test = df.filter(F.col("source_month") == TEST_MONTH).sample(fraction=0.10, seed=42).cache()
        sizes = {"train": train.count(), "val": val.count(), "test": test.count()}
    # leakage checks
    audit = {
        "forbidden_not_in_features": not set(FORBIDDEN) & set(ALLOWED),
        "train_max_pickup": str(train.agg(F.max("tpep_pickup_datetime")).first()[0]),
        "val_min_pickup": str(val.agg(F.min("tpep_pickup_datetime")).first()[0]),
        "test_min_pickup": str(test.agg(F.min("tpep_pickup_datetime")).first()[0]),
    }
    audit["temporal_order_ok"] = audit["train_max_pickup"] < audit["val_min_pickup"] < audit["test_min_pickup"]

    results = {}
    # 1) baseline: median duration of the same pickup->dropoff zone pair in training (global median fallback)
    with t("baseline_lookup"):
        med = train.groupBy("pu", "do").agg(F.expr("percentile_approx(duration_min, 0.5)").alias("pair_median"))
        global_med = train.approxQuantile("duration_min", [0.5], 0.001)[0]
        for name, part in [("val", val), ("test", test)]:
            p = part.join(med, ["pu", "do"], "left").withColumn("prediction", F.coalesce("pair_median", F.lit(global_med)))
            results.setdefault("Médiane par paire de zones", {})[name] = metrics(p)

    idx = [StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep") for c in ("pu", "do")]
    ohe = OneHotEncoder(inputCols=["pu_idx", "do_idx", "pickup_hour", "pickup_dow"],
                        outputCols=["pu_oh", "do_oh", "hour_oh", "dow_oh"], handleInvalid="keep")
    # 2) linear regression on one-hot zones/time + distance
    with t("linear_regression"):
        lr_feats = VectorAssembler(inputCols=["pu_oh", "do_oh", "hour_oh", "dow_oh", "trip_distance", "is_weekend_i",
                                              "is_airport_i", "passenger_count_f"], outputCol="features")
        lr = Pipeline(stages=idx + [ohe, lr_feats, LinearRegression(labelCol="duration_min", regParam=0.01, elasticNetParam=0.0)]).fit(train)
        results["Régression linéaire"] = {n: metrics(lr.transform(p)) for n, p in [("val", val), ("test", test)]}
    # 3) gradient-boosted trees, small grid tuned on May
    gbt_assembler = VectorAssembler(inputCols=["pu_idx", "do_idx", "trip_distance", "pickup_hour", "pickup_dow",
                                               "is_weekend_i", "is_airport_i", "passenger_count_f"], outputCol="features")
    grid = []
    best = None
    for depth in (6, 8):
        with t(f"gbt_depth{depth}"):
            gbt = GBTRegressor(labelCol="duration_min", maxDepth=depth, maxIter=40, stepSize=0.15, maxBins=300,
                               subsamplingRate=0.7, seed=42)
            model = Pipeline(stages=idx + [gbt_assembler, gbt]).fit(train)
            m = metrics(model.transform(val))
        grid.append({"maxDepth": depth, "maxIter": 40, **{f"val_{k}": v for k, v in m.items()}})
        if best is None or m["mae"] < best[1]["mae"]:
            best = (model, m, depth)
    model, _, best_depth = best
    results[f"Gradient boosting (profondeur {best_depth})"] = {"val": best[1], "test": metrics(model.transform(test))}
    importances = dict(zip(gbt_assembler.getInputCols(), [round(float(x), 4) for x in model.stages[-1].featureImportances]))
    model.write().overwrite().save(str(ROOT / "models" / "duration_gbt"))

    # 4) leakage demonstration: same model with the metered fare and total as inputs
    with t("leaky_model"):
        leaky_assembler = VectorAssembler(inputCols=gbt_assembler.getInputCols() + ["fare_amount", "total_amount"], outputCol="features")
        leaky = Pipeline(stages=idx + [leaky_assembler, GBTRegressor(labelCol="duration_min", maxDepth=best_depth, maxIter=40,
                                                                     stepSize=0.15, maxBins=300, subsamplingRate=0.7, seed=42)]).fit(train)
        results["Avec fuite (tarif inclus) : NON VALIDE"] = {n: metrics(leaky.transform(p)) for n, p in [("val", val), ("test", test)]}

    # error analysis on the test month for the retained model
    pred = model.transform(test).withColumn("abs_err", F.abs(F.col("prediction") - F.col("duration_min")))
    by_hour = {int(r["pickup_hour"]): round(r["mae"], 2) for r in pred.groupBy("pickup_hour").agg(F.avg("abs_err").alias("mae")).collect()}
    by_airport = {str(r["is_airport_i"]): round(r["mae"], 2) for r in pred.groupBy("is_airport_i").agg(F.avg("abs_err").alias("mae")).collect()}
    sample = pred.select("duration_min", "prediction", "trip_distance").sample(fraction=0.02, seed=1).toPandas()
    sample.to_csv(ROOT / "reports" / "phase3_test_sample.csv", index=False)

    report = {"sizes": sizes, "leakage_audit": audit, "results": results, "gbt_grid": grid, "best_depth": best_depth,
              "feature_importances": importances, "test_mae_by_hour": by_hour, "test_mae_by_airport": by_airport,
              "timings_s": t.times}
    write_report("phase3_ml", report)
    for k, v in results.items():
        print(f"{k:45s} val {v['val']}  test {v['test']}")
    spark.stop()


if __name__ == "__main__":
    main()
