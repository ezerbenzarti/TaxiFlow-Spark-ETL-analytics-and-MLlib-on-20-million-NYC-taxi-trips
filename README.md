# TaxiFlow: Spark ETL, analytics and MLlib on 20 million NYC taxi trips

Big Data project (Master DSSD). A batch pipeline built with Apache Spark on the official
[NYC TLC Yellow Taxi trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) for January–June 2024:
20,332,093 trips in six monthly Parquet files.

| Phase | Module | What it does |
|---|---|---|
| 1. Ingestion and quality | `src/taxiflow/ingest.py` | Schema contract on every raw file, 8 documented quality rules, profiling, clean dataset partitioned by month, read-back check |
| 2. ETL and analytics | `src/taxiflow/etl.py` | Enrichment with the taxi-zone lookup (broadcast joins), 7 analytics tables incl. a window function; each table is reconciled with an independent Spark SQL query |
| 3. Machine learning | `src/taxiflow/ml.py` | MLlib: trip-duration prediction at pickup time; temporal split (Jan–Apr / May / Jun), leakage audit, baseline vs linear regression vs gradient-boosted trees |
| 4. Benchmark | `src/taxiflow/benchmark.py` | Spark vs Pandas on identical files at 1M, 5M, 10M and 19.5M rows, results cross-checked |
| Dashboard | `dashboard/app.py` | Streamlit: trends, demand and speed heatmaps, zones, quality, model and benchmark results |
| Tests | `tests/test_pipeline.py` | Quality rules on synthetic rows, schema contract, reconciliation and leakage checks |

## Why Docker

On Windows, Spark needs Hadoop native binaries (`winutils.exe`, `hadoop.dll`) that are only distributed by third parties,
and its launcher breaks on paths containing spaces. The pipeline therefore runs in a Linux container
(`Dockerfile`: Python 3.12, OpenJDK 17, PySpark 4.0.1) with the project mounted at `/workspace`.
The dashboard runs on the host and only reads Parquet files.

## Run it

Requirements: Docker Desktop (Linux engine), about 2 GB of free disk space, 8 GB+ of RAM for Docker.

```powershell
# 1. download the data (six months + zone lookup, ~340 MB)
mkdir data/raw
foreach ($m in "01","02","03","04","05","06") { curl.exe -sSo "data/raw/yellow_tripdata_2024-$m.parquet" "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-$m.parquet" }
curl.exe -sSo data/raw/taxi_zone_lookup.csv https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv

# 2. build the Spark image, then run each phase
docker compose build
docker compose run --rm spark python -m taxiflow.ingest      # ~3.5 min
docker compose run --rm spark python -m taxiflow.etl         # ~1 min
docker compose run --rm spark python -m taxiflow.ml          # ~6 min
docker compose run --rm spark python -m taxiflow.benchmark
docker compose run --rm spark python -m pytest -q tests

# 3. dashboard (on the host)
python -m venv .venv; .venv\Scripts\activate
pip install streamlit pandas pyarrow altair
streamlit run dashboard/app.py
```

Each phase writes a JSON report to `reports/` (row counts, rule violations, reconciliations, metrics, timings).

## Results

- **Quality:** 20,332,093 raw trips → 19,467,385 valid (95.7%); every raw file matches the schema contract; read-back check passes.
- **ETL:** 7 analytics tables, all identical to their independent Spark SQL versions.
- **Trip-duration model (test month: June 2024):**

| Model | MAE (min) | RMSE (min) | R² |
|---|---|---|---|
| Baseline: median per zone pair | 4.90 | 8.32 | 0.641 |
| Linear regression | 4.74 | 7.46 | 0.711 |
| Gradient-boosted trees (depth 8) | 3.76 | 6.81 | 0.759 |
| Leaky model (fare as input), NOT VALID | 2.25 | 5.54 | 0.841 |

- **Spark vs Pandas (median seconds, same container):**

| Rows | Pandas total | Spark total | Pandas processing | Spark processing |
|---|---|---|---|---|
| 1,000,000 | 0.26 | 1.52 | 0.08 | 0.41 |
| 5,000,000 | 0.78 | 3.66 | 0.37 | 0.87 |
| 10,000,000 | 1.79 | 7.18 | 0.97 | 1.26 |
| 19,467,385 | 2.52 | 6.17 | 1.52 | 0.90 |

On one machine with data that fits in memory, Pandas wins overall; Spark's processing time stays nearly flat as the data grows, and Spark scales beyond one machine.

## Repository layout

```
Dockerfile, compose.yaml, requirements-spark.txt   Spark runtime
src/taxiflow/        common.py (session, paths, schema contract), ingest.py, etl.py, ml.py, benchmark.py
tests/               pytest suite (run in the container)
dashboard/app.py     Streamlit dashboard
reports/             JSON reports of every phase
report/              project report (PDF, French)
data/                raw/, processed/, analytics/ (not versioned)
```
