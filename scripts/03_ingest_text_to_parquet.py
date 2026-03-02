


from __future__ import annotations
from pathlib import Path
import time
import sys

from pyspark.sql import SparkSession, functions as F

RAW_TXT = "data/raw/openslr11/librispeech-lm-norm.txt"
OUT_PARQUET = "data/processed/librispeech_parquet"
LOG_PATH = Path("logs/ingest_parquet_report.txt")

def build_spark() -> SparkSession:
   
    return (
        SparkSession.builder
        .appName("LibriSpeechLM_IngestToParquet_Safe")
        .master("local[*]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "64")
        .config("spark.default.parallelism", "64")
        .config("spark.sql.files.maxPartitionBytes", str(64 * 1024 * 1024))  
        .config("spark.sql.adaptive.enabled", "true")
        .getOrCreate()
    )

def main() -> int:
    t0 = time.time()

    if not Path(RAW_TXT).exists():
        print(f"ERROR: Missing input file: {RAW_TXT}", file=sys.stderr)
        return 1

    Path("logs").mkdir(parents=True, exist_ok=True)
    Path("data/processed").mkdir(parents=True, exist_ok=True)

    spark = build_spark()
    spark.sparkContext.setLogLevel("WARN")

    df = spark.read.text(RAW_TXT).withColumnRenamed("value", "text")

    df = (
        df.withColumn("text", F.trim(F.col("text")))
          .filter(F.col("text").isNotNull())
          .filter(F.length("text") > 0)
    )


    df = df.withColumn("char_len", F.length("text"))
    df = df.withColumn("token_count", F.size(F.split(F.col("text"), r"\s+")))
    df = df.withColumn("avg_token_len", (F.col("char_len") / F.greatest(F.col("token_count"), F.lit(1))).cast("double"))

    df = df.withColumn("count_apostrophe", F.length("text") - F.length(F.regexp_replace("text", "'", "")))
    df = df.withColumn("count_hyphen", F.length("text") - F.length(F.regexp_replace("text", "-", "")))
    df = df.withColumn("count_comma", F.length("text") - F.length(F.regexp_replace("text", ",", "")))
    df = df.withColumn("count_period", F.length("text") - F.length(F.regexp_replace("text", r"\.", "")))

    df = df.withColumn("digit_count", F.length(F.regexp_replace("text", r"[^0-9]", "")))
    df = df.withColumn("alpha_count", F.length(F.regexp_replace("text", r"[^A-Z]", "")))
    df = df.withColumn("digit_ratio", (F.col("digit_count") / F.greatest(F.col("char_len"), F.lit(1))).cast("double"))

   
    df = df.withColumn(
        "label",
        F.when(F.col("token_count") <= 3, F.lit(0))
         .when(F.col("token_count") <= 7, F.lit(1))
         .when(F.col("token_count") <= 12, F.lit(2))
         .otherwise(F.lit(3))
    )

   
    sample_frac = 0.001  
    sample = df.sample(withReplacement=False, fraction=sample_frac, seed=42)
    label_dist_sample = sample.groupBy("label").count().orderBy("label").collect()


    (
        df.write.mode("overwrite")
        .partitionBy("label")
        .parquet(OUT_PARQUET)
    )

    elapsed = time.time() - t0

 
    with LOG_PATH.open("w", encoding="utf-8") as f:
        f.write("Ingestion Report: LibriSpeech LM -> Parquet (SAFE)\n")
        f.write("===============================================\n\n")
        f.write(f"Input file: {Path(RAW_TXT).resolve()}\n")
        f.write(f"Output Parquet: {Path(OUT_PARQUET).resolve()}\n\n")
        f.write("NOTE: Full row-count is intentionally skipped to avoid JVM OOM on laptops.\n")
        f.write(f"Sample fraction used for label distribution: {sample_frac}\n\n")
        f.write("Label distribution on sample:\n")
        for r in label_dist_sample:
            f.write(f"  label={r['label']}  count={r['count']}\n")

        f.write("\nSchema:\n")
        f.write(df.schema.simpleString() + "\n\n")
        f.write(f"Elapsed seconds: {elapsed:.2f}\n")

    print(f"\nDONE. Parquet written to: {OUT_PARQUET}")
    print(f"Log written to: {LOG_PATH.resolve()}")
    print(f"Elapsed sec: {elapsed:.2f}")

    spark.stop()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())