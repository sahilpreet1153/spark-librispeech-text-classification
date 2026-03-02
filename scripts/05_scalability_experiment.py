

from __future__ import annotations
from pathlib import Path
from datetime import datetime
import time

from pyspark.sql import SparkSession, functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import RegexTokenizer, StopWordsRemover, CountVectorizer
from pyspark.ml.classification import (
    LogisticRegression,
    NaiveBayes,
    LinearSVC,
    RandomForestClassifier,
    OneVsRest,
)
from pyspark.ml.evaluation import MulticlassClassificationEvaluator


DATA_PATH = "data/processed/librispeech_parquet"
OUT_TABLEAU = Path("data/tableau")
OUT_LOGS = Path("logs")

OUT_CSV = OUT_TABLEAU / "scalability_times.csv"
OUT_REPORT = OUT_LOGS / "scalability_report.txt"


SAMPLE_FRACTIONS = [0.001, 0.002, 0.005]  
MAX_ROWS_CAP = 300_000                   
VOCAB_SIZE = 50_000                     
MIN_DF = 5.0                             
SHUFFLE_PARTS = 16
SEED = 42


LR_MAX_ITER = 15
SVC_MAX_ITER = 15
RF_TREES = 20
RF_MAX_DEPTH = 7


def build_spark() -> SparkSession:
    return (
        SparkSession.builder
        .appName("LibriSpeechLM_Scalability_Experiment")
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", str(SHUFFLE_PARTS))
        .config("spark.default.parallelism", str(SHUFFLE_PARTS))
        .config("spark.sql.adaptive.enabled", "true")
        .getOrCreate()
    )

def ensure_dirs():
    OUT_TABLEAU.mkdir(parents=True, exist_ok=True)
    OUT_LOGS.mkdir(parents=True, exist_ok=True)

def multiclass_metrics(pred_df):
    acc_eval = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="accuracy")
    f1_eval = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="f1")
    prec_eval = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="weightedPrecision")
    rec_eval = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="weightedRecall")
    return (
        float(acc_eval.evaluate(pred_df)),
        float(f1_eval.evaluate(pred_df)),
        float(prec_eval.evaluate(pred_df)),
        float(rec_eval.evaluate(pred_df)),
    )

def save_single_csv(df, out_path: Path):
    """
    Write a single CSV file (not a folder) for easy Tableau import.
    """
    tmp_dir = out_path.with_suffix(".tmp")
    df.coalesce(1).write.mode("overwrite").option("header", True).csv(str(tmp_dir))
    part = next(tmp_dir.glob("part-*.csv"))
    part.replace(out_path)

   
    for p in tmp_dir.glob("*"):
        try:
            p.unlink()
        except Exception:
            pass
    try:
        tmp_dir.rmdir()
    except Exception:
        pass


if __name__ == "__main__":
    ensure_dirs()
    spark = build_spark()
    spark.sparkContext.setLogLevel("WARN")

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")


    base = (
        spark.read.parquet(DATA_PATH)
        .select("text", "label")
        .filter(F.col("text").isNotNull())
        .filter(F.length("text") > 0)
        .withColumn("label", F.col("label").cast("double"))
    )

  
    tokenizer = RegexTokenizer(inputCol="text", outputCol="tokens", pattern=r"\s+")
    remover = StopWordsRemover(inputCol="tokens", outputCol="filtered")
    cv = CountVectorizer(inputCol="filtered", outputCol="features", vocabSize=VOCAB_SIZE, minDF=MIN_DF)

   
    ovr_svc = OneVsRest(
        classifier=LinearSVC(featuresCol="features", labelCol="label", maxIter=SVC_MAX_ITER, regParam=0.1),
        featuresCol="features",
        labelCol="label",
    )

    models = [
        ("LogReg", LogisticRegression(featuresCol="features", labelCol="label", maxIter=LR_MAX_ITER, regParam=0.1)),
        ("NaiveBayes", NaiveBayes(featuresCol="features", labelCol="label", smoothing=1.0)),
        ("OneVsRest_LinearSVC", ovr_svc),
        ("RandomForest", RandomForestClassifier(featuresCol="features", labelCol="label", numTrees=RF_TREES, maxDepth=RF_MAX_DEPTH)),
    ]

    results_rows = []
    report_lines = []

    report_lines.append("Scalability Experiment Report\n")
    report_lines.append("================================\n")
    report_lines.append(f"Timestamp: {ts}\n")
    report_lines.append(f"Input Parquet: {Path(DATA_PATH).resolve()}\n")
    report_lines.append(f"Sample fractions: {SAMPLE_FRACTIONS}\n")
    report_lines.append(f"Row cap: {MAX_ROWS_CAP}\n")
    report_lines.append(f"CountVectorizer vocabSize: {VOCAB_SIZE}, minDF: {MIN_DF}\n")
    report_lines.append(f"Shuffle partitions: {SHUFFLE_PARTS}\n\n")

    for frac in SAMPLE_FRACTIONS:
        print(f"\n=== Experiment: sample_fraction={frac} (cap={MAX_ROWS_CAP}) ===")

        sampled = base.sample(False, frac, seed=SEED).limit(MAX_ROWS_CAP)
        sampled_rows = sampled.count()

       
        label_dist = sampled.groupBy("label").count().orderBy("label").collect()
        dist_str = ", ".join([f"{int(r['label'])}:{r['count']}" for r in label_dist])

        report_lines.append(f"Run: sample_fraction={frac}\n")
        report_lines.append(f"Sampled rows used: {sampled_rows}\n")
        report_lines.append(f"Label distribution (sample): {dist_str}\n")

   
        train_df, val_df, test_df = sampled.randomSplit([0.8, 0.1, 0.1], seed=SEED)

        for name, clf in models:
            print(f"Training model: {name} on sample_fraction={frac}")
            t0 = time.time()

            pipe = Pipeline(stages=[tokenizer, remover, cv, clf])
            fitted = pipe.fit(train_df)

            train_time = time.time() - t0

            pred = fitted.transform(test_df).select("label", "prediction")
            acc, f1, prec, rec = multiclass_metrics(pred)

            results_rows.append((
                ts,
                float(frac),
                int(sampled_rows),
                name,
                float(acc),
                float(prec),
                float(rec),
                float(f1),
                float(train_time),
            ))

            report_lines.append(
                f"  {name}: Acc={acc:.4f}, F1={f1:.4f}, Prec={prec:.4f}, Rec={rec:.4f}, TrainSec={train_time:.2f}\n"
            )

        report_lines.append("\n")

   
    results_df = spark.createDataFrame(
        results_rows,
        schema=[
            "timestamp",
            "sample_fraction",
            "sampled_rows",
            "model",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "train_time_sec",
        ],
    )

    save_single_csv(results_df, OUT_CSV)

 
    OUT_REPORT.write_text("".join(report_lines), encoding="utf-8")

    print("\nDONE ")
    print(f"Wrote: {OUT_CSV.resolve()}")
    print(f"Wrote: {OUT_REPORT.resolve()}")

    spark.stop()
