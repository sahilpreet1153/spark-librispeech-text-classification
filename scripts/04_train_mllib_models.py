

from __future__ import annotations
from pathlib import Path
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
OUT_MODELS = Path("models")
LOG_PATH = Path("logs/train_report.txt")


TRAIN_SAMPLE_FRAC = 0.002    
MAX_ROWS_CAP = 300_000       
VOCAB_SIZE = 50_000         
MIN_DF = 5.0                 
SHUFFLE_PARTS = 16


def build_spark() -> SparkSession:
    return (
        SparkSession.builder
        .appName("LibriSpeechLM_Train4Models_UltraSafe_OneVsRestSVC")
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", str(SHUFFLE_PARTS))
        .config("spark.default.parallelism", str(SHUFFLE_PARTS))
        .config("spark.sql.adaptive.enabled", "true")
        .getOrCreate()
    )

def ensure_dirs():
    OUT_TABLEAU.mkdir(parents=True, exist_ok=True)
    OUT_MODELS.mkdir(parents=True, exist_ok=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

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
    Writes a single CSV file for Tableau (not a folder).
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

    base = (
        spark.read.parquet(DATA_PATH)
        .select("text", "label")
        .filter(F.col("text").isNotNull())
        .filter(F.length("text") > 0)
   
        .withColumn("label", F.col("label").cast("double"))
    )

  
    sampled = base.sample(False, TRAIN_SAMPLE_FRAC, seed=42).limit(MAX_ROWS_CAP)

 
    sampled_count = sampled.count()
    label_dist = sampled.groupBy("label").count().orderBy("label").collect()


    train_df, val_df, test_df = sampled.randomSplit([0.8, 0.1, 0.1], seed=42)

  
    tokenizer = RegexTokenizer(inputCol="text", outputCol="tokens", pattern=r"\s+")
    remover = StopWordsRemover(inputCol="tokens", outputCol="filtered")
    cv = CountVectorizer(
        inputCol="filtered",
        outputCol="features",
        vocabSize=VOCAB_SIZE,
        minDF=MIN_DF
    )

 
    ovr_svc = OneVsRest(
        classifier=LinearSVC(featuresCol="features", labelCol="label", maxIter=15, regParam=0.1),
        featuresCol="features",
        labelCol="label"
    )

    models = [
        ("LogReg", LogisticRegression(featuresCol="features", labelCol="label", maxIter=15, regParam=0.1)),
        ("NaiveBayes", NaiveBayes(featuresCol="features", labelCol="label", smoothing=1.0)),
        ("OneVsRest_LinearSVC", ovr_svc),
        ("RandomForest", RandomForestClassifier(featuresCol="features", labelCol="label", numTrees=20, maxDepth=7)),
    ]

    metrics_rows = []
    cm_all = None

    for name, clf in models:
        print(f"\nTraining model: {name}")
        t0 = time.time()

        pipe = Pipeline(stages=[tokenizer, remover, cv, clf])
        fitted = pipe.fit(train_df)

        train_time = time.time() - t0

        pred = fitted.transform(test_df).select("label", "prediction")

        acc, f1, prec, rec = multiclass_metrics(pred)
        metrics_rows.append((name, acc, prec, rec, f1, train_time))

        cm = pred.groupBy("label", "prediction").count().withColumn("model", F.lit(name))
        cm_all = cm if cm_all is None else cm_all.unionByName(cm)

        fitted.write().overwrite().save(str(OUT_MODELS / name))

        print(f"[{name}] Acc={acc:.4f} F1={f1:.4f} Prec={prec:.4f} Rec={rec:.4f} TrainSec={train_time:.2f}")

    metrics_df = spark.createDataFrame(
        metrics_rows,
        ["model", "accuracy", "precision", "recall", "f1", "train_time_sec"]
    )

    save_single_csv(metrics_df, OUT_TABLEAU / "model_metrics_final.csv")
    save_single_csv(cm_all.select("model", "label", "prediction", "count"), OUT_TABLEAU / "confusion_matrix_long_final.csv")

  
    with LOG_PATH.open("w", encoding="utf-8") as f:
        f.write("Training Report (UltraSafe + OneVsRest LinearSVC)\n")
        f.write("===============================================\n\n")
        f.write(f"Input Parquet: {Path(DATA_PATH).resolve()}\n")
        f.write(f"Sample fraction: {TRAIN_SAMPLE_FRAC}\n")
        f.write(f"Row cap: {MAX_ROWS_CAP}\n")
        f.write(f"Sampled rows used: {sampled_count}\n")
        f.write(f"CountVectorizer vocabSize: {VOCAB_SIZE}\n")
        f.write(f"CountVectorizer minDF: {MIN_DF}\n")
        f.write(f"Shuffle partitions: {SHUFFLE_PARTS}\n\n")
        f.write("Sample label distribution:\n")
        for r in label_dist:
            f.write(f"  label={r['label']} count={r['count']}\n")
        f.write("\nOutputs:\n")
        f.write(f"- {(OUT_TABLEAU / 'model_metrics_final.csv').resolve()}\n")
        f.write(f"- {(OUT_TABLEAU / 'confusion_matrix_long_final.csv').resolve()}\n")
        f.write(f"- Models: {OUT_MODELS.resolve()}\n")

    print("\nWROTE:")
    print("- data/tableau/model_metrics_final.csv")
    print("- data/tableau/confusion_matrix_long_final.csv")
    print("- logs/train_report.txt")
    print("- models/")

    spark.stop()