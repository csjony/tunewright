"""Spark job: raw helpdesk export (JSON lines) to clean, deduplicated, split Parquet.

Steps: read with an explicit schema, clean text with the shared rules, map
messy labels to the five known categories, drop unusable rows, drop repeat
submissions (keeping the earliest), and split train / validation / test by a
hash of the cleaned text, so the same text can never land in two splits.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from pyspark.sql import Column, DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql import types as T

from tunewright.text import CLEAN_RULES, LABEL_ALIASES, MIN_TEXT_CHARS

RAW_SCHEMA = T.StructType(
    [
        T.StructField("ticket_id", T.StringType()),
        T.StructField("created_at", T.StringType()),
        T.StructField("channel", T.StringType()),
        T.StructField("subject", T.StringType()),
        T.StructField("body", T.StringType()),
        T.StructField("category", T.StringType()),
    ]
)


@dataclass(frozen=True)
class SplitRatios:
    train: int = 80
    validation: int = 10  # the rest of 100 is test

    def __post_init__(self) -> None:
        if self.train <= 0 or self.validation <= 0 or self.train + self.validation >= 100:
            raise ValueError("split percentages must be positive and leave room for test")


def spark_session(app_name: str = "tunewright-etl") -> SparkSession:
    return (
        SparkSession.builder.appName(app_name)
        .master("local[*]")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )


def clean_col(col: Column) -> Column:
    out = F.lower(F.coalesce(col, F.lit("")))
    for pattern, replacement in CLEAN_RULES:
        out = F.regexp_replace(out, pattern, replacement)
    return F.trim(out)


def _label_map() -> Column:
    pairs: list[Column] = []
    for alias, label in LABEL_ALIASES.items():
        pairs += [F.lit(alias), F.lit(label)]
    return F.create_map(*pairs)


def transform(raw: DataFrame, ratios: SplitRatios = SplitRatios()) -> tuple[DataFrame, dict[str, int]]:
    """Return the clean frame and a count of rows dropped per reason."""
    total = raw.count()
    joined = F.concat_ws(" . ", F.coalesce(F.col("subject"), F.lit("")), F.coalesce(F.col("body"), F.lit("")))
    df = (
        raw.withColumn("text", F.regexp_replace(clean_col(joined), r"^[ .]+|[ .]+$", ""))
        .withColumn("label", _label_map()[F.lower(F.trim(F.col("category")))])
        .withColumn("created_at", F.try_to_timestamp("created_at"))  # a bad date is no reason to stop
        .cache()
    )

    no_label = df.filter(F.col("label").isNull())
    df = df.filter(F.col("label").isNotNull())
    dropped_no_label = no_label.count()

    too_short = df.filter(F.length("text") < MIN_TEXT_CHARS).count()
    df = df.filter(F.length("text") >= MIN_TEXT_CHARS)

    # The same text sent twice is one ticket; keep the first one we received.
    window = Window.partitionBy("text").orderBy(F.col("created_at").asc_nulls_last(), "ticket_id")
    ranked = df.withColumn("_rank", F.row_number().over(window))
    duplicates = ranked.filter(F.col("_rank") > 1).count()
    df = ranked.filter(F.col("_rank") == 1).drop("_rank")

    bucket = F.pmod(F.xxhash64("text"), F.lit(100))
    df = df.withColumn(
        "split",
        F.when(bucket < ratios.train, "train")
        .when(bucket < ratios.train + ratios.validation, "validation")
        .otherwise("test"),
    ).select("ticket_id", "created_at", "channel", "text", "label", "split")

    stats = {
        "input_rows": total,
        "dropped_unknown_label": dropped_no_label,
        "dropped_too_short": too_short,
        "dropped_duplicates": duplicates,
    }
    stats["output_rows"] = total - dropped_no_label - too_short - duplicates
    return df, stats


def run(input_path: str | Path, output_dir: str | Path, spark: SparkSession | None = None) -> dict[str, int]:
    spark = spark or spark_session()
    output = Path(output_dir)
    raw = spark.read.schema(RAW_SCHEMA).json(str(input_path))
    df, stats = transform(raw)
    df.repartition(1).write.mode("overwrite").partitionBy("split").parquet(str(output / "tickets"))
    for row in df.groupBy("split").count().collect():
        stats[f"rows_{row['split']}"] = int(row["count"])
    output.mkdir(parents=True, exist_ok=True)
    (output / "etl_stats.json").write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n")
    return stats
