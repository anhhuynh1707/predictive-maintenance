"""Snapshot CSV validation and aggregate data-quality evidence."""

from __future__ import annotations

from functools import reduce
from operator import and_

from pyspark.sql import DataFrame, Window, functions as F
from pyspark.sql.types import LongType, StringType, StructField, StructType


RAW_FIELDS = {
    "UDI": "source_udi",
    "Product ID": "product_id",
    "Type": "product_type",
    "Air temperature [K]": "air_temperature_k",
    "Process temperature [K]": "process_temperature_k",
    "Rotational speed [rpm]": "rotational_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
    "Machine failure": "label",
    "TWF": "twf",
    "HDF": "hdf",
    "PWF": "pwf",
    "OSF": "osf",
    "RNF": "rnf",
}
SENSOR_TYPES = {
    "product_type": "string",
    "air_temperature_k": "double",
    "process_temperature_k": "double",
    "rotational_speed_rpm": "int",
    "torque_nm": "double",
    "tool_wear_min": "int",
}
MODE_FIELDS = ("twf", "hdf", "pwf", "osf", "rnf")
CLEAN_FIELDS = ("event_id", "source_udi", "product_id", "label", *SENSOR_TYPES)
RAW_SCHEMA = StructType(
    [
        StructField("source_uri", StringType(), False),
        StructField("source_offset", LongType(), False),
        StructField("raw_csv", StringType(), False),
        StructField("parse_error", StringType(), True),
        *(StructField(f"raw_{field}", StringType(), True) for field in RAW_FIELDS.values()),
    ]
)


def assess_snapshots(raw: DataFrame) -> DataFrame:
    """Normalize a physical snapshot row, validate it, and reconcile repeated UDI."""
    parsed_text = {
        field: F.when(F.trim(F.col(f"raw_{field}")) != "", F.trim(F.col(f"raw_{field}")))
        for field in RAW_FIELDS.values()
    }
    typed = raw.withColumns({f"raw_{field}": value for field, value in parsed_text.items()})
    type_map = {
        "source_udi": "int",
        "product_id": "string",
        "label": "double",
        **SENSOR_TYPES,
        **dict.fromkeys(MODE_FIELDS, "int"),
    }
    typed = typed.withColumns(
        {field: F.expr(f"try_cast(raw_{field} AS {dtype})") for field, dtype in type_map.items()}
    ).withColumn("event_id", F.concat(F.lit("kaggle-v4:"), F.col("source_udi")))

    numeric_sensors = tuple(field for field, dtype in SENSOR_TYPES.items() if dtype != "string")
    invalid_numeric = [
        F.when(
            F.col(f"raw_{field}").isNotNull()
            & (
                F.col(field).isNull()
                | F.isnan(F.col(field))
                | (F.abs(F.col(field)) == float("inf"))
                | (F.col(field) < 0)
                | (F.lit(field.endswith("_k")) & (F.col(field) == 0))
            ),
            F.lit(f"invalid_{field}"),
        )
        for field in numeric_sensors
    ]
    rules = [
        F.col("parse_error"),
        F.when(F.col("source_udi").isNull() | (F.col("source_udi") <= 0), "invalid_udi"),
        F.when(F.col("product_id").isNull(), "missing_product_id"),
        F.when(F.col("label").isNull() | ~F.col("label").isin(0, 1), "invalid_label"),
        F.when(
            F.col("product_type").isNotNull() & ~F.col("product_type").isin("H", "L", "M"),
            "invalid_product_type",
        ),
        F.when(reduce(and_, (F.col(f"raw_{c}").isNull() for c in numeric_sensors)), "no_sensor_readings"),
        *invalid_numeric,
    ]
    assessed = typed.withColumn(
        "validation_errors",
        F.when(F.col("parse_error").isNotNull(), F.array("parse_error")).otherwise(
            F.filter(F.array(*rules), lambda reason: reason.isNotNull())
        ),
    )
    invalid = assessed.where(F.size("validation_errors") > 0).withColumn("disposition", F.lit("invalid"))
    valid = assessed.where(F.size("validation_errors") == 0)
    by_id = Window.partitionBy("source_udi")
    ordered = by_id.orderBy("source_uri", "source_offset")
    signature = F.to_json(
        F.struct("product_id", "label", *SENSOR_TYPES, *(f"raw_{c}" for c in MODE_FIELDS)),
        {"ignoreNullFields": "false"},
    )
    classified = (
        valid.withColumn("signature", signature)
        .withColumn(
            "disposition",
            F.when(F.min("signature").over(by_id) != F.max("signature").over(by_id), "conflicting_udi")
            .when(F.row_number().over(ordered) > 1, "exact_duplicate")
            .otherwise("accepted"),
        )
        .withColumn(
            "validation_errors",
            F.when(F.col("disposition") != "accepted", F.array("disposition")).otherwise(
                F.col("validation_errors")
            ),
        )
        .drop("signature")
    )
    return classified.unionByName(invalid)


def summarize_snapshots(assessed: DataFrame) -> dict:
    """Collect only aggregate audit results from the Spark job."""
    parsed = F.col("parse_error").isNull()
    accepted = F.col("disposition") == "accepted"
    valid_modes = reduce(
        and_, (F.coalesce(F.col(field).isin(0, 1), F.lit(False)) for field in MODE_FIELDS)
    )
    any_mode = F.greatest(*MODE_FIELDS) == 1

    def count_if(condition, name):
        return F.count(F.when(condition, 1)).alias(name)

    def label_count(condition, label, name):
        return count_if(condition & (F.col("label") == label), name)

    aggregate = assessed.agg(
        F.count("*").alias("source_rows"),
        count_if(F.col("parse_error").isNotNull(), "malformed_csv_rows"),
        count_if(F.col("disposition") == "invalid", "invalid_rows"),
        count_if(F.col("disposition") == "conflicting_udi", "conflicting_udi_rows"),
        count_if(F.col("disposition") == "exact_duplicate", "exact_duplicate_rows"),
        count_if(accepted, "clean_rows"),
        label_count(parsed, 0, "source_non_failures"),
        label_count(parsed, 1, "source_failures"),
        label_count(accepted, 0, "clean_non_failures"),
        label_count(accepted, 1, "clean_failures"),
        label_count(parsed & valid_modes & any_mode, 0, "mode_positive_label_negative"),
        label_count(parsed & valid_modes & ~any_mode, 1, "mode_negative_label_positive"),
        count_if(parsed & ~valid_modes, "incomplete_failure_mode_rows"),
        *(count_if(parsed & F.col(f"raw_{field}").isNull(), f"blank_{field}") for field in RAW_FIELDS.values()),
        *(count_if(accepted & F.col(field).isNull(), f"clean_null_{field}") for field in SENSOR_TYPES),
        *(
            fn(F.when(accepted, F.col(field))).alias(f"{label}_{field}")
            for field in SENSOR_TYPES
            if field != "product_type"
            for label, fn in (("min", F.min), ("max", F.max))
        ),
    ).first().asDict()
    reasons = (
        assessed.select(F.explode("validation_errors").alias("reason"))
        .groupBy("reason")
        .count()
        .orderBy("reason")
        .collect()
    )
    type_labels = (
        assessed.where(accepted)
        .groupBy("product_type", "label")
        .count()
        .orderBy("product_type", "label")
        .collect()
    )
    quarantine_count = sum(aggregate[key] for key in ("invalid_rows", "conflicting_udi_rows", "exact_duplicate_rows"))
    return {
        "source_rows": aggregate["source_rows"],
        "clean_rows": aggregate["clean_rows"],
        "quarantine_rows": quarantine_count,
        "row_counts_reconciled": aggregate["source_rows"] == aggregate["clean_rows"] + quarantine_count,
        "malformed_csv_rows": aggregate["malformed_csv_rows"],
        "invalid_rows": aggregate["invalid_rows"],
        "conflicting_udi_rows": aggregate["conflicting_udi_rows"],
        "exact_duplicate_rows": aggregate["exact_duplicate_rows"],
        "source_label_counts": {"0": aggregate["source_non_failures"], "1": aggregate["source_failures"]},
        "clean_label_counts": {"0": aggregate["clean_non_failures"], "1": aggregate["clean_failures"]},
        "mode_positive_label_negative": aggregate["mode_positive_label_negative"],
        "mode_negative_label_positive": aggregate["mode_negative_label_positive"],
        "incomplete_failure_mode_rows": aggregate["incomplete_failure_mode_rows"],
        "source_blank_by_field": {field: aggregate[f"blank_{field}"] for field in RAW_FIELDS.values()},
        "clean_null_by_sensor": {field: aggregate[f"clean_null_{field}"] for field in SENSOR_TYPES},
        "clean_sensor_ranges": {
            field: [aggregate[f"min_{field}"], aggregate[f"max_{field}"]]
            for field in SENSOR_TYPES
            if field != "product_type"
        },
        "quarantine_reasons": {row["reason"]: row["count"] for row in reasons},
        "clean_labels_by_type": [row.asDict() for row in type_labels],
    }


def plot_quality(summary: dict, destination) -> None:
    """Plot class counts and rejections from the executed Spark audit."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows_by_type = summary["clean_labels_by_type"]
    grades = sorted({row["product_type"] or "Missing" for row in rows_by_type})
    counts = {(row["product_type"] or "Missing", row["label"]): row["count"] for row in rows_by_type}
    labels = ["Clean", "Invalid", "Duplicate", "Conflicting UDI"]
    totals = [
        summary["clean_rows"],
        summary["invalid_rows"],
        summary["exact_duplicate_rows"],
        summary["conflicting_udi_rows"],
    ]
    figure, (classes, disposition) = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    points = list(range(len(grades)))
    classes.bar([point - 0.18 for point in points], [counts.get((g, 0), 0) for g in grades], 0.36, label="No failure", color="#197278")
    classes.bar([point + 0.18 for point in points], [counts.get((g, 1), 0) for g in grades], 0.36, label="Failure", color="#CB583E")
    classes.set_xticks(points, grades)
    classes.set_yscale("log")
    classes.set(xlabel="Product type", ylabel="Records (log scale)", title="Class balance by product type")
    classes.legend()
    disposition.barh(labels[::-1], totals[::-1], color=["#929BAA"] * 3 + ["#197278"])
    disposition.bar_label(disposition.containers[0], padding=4, fmt="%d")
    disposition.set_xlim(0, max(totals + [1]) * 1.2)
    disposition.set(xlabel="Records", title="Raw-to-clean reconciliation")
    figure.savefig(destination, dpi=160)
    plt.close(figure)
