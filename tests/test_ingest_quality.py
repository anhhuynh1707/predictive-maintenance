"""Regression coverage for snapshot cleaning and transactional Parquet publication."""

from pathlib import Path

import pytest
from pyspark.sql import SparkSession

from deployment.data_quality import CLEAN_FIELDS, RAW_FIELDS
from deployment.ingest import ingest_dataset, read_snapshot_csv
from deployment.platform_utils import configure_spark_environment
from deployment.storage import quarantine_uri, read_clean


@pytest.fixture(scope="module")
def spark():
    configure_spark_environment()
    session = (
        SparkSession.builder.master("local[2]")
        .appName("predictive-maintenance-ingestion-tests")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    session.sparkContext.setLogLevel("ERROR")
    try:
        yield session
    finally:
        session.stop()


def snapshot(udi, torque="41", air="297.6", label=0):
    return f"{udi},L{udi},L,{air},307.2,1600,{torque},4,{label},0,0,0,0,0"


def write_fixture(path: Path, rows: list[str]) -> None:
    path.write_bytes(("\ufeff" + "\r\n".join([",".join(RAW_FIELDS), *rows]) + "\r\n").encode("utf-8"))


def test_duplicates_invalid_rows_and_parquet_read_back(spark, tmp_path):
    source = tmp_path / "synthetic fixtures.csv"
    rows = [
        snapshot(1),
        snapshot(1),
        snapshot(2),
        snapshot(2, torque="50"),
        snapshot(3, air="", label=1),
        snapshot(4, air="-10"),
        snapshot(5) + ",extra",
        snapshot(6, torque="inf"),
        '7,"unterminated',
    ]
    write_fixture(source, rows)
    destination = tmp_path / "processed"
    report = ingest_dataset(spark, source, destination, tmp_path / "audit")

    assert report["source_rows"] == 9
    assert report["clean_rows"] == 2
    assert report["quarantine_rows"] == 7
    assert report["row_counts_reconciled"]
    assert report["malformed_csv_rows"] == 2
    assert report["exact_duplicate_rows"] == 1
    assert report["conflicting_udi_rows"] == 2
    assert report["clean_null_by_sensor"]["air_temperature_k"] == 1
    assert report["mode_negative_label_positive"] == 1
    assert report["storage"]["read_back_verified"]

    clean = read_clean(spark, destination)
    assert clean.columns == list(CLEAN_FIELDS)
    assert [row["event_id"] for row in clean.orderBy("source_udi").collect()] == ["kaggle-v4:1", "kaggle-v4:3"]
    rejected = spark.read.parquet(quarantine_uri(destination)).orderBy("source_offset").collect()
    assert len({row["source_offset"] for row in rejected}) == 7
    assert rejected[0]["raw_csv"] == snapshot(1)
    assert rejected[0]["validation_errors"] == ["exact_duplicate"]
    assert rejected[-1]["validation_errors"] == ["invalid_csv_syntax"]

    with pytest.raises(FileExistsError, match="new ingestion destination"):
        ingest_dataset(spark, source, destination, tmp_path / "repeated")
    assert read_clean(spark, destination).count() == 2


def test_rejects_misaligned_headers(spark, tmp_path):
    path = tmp_path / "invalid.csv"
    path.write_text("Product ID,UDI\nL1,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected CSV header"):
        read_snapshot_csv(spark, path)
