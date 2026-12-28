"""Build the submission report from recorded predictive maintenance experiment evidence."""

from __future__ import annotations

import argparse
from collections import Counter
from html import escape
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Table, TableStyle


BLUE = colors.HexColor("#153751")
TEAL = colors.HexColor("#006878")
MUTED = colors.HexColor("#455a6a")
GRID = colors.HexColor("#d9e5eb")
STYLE = {
    "section": ParagraphStyle("section", fontName="Helvetica-Bold", fontSize=10, leading=14,
                              textColor=TEAL, spaceAfter=7),
    "title": ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=31, leading=35,
                            textColor=BLUE, spaceAfter=12),
    "heading": ParagraphStyle("heading", fontName="Helvetica-Bold", fontSize=16, leading=21,
                              textColor=BLUE, spaceBefore=9, spaceAfter=7, keepWithNext=True),
    "body": ParagraphStyle("body", fontName="Helvetica", fontSize=10.4, leading=15.3,
                           textColor=BLUE, spaceAfter=9, alignment=TA_LEFT),
    "small": ParagraphStyle("small", fontName="Helvetica", fontSize=8.6, leading=12.0,
                            textColor=MUTED, spaceBefore=6, spaceAfter=9),
}
MODEL_NAMES = {
    "majority": "Majority baseline",
    "logistic_regression": "Logistic regression",
    "random_forest": "Random forest",
    "gradient_boosted_trees": "Gradient-boosted trees",
    "multilayer_perceptron": "Multilayer perceptron",
}
BENCHMARK_NAMES = {
    "baseline": "Baseline", "faster_trigger": "Faster trigger",
    "more_files": "More files", "parallel_scan": "Parallel scan",
}


def read(root: Path, relative: str) -> dict:
    return json.loads((root / "artifacts" / relative).read_text(encoding="utf-8"))


def table(rows, widths) -> Table:
    return Table(
        rows, colWidths=widths, hAlign="LEFT", repeatRows=1,
        style=TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), BLUE),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
            ("TEXTCOLOR", (0, 1), (-1, -1), BLUE),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#edf5f8")]),
            ("LINEBELOW", (0, -1), (-1, -1), 0.8, GRID),
            ("FONTSIZE", (0, 0), (-1, -1), 8.7),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ]),
    )


def figure(root: Path, name: str, max_width: float, max_height: float) -> Image:
    path = root / "visualizations" / f"{name}.png"
    width, height = ImageReader(str(path)).getSize()
    scale = min(max_width / width, max_height / height)
    result = Image(str(path), width * scale, height * scale)
    result.hAlign = "CENTER"
    return result


def footer(canvas, document) -> None:
    canvas.saveState()
    canvas.setStrokeColor(GRID)
    canvas.line(52, 40, 560, 40)
    canvas.setFillColor(MUTED)
    canvas.setFont("Helvetica", 8)
    canvas.drawString(52, 25, "PREDICTIVE MAINTENANCE  /  SCALABLE AND DISTRIBUTED SYSTEMS")
    canvas.drawRightString(560, 25, f"{document.page:02}")
    canvas.restoreState()


def build_report(root: Path, output: Path) -> None:
    provenance = read(root, "verification/dataset_provenance.json")
    ingestion = read(root, "verification/assigned_hdfs_ingestion.json")
    cluster = read(root, "verification/cluster_probe.json")
    replay = read(root, "verification/release_stream.json")
    split = read(root, "splits/manifest.json")
    evaluation = read(root, "evaluation/evaluation.json")
    stream_benchmark = read(root, "benchmarks/streaming.json")
    skew = read(root, "benchmarks/skew.json")
    chosen = evaluation["selected_candidate"]
    test = evaluation["test"][chosen]
    validation = evaluation["validation"][chosen]
    matrix = test["confusion_matrix"]
    budget = evaluation["max_validation_false_positive_rate"]
    model_version = evaluation["model_version"]
    if (
        replay["model_version"] != model_version
        or stream_benchmark["model_version"] != model_version
        or replay["threshold"] != evaluation["threshold"]
        or stream_benchmark["alert_threshold"] != evaluation["threshold"]
        or replay["threshold_policy_sha256"] != evaluation["threshold_policy_sha256"]
    ):
        raise ValueError("Deployment or benchmark evidence disagrees with the frozen evaluation policy.")

    story = []

    def add(text: str, style: str = "body") -> None:
        story.append(Paragraph(text, STYLE[style]))

    def page(section: str, title: str) -> None:
        if story:
            story.append(PageBreak())
        add(section, "section")
        add(title, "title")

    page("ASSIGNMENT REPORT", "Predictive maintenance with PySpark")
    add(
        f"The release scores the declared failure outcome for each equipment snapshot. "
        f"The selected model detected <b>{matrix[1][1]} of {test['positive']}</b> held-out failures and "
        f"produced {matrix[0][1]} false alerts. The checkpointed HDFS replay delivered "
        f"{replay['sink']['predictions']:,} unique predictions to the local operator view."
    )
    add("Dataset and target", "heading")
    add(
        f"The assigned Kaggle version {provenance['kaggle_version']} CSV has "
        f"{provenance['row_count']:,} rows and {provenance['label_counts']['1']:,} positives "
        f"({provenance['label_counts']['1'] / provenance['row_count']:.2%}). The published file "
        "matches the synthetic UCI AI4I data after normalizing the header encoding. Its row and product "
        "IDs do not identify histories for individual equipment. The model classifies the same-row "
        "label, and the replay clock measures delivery delay."
    )
    add("Source quality and storage", "heading")
    add(
        f"Spark checked the schema, units, plausible sensor ranges, duplicates, and null readings, "
        f"with source offsets for quarantine auditing. HDFS read-back verified "
        f"<b>{ingestion['clean_rows']:,} accepted</b> and <b>{ingestion['quarantine_rows']:,} quarantined</b> records. "
        f"The declared target disagreed with the combined failure-mode flags in "
        f"{ingestion['mode_positive_label_negative'] + ingestion['mode_negative_label_positive']} rows. "
        "The original target was retained and the five mode flags were excluded from model inputs."
    )
    story.append(figure(root, "data_quality", 508, 235))
    add(
        f'Assigned data: <link href="{escape(provenance["kaggle_url"])}" color="#006878">Machine Failure Predictions, v4</link>. '
        f'Generator context: <link href="{escape(provenance["uci_reference"]["url"])}" color="#006878">UCI AI4I</link>. '
        "Kaggle lists the license as unknown. The archive omits the source CSV.", "small",
    )

    page("MODEL DEVELOPMENT", "Design and evaluation")
    add(
        "The raw feature vector uses product type, air and process temperature, rotational speed, torque, "
        "and tool wear. The engineered variant adds process-minus-air temperature, rotational power "
        "(torque x rpm x 2 pi / 60), and the torque-wear interaction. Spark fits median imputation, "
        "category encoding, and scaling separately within each applicable training fold. Power, wear, "
        "and temperature interactions resemble the synthetic label rules, which can improve classification "
        "on this benchmark and limit external generalization."
    )
    rows = [["Split", "Snapshots", "Failure", "Failure prevalence"]]
    rows.extend([name.capitalize(), f"{part['rows']:,}", str(part["failure"]),
                 f"{part['failure_prevalence']:.2%}"] for name, part in split["splits"].items())
    story.append(table(rows, [172, 110, 105, 121]))
    add("Independent holdout and alert selection", "heading")
    add(
        f"The development run compared {len(evaluation['cross_validation'])} configurations over "
        f"{split['num_folds']} deterministic class-stratified training folds. It chose the best average "
        "precision in each model family on out-of-fold scores. The validation split chose the deployable "
        "winner by average precision and calibrated the alert threshold before the holdout was scored. "
        f"The inclusive score cutoff was <b>{evaluation['threshold']:.6f}</b>. "
        f"The observed validation false-positive rate was {validation['false_positive_rate']:.2%} "
        f"under the {budget:.0%} demonstration budget."
    )
    rows = [["Model", "CV AP", "Test AP", "ROC AUC", "Accuracy", "Precision", "Recall", "F1"]]
    for row in evaluation["test"].values():
        candidate = evaluation["family_candidates"][row["family"]]
        cv = evaluation["cross_validation"][candidate]
        rows.append([
            MODEL_NAMES[row["family"]], f"{cv['mean_pr_auc']:.3f}",
            *(f"{row[key]:.3f}" for key in ("pr_auc", "roc_auc", "accuracy", "precision", "recall", "f1")),
        ])
    story.append(table(rows, [119, 53, 55, 61, 56, 62, 52, 50]))
    add(
        f"Selected model: {escape(model_version)}. Its mean training-fold AP was "
        f"{evaluation['cross_validation'][chosen]['mean_pr_auc']:.3f} with sample SD "
        f"{evaluation['cross_validation'][chosen]['sd_pr_auc']:.3f}. AP is the stepwise "
        "precision-recall area. Precision, recall, and F1 are for the failure class.", "small",
    )

    page("HOLDOUT RESULTS", "Detection and alert trade-offs")
    add(
        f"The chosen model produced {test['pr_auc']:.3f} holdout average precision and {test['roc_auc']:.3f} "
        f"ROC AUC. It flagged {matrix[1][1]} true failures and {matrix[0][1]} non-failures, while "
        f"{matrix[1][0]} failures were missed. The observed holdout FPR of {test['false_positive_rate']:.2%} "
        f"exceeded the {budget:.0%} validation budget. Reported results retain the frozen policy."
    )
    story.append(figure(root, "precision_recall", 508, 212))
    story.append(figure(root, "threshold_analysis", 508, 223))
    add(
        "The majority reference attains high accuracy because failures are rare. The precision-recall "
        "comparison and confusion matrix show the detection trade-off. The submission includes the "
        "full ROC curve, confusion matrix, and model comparison figures.", "small",
    )

    page("DISTRIBUTED EXECUTION", "HDFS, replay, and recovery")
    add(
        "The batch pipeline reads typed snapshots, publishes audit and clean Parquet, and saves a "
        "versioned Spark pipeline and alert policy. Structured Streaming reads complete, typed JSON "
        "files from HDFS. Workers score each admitted file. The supervised driver commits "
        "predictions and notifications to a durable SQLite inbox keyed by event ID and model version."
    )
    add("Verified execution", "heading")
    topology = ", ".join(
        f"executor {item['executor_id']} ({item['completed_tasks']} tasks)"
        for item in cluster["participating_executors"]
    )
    add(
        f"A separate single-host standalone probe wrote and read back {cluster['read_rows']:,} "
        f"rows on HDFS using {escape(topology)}. HDFS ran one NameNode and one DataNode. The HDFS "
        f"Parquet path for the actual dataset was verified independently with all {ingestion['clean_rows']:,} records."
    )
    rows = [
        ["Release replay check", "Recorded outcome"],
        ["Published inputs including duplicate", f"{replay['processed_input_rows_including_duplicate']:,}"],
        ["Unique committed scores", f"{replay['sink']['predictions']:,}"],
        ["Notifications created", f"{replay['sink']['alerts']:,}"],
        ["Maximum batch/stream score difference", f"{replay['batch_stream_max_absolute_probability_delta']:g}"],
        ["Same query identity after checkpoint restart", str(replay["same_checkpoint_query_identity"])],
        ["Acknowledgement retained after duplicate", str(replay["acknowledgement_preserved_after_duplicate"])],
        ["Dashboard HTTP acknowledgement verified", str(replay["dashboard_http_verified"])],
    ]
    story.append(table(rows, [307, 201]))
    add("Operating scope", "heading")
    add(
        "The dashboard displays simulated event time separately from processing time. SQLite is a "
        "single-driver demonstration sink. Back up its database with the matching checkpoint and keep "
        "the model and threshold version paired. Track sensor drift and missingness, label incoming "
        "outcomes when possible, retrain after sufficient feedback, and verify a replacement policy "
        "before promotion. Preserve the previous bundle and checkpoint state for rollback."
    )

    page("PERFORMANCE", "Measured tuning results")
    summary = stream_benchmark["summary"]
    baseline = summary["baseline"]
    best_name = min(summary, key=lambda key: summary[key]["latency_p95_ms"])
    best = summary[best_name]
    best_label = BENCHMARK_NAMES[best_name]
    add(
        f"On a {stream_benchmark['execution_topology']} Spark standalone configuration with HDFS, "
        "each arm reused the same held-out observations, frozen model, source schedule, and storage. "
        "Each query warmed up before measurement. Times are measured from complete file publication "
        "to durable sink commit. Each summary shows the median of repeated run measurements."
    )
    rows = [["Setting", "Run count", "p50 ms", "p95 ms", "Rows/s", "Peak backlog", "Drain ms"]]
    for name, arm in summary.items():
        rows.append([
            BENCHMARK_NAMES[name], str(arm["repetitions"]), f"{arm['latency_p50_ms']:.0f}",
            f"{arm['latency_p95_ms']:.0f}", f"{arm['sustained_rows_per_second']:.1f}",
            f"{arm['peak_backlog_rows']:.0f}", f"{arm['drain_after_last_publish_ms']:.0f}",
        ])
    story.append(table(rows, [110, 66, 62, 62, 62, 84, 62]))
    task_counts = Counter()
    for run in stream_benchmark["runs"]:
        task_counts.update(run["stream_task_summary"]["executor_completed_tasks"])
    task_text = ", ".join(f"{number}: {count:,}" for number, count in sorted(task_counts.items()))
    add(
        f"{best_label} had the lowest median p95 ({best['latency_p95_ms']:.0f} ms, versus "
        f"{baseline['latency_p95_ms']:.0f} ms for the baseline) with a {best['setting']['trigger_ms']} ms trigger "
        f"and up to {best['setting']['max_files_per_trigger']} files per trigger. The faster trigger alone "
        "raised p95 on this run. Query-specific completed task counts "
        f"across runs by executor were {escape(task_text)}. The run evidence preserves Spark input and "
        "processing rates and micro-batch duration per repetition.", "small",
    )
    story.append(figure(root, "performance_comparison", 508, 218))
    before, after = (skew["summary"][key] for key in ("unsalted", "salted"))
    add("Separate skew experiment", "heading")
    add(
        f"On {skew['rows']:,} synthetic rows in a local sort-merge join, salting changed the largest "
        f"partition from {before['median_largest_partition_share']:.2%} to "
        f"{after['median_largest_partition_share']:.2%} of rows across {skew['repetitions']} runs, "
        f"and median wall time changed from {before['median_wall_ms']:.1f} to {after['median_wall_ms']:.1f} ms. "
        "Per-key counts and checksums matched. This distinguishes improved distribution from elapsed-time gain."
    )
    add(
        "Reproduction: use the provided notebook, operator runbook, and the JSON evidence under "
        "artifacts/verification, artifacts/evaluation, and artifacts/benchmarks. The benchmark "
        "describes this single-host workload. Results do not establish multi-machine scaling or operational "
        "reliability in a real maintenance deployment.", "small",
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(output), pagesize=(612, 792), leftMargin=52, rightMargin=52,
        topMargin=49, bottomMargin=55, title="Predictive Maintenance with PySpark",
        author="Scalable and Distributed Systems Project Team",
    )
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("report.pdf"))
    args = parser.parse_args()
    build_report(Path.cwd(), args.output)


if __name__ == "__main__":
    main()
