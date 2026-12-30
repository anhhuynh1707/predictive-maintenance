import pytest

from deployment.feature_ablation import (
    ABLATION_CANDIDATES, DERIVED_DEFINITIONS, cohort_hash, evaluate_development_scores,
    validate_scored_rows,
)
from deployment.features import DERIVED_INPUTS, FEATURE_INPUTS, FEATURE_SETS, selected_numeric_inputs


def test_feature_ablations_preserve_the_original_sets_and_isolate_one_new_dimension():
    raw = FEATURE_INPUTS[1:]
    assert selected_numeric_inputs("raw") == raw
    assert selected_numeric_inputs("engineered") == (*raw, *DERIVED_INPUTS)
    assert len(FEATURE_SETS) == 5
    for derived in DERIVED_INPUTS:
        assert selected_numeric_inputs(f"raw_plus_{derived}") == (*raw, derived)
    assert {item.candidate_id for item in ABLATION_CANDIDATES} == set(FEATURE_SETS)
    assert {(item.family, item.weighted, item.scale) for item in ABLATION_CANDIDATES} == {
        ("gradient_boosted_trees", True, False)
    }
    assert {item["unit"] for item in DERIVED_DEFINITIONS.values()} == {"K", "W", "N·m·min"}
    with pytest.raises(ValueError):
        selected_numeric_inputs("label")


def fixture_predictions():
    train = {"t0": (0, 0), "t1": (1, 0), "t2": (0, 1), "t3": (1, 1)}
    validation = {"v0": (0, None), "v1": (1, None)}
    oof = [
        {"event_id": "t0", "label": 0, "fold": 0, "probability": 0.4},
        {"event_id": "t1", "label": 1, "fold": 0, "probability": 0.8},
        {"event_id": "t2", "label": 0, "fold": 1, "probability": 0.1},
        {"event_id": "t3", "label": 1, "fold": 1, "probability": 0.6},
    ]
    # Validation score distribution differs: the test asserts no retuning to it.
    val = [
        {"event_id": "v0", "label": 0, "probability": 0.65},
        {"event_id": "v1", "label": 1, "probability": 0.5},
    ]
    return train, validation, oof, val


def test_freeze_policy_from_oof_only_and_report_validation_workload():
    train, validation, oof, val = fixture_predictions()
    result = evaluate_development_scores(oof, val, train, validation)
    assert result["threshold"] == 0.6
    assert result["mean_fold_average_precision"] == 1.0
    assert result["pooled_oof"]["false_positive_rate"] == 0
    assert result["pooled_oof"]["recall"] == 1
    assert result["validation"]["false_positive"] == 1
    assert result["validation"]["false_negative"] == 1
    assert result["validation"]["false_alerts_per_1000"] == 500
    assert result["validation"]["confusion_matrix"] == [[0, 1], [1, 0]]


@pytest.mark.parametrize("kind", ["overlap", "missing", "duplicate", "relabel", "different_fold", "nan"])
def test_reject_invalid_experiment_membership_and_scores(kind):
    train, validation, oof, val = fixture_predictions()
    if kind == "overlap":
        validation["t0"] = (0, None)
    elif kind == "missing":
        oof.pop()
    elif kind == "duplicate":
        oof.append(oof[0].copy())
    elif kind == "relabel":
        oof[0]["label"] = 1
    elif kind == "different_fold":
        oof[0]["fold"] = 1
    elif kind == "nan":
        oof[0]["probability"] = float("nan")
    with pytest.raises(ValueError):
        evaluate_development_scores(oof, val, train, validation)


def test_cohort_hash_order_independent_but_sensitive_to_labels_and_folds():
    train, _, oof, _ = fixture_predictions()
    assert cohort_hash(train) == cohort_hash(dict(reversed(list(train.items()))))
    modified = dict(train, t0=(0, 1))
    assert cohort_hash(modified) != cohort_hash(train)
    assert set(validate_scored_rows(oof, train, with_folds=True)) == set(train)


def test_sampling_does_not_change_preprocessor_fit_population(monkeypatch):
    from unittest.mock import Mock, MagicMock

    import deployment.feature_ablation as ablation
    from deployment.models import Candidate

    original, sampled, selected, transformed = (MagicMock(name=name) for name in (
        "original", "sampled", "selected", "transformed",
    ))
    sampled.select.return_value = selected
    selected.persist.return_value = selected
    selected.alias.return_value.join.return_value.limit.return_value.count.return_value = 0
    selected.count.return_value = 6
    transformed.select.return_value = transformed
    transformed.persist.return_value = transformed

    preprocessor = Mock(stages=["fitted-preprocessor"])
    preprocessor.transform.return_value = transformed
    pipeline = Mock()
    pipeline.fit.return_value = preprocessor
    monkeypatch.setattr(ablation, "Pipeline", Mock(return_value=pipeline))
    monkeypatch.setattr(ablation, "PipelineModel", Mock(return_value="combined-model"))
    monkeypatch.setattr(ablation, "feature_stages", Mock(return_value=["unfitted-preprocessor"]))
    monkeypatch.setattr(ablation, "F", MagicMock())
    monkeypatch.setattr(ablation, "_binary_class_counts", Mock(return_value=(3, 3)))

    estimator = Mock()
    estimator.fit.return_value = "fitted-classifier"
    monkeypatch.setattr(ablation, "build_classifier", Mock(return_value=(estimator, {"seed": 42})))
    sampler = Mock(return_value=(sampled, {"method": "oversampling"}))

    candidate = Candidate("oversampled", "gradient_boosted_trees", "engineered")
    model, _, metadata = ablation._fit_one(original, candidate, (3, 1), 42, 0, sampler)

    pipeline.fit.assert_called_once_with(original)
    sampler.assert_called_once_with(original, candidate, 42, 0)
    preprocessor.transform.assert_called_once_with(selected)
    estimator.fit.assert_called_once_with(transformed)
    ablation.PipelineModel.assert_called_once_with(stages=["fitted-preprocessor", "fitted-classifier"])
    assert model == "combined-model"
    assert metadata["before"] == {"non_failure": 3, "failure": 1}
    assert metadata["after"] == {"non_failure": 3, "failure": 3}
    assert metadata["preprocessing_fit_on"] == "original_unsampled_fitting_subset"


@pytest.mark.parametrize("valid", [True, False])
def test_shared_runner_audits_exact_rows_before_any_fitting(tmp_path, monkeypatch, valid):
    from unittest.mock import Mock, MagicMock

    import deployment.feature_ablation as ablation

    raw_path = tmp_path / "raw.csv"
    train_rows = [{"event_id": "train", "torque_nm": 42.0}]
    val_rows = [{"event_id": "validation", "torque_nm": 43.0}]
    assignments = [{"event_id": "train"}, {"event_id": "validation"}, {"event_id": "test"}]

    def df(rows):
        result = MagicMock()
        result.collect.return_value = [Mock(asDict=Mock(return_value=row)) for row in rows]
        return result

    training_raw, validation_raw, assignment_df = map(df, (train_rows, val_rows, assignments))
    load = Mock(side_effect=[training_raw, validation_raw])
    monkeypatch.setattr(ablation, "load_split", load)
    spark = MagicMock()
    spark.read.parquet.return_value.select.return_value = assignment_df
    verifier = Mock()
    monkeypatch.setattr(ablation, "verify_snapshot_provenance", verifier)
    if not valid:
        verifier.side_effect = ValueError("wrong source values")
    spark.createDataFrame.side_effect = [MagicMock(), RuntimeError("stop after verified frame construction")]
    fit = Mock()
    monkeypatch.setattr(ablation, "_fit_one", fit)
    output = tmp_path / "output"

    expected_error = RuntimeError if valid else ValueError
    with pytest.raises(expected_error):
        ablation.run_development_experiment(
            spark, tmp_path, output, candidates=ABLATION_CANDIDATES,
            experiment_id="fixture", raw_path=raw_path,
        )

    assert [call.args[-1] for call in load.call_args_list] == ["train", "validation"]
    from deployment.platform_utils import is_windows
    assignment_path = (tmp_path / "assignments").resolve()
    expected_uri = "file:///" + assignment_path.as_posix() if is_windows() else str(assignment_path)
    spark.read.parquet.assert_called_once_with(expected_uri)
    verifier.assert_called_once_with({"train": train_rows, "validation": val_rows}, assignments, raw_path)
    if valid:
        assert [call.args[0] for call in spark.createDataFrame.call_args_list] == [train_rows, val_rows]
        assert [call.kwargs["schema"] for call in spark.createDataFrame.call_args_list] == [
            training_raw.schema, validation_raw.schema,
        ]
    else:
        spark.createDataFrame.assert_not_called()
    fit.assert_not_called()
    assert not output.exists()
