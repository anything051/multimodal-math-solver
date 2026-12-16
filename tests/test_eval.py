import json
from pathlib import Path

import pytest

from eval import evaluate, main


def record(image, tag, answer):
    return {"image": image, "tag": tag, "answer": answer}


@pytest.mark.parametrize(
    ("prediction", "expected_correct", "expected_error"),
    [
        ("B", 1, None),
        ("C", 0, "wrong_answer"),
        ("B because", 0, "format_error"),
    ],
)
def test_choice_answer_and_format(prediction, expected_correct, expected_error):
    report = evaluate(
        [record("choice.jpg", "选择题", prediction)],
        [record("choice.jpg", "选择题", "B")],
    )

    assert report["overall"]["correct"] == expected_correct
    assert report["overall"]["format_correct"] == (0 if expected_error == "format_error" else 1)
    if expected_error:
        assert report["errors"][0]["error_category"] == expected_error
    else:
        assert report["errors"] == []


def test_numeric_one_percent_tolerance_boundary_is_inclusive():
    report = evaluate(
        [record("within.jpg", "填空题", "101.000000")],
        [record("within.jpg", "填空题", "100.000000")],
    )

    assert report["overall"]["correct"] == 1


def test_numeric_outside_one_percent_is_wrong_answer():
    report = evaluate(
        [record("outside.jpg", "填空题", "101.000001")],
        [record("outside.jpg", "填空题", "100.000000")],
    )

    assert report["overall"]["correct"] == 0
    assert report["overall"]["format_correct"] == 1
    assert report["errors"][0]["error_category"] == "wrong_answer"


@pytest.mark.parametrize("prediction", ["1", "1.0", "1.0000000", "1.000000 text", 1.0])
def test_numeric_answer_requires_exactly_six_decimal_places(prediction):
    report = evaluate(
        [record("number.jpg", "填空题", prediction)],
        [record("number.jpg", "填空题", "1.000000")],
    )

    assert report["overall"]["format_correct"] == 0
    assert report["errors"][0]["error_category"] == "format_error"


def test_zero_reference_uses_absolute_tolerance_of_one_e_minus_six():
    report = evaluate(
        [record("zero.jpg", "计算应用题", "0.000001")],
        [record("zero.jpg", "计算应用题", "0.000000")],
    )

    assert report["overall"]["correct"] == 1


def test_zero_reference_outside_absolute_tolerance_is_wrong():
    report = evaluate(
        [record("zero.jpg", "计算应用题", "0.000002")],
        [record("zero.jpg", "计算应用题", "0.000000")],
    )

    assert report["overall"]["correct"] == 0


def test_missing_prediction_is_wrong_and_format_error():
    report = evaluate([], [record("missing.jpg", "选择题", "A")])

    assert report["overall"] == {
        "total": 1,
        "correct": 0,
        "format_correct": 0,
        "accuracy": 0.0,
        "format_accuracy": 0.0,
    }
    assert report["errors"] == [{
        "image": "missing.jpg",
        "tag": "选择题",
        "prediction": None,
        "standard_answer": "A",
        "error_category": "missing",
    }]


def test_extra_prediction_is_reported_without_entering_denominator():
    report = evaluate(
        [record("known.jpg", "选择题", "A"), record("extra.jpg", "填空题", "3.000000")],
        [record("known.jpg", "选择题", "A")],
    )

    assert report["overall"]["total"] == 1
    assert report["overall"]["accuracy"] == 1.0
    assert report["extra_prediction_count"] == 1
    assert report["extra_predictions"][0]["image"] == "extra.jpg"


def test_records_are_aligned_by_image_when_order_differs():
    report = evaluate(
        [record("second.jpg", "填空题", "2.000000"), record("first.jpg", "选择题", "A")],
        [record("first.jpg", "选择题", "A"), record("second.jpg", "填空题", "2.000000")],
    )

    assert report["overall"]["correct"] == 2
    assert report["errors"] == []


def test_per_type_statistics_are_correct():
    report = evaluate(
        [
            record("choice-ok.jpg", "选择题", "A"),
            record("choice-bad.jpg", "选择题", "C"),
            record("blank-ok.jpg", "填空题", "2.000000"),
            record("application-bad.jpg", "计算应用题", "3.000000"),
        ],
        [
            record("choice-ok.jpg", "选择题", "A"),
            record("choice-bad.jpg", "选择题", "B"),
            record("blank-ok.jpg", "填空题", "2.000000"),
            record("application-bad.jpg", "计算应用题", "4.000000"),
        ],
    )

    assert report["by_type"]["选择题"]["total"] == 2
    assert report["by_type"]["选择题"]["accuracy"] == 0.5
    assert report["by_type"]["选择题"]["format_accuracy"] == 1.0
    assert report["by_type"]["填空题"]["accuracy"] == 1.0
    assert report["by_type"]["计算应用题"]["accuracy"] == 0.0


def test_dataset_ground_truth_as_predictions_scores_perfect():
    repo_root = Path(__file__).resolve().parents[1]
    ground_truth = [json.loads(line) for line in (repo_root / "dataset/gt.jsonl").read_text(encoding="utf-8").splitlines()]
    predictions = [
        {"image": item["image"], "tag": item["tag"], "step": "", "answer": item["answer"]}
        for item in ground_truth
    ]

    report = evaluate(predictions, ground_truth)

    assert report["overall"]["total"] == len(ground_truth)
    assert report["overall"]["correct"] == len(ground_truth)
    assert report["overall"]["format_correct"] == len(ground_truth)
    assert report["overall"]["accuracy"] == 1.0
    assert report["overall"]["format_accuracy"] == 1.0


def test_json_cli_outputs_machine_readable_report(tmp_path, capsys):
    predictions_path = tmp_path / "predictions.jsonl"
    ground_truth_path = tmp_path / "ground_truth.jsonl"
    predictions_path.write_text(json.dumps(record("one.jpg", "选择题", "A")) + "\n", encoding="utf-8")
    ground_truth_path.write_text(json.dumps(record("one.jpg", "选择题", "A")) + "\n", encoding="utf-8")

    assert main([str(predictions_path), str(ground_truth_path), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["overall"]["accuracy"] == 1.0
