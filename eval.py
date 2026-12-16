#!/usr/bin/env python3
"""Evaluate JSONL predictions against ground-truth answers.

This module uses only the Python standard library and does not run inference.
"""

import argparse
import json
import re
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any


QUESTION_TYPES = ("选择题", "填空题", "计算应用题")
CHOICE_PATTERN = re.compile(r"^[A-Z]$")
NUMBER_PATTERN = re.compile(r"^[+-]?\d+\.\d{6}$")
RELATIVE_TOLERANCE = Decimal("0.01")


def _validate_records(records: list[dict[str, Any]], label: str) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for line_number, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            raise ValueError(f"{label} record {line_number} must be a JSON object")
        image = record.get("image")
        if not isinstance(image, str) or not image:
            raise ValueError(f"{label} record {line_number} needs a non-empty string 'image'")
        if image in indexed:
            raise ValueError(f"duplicate image {image!r} in {label}")
        if not isinstance(record.get("tag"), str):
            raise ValueError(f"{label} record {line_number} needs a string 'tag'")
        if "answer" not in record:
            raise ValueError(f"{label} record {line_number} needs an 'answer'")
        indexed[image] = record
    return indexed


def _number_answer(value: Any) -> Decimal | None:
    """Return a numeric answer only when its text has exactly six decimals."""
    if not isinstance(value, str) or not NUMBER_PATTERN.fullmatch(value):
        return None
    try:
        number = Decimal(value)
    except InvalidOperation:
        return None
    return number if number.is_finite() else None


def _is_correct(tag: str, prediction: Any, expected: Any) -> tuple[bool, bool]:
    """Return (format_is_valid, answer_is_correct)."""
    if tag == "选择题":
        valid_format = isinstance(prediction, str) and CHOICE_PATTERN.fullmatch(prediction) is not None
        return valid_format, valid_format and prediction == expected

    if tag in ("填空题", "计算应用题"):
        predicted_number = _number_answer(prediction)
        expected_number = _number_answer(expected)
        if expected_number is None:
            # Short fill-in answers may be symbolic text; numeric answers
            # retain the exact six-decimal checks and tolerance below.
            if not isinstance(expected, str):
                raise ValueError(f"invalid fill-in ground truth: {expected!r}")
            valid_format = isinstance(prediction, str) and bool(prediction.strip())
            return valid_format, valid_format and prediction.strip() == expected.strip()
        if predicted_number is None:
            return False, False
        difference = abs(predicted_number - expected_number)
        if expected_number == 0:
            # A zero reference has no meaningful relative error, so use an absolute 1e-6 floor.
            correct = difference <= Decimal("0.000001")
        else:
            correct = difference / abs(expected_number) <= RELATIVE_TOLERANCE
        return True, correct

    # The card defines scoring only for the three known question types. For an
    # unknown type, require an exact string answer rather than guessing a rule.
    valid_format = isinstance(prediction, str)
    return valid_format, valid_format and prediction == expected


def _empty_stats() -> dict[str, int | float]:
    return {"total": 0, "correct": 0, "format_correct": 0, "accuracy": 0.0, "format_accuracy": 0.0}


def _finish_stats(stats: dict[str, int | float]) -> None:
    total = int(stats["total"])
    stats["accuracy"] = int(stats["correct"]) / total if total else 0.0
    stats["format_accuracy"] = int(stats["format_correct"]) / total if total else 0.0


def evaluate(predictions: list[dict[str, Any]], ground_truth: list[dict[str, Any]]) -> dict[str, Any]:
    """Score predictions by image and return counts, rates, errors, and extras.

    Rates are fractions from 0 to 1. Missing predictions count in both overall
    denominators and are reported as ``missing`` format errors.
    """
    predicted_by_image = _validate_records(predictions, "predictions")
    truth_by_image = _validate_records(ground_truth, "ground truth")
    per_type = {tag: _empty_stats() for tag in QUESTION_TYPES}
    errors: list[dict[str, Any]] = []

    total_correct = 0
    total_format_correct = 0
    for image, expected_record in truth_by_image.items():
        tag = expected_record["tag"]
        stats = per_type.setdefault(tag, _empty_stats())
        stats["total"] = int(stats["total"]) + 1
        prediction_record = predicted_by_image.get(image)

        if prediction_record is None:
            errors.append({
                "image": image,
                "tag": tag,
                "prediction": None,
                "standard_answer": expected_record["answer"],
                "error_category": "missing",
            })
            continue

        prediction = prediction_record["answer"]
        valid_format, correct = _is_correct(tag, prediction, expected_record["answer"])
        if valid_format:
            stats["format_correct"] = int(stats["format_correct"]) + 1
            total_format_correct += 1
        if correct:
            stats["correct"] = int(stats["correct"]) + 1
            total_correct += 1
        else:
            errors.append({
                "image": image,
                "tag": tag,
                "prediction": prediction,
                "standard_answer": expected_record["answer"],
                "error_category": "wrong_answer" if valid_format else "format_error",
            })

    overall = {
        "total": len(truth_by_image),
        "correct": total_correct,
        "format_correct": total_format_correct,
        "accuracy": total_correct / len(truth_by_image) if truth_by_image else 0.0,
        "format_accuracy": total_format_correct / len(truth_by_image) if truth_by_image else 0.0,
    }
    for stats in per_type.values():
        _finish_stats(stats)

    extras = [
        {"image": image, "tag": record["tag"], "prediction": record["answer"]}
        for image, record in predicted_by_image.items()
        if image not in truth_by_image
    ]
    return {
        "overall": overall,
        "by_type": per_type,
        "errors": errors,
        "extra_prediction_count": len(extras),
        "extra_predictions": extras,
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc.msg}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: each JSONL line must be an object")
            records.append(record)
    return records


def _format_stats(stats: dict[str, Any]) -> str:
    return (
        f"准确率 {stats['correct']}/{stats['total']} ({stats['accuracy']:.2%})，"
        f"格式正确率 {stats['format_correct']}/{stats['total']} ({stats['format_accuracy']:.2%})"
    )


def _print_human(report: dict[str, Any]) -> None:
    print(f"总计：{_format_stats(report['overall'])}")
    print("分题型：")
    for tag, stats in report["by_type"].items():
        print(f"  {tag}：{_format_stats(stats)}")
    print(f"错题：{len(report['errors'])}；多余预测：{report['extra_prediction_count']}")
    for error in report["errors"]:
        print(
            f"  {error['image']} [{error['tag']}] {error['error_category']}: "
            f"预测={error['prediction']!r}, 标准答案={error['standard_answer']!r}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score JSONL predictions against ground truth.")
    parser.add_argument("predictions", help="prediction JSONL (image/tag/step/answer)")
    parser.add_argument("ground_truth", help="ground-truth JSONL (image/tag/answer)")
    parser.add_argument("--json", action="store_true", help="write a machine-readable JSON report")
    args = parser.parse_args(argv)

    try:
        report = evaluate(_load_jsonl(Path(args.predictions)), _load_jsonl(Path(args.ground_truth)))
    except (OSError, ValueError) as exc:
        print(f"eval.py: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        _print_human(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
