import json
from pathlib import Path

from PIL import Image

from eval_package.prepare_dataset import prepare_rows, stratified_manifest
from eval_package.run_eval import build_report, mock_math_batch, mock_ocr_batch, run_pipeline, run_stage


def rows_fixture():
    return [
        {"id": "choice-text", "image": [], "answer": "A", "level": "一年级", "question": "Choose the correct answer $1+1$", "options": "A. 2\nB. 3"},
        {"id": "blank-text", "image": [], "answer": "1", "level": "七年级", "question": "Fill in: $0+1=$", "options": []},
        {"id": "choice-image", "image": ["diagram.png"], "answer": "B", "level": "高一", "question": "Choose from the figure $x$", "options": "A. 1\nB. 2"},
        {"id": "symbolic", "image": [], "answer": r"\sqrt{3}", "level": "高二", "question": "Find the edge length", "options": []},
    ]


def test_stratified_sampling_is_seeded_and_records_actual_strata():
    rows = rows_fixture()
    first = stratified_manifest(rows, seed=7, sample_size=4, robust_size=2)
    second = stratified_manifest(rows, seed=7, sample_size=4, robust_size=2)

    assert [item["id"] for item in first["selected"]] == [item["id"] for item in second["selected"]]
    assert sum(first["strata_sample"].values()) == 4
    assert sum(item["robust"] for item in first["selected"]) == 2
    assert all("|" in key for key in first["strata_sample"])


def test_prepare_renders_dataset_shape_and_robust_subset(tmp_path):
    image_dir = tmp_path / "source-images"
    image_dir.mkdir()
    Image.new("RGB", (160, 100), "lightblue").save(image_dir / "diagram.png")
    rows = rows_fixture()
    manifest = stratified_manifest(rows, seed=7, sample_size=4, robust_size=2)

    summary = prepare_rows(rows, tmp_path / "eval_data", manifest=manifest, image_dir=image_dir, seed=7)

    output = tmp_path / "eval_data"
    inputs = [json.loads(line) for line in (output / "input.jsonl").read_text(encoding="utf-8").splitlines()]
    ground_truth = [json.loads(line) for line in (output / "gt.jsonl").read_text(encoding="utf-8").splitlines()]
    robust = [json.loads(line) for line in (output / "robust_input.jsonl").read_text(encoding="utf-8").splitlines()]
    assert summary["sampled"] == 4
    assert summary["robust"] == 2
    assert inputs[0].keys() == {"image", "tag"}
    assert len(inputs) == len(ground_truth) == 4
    assert len(robust) == 2
    assert all((output / item["image"]).is_file() for item in inputs + robust)
    assert Image.open(output / inputs[0]["image"]).format == "PNG"
    assert (output / "metadata.jsonl").is_file()
    assert (output / "sampling_manifest.json").is_file()


def test_run_stage_skips_completed_records(tmp_path):
    records = [{"image": "a.png"}, {"image": "b.png"}, {"image": "c.png"}]
    checkpoint = tmp_path / "stage.jsonl"
    checkpoint.write_text(json.dumps({"image": "a.png", "value": 1}) + "\n", encoding="utf-8")
    seen = []

    def infer(batch):
        seen.extend(item["image"] for item in batch)
        return [{"image": item["image"], "value": 2} for item in batch]

    results = run_stage(records, checkpoint, 1, infer, stage="test")

    assert seen == ["b.png", "c.png"]
    assert [item["image"] for item in results] == ["a.png", "b.png", "c.png"]
    assert len(checkpoint.read_text(encoding="utf-8").splitlines()) == 3


def test_report_groups_by_type_grade_image_and_lists_errors():
    truth = [
        {"image": "a.png", "tag": "选择题", "answer": "A"},
        {"image": "b.png", "tag": "填空题", "answer": "2.000000"},
    ]
    predictions = [
        {"image": "a.png", "tag": "选择题", "answer": "A"},
        {"image": "b.png", "tag": "填空题", "answer": "3.000000"},
    ]
    metadata = [
        {"image": "a.png", "grade_band": "小学", "has_image": False, "source_id": "1"},
        {"image": "b.png", "grade_band": "高中", "has_image": True, "source_id": "2"},
    ]

    report = build_report(predictions, truth, metadata)

    assert report["overall"]["correct"] == 1
    assert report["by_type"]["选择题"]["accuracy"] == 1.0
    assert report["by_grade_band"]["高中"]["accuracy"] == 0.0
    assert report["by_image_presence"]["含图"]["total"] == 1
    assert report["errors"][0]["source_id"] == "2"
    assert report["official_score_context"]["score"] == 67.2


def test_mock_pipeline_writes_stage_checkpoints_and_reports(tmp_path):
    inputs = [{"image": "choice.png", "tag": "选择题"}, {"image": "blank.png", "tag": "填空题"}]
    truths = [
        {"image": "choice.png", "tag": "选择题", "answer": "A"},
        {"image": "blank.png", "tag": "填空题", "answer": "1.000000"},
    ]
    metadata = [{"image": row["image"], "grade_band": "小学", "has_image": False} for row in inputs]

    report = run_pipeline(
        inputs, truths, metadata, output_dir=tmp_path / "run", ocr_batch_size=1, math_batch_size=1,
        ocr_batch_fn=mock_ocr_batch, math_batch_fn=mock_math_batch, mock=True,
    )

    assert report["mock_run"] is True
    assert report["overall"]["accuracy"] == 1.0
    assert (tmp_path / "run" / "ocr_predictions.jsonl").exists()
    assert (tmp_path / "run" / "predictions.jsonl").exists()
    assert json.loads((tmp_path / "run" / "report.json").read_text(encoding="utf-8"))["overall"]["total"] == 2
    assert "官方综合算法得分" in (tmp_path / "run" / "report.md").read_text(encoding="utf-8")


def test_fill_in_short_answer_uses_exact_matching():
    from eval import evaluate

    report = evaluate(
        [{"image": "symbol.png", "tag": "填空题", "answer": r"\sqrt{3}"}],
        [{"image": "symbol.png", "tag": "填空题", "answer": r"\sqrt{3}"}],
    )
    assert report["overall"]["accuracy"] == 1.0

