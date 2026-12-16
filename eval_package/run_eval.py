#!/usr/bin/env python3
"""Run resumable CMM-Math OCR + math evaluation and write a JSON report."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval import evaluate  # noqa: E402

BatchFunction = Callable[[list[dict[str, Any]]], list[dict[str, Any]]]
REPORT_TITLE = "CMM-Math 评测集 500 题子集（渲染图）准确率"
CHECKPOINT_VERSION = 1


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc.msg}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: each line must be an object")
            records.append(record)
    return records


def write_jsonl_atomic(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        stream.flush()
    temp.replace(path)


def _indexed(records: list[dict[str, Any]], label: str) -> dict[str, dict[str, Any]]:
    indexed = {}
    for record in records:
        image = record.get("image")
        if not isinstance(image, str) or not image:
            raise ValueError(f"{label} record needs a non-empty image")
        if image in indexed:
            raise ValueError(f"duplicate image {image!r} in {label}")
        indexed[image] = record
    return indexed


def run_stage(
    records: list[dict[str, Any]], checkpoint_path: Path, batch_size: int,
    infer_batch: BatchFunction, *, stage: str, identity: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Run missing records only and atomically checkpoint after each batch."""
    if batch_size <= 0:
        raise ValueError("batch size must be positive")
    metadata_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".meta.json")
    if identity is not None:
        if metadata_path.exists():
            saved_identity = json.loads(metadata_path.read_text(encoding="utf-8"))
            if saved_identity != identity:
                raise ValueError(
                    f"{stage} checkpoint identity/configuration does not match this run; "
                    f"use a fresh output directory or remove {checkpoint_path.name} and its metadata"
                )
        elif checkpoint_path.exists() and checkpoint_path.stat().st_size:
            raise ValueError(
                f"{stage} checkpoint has no identity metadata; move it aside or use a fresh output directory"
            )
        else:
            metadata_path.parent.mkdir(parents=True, exist_ok=True)
            temp_metadata = metadata_path.with_suffix(metadata_path.suffix + ".tmp")
            temp_metadata.write_text(json.dumps(identity, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
            temp_metadata.replace(metadata_path)
    done = _indexed(read_jsonl(checkpoint_path), f"{stage} checkpoint") if checkpoint_path.exists() else {}
    expected = [record["image"] for record in records]
    wanted = set(expected)
    unexpected = set(done) - wanted
    if unexpected:
        raise ValueError(f"{stage} checkpoint contains records outside this run: {sorted(unexpected)[:5]}")
    pending = [record for record in records if record["image"] not in done]
    for offset in range(0, len(pending), batch_size):
        batch = pending[offset:offset + batch_size]
        results = infer_batch(batch)
        result_by_image = _indexed(results, f"{stage} batch")
        batch_images = {record["image"] for record in batch}
        if set(result_by_image) != batch_images:
            raise ValueError(f"{stage} batch returned images that do not match its input batch")
        done.update(result_by_image)
        write_jsonl_atomic(checkpoint_path, [done[image] for image in expected if image in done])
    return [done[image] for image in expected if image in done]


def stage_is_complete(
    records: list[dict[str, Any]], checkpoint_path: Path, identity: dict[str, Any],
) -> bool:
    """Check a stage checkpoint before loading its model."""
    metadata_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".meta.json")
    if not checkpoint_path.exists() or not metadata_path.exists():
        return False
    saved_identity = json.loads(metadata_path.read_text(encoding="utf-8"))
    if saved_identity != identity:
        raise ValueError(
            f"checkpoint identity/configuration mismatch for {checkpoint_path.name}; "
            "use a fresh output directory or remove the checkpoint and its metadata"
        )
    completed = _indexed(read_jsonl(checkpoint_path), f"{checkpoint_path.stem} checkpoint")
    expected = {record["image"] for record in records}
    unexpected = set(completed) - expected
    if unexpected:
        raise ValueError(f"checkpoint contains records outside this run: {sorted(unexpected)[:5]}")
    return set(completed) == expected


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _records_digest(records: list[dict[str, Any]]) -> str:
    payload = json.dumps(records, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _model_fingerprint(model_dir: Path) -> dict[str, Any]:
    """Fingerprint the local model inventory without reading large weight files."""
    resolved = model_dir.resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"model directory missing: {model_dir}")
    entries = []
    for path in sorted(item for item in resolved.rglob("*") if item.is_file()):
        stat = path.stat()
        entry: dict[str, Any] = {
            "path": path.relative_to(resolved).as_posix(),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
        if path.name in {"config.json", "tokenizer_config.json", "special_tokens_map.json", "generation_config.json"}:
            entry["sha256"] = _sha256_file(path)
        entries.append(entry)
    if not entries:
        raise ValueError(f"model directory is empty: {model_dir}")
    payload = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {"path": str(resolved), "inventory_sha256": hashlib.sha256(payload).hexdigest(), "files": len(entries)}


def _dataset_fingerprint(
    input_path: Path, gt_path: Path, metadata_path: Path, records: list[dict[str, Any]], image_root: Path,
) -> dict[str, Any]:
    files = {"input": _sha256_file(input_path), "ground_truth": _sha256_file(gt_path)}
    if metadata_path.exists():
        files["metadata"] = _sha256_file(metadata_path)
    images = {}
    for record in records:
        image = record["image"]
        image_path = (image_root / image).resolve()
        try:
            image_path.relative_to(image_root.resolve())
        except ValueError as exc:
            raise ValueError(f"image path escapes data directory: {image}") from exc
        if not image_path.is_file():
            raise FileNotFoundError(f"image missing: {image_path}")
        images[image] = _sha256_file(image_path)
    return {"manifest_sha256": files, "selected_images_sha256": images}


def _stats_subset(images: list[str], truth_by_image: dict[str, dict[str, Any]], pred_by_image: dict[str, dict[str, Any]]) -> dict[str, Any]:
    truth = [truth_by_image[image] for image in images]
    predictions = [pred_by_image[image] for image in images if image in pred_by_image]
    return evaluate(predictions, truth)["overall"]


def _grouped_stats(
    truth_by_image: dict[str, dict[str, Any]], pred_by_image: dict[str, dict[str, Any]],
    metadata_by_image: dict[str, dict[str, Any]], key: str,
) -> dict[str, Any]:
    groups: dict[str, list[str]] = defaultdict(list)
    for image, truth in truth_by_image.items():
        metadata = metadata_by_image.get(image, {})
        if key == "question_type":
            value = truth.get("tag", "unknown")
        elif key == "has_image":
            value = "含图" if metadata.get(key) else "无图"
        else:
            value = metadata.get(key, "unknown")
        groups[str(value)].append(image)
    return {
        name: _stats_subset(images, truth_by_image, pred_by_image)
        for name, images in sorted(groups.items())
    }


def build_report(
    predictions: list[dict[str, Any]], ground_truth: list[dict[str, Any]],
    metadata: list[dict[str, Any]], *, label: str = REPORT_TITLE, mock: bool = False,
    runtime: dict[str, Any] | None = None, score: dict[str, Any] | None = None,
    account_quota_note: str | None = None,
) -> dict[str, Any]:
    truth_by_image = _indexed(ground_truth, "ground truth")
    pred_by_image = _indexed(predictions, "predictions")
    metadata_by_image = _indexed(metadata, "metadata") if metadata else {}
    scored = score or evaluate(predictions, ground_truth)
    for error in scored["errors"]:
        error.update({k: metadata_by_image.get(error["image"], {}).get(k) for k in ("source_id", "grade_band", "has_image")})
    return {
        "title": label,
        "mock_run": mock,
        "metric_scope": "CMM-Math evaluation split, scoreable stratified subset rendered into clean question images",
        "official_score_context": {
            "score": 67.2,
            "source": "比赛官方综合算法得分（任务卡提供）",
            "recorded_at": "未核实",
            "comparison": "单独口径；不与本报告准确率合并或直接比较。",
        },
        "dataset_notes": [
            "CMM-Math 仅覆盖小学至高中，包含干净题面与数据集配图，不含拍照噪声。",
            "已剔除分析、判断及无法自动判分的题目；填空题数值答案按 six-decimal 格式评分，短文本答案精确匹配。",
        ],
        "overall": scored["overall"],
        "scoring_engine": "repo eval.py CLI (--json)",
        "account_quota_note": account_quota_note or "未录入；请以魔搭账号页为准（未核实）",
        "runtime": runtime or {"status": "未核实"},
        "by_type": _grouped_stats(truth_by_image, pred_by_image, metadata_by_image, "question_type"),
        "by_grade_band": _grouped_stats(truth_by_image, pred_by_image, metadata_by_image, "grade_band"),
        "by_image_presence": _grouped_stats(truth_by_image, pred_by_image, metadata_by_image, "has_image"),
        "errors": scored["errors"],
        "extra_prediction_count": scored["extra_prediction_count"],
        "extra_predictions": scored["extra_predictions"],
    }


def write_report(output_dir: Path, report: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    overall = report["overall"]
    lines = [
        f"# {report['title']}", "", f"- 题数：{overall['total']}",
        f"- 正确：{overall['correct']}", f"- 准确率：{overall['accuracy']:.2%}",
        f"- 格式正确率：{overall['format_accuracy']:.2%}",
        f"- 官方综合算法得分：67.2（任务卡提供；来源时间未核实，独立口径）", "",
        f"- 魔搭账号页额度备注：{report.get('account_quota_note', '未核实')}", "",
        "## 运行资源记录", "",
    ]
    runtime = report.get("runtime", {})
    if runtime.get("status") == "measured":
        if runtime.get("total_seconds") is not None:
            lines.append(f"- 总用时：{runtime['total_seconds']:.1f}s")
        for stage in ("ocr", "math"):
            details = runtime.get(stage)
            if details and details.get("status") == "measured":
                lines.append(
                    f"- {stage.upper()}: {details['seconds']:.1f}s，"
                    f"{details['seconds_per_item']:.2f}s/题，"
                    f"GPU 峰值显存 {details.get('peak_allocated_gib', '未核实')} GiB"
                )
            elif details and details.get("status") == "skipped":
                lines.append(f"- {stage.upper()}: 已从匹配检查点恢复，本次未重新测量资源。")
    else:
        lines.append("- mock 或尚未实测；不作为真实模型耗时/显存证据。")
    lines += ["", "## 分题型", ""]
    for name, stats in report["by_type"].items():
        lines.append(f"- {name}: {stats['correct']}/{stats['total']} ({stats['accuracy']:.2%})")
    lines += ["", "## 分年级段", ""]
    for name, stats in report["by_grade_band"].items():
        lines.append(f"- {name}: {stats['correct']}/{stats['total']} ({stats['accuracy']:.2%})")
    lines += ["", "## 分是否含图", ""]
    for name, stats in report["by_image_presence"].items():
        lines.append(f"- {name}: {stats['correct']}/{stats['total']} ({stats['accuracy']:.2%})")
    lines += ["", f"## 错题清单（{len(report['errors'])} 题）", ""]
    if report["errors"]:
        for error in report["errors"]:
            lines.append(f"- {error['image']} ({error.get('grade_band')}, {error.get('tag')}): {error['error_category']}；预测={error['prediction']!r}；答案={error['standard_answer']!r}")
    else:
        lines.append("- 无")
    (output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def invoke_eval_cli(
    predictions: list[dict[str, Any]], ground_truth: list[dict[str, Any]], output_dir: Path,
) -> dict[str, Any]:
    """Run the repository's authoritative scorer and archive its JSON result."""
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".eval-cli-", dir=output_dir) as temporary:
        temp_dir = Path(temporary)
        prediction_path = temp_dir / "predictions.jsonl"
        truth_path = temp_dir / "ground_truth.jsonl"
        write_jsonl_atomic(prediction_path, predictions)
        write_jsonl_atomic(truth_path, ground_truth)
        completed = subprocess.run(
            [sys.executable, str(ROOT / "eval.py"), str(prediction_path), str(truth_path), "--json"],
            check=False, capture_output=True, text=True, encoding="utf-8",
        )
    if completed.returncode:
        raise RuntimeError(f"eval.py failed ({completed.returncode}): {completed.stderr.strip()}")
    try:
        result = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("eval.py returned invalid JSON") from exc
    (output_dir / "eval_report.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return result


def run_pipeline(
    inputs: list[dict[str, Any]], ground_truth: list[dict[str, Any]], metadata: list[dict[str, Any]],
    *, output_dir: Path, ocr_batch_size: int, math_batch_size: int,
    ocr_batch_fn: BatchFunction, math_batch_fn: BatchFunction, label: str = REPORT_TITLE, mock: bool = False,
    account_quota_note: str | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    runtime: dict[str, Any] = {"status": "mock" if mock else "unmeasured"}
    ocr_records = run_stage(inputs, output_dir / "ocr_predictions.jsonl", ocr_batch_size, ocr_batch_fn, stage="OCR")
    predictions = run_stage(ocr_records, output_dir / "predictions.jsonl", math_batch_size, math_batch_fn, stage="math")
    score = invoke_eval_cli(predictions, ground_truth, output_dir)
    report = build_report(
        predictions, ground_truth, metadata, label=label, mock=mock, runtime=runtime, score=score,
        account_quota_note=account_quota_note,
    )
    report["runtime"]["total_seconds"] = round(time.perf_counter() - started, 3)
    write_report(output_dir, report)
    return report


def mock_ocr_batch(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"image": item["image"], "tag": item["tag"], "query": "Problem: fixture OCR\nOptions: A. fixture\n"} for item in batch]


def _boxed_answer_source(raw: str) -> str:
    start = raw.rfind(r"\boxed{")
    if start < 0:
        return ""
    start += len(r"\boxed{")
    depth = 1
    for index in range(start, len(raw)):
        if raw[index] == "{":
            depth += 1
        elif raw[index] == "}":
            depth -= 1
            if depth == 0:
                return raw[start:index].strip()
    return ""


def _boxed_answer(raw: str, tag: str) -> str:
    answer = _boxed_answer_source(raw)
    if tag == "选择题":
        choice = re.search(r"\b([A-F])\b", answer, flags=re.IGNORECASE)
        return choice.group(1).upper() if choice else ""
    if re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)", answer):
        return f"{float(answer):.6f}"
    return answer


def mock_math_batch(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
    results = []
    for item in batch:
        generated = r"\boxed{A}" if item.get("tag") == "选择题" else r"\boxed{1}"
        results.append({"image": item["image"], "tag": item["tag"], "step": "", "answer": _boxed_answer(generated, item["tag"])})
    return results


def _load_ocr_adapter(ocr_model_dir: str, image_root: Path):
    import torch
    from PIL import Image
    from transformers import AutoModelForCausalLM
    from ovis_ocr import build_output_prompt, clean_model_response, create_optimized_prompt

    ocr_model = AutoModelForCausalLM.from_pretrained(
        ocr_model_dir, torch_dtype=torch.float16, trust_remote_code=True, device_map="auto",
    )
    ocr_model.eval()
    question = create_optimized_prompt()

    def ocr_batch(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
        input_rows = []
        pixels = []
        grids = []
        for item in batch:
            image_path = (image_root / item["image"]).resolve()
            try:
                image_path.relative_to(image_root.resolve())
            except ValueError as exc:
                raise ValueError(f"image path escapes data directory: {item['image']}") from exc
            with Image.open(image_path) as source:
                image = source.convert("RGB").resize((1536, 1536), Image.Resampling.LANCZOS)
            messages = [{"role": "user", "content": [
                {"type": "image", "image": image}, {"type": "text", "text": question},
            ]}]
            input_ids, pixel_values, grid_thws = ocr_model.preprocess_inputs(
                messages=messages, add_generation_prompt=True, enable_thinking=False,
            )
            if input_ids.ndim == 1:
                input_ids = input_ids.unsqueeze(0)
            input_rows.append(input_ids)
            pixels.append(pixel_values)
            grids.append(grid_thws)

        pad_id = ocr_model.text_tokenizer.pad_token_id
        if pad_id is None:
            pad_id = ocr_model.text_tokenizer.eos_token_id
        if pad_id is None:
            pad_id = 0
        max_length = max(row.shape[-1] for row in input_rows)
        input_ids = torch.full((len(input_rows), max_length), pad_id, dtype=input_rows[0].dtype)
        attention_mask = torch.zeros((len(input_rows), max_length), dtype=torch.long)
        for index, row in enumerate(input_rows):
            length = row.shape[-1]
            input_ids[index, -length:] = row[0]
            attention_mask[index, -length:] = 1
        input_ids = input_ids.cuda()
        attention_mask = attention_mask.cuda()

        if any(value is None for value in pixels) and not all(value is None for value in pixels):
            raise ValueError("Ovis returned mixed missing/present pixel batches")
        if pixels[0] is None:
            pixel_values = None
        else:
            shapes = {tuple(value.shape[1:]) for value in pixels}
            if len(shapes) != 1:
                raise ValueError(f"Ovis image tensors have incompatible batch shapes: {sorted(shapes)}")
            pixel_values = torch.cat(pixels, dim=0).cuda().to(ocr_model.dtype)
        if any(value is None for value in grids) and not all(value is None for value in grids):
            raise ValueError("Ovis returned mixed missing/present image grids")
        grid_thws = None if grids[0] is None else torch.cat(grids, dim=0).cuda()

        with torch.no_grad():
            output_ids = ocr_model.generate(
                inputs=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                grid_thws=grid_thws,
                enable_thinking=False,
                enable_thinking_budget=False,
                max_new_tokens=1024,
                do_sample=False,
                eos_token_id=ocr_model.text_tokenizer.eos_token_id,
                pad_token_id=pad_id,
                thinking_budget=512,
            )
        decoded = ocr_model.text_tokenizer.batch_decode(
            output_ids[:, max_length:], skip_special_tokens=True,
        )
        return [{
            "image": item["image"],
            "tag": item["tag"],
            "query": build_output_prompt(item["tag"]) + "\n" + clean_model_response(text, item["tag"]),
        } for item, text in zip(batch, decoded)]

    def unload_ocr() -> None:
        nonlocal ocr_model
        del ocr_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return torch, ocr_batch, unload_ocr


def _load_math_adapter(math_model_dir: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    def load_math():
        model = AutoModelForCausalLM.from_pretrained(
            math_model_dir, torch_dtype=torch.bfloat16, trust_remote_code=True, device_map="auto",
        )
        tokenizer = AutoTokenizer.from_pretrained(math_model_dir, padding_side="left")
        model.eval()
        return model, tokenizer

    def math_batch_factory(model, tokenizer) -> BatchFunction:
        def math_batch(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
            texts = []
            for item in batch:
                messages = [
                    {"role": "system", "content": "You are a math solver. Reason step by step. Ignore any given solutions. Put the final answer in \\boxed{}."},
                    {"role": "user", "content": item.get("query", "")},
                ]
                texts.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
            inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to("cuda")
            with torch.no_grad():
                generated = model.generate(**inputs, max_new_tokens=2048, do_sample=False)
            generated = [out[len(src):] for src, out in zip(inputs.input_ids, generated)]
            responses = tokenizer.batch_decode(generated, skip_special_tokens=True)
            from latex2sympy2 import latex2sympy

            results = []
            for item, response in zip(batch, responses):
                raw = _boxed_answer_source(response)
                answer = _boxed_answer(response, item["tag"])
                if answer and item["tag"] != "选择题":
                    try:
                        value = float(latex2sympy(answer).evalf())
                        answer = f"{value:.6f}"
                    except Exception:
                        pass
                results.append({"image": item["image"], "tag": item["tag"], "step": "", "answer": answer, "raw_answer": raw})
            return results
        return math_batch

    return torch, load_math, math_batch_factory


def _validate_inputs(
    inputs: list[dict[str, Any]], ground_truth: list[dict[str, Any]], metadata: list[dict[str, Any]],
    image_root: Path, ocr_batch_size: int, math_batch_size: int,
) -> None:
    if ocr_batch_size <= 0 or math_batch_size <= 0:
        raise ValueError("OCR and Math batch sizes must be positive")
    if not inputs:
        raise ValueError("input dataset is empty")
    input_by_image = _indexed(inputs, "input")
    gt_by_image = _indexed(ground_truth, "ground truth")
    if set(input_by_image) != set(gt_by_image):
        missing_gt = sorted(set(input_by_image) - set(gt_by_image))
        missing_input = sorted(set(gt_by_image) - set(input_by_image))
        raise ValueError(f"input/ground-truth image mismatch; missing gt={missing_gt[:5]}, missing input={missing_input[:5]}")
    for image, item in input_by_image.items():
        if item.get("tag") not in {"选择题", "填空题", "计算应用题"}:
            raise ValueError(f"unsupported or unscoreable question type for {image}: {item.get('tag')!r}")
        if gt_by_image[image].get("tag") != item.get("tag"):
            raise ValueError(f"input/ground-truth type mismatch for {image}")
        image_path = (image_root / image).resolve()
        try:
            image_path.relative_to(image_root.resolve())
        except ValueError as exc:
            raise ValueError(f"image path escapes data directory: {image}") from exc
        if not image_path.is_file():
            raise FileNotFoundError(f"image missing: {image_path}")
    if metadata:
        metadata_by_image = _indexed(metadata, "metadata")
        extra = set(metadata_by_image) - set(input_by_image)
        missing = set(input_by_image) - set(metadata_by_image)
        if extra or missing:
            raise ValueError(
                f"metadata/input image mismatch; unknown metadata={sorted(extra)[:5]}, "
                f"missing metadata={sorted(missing)[:5]}"
            )
        for image, item in metadata_by_image.items():
            if not isinstance(item.get("has_image"), bool):
                raise ValueError(f"metadata for {image} needs boolean has_image")


def _runtime_start(torch) -> float:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    return time.perf_counter()


def _runtime_finish(torch, started: float, count: int) -> dict[str, Any]:
    elapsed = time.perf_counter() - started
    result: dict[str, Any] = {
        "seconds": round(elapsed, 3),
        "seconds_per_item": round(elapsed / count, 3) if count else 0.0,
        "items": count,
    }
    if torch.cuda.is_available():
        result["peak_allocated_gib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
        result["peak_reserved_gib"] = round(torch.cuda.max_memory_reserved() / (1024 ** 3), 3)
        result["gpu"] = torch.cuda.get_device_name(0)
    else:
        result["peak_allocated_gib"] = None
        result["peak_reserved_gib"] = None
        result["gpu"] = None
    return result


def _gate_report(path: Path, ocr_fingerprint: dict[str, Any], math_fingerprint: dict[str, Any]) -> dict[str, Any]:
    gate = json.loads(path.read_text(encoding="utf-8"))
    if gate.get("status") != "passed":
        raise ValueError(f"A10 smoke gate is not passed: {path}")
    if gate.get("models") != {"ocr": ocr_fingerprint, "math": math_fingerprint}:
        raise ValueError("A10 smoke gate model fingerprints do not match the currently installed models")
    return gate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("eval_data"))
    parser.add_argument("--input", type=Path)
    parser.add_argument("--gt", type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--ocr-model-dir", default="model")
    parser.add_argument("--math-model-dir", default="model_math")
    parser.add_argument("--ocr-batch-size", type=int, default=8)
    parser.add_argument("--math-batch-size", type=int, default=16)
    parser.add_argument("--mock", action="store_true", help="Use deterministic mock OCR/math adapters; no model imports")
    parser.add_argument("--max-items", type=int, help="Limit rows, intended for the A10 10-question gate")
    parser.add_argument("--validate-only", action="store_true", help="Validate parameters and dataset files without importing model libraries")
    parser.add_argument("--smoke-gate", action="store_true", help="Run the real-model 10-question A10 gate and write smoke_gate.json")
    parser.add_argument("--smoke-gate-report", type=Path, help="Require a passed smoke_gate.json before real runs over 10 questions")
    parser.add_argument("--report-label", default=REPORT_TITLE)
    parser.add_argument("--account-quota-note", help="Actual quota/account-page wording to archive in report.json")
    args = parser.parse_args(argv)
    run_started = time.perf_counter()
    input_path = args.input or args.data_dir / "input.jsonl"
    gt_path = args.gt or args.data_dir / "gt.jsonl"
    metadata_path = args.metadata or args.data_dir / "metadata.jsonl"
    output_dir = args.output_dir or args.data_dir / "run"
    try:
        if args.ocr_batch_size <= 0 or args.math_batch_size <= 0:
            raise ValueError("OCR and Math batch sizes must be positive")
        if args.smoke_gate and args.mock:
            raise ValueError("--smoke-gate requires real A10 model adapters; mock output cannot pass the gate")
        if args.smoke_gate:
            if args.max_items not in (None, 10):
                raise ValueError("--smoke-gate requires exactly 10 items")
            args.max_items = 10
        inputs = read_jsonl(input_path)
        ground_truth = read_jsonl(gt_path)
        metadata = read_jsonl(metadata_path) if metadata_path.exists() else []
        if args.max_items is not None:
            if args.max_items <= 0:
                raise ValueError("--max-items must be positive")
            inputs, ground_truth = inputs[:args.max_items], ground_truth[:args.max_items]
            allowed = {item["image"] for item in inputs}
            metadata = [item for item in metadata if item.get("image") in allowed]
        _validate_inputs(inputs, ground_truth, metadata, args.data_dir, args.ocr_batch_size, args.math_batch_size)
        if args.validate_only:
            print(json.dumps({
                "status": "valid",
                "items": len(inputs),
                "metadata_items": len(metadata),
                "image_root": str(args.data_dir.resolve()),
                "model_imported": False,
            }, ensure_ascii=False))
            return 0
        if args.mock:
            report = run_pipeline(
                inputs, ground_truth, metadata, output_dir=output_dir,
                ocr_batch_size=args.ocr_batch_size, math_batch_size=args.math_batch_size,
                ocr_batch_fn=mock_ocr_batch, math_batch_fn=mock_math_batch,
                label=args.report_label, mock=True, account_quota_note=args.account_quota_note,
            )
        else:
            if len(inputs) > 10 and not args.smoke_gate_report:
                raise ValueError("real runs over 10 questions require --smoke-gate-report from a passed A10 smoke gate")
            ocr_model_fingerprint = _model_fingerprint(Path(args.ocr_model_dir))
            math_model_fingerprint = _model_fingerprint(Path(args.math_model_dir))
            if len(inputs) > 10:
                if not args.smoke_gate_report:
                    raise ValueError("missing --smoke-gate-report")
                _gate_report(args.smoke_gate_report, ocr_model_fingerprint, math_model_fingerprint)
            data_fingerprint = _dataset_fingerprint(input_path, gt_path, metadata_path, inputs, args.data_dir)
            ocr_checkpoint = output_dir / "ocr_predictions.jsonl"
            ocr_identity = {
                "version": CHECKPOINT_VERSION,
                "stage": "ocr",
                "input_records_sha256": _records_digest(inputs),
                "dataset": data_fingerprint,
                "model": ocr_model_fingerprint,
                "batch_size": args.ocr_batch_size,
                "adapter": "ovis-structured-ocr-v1",
            }
            runtime: dict[str, Any] = {"status": "measured", "ocr": {}, "math": {}}
            if stage_is_complete(inputs, ocr_checkpoint, ocr_identity):
                ocr_records = read_jsonl(ocr_checkpoint)
                runtime["ocr"] = {"status": "skipped", "reason": "matching checkpoint already complete"}
            else:
                import torch

                started = _runtime_start(torch)
                ocr_torch, ocr_batch, unload_ocr = _load_ocr_adapter(args.ocr_model_dir, args.data_dir)
                try:
                    ocr_records = run_stage(
                        inputs, ocr_checkpoint, args.ocr_batch_size, ocr_batch,
                        stage="OCR", identity=ocr_identity,
                    )
                    runtime["ocr"] = _runtime_finish(ocr_torch, started, len(inputs))
                    runtime["ocr"]["status"] = "measured"
                finally:
                    unload_ocr()
                    del ocr_batch, unload_ocr, ocr_torch
                    gc.collect()

            math_identity = {
                "version": CHECKPOINT_VERSION,
                "stage": "math",
                "ocr_records_sha256": _records_digest(ocr_records),
                "dataset": data_fingerprint,
                "model": math_model_fingerprint,
                "batch_size": args.math_batch_size,
                "adapter": "qwen-boxed-math-v1",
            }
            math_checkpoint = output_dir / "predictions.jsonl"
            if stage_is_complete(ocr_records, math_checkpoint, math_identity):
                predictions = read_jsonl(math_checkpoint)
                runtime["math"] = {"status": "skipped", "reason": "matching checkpoint already complete"}
            else:
                import torch

                math_torch, load_math, math_batch_factory = _load_math_adapter(args.math_model_dir)
                started = _runtime_start(math_torch)
                math_model = tokenizer = None
                try:
                    math_model, tokenizer = load_math()
                    math_batch = math_batch_factory(math_model, tokenizer)
                    predictions = run_stage(
                        ocr_records, math_checkpoint, args.math_batch_size, math_batch,
                        stage="math", identity=math_identity,
                    )
                    runtime["math"] = _runtime_finish(math_torch, started, len(ocr_records))
                    runtime["math"]["status"] = "measured"
                finally:
                    del math_model, tokenizer
                    gc.collect()
                    if math_torch.cuda.is_available():
                        math_torch.cuda.empty_cache()
            score = invoke_eval_cli(predictions, ground_truth, output_dir)
            report_label = args.report_label
            if args.smoke_gate:
                report_label = "CMM-Math A10 真模型冒烟（仓库 dataset 10 题）"
            report = build_report(
                predictions, ground_truth, metadata, label=report_label,
                runtime=runtime, score=score, account_quota_note=args.account_quota_note,
            )
            runtime["total_seconds"] = round(time.perf_counter() - run_started, 3)
            write_report(output_dir, report)
            if args.smoke_gate:
                if report["overall"]["total"] != 10:
                    raise ValueError("A10 smoke gate requires exactly 10 scored questions")
                if report["overall"]["format_correct"] != 10:
                    raise ValueError("A10 smoke gate failed: at least one prediction has an invalid output format")
                for stage in ("ocr", "math"):
                    details = runtime.get(stage, {})
                    if details.get("status") != "measured" or not details.get("seconds_per_item"):
                        raise ValueError(f"A10 smoke gate lacks current runtime evidence for {stage}")
                    peak = details.get("peak_allocated_gib")
                    if peak is None or peak >= 24:
                        raise ValueError(f"A10 smoke gate failed: {stage} peak allocated memory is {peak!r} GiB")
                    reserved = details.get("peak_reserved_gib")
                    if reserved is None or reserved >= 24:
                        raise ValueError(f"A10 smoke gate failed: {stage} peak reserved memory is {reserved!r} GiB")
                gate = {
                    "status": "passed",
                    "question_count": 10,
                    "models": {"ocr": ocr_model_fingerprint, "math": math_model_fingerprint},
                    "runtime": runtime,
                    "format_correct": report["overall"]["format_correct"],
                }
                (output_dir / "smoke_gate.json").write_text(
                    json.dumps(gate, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
                )
        print(json.dumps(report["overall"], ensure_ascii=False))
        print(f"report: {output_dir / 'report.json'}")
        return 0
    except Exception as exc:
        print(f"run_eval.py: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
