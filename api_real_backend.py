"""Adapter for the repository's existing local Ovis and Qwen inference code."""

from __future__ import annotations

import tempfile
from pathlib import Path

from api import BackendUnavailable, QuestionTag, SolveResult, ValidatedImage


def infer_with_local_models(image: ValidatedImage, tag: QuestionTag) -> SolveResult:
    # Require both local directories before importing Transformers or invoking
    # from_pretrained. This prevents an API request from trying to download a
    # missing model from a remote registry.
    model_root = Path("model")
    math_model_root = Path("model_math")
    if not model_root.is_dir() or not math_model_root.is_dir():
        raise BackendUnavailable("Local model directories are missing.")

    try:
        from ovis_ocr import process_ocr
        from qwen_math import process_math
    except (ImportError, OSError) as exc:
        raise BackendUnavailable("Inference dependencies are unavailable.") from exc

    suffix = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}[image.media_type]
    try:
        with tempfile.TemporaryDirectory(prefix="math-solver-api-") as directory:
            image_path = Path(directory) / ("upload" + suffix)
            image_path.write_bytes(image.data)
            input_record = {"image": image_path.name, "tag": tag}
            ocr_records = process_ocr(directory, [input_record], batch_size=1)
            if not ocr_records or not isinstance(ocr_records[0], dict):
                raise BackendUnavailable("The OCR stage returned no structured result.")
            if ocr_records[0].get("query") == "OCR failed":
                raise BackendUnavailable("The OCR stage returned its degraded failure marker.")
            math_records = process_math(ocr_records, strict=True)
    except (ImportError, FileNotFoundError, OSError) as exc:
        raise BackendUnavailable("Local models or their dependencies could not be loaded.") from exc

    if not math_records or not isinstance(math_records[0], dict):
        raise RuntimeError("The inference pipeline returned no structured result.")
    item = math_records[0]
    return SolveResult(
        tag=tag,
        query=ocr_records[0].get("query"),
        step=item.get("step") if isinstance(item.get("step"), str) else None,
        answer=item.get("answer") if isinstance(item.get("answer"), str) else None,
    )
