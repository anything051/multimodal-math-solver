#!/usr/bin/env python3
"""Build a deterministic, rendered CMM-Math test subset.

Only ``test_data.jsonl`` is read from the Hugging Face dataset. Source images
are extracted on demand from its ``images.zip`` archive; the training split is
never opened. The renderer needs Pillow and Matplotlib, but no model or GPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import tempfile
import urllib.request
import zipfile
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterable


DATASET_ID = "ecnu-icalk/cmm-math"
DATASET_REVISION = "5b227e818a47ebfd0090b4fdcaac38cbf8cb7aa3"
TEST_URL = f"https://huggingface.co/datasets/{DATASET_ID}/resolve/{DATASET_REVISION}/test_data.jsonl"
IMAGE_ARCHIVE_SOURCES = {
    "huggingface": f"https://huggingface.co/datasets/{DATASET_ID}/resolve/{DATASET_REVISION}/images.zip",
    "hf-mirror": f"https://hf-mirror.com/datasets/{DATASET_ID}/resolve/{DATASET_REVISION}/images.zip",
}
DEFAULT_IMAGE_SOURCE = "huggingface"
DEFAULT_MANIFEST = Path(__file__).with_name("sample_manifest.json")
CHOICE_ANSWER = re.compile(r"^[A-F]$", re.IGNORECASE)
PLAIN_NUMBER = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$")
EXPLANATION_MARKERS = re.compile(r"证明|求证|论证|解释|说明|推导|因为|所以|\n")
JUDGEMENT_MARKERS = re.compile(r"判断|正误|正确或错误|是否成立|真命题|假命题")
NON_AUTOSCORE_QUESTION = re.compile(r"证明|求证|论证|解释|说明|推导|分析|判断|正误|是否成立")
JUDGEMENT_ANSWERS = {"正确", "错误", "是", "否", "对", "错", "√", "×", "对/错", "正确/错误"}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc.msg}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: each line must be an object")
            rows.append(value)
    return rows


def download_test_rows() -> list[dict[str, Any]]:
    request = urllib.request.Request(TEST_URL, headers={"User-Agent": "cmm-math-eval-package/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        content = response.read().decode("utf-8")
    return [json.loads(line) for line in content.splitlines() if line.strip()]


def download_image_archive(source: str, destination: Path) -> Path:
    """Download and cache the pinned image archive from a supported source."""
    try:
        url = IMAGE_ARCHIVE_SOURCES[source]
    except KeyError as exc:
        raise ValueError(f"unsupported image source {source!r}; choose from {', '.join(IMAGE_ARCHIVE_SOURCES)}") from exc

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and zipfile.is_zipfile(destination):
        return destination

    partial = destination.with_name(destination.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "cmm-math-eval-package/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
        if not zipfile.is_zipfile(partial):
            raise ValueError(f"download from {source} is not a valid ZIP archive")
        partial.replace(destination)
    finally:
        if partial.exists():
            partial.unlink()
    return destination


def grade_band(level: str) -> str | None:
    level = str(level).strip()
    if re.fullmatch(r"[一二三四五六]年级", level):
        return "小学"
    if re.fullmatch(r"[七八九]年级", level):
        return "初中"
    if re.fullmatch(r"高[一二三]", level):
        return "高中"
    return None


def image_names(value: Any) -> list[str]:
    """Normalize the JSON/list representation used by the hosted JSONL."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            value = [value] if value.strip() else []
    if not isinstance(value, (list, tuple)):
        return []
    return [str(item) for item in value if isinstance(item, str) and item.strip()]


def _usable_fill_answer(answer: Any, question: str) -> bool:
    if not isinstance(answer, str):
        return False
    answer = answer.strip()
    if not answer or len(answer) > 48 or EXPLANATION_MARKERS.search(answer):
        return False
    if JUDGEMENT_MARKERS.search(question) or answer in JUDGEMENT_ANSWERS or answer.lower() in {"null", "none", "[]", "<imagehere>"}:
        return False
    if NON_AUTOSCORE_QUESTION.search(question):
        return False
    if CHOICE_ANSWER.fullmatch(answer):
        return False
    if answer in {"图片", "见图", "如图", "图中"}:
        return False
    if PLAIN_NUMBER.fullmatch(answer):
        return True
    # Keep only short answer strings. Multi-step prose and analysis answers are
    # filtered out; non-numeric values are scored by exact string match.
    return not EXPLANATION_MARKERS.search(answer) and len(answer) <= 24


def classify(row: dict[str, Any]) -> dict[str, Any] | None:
    """Return normalized sampling metadata for a scoreable row, else ``None``."""
    source_id = str(row.get("id", "")).strip()
    band = grade_band(str(row.get("level", "")))
    question = str(row.get("question", "")).strip()
    answer = row.get("answer")
    options = row.get("options")
    if not source_id or band is None or not question or not isinstance(answer, str):
        return None
    if isinstance(options, list):
        has_options = bool(options)
    else:
        options_text = str(options or "").strip()
        try:
            parsed_options = json.loads(options_text)
            has_options = bool(parsed_options) if isinstance(parsed_options, list) else bool(options_text)
        except json.JSONDecodeError:
            has_options = bool(options_text)
    normalized_answer = answer.strip()
    if (
        has_options and CHOICE_ANSWER.fullmatch(normalized_answer)
        and not NON_AUTOSCORE_QUESTION.search(question)
    ):
        question_type = "选择题"
        normalized_answer = normalized_answer.upper()
    elif not has_options and _usable_fill_answer(normalized_answer, question):
        question_type = "填空题"
    else:
        return None
    names = image_names(row.get("image"))
    return {
        "id": source_id,
        "grade_band": band,
        "question_type": question_type,
        "has_image": bool(names),
        "image_names": names,
        "answer": normalized_answer,
    }


def eligible_rows(rows: Iterable[dict[str, Any]]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    result = []
    seen: set[str] = set()
    for row in rows:
        meta = classify(row)
        if meta is None:
            continue
        if meta["id"] in seen:
            raise ValueError(f"duplicate CMM-Math test id {meta['id']!r}")
        seen.add(meta["id"])
        result.append((row, meta))
    return result


def _stable_rank(seed: int, source_id: str) -> str:
    return hashlib.sha256(f"{seed}:{source_id}".encode("utf-8")).hexdigest()


def stratified_manifest(
    rows: Iterable[dict[str, Any]], *, seed: int = 2026, sample_size: int = 500,
    robust_size: int = 100,
) -> dict[str, Any]:
    eligible = eligible_rows(rows)
    if len(eligible) < sample_size:
        raise ValueError(f"only {len(eligible)} scoreable test rows; cannot sample {sample_size}")
    strata: dict[tuple[str, str, bool], list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for pair in eligible:
        meta = pair[1]
        strata[(meta["grade_band"], meta["question_type"], meta["has_image"])].append(pair)
    ordered_keys = sorted(strata, key=lambda key: (key[0], key[1], key[2]))

    # Proportional allocation with largest-remainder rounding, capped by each
    # stratum's population. The stable SHA-256 rank avoids Python RNG drift.
    quotas = {key: sample_size * len(strata[key]) / len(eligible) for key in ordered_keys}
    allocation = {key: min(len(strata[key]), math.floor(quotas[key])) for key in ordered_keys}
    remaining = sample_size - sum(allocation.values())
    order = sorted(ordered_keys, key=lambda key: (-(quotas[key] - math.floor(quotas[key])), key))
    while remaining:
        progressed = False
        for key in order:
            if allocation[key] < len(strata[key]):
                allocation[key] += 1
                remaining -= 1
                progressed = True
                if remaining == 0:
                    break
        if not progressed:
            raise ValueError("stratified allocation exceeded eligible rows")

    selected: list[dict[str, Any]] = []
    for key in ordered_keys:
        ranked = sorted(strata[key], key=lambda pair: _stable_rank(seed, pair[1]["id"]))
        for _, meta in ranked[:allocation[key]]:
            # Commit only IDs and sampling strata, never holdout answers,
            # question text, or source image references.
            selected.append({
                "id": meta["id"], "grade_band": meta["grade_band"],
                "question_type": meta["question_type"], "has_image": meta["has_image"],
            })
    if robust_size > len(selected):
        raise ValueError("robust_size cannot exceed sample_size")
    robust_ids = {
        item["id"] for item in sorted(selected, key=lambda item: _stable_rank(seed + 1, item["id"]))[:robust_size]
    }
    for item in selected:
        item["robust"] = item["id"] in robust_ids

    return {
        "dataset": DATASET_ID,
        "revision": DATASET_REVISION,
        "seed": seed,
        "sample_size": sample_size,
        "eligible_count": len(eligible),
        "robust_size": robust_size,
        "strata_population": {
            _stratum_key(key): len(strata[key]) for key in ordered_keys
        },
        "strata_sample": {
            _stratum_key(key): allocation[key] for key in ordered_keys
        },
        "selected": selected,
    }


def _stratum_key(key: tuple[str, str, bool]) -> str:
    return f"{key[0]}|{key[1]}|{'含图' if key[2] else '无图'}"


def _font(size: int):
    import os
    from PIL import ImageFont

    font_path = os.environ.get("CMM_EVAL_FONT")
    if font_path:
        path = Path(font_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"CMM_EVAL_FONT does not exist: {path}")
        return ImageFont.truetype(str(path), size=size, index=0)
    return ImageFont.load_default(size=size)


def render_question(
    text: str, destination: Path, diagram: Path | list[Path] | None = None, *, width: int = 1280,
) -> None:
    """Render Chinese text and inline math to a clean PNG using CPU only."""
    import os
    from PIL import Image, ImageDraw

    destination.parent.mkdir(parents=True, exist_ok=True)
    mpl_dir = destination.parent / ".mplconfig"
    mpl_dir.mkdir(exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(mpl_dir)
    os.environ["XDG_CACHE_HOME"] = str(mpl_dir / "xdg-cache")
    fontconfig = mpl_dir / "fonts.conf"
    import importlib.util

    spec = importlib.util.find_spec("matplotlib")
    if spec is None or spec.origin is None:
        raise RuntimeError("Matplotlib installation path could not be resolved")
    font_dirs = [Path(spec.origin).parent / "mpl-data" / "fonts" / "ttf"]
    configured_font = os.environ.get("CMM_EVAL_FONT")
    if configured_font:
        font_dirs.append(Path(configured_font).expanduser().resolve().parent)
    fontconfig.write_text(
        "<?xml version='1.0'?><fontconfig>"
        + "".join(f"<dir>{path}</dir>" for path in font_dirs)
        + f"<cachedir>{mpl_dir / 'fontconfig-cache'}</cachedir></fontconfig>",
        encoding="utf-8",
    )
    os.environ["FONTCONFIG_FILE"] = str(fontconfig)
    from matplotlib.font_manager import FontProperties
    from matplotlib.mathtext import MathTextParser

    margin = 56
    font_size = 34
    text_font = _font(font_size)
    parser = MathTextParser("agg")
    math_prop = FontProperties(size=font_size)
    max_width = width - 2 * margin
    runs_by_line: list[list[tuple[str, Any]]] = [[]]
    x_width = 0

    def add_run(kind: str, value: Any, run_width: int) -> None:
        nonlocal x_width
        if x_width and x_width + run_width > max_width:
            runs_by_line.append([])
            x_width = 0
        runs_by_line[-1].append((kind, value))
        x_width += run_width

    for raw_line in text.splitlines() or [text]:
        if runs_by_line[-1] and runs_by_line[-1][-1] != ("newline", None):
            runs_by_line.append([])
            x_width = 0
        for part in re.split(r"(\$[^$]+\$)", raw_line):
            if not part:
                continue
            if part.startswith("$") and part.endswith("$"):
                expression = part[1:-1].strip()
                try:
                    parsed = parser.parse(expression, dpi=120, prop=math_prop)
                    formula = Image.frombytes("RGBA", parsed.image.get_size(), parsed.image.as_rgba_str())
                    if formula.width > max_width:
                        factor = max_width / formula.width
                        formula = formula.resize((max_width, max(1, int(formula.height * factor))), Image.Resampling.LANCZOS)
                    add_run("math", formula, formula.width + 6)
                except Exception:
                    # Keep unusual LaTeX visible if Matplotlib mathtext cannot parse it.
                    for character in part:
                        add_run("text", character, int(ImageDraw.Draw(Image.new("RGB", (2, 2))).textlength(character, font=text_font)))
                continue
            draw_probe = ImageDraw.Draw(Image.new("RGB", (2, 2)))
            for character in part:
                if character == "\t":
                    character = "    "
                char_width = int(draw_probe.textlength(character, font=text_font))
                add_run("text", character, max(1, char_width))

    line_height = font_size + 22
    diagram_paths = [diagram] if isinstance(diagram, Path) else (diagram or [])
    diagram_images = []
    for diagram_path in diagram_paths:
        if diagram_path.exists():
            with Image.open(diagram_path) as source:
                image = source.convert("RGB")
            image.thumbnail((max_width, 440), Image.Resampling.LANCZOS)
            diagram_images.append(image)
    diagram_height = sum(image.height + 24 for image in diagram_images)
    height = margin * 2 + max(1, len(runs_by_line)) * line_height + diagram_height
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    y = margin
    for line in runs_by_line:
        x = margin
        for kind, value in line:
            if kind == "math":
                canvas.paste(value, (x, y + max(0, (font_size - value.height) // 2)), value)
                x += value.width + 6
            else:
                draw.text((x, y), value, font=text_font, fill=(24, 30, 40))
                x += int(draw.textlength(value, font=text_font))
        y += line_height
    for diagram_image in diagram_images:
        x = (width - diagram_image.width) // 2
        canvas.paste(diagram_image, (x, y + 12))
        y += diagram_image.height + 24
    canvas.save(destination, format="PNG", optimize=True)


def _find_diagrams(
    row: dict[str, Any], image_dir: Path | None, archive: zipfile.ZipFile | None, temp_dir: Path,
) -> list[Path]:
    names = image_names(row.get("image"))
    if not names:
        return []
    resolved: list[Path] = []
    for name in names:
        if image_dir:
            candidate = image_dir / Path(name).name
            if candidate.is_file():
                resolved.append(candidate)
                continue
        if archive:
            member = next((member for member in archive.namelist() if Path(member).name == Path(name).name), None)
            if member:
                destination = temp_dir / Path(name).name
                if not destination.exists():
                    destination.write_bytes(archive.read(member))
                resolved.append(destination)
                continue
        raise FileNotFoundError(f"CMM-Math diagram missing for id={row.get('id')!r}: {name}")
    return resolved


def _perturb(source: Path, destination: Path, seed: int, source_id: str) -> None:
    from PIL import Image

    digest = hashlib.sha256(f"{seed}:{source_id}:perturb".encode("utf-8")).digest()
    angle = (int.from_bytes(digest[:2], "big") / 65535 * 2 - 1) * 2.0
    scale = 0.97 + int.from_bytes(digest[2:4], "big") / 65535 * 0.06
    with Image.open(source) as original:
        image = original.convert("RGB")
        width, height = image.size
        scaled = image.resize((max(1, round(width * scale)), max(1, round(height * scale))), Image.Resampling.BICUBIC)
        fitted = Image.new("RGB", (width, height), "white")
        fitted.paste(scaled, ((width - scaled.width) // 2, (height - scaled.height) // 2))
        fitted = fitted.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor="white")
        destination.parent.mkdir(parents=True, exist_ok=True)
        fitted.save(destination, format="PNG", optimize=True)


def _normalise_numeric_answer(answer: str) -> str:
    cleaned = answer.strip().replace("$", "")
    if PLAIN_NUMBER.fullmatch(cleaned):
        try:
            return f"{Decimal(cleaned):.6f}"
        except InvalidOperation:
            return cleaned
    try:
        from latex2sympy2 import latex2sympy

        numeric = float(latex2sympy(cleaned).evalf())
        if math.isfinite(numeric):
            return f"{numeric:.6f}"
    except Exception:
        pass
    return cleaned


def _write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def prepare_rows(
    rows: list[dict[str, Any]], output_dir: Path, *, manifest: dict[str, Any] | None = None,
    seed: int = 2026, sample_size: int = 500, robust_size: int = 100,
    image_dir: Path | None = None, image_archive: Path | None = None,
) -> dict[str, Any]:
    manifest = manifest or stratified_manifest(rows, seed=seed, sample_size=sample_size, robust_size=robust_size)
    wanted = {str(item["id"]): item for item in manifest["selected"]}
    available: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {
        meta["id"]: (row, meta) for row, meta in eligible_rows(rows)
    }
    missing = sorted(set(wanted) - set(available))
    if missing:
        raise ValueError(f"sample manifest ids missing from pinned test split: {missing[:5]}")

    archive: zipfile.ZipFile | None = zipfile.ZipFile(image_archive) if image_archive else None
    temp_dir = output_dir / ".source-cache" / "selected-images"
    input_records, truth_records, metadata_records = [], [], []
    robust_input, robust_truth, robust_metadata = [], [], []
    try:
        for source_id in [str(item["id"]) for item in manifest["selected"]]:
            row, meta = available[source_id]
            image_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", source_id) + ".png"
            clean_rel = f"images/{image_name}"
            question = str(row.get("question", "")).replace("<ImageHere>", "").strip()
            options = row.get("options")
            if meta["question_type"] == "选择题" and options:
                question = f"{question}\n\n{str(options).strip()}"
            diagrams = _find_diagrams(row, image_dir, archive, temp_dir)
            clean_path = output_dir / clean_rel
            render_question(question, clean_path, diagrams)
            answer = str(meta["answer"])
            if meta["question_type"] == "填空题":
                answer = _normalise_numeric_answer(answer)
            input_records.append({"image": clean_rel, "tag": meta["question_type"]})
            truth_records.append({"image": clean_rel, "tag": meta["question_type"], "steps": "", "answer": answer})
            metadata_records.append({
                "image": clean_rel, "source_id": source_id, "grade_band": meta["grade_band"],
                "question_type": meta["question_type"], "has_image": meta["has_image"], "robust": False,
            })
            if wanted[source_id].get("robust"):
                robust_rel = f"images_robust/{image_name}"
                _perturb(clean_path, output_dir / robust_rel, seed, source_id)
                robust_input.append({"image": robust_rel, "tag": meta["question_type"]})
                robust_truth.append({"image": robust_rel, "tag": meta["question_type"], "steps": "", "answer": answer})
                robust_metadata.append({
                    "image": robust_rel, "source_id": source_id, "grade_band": meta["grade_band"],
                    "question_type": meta["question_type"], "has_image": meta["has_image"], "robust": True,
                })
    finally:
        if archive:
            archive.close()

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(output_dir / "input.jsonl", input_records)
    _write_jsonl(output_dir / "gt.jsonl", truth_records)
    _write_jsonl(output_dir / "metadata.jsonl", metadata_records)
    _write_jsonl(output_dir / "robust_input.jsonl", robust_input)
    _write_jsonl(output_dir / "robust_gt.jsonl", robust_truth)
    _write_jsonl(output_dir / "robust_metadata.jsonl", robust_metadata)
    (output_dir / "sampling_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {
        "sampled": len(input_records), "robust": len(robust_input),
        "strata_population": manifest["strata_population"], "strata_sample": manifest["strata_sample"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-jsonl", type=Path, help="Use a local copy of test_data.jsonl instead of downloading it")
    parser.add_argument("--output-dir", type=Path, default=Path("eval_data"))
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--image-dir", type=Path, help="Directory containing the test split's diagram files")
    parser.add_argument("--image-archive", type=Path, help="Use a local images.zip instead of downloading one")
    parser.add_argument(
        "--source", choices=tuple(IMAGE_ARCHIVE_SOURCES), default=DEFAULT_IMAGE_SOURCE,
        help=f"Image archive source when downloading (default: {DEFAULT_IMAGE_SOURCE})",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--sample-size", type=int, default=500)
    parser.add_argument("--robust-size", type=int, default=100)
    args = parser.parse_args(argv)
    try:
        rows = load_jsonl(args.source_jsonl) if args.source_jsonl else download_test_rows()
        manifest = json.loads(args.manifest.read_text(encoding="utf-8")) if args.manifest.is_file() else None
        if (
            manifest is None or args.sample_size != manifest.get("sample_size")
            or args.seed != manifest.get("seed") or args.robust_size != manifest.get("robust_size")
        ):
            manifest = stratified_manifest(rows, seed=args.seed, sample_size=args.sample_size, robust_size=args.robust_size)
        archive = args.image_archive
        if any(item["has_image"] for item in manifest["selected"]) and not args.image_dir and not archive:
            archive_cache = Path(tempfile.gettempdir()) / f"cmm-math-images-{DATASET_REVISION}.zip"
            archive = download_image_archive(args.source, archive_cache)
        result = prepare_rows(rows, args.output_dir, manifest=manifest, image_dir=args.image_dir, image_archive=archive, seed=args.seed)
    except Exception as exc:
        print(f"prepare_dataset.py: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
