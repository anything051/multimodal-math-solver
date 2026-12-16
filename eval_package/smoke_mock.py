#!/usr/bin/env python3
"""Run the CPU-only fixture path from preparation through eval.py."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval_package.prepare_dataset import prepare_rows, stratified_manifest
from eval_package.run_eval import main as run_eval_main


def run(output_dir: Path) -> dict:
    rows = [
        {"id": "mock-choice", "image": [], "answer": "A", "level": "一年级", "question": "Mock choice $1+1$?", "options": "A. 2\nB. 3"},
        {"id": "mock-blank", "image": [], "answer": "1", "level": "七年级", "question": "Mock blank $0+1=$", "options": []},
    ]
    manifest = stratified_manifest(rows, seed=2026, sample_size=2, robust_size=1)
    prepare_rows(rows, output_dir, manifest=manifest, seed=2026)
    run_dir = output_dir / "run-mock"
    status = run_eval_main([
        "--data-dir", str(output_dir),
        "--input", str(output_dir / "input.jsonl"),
        "--gt", str(output_dir / "gt.jsonl"),
        "--metadata", str(output_dir / "metadata.jsonl"),
        "--output-dir", str(run_dir),
        "--ocr-batch-size", "1",
        "--math-batch-size", "1",
        "--mock",
        "--report-label", "Mock fixture smoke (not a model result)",
    ])
    if status:
        raise AssertionError(f"run_eval.py exited with {status}")
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    if report["overall"]["total"] != 2 or not report["mock_run"]:
        raise AssertionError("mock fixture smoke did not produce the expected report")
    if report.get("scoring_engine") != "repo eval.py CLI (--json)":
        raise AssertionError("eval.py CLI was not invoked")
    if not (output_dir / "run-mock" / "eval_report.json").is_file():
        raise AssertionError("eval.py result JSON was not archived")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Default: create and clean up a temporary directory")
    args = parser.parse_args()
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        report = run(args.output_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="cmm-mock-smoke-") as temporary:
            report = run(Path(temporary))
    print(json.dumps({"mock_run": report["mock_run"], "overall": report["overall"], "scoring_engine": report["scoring_engine"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
