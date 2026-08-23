"""Build the Kaggle datasets from repo sources (KAGGLE_IMPLEMENTATION_PROMPT
Steps 1-2).

Produces:
- kaggle/shared/envforge.zip  — the envforge package + benchmark runner
  (single source of truth for all three arm notebooks), plus
  envforge_kaggle.py and a dataset metadata file.
- kaggle/dataset_upload/      — copies of benchmark/v1 prompts + annotations
  (copy, never edit) with dataset metadata.

Run from the repo root:  python kaggle/build_shared.py
"""

from __future__ import annotations

import json
import pathlib
import shutil
import zipfile

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
KAGGLE_DIR = REPO_ROOT / "kaggle"


def build_core() -> None:
    out = KAGGLE_DIR / "shared"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    zip_path = out / "envforge.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for py in sorted((REPO_ROOT / "envforge").rglob("*.py")):
            if "__pycache__" in py.parts:
                continue
            zf.write(py, py.relative_to(REPO_ROOT))
        # namespace-package marker so `import benchmark.runner` works
        zf.writestr("benchmark/__init__.py", "")
        zf.write(REPO_ROOT / "benchmark" / "runner.py",
                 "benchmark/runner.py")
    shutil.copy(KAGGLE_DIR / "shared_src" / "envforge_kaggle.py",
                out / "envforge_kaggle.py")

    (out / "dataset-metadata.json").write_text(json.dumps({
        "title": "envforge-bench-core",
        "id": "parthivgod/envforge-bench-core",
        "licenses": [{"name": "MIT"}],
        "private": True,
    }, indent=2), encoding="utf-8")
    print(f"core dataset staged at {out} (envforge.zip + "
          f"envforge_kaggle.py + metadata)")


def build_bench_dataset() -> None:
    out = KAGGLE_DIR / "dataset_upload"
    out.mkdir(parents=True, exist_ok=True)
    for name in ("prompts.jsonl", "annotations.jsonl",
                 "benchmark_config.yaml"):
        shutil.copy(REPO_ROOT / "benchmark" / "v1" / name, out / name)
    (out / "dataset-metadata.json").write_text(json.dumps({
        "title": "envforge-bench-v1",
        "id": "parthivgod/envforge-bench-v1",
        "licenses": [{"name": "MIT"}],
        "private": True,
    }, indent=2), encoding="utf-8")
    print(f"benchmark dataset staged at {out}")


if __name__ == "__main__":
    build_core()
    build_bench_dataset()
