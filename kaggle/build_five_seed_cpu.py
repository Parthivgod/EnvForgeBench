"""Stage the private input dataset and CPU-only Kaggle kernels for Step 2."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import pathlib
import shutil
import zipfile

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
KAGGLE_ROOT = REPO_ROOT / "kaggle"
INPUT_ROOT = KAGGLE_ROOT / "five_seed_input"
KERNEL_SOURCE = KAGGLE_ROOT / "five_seed_cpu_src" / "kernel.py"
PARTIAL_ROOT = REPO_ROOT / "results" / "raw" / "five_seed_ppo" / "v1"

MODELS = {
    "gpt": {
        "model": "openai/gpt-5.4-nano-2026-03-17",
        "kernel_id": "parthivgod/envforge-five-seed-gpt-cpu",
        "title": "EnvForge Five Seed GPT CPU",
    },
    "gemini31": {
        "model": "google/gemini-3.1-flash-lite-preview",
        "kernel_id": "parthivgod/envforge-five-seed-gemini-31-cpu",
        "title": "EnvForge Five Seed Gemini 31 CPU",
    },
    "gemini3": {
        "model": "google/gemini-3-flash-preview",
        "kernel_id": "parthivgod/envforge-five-seed-gemini-3-cpu",
        "title": "EnvForge Five Seed Gemini 3 CPU",
    },
}


def _load_reeval_module():
    path = REPO_ROOT / "experiments" / "five_seed_reeval.py"
    spec = importlib.util.spec_from_file_location("five_seed_reeval_build", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _replace_generated_directory(path: pathlib.Path) -> None:
    resolved = path.resolve()
    if resolved.parent != KAGGLE_ROOT.resolve():
        raise ValueError(f"refusing to replace unexpected directory: {resolved}")
    if resolved.exists():
        shutil.rmtree(resolved)
    resolved.mkdir(parents=True)


def build_input_dataset() -> dict[str, object]:
    """Copy the 804 gated source records and current partial seed records."""
    reeval = _load_reeval_module()
    sources = reeval.discover_sources()
    _replace_generated_directory(INPUT_ROOT)
    manifest_rows: list[dict[str, object]] = []
    for source in sources:
        record = source["record"]
        staged_relative = pathlib.Path("sources") / record["method"] / reeval._safe_slug(
            record["model"]
        ) / f"{record['task_id']}.json"
        destination = INPUT_ROOT / staged_relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source["source_path"], destination)
        manifest_rows.append(
            {
                "source_record": str(source["source_path"].relative_to(REPO_ROOT)),
                "staged_record": staged_relative.as_posix(),
                "source_record_sha256": source["source_record_sha256"],
                "environment_sha256": source["environment_sha256"],
                "task_id": record["task_id"],
                "method": record["method"],
                "model": record["model"],
            }
        )
    manifest_path = INPUT_ROOT / "source_manifest.jsonl"
    manifest_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in manifest_rows),
        encoding="utf-8",
    )

    partial_paths = sorted(PARTIAL_ROOT.glob("*/*/*/seed-*.json"))
    for source in partial_paths:
        relative = source.relative_to(PARTIAL_ROOT)
        destination = INPUT_ROOT / "partial_results" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)

    code_dir = INPUT_ROOT / "code"
    code_dir.mkdir()
    shutil.copy2(REPO_ROOT / "experiments" / "five_seed_reeval.py", code_dir)

    source_set_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    partial_set_hash = hashlib.sha256(
        "".join(hashlib.sha256(path.read_bytes()).hexdigest() for path in partial_paths).encode()
    ).hexdigest()
    snapshot = {
        "experiment_version": "1.0",
        "timesteps": 8000,
        "seeds": [0, 1, 2, 3, 4],
        "ppo_device": "cpu",
        "source_records": len(manifest_rows),
        "partial_seed_records": len(partial_paths),
        "source_manifest_sha256": source_set_hash,
        "partial_record_set_sha256": partial_set_hash,
    }
    (INPUT_ROOT / "snapshot.json").write_text(
        json.dumps(snapshot, indent=2), encoding="utf-8"
    )
    (INPUT_ROOT / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "title": "envforge-five-seed-input-v1",
                "id": "parthivgod/envforge-five-seed-input-v1",
                "licenses": [{"name": "MIT"}],
                "private": True,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    payload_path = INPUT_ROOT / "five_seed_payload.zip"
    with zipfile.ZipFile(payload_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(INPUT_ROOT.rglob("*")):
            if not path.is_file() or path.name in {
                "dataset-metadata.json",
                "five_seed_payload.zip",
            }:
                continue
            archive.write(path, path.relative_to(INPUT_ROOT))
    for directory in (INPUT_ROOT / "sources", INPUT_ROOT / "partial_results", code_dir):
        if directory.exists():
            shutil.rmtree(directory)
    manifest_path.unlink()
    (INPUT_ROOT / "snapshot.json").unlink()
    return snapshot


def build_kernels() -> None:
    """Render three private CPU-only kernels from one source template."""
    template = KERNEL_SOURCE.read_text(encoding="utf-8")
    for slug, config in MODELS.items():
        output = KAGGLE_ROOT / "notebooks" / f"five_seed_{slug}_cpu"
        output.mkdir(parents=True, exist_ok=True)
        (output / "kernel.py").write_text(
            template.replace("__MODEL_ID__", str(config["model"])), encoding="utf-8"
        )
        (output / "kernel-metadata.json").write_text(
            json.dumps(
                {
                    "id": config["kernel_id"],
                    "title": config["title"],
                    "code_file": "kernel.py",
                    "language": "python",
                    "kernel_type": "script",
                    "is_private": True,
                    "enable_gpu": False,
                    "enable_internet": True,
                    "dataset_sources": [
                        "parthivgod/envforge-bench-core",
                        "parthivgod/envforge-five-seed-input-v1",
                    ],
                    "competition_sources": [],
                    "kernel_sources": [],
                    "model_sources": [],
                },
                indent=2,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    print(json.dumps(build_input_dataset(), indent=2))
    build_kernels()
    print("staged private CPU kernels for gpt, gemini31, and gemini3")
