"""Private Kaggle CPU runner for one EnvForge five-seed model batch."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

MODEL = "google/gemini-3.1-flash-lite-preview"
WORKING_ROOT = pathlib.Path(os.environ.get("ENVFORGE_OUTPUT_ROOT", "/kaggle/working"))
OUTPUT_ROOT = WORKING_ROOT / "five_seed_ppo" / "v1"


def _find_named_file(name: str) -> pathlib.Path:
    for base in (pathlib.Path("/kaggle/input"), pathlib.Path("../input")):
        if base.exists():
            matches = list(base.rglob(name))
            if matches:
                return matches[0]
    raise FileNotFoundError(f"could not find {name} in Kaggle inputs")


def _ensure_dependencies() -> None:
    try:
        import gymnasium  # noqa: F401
        import pydantic  # noqa: F401
        import stable_baselines3  # noqa: F401
        import yaml  # noqa: F401
    except ImportError:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "gymnasium",
                "stable-baselines3",
                "pydantic>=2.5,<3",
                "pyyaml",
            ],
            check=True,
        )


def _install_core() -> None:
    configured = os.environ.get("ENVFORGE_CORE_ZIP")
    if configured:
        core_zip = pathlib.Path(configured)
    else:
        try:
            core_zip = _find_named_file("envforge.zip")
        except FileNotFoundError:
            for base in (pathlib.Path("/kaggle/input"), pathlib.Path("../input")):
                if not base.exists():
                    continue
                for dsl_dir in base.rglob("envforge/dsl"):
                    sys.path.insert(0, str(dsl_dir.parent.parent))
                    return
            raise
    target = pathlib.Path(tempfile.gettempdir()) / "envforge_five_seed_core"
    if target.exists():
        shutil.rmtree(target)
    with zipfile.ZipFile(core_zip) as archive:
        archive.extractall(target)
    sys.path.insert(0, str(target))


def _input_root() -> pathlib.Path:
    configured = os.environ.get("ENVFORGE_INPUT_ROOT")
    if configured:
        candidate = pathlib.Path(configured)
        payload = candidate / "five_seed_payload.zip"
        if not payload.exists() and (candidate / "source_manifest.jsonl").exists():
            return candidate
    else:
        try:
            payload = _find_named_file("five_seed_payload.zip")
        except FileNotFoundError:
            return _find_named_file("source_manifest.jsonl").parent
    target = pathlib.Path(tempfile.gettempdir()) / "envforge_five_seed_input"
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    with zipfile.ZipFile(payload) as archive:
        archive.extractall(target)
    return target


def _load_reeval(path: pathlib.Path):
    spec = importlib.util.spec_from_file_location("five_seed_reeval_kaggle", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _copy_partial_records(input_root: pathlib.Path) -> int:
    copied = 0
    partial_root = input_root / "partial_results"
    for source in sorted(partial_root.glob("*/*/*/seed-*.json")):
        record = json.loads(source.read_text(encoding="utf-8"))
        if record["model"] != MODEL:
            continue
        destination = OUTPUT_ROOT / source.relative_to(partial_root)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        copied += 1
    return copied


def _record_set_hash(paths: list[pathlib.Path]) -> str:
    return hashlib.sha256(
        "".join(hashlib.sha256(path.read_bytes()).hexdigest() for path in paths).encode()
    ).hexdigest()


def main() -> None:
    started = time.perf_counter()
    _ensure_dependencies()
    _install_core()
    input_root = _input_root()
    reeval = _load_reeval(input_root / "code" / "five_seed_reeval.py")
    sources = reeval.select_model_sources(
        reeval.load_source_manifest(input_root / "source_manifest.jsonl"), MODEL
    )
    snapshot = json.loads((input_root / "snapshot.json").read_text(encoding="utf-8"))
    print(
        f"model={MODEL} environments={len(sources)} timesteps={reeval.TIMESTEPS} "
        f"device=cpu partial_snapshot_records={snapshot['partial_seed_records']}",
        flush=True,
    )
    if os.environ.get("ENVFORGE_DRY_RUN") == "1":
        print("dry-run validation complete", flush=True)
        return

    copied = _copy_partial_records(input_root)
    written = 0
    for index, source in enumerate(sources, start=1):
        written += reeval.evaluate_source(source, output_root=OUTPUT_ROOT)
        print(
            f"completed={index}/{len(sources)} copied={copied} written={written} "
            f"elapsed_seconds={time.perf_counter() - started:.2f}",
            flush=True,
        )

    model_paths = []
    for path in sorted(OUTPUT_ROOT.glob("*/*/*/seed-*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["model"] == MODEL:
            model_paths.append(path)
    expected = len(sources) * len(reeval.SEEDS)
    if len(model_paths) != expected:
        raise RuntimeError(f"expected {expected} model records, found {len(model_paths)}")

    environments, cells = reeval.summarize_results(OUTPUT_ROOT)
    reeval._write_csv(WORKING_ROOT / "five_seed_environments.csv", environments)
    reeval._write_csv(WORKING_ROOT / "five_seed_cells.csv", cells)
    completion = {
        "experiment_version": "1.0",
        "model": MODEL,
        "ppo_device": "cpu",
        "timesteps": reeval.TIMESTEPS,
        "seeds": list(reeval.SEEDS),
        "environments": len(sources),
        "seed_records": len(model_paths),
        "copied_partial_records": copied,
        "new_records": written,
        "record_set_sha256": _record_set_hash(model_paths),
        "elapsed_seconds": time.perf_counter() - started,
    }
    (WORKING_ROOT / "completion.json").write_text(
        json.dumps(completion, indent=2), encoding="utf-8"
    )
    print(json.dumps(completion, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
