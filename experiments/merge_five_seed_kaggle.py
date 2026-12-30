"""Validate and append completed Kaggle five-seed outputs to raw results.

This utility never runs PPO or calls an LLM. By default it performs a read-only
integrity check. Passing ``--apply`` copies only missing seed records and refuses
to overwrite or accept a conflicting existing raw record.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import shutil
import sys
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from experiments import five_seed_reeval

DOWNLOAD_ROOT = REPO_ROOT / "results" / "kaggle" / "five_seed_cpu"
RAW_ROOT = REPO_ROOT / "results" / "raw" / "five_seed_ppo" / "v1"
BATCHES = {
    "gpt": "openai/gpt-5.4-nano-2026-03-17",
    "gemini31": "google/gemini-3.1-flash-lite-preview",
    "gemini3": "google/gemini-3-flash-preview",
}


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _record_set_hash(paths: list[pathlib.Path]) -> str:
    return hashlib.sha256("".join(_sha256(path) for path in paths).encode()).hexdigest()


def _load(path: pathlib.Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"{path}: expected a JSON object")
    return value


def _source_index() -> dict[tuple[str, str, str], dict[str, Any]]:
    sources = five_seed_reeval.discover_sources()
    if len(sources) != 804:
        raise ValueError(f"expected 804 stored solvable environments, found {len(sources)}")
    return {
        (
            source["record"]["method"],
            source["record"]["model"],
            source["record"]["task_id"],
        ): source
        for source in sources
    }


def _validate_batch(
    batch: str,
    model: str,
    sources: dict[tuple[str, str, str], dict[str, Any]],
) -> tuple[list[pathlib.Path], dict[str, Any]]:
    batch_root = DOWNLOAD_ROOT / batch
    raw_root = batch_root / "five_seed_ppo" / "v1"
    completion = _load(batch_root / "completion.json")
    expected_sources = {
        key: source for key, source in sources.items() if key[1] == model
    }
    expected_records = len(expected_sources) * len(five_seed_reeval.SEEDS)
    required_manifest = {
        "experiment_version": "1.0",
        "model": model,
        "ppo_device": "cpu",
        "timesteps": five_seed_reeval.TIMESTEPS,
        "seeds": list(five_seed_reeval.SEEDS),
        "environments": len(expected_sources),
        "seed_records": expected_records,
    }
    for field, expected in required_manifest.items():
        if completion.get(field) != expected:
            raise ValueError(
                f"{batch}/completion.json: {field}={completion.get(field)!r}, "
                f"expected {expected!r}"
            )

    paths = sorted(raw_root.glob("*/*/*/seed-*.json"))
    if len(paths) != expected_records:
        raise ValueError(f"{batch}: expected {expected_records} records, found {len(paths)}")
    if _record_set_hash(paths) != completion["record_set_sha256"]:
        raise ValueError(f"{batch}: record-set hash does not match completion manifest")

    seen: set[tuple[str, str, str, int]] = set()
    for path in paths:
        record = _load(path)
        relative = path.relative_to(raw_root)
        method, model_slug, task_id, filename = relative.parts
        seed = int(filename.removeprefix("seed-").removesuffix(".json"))
        identity = (method, model, task_id)
        source = expected_sources.get(identity)
        if source is None:
            raise ValueError(f"{path}: no matching frozen stored environment")
        expected_fields = {
            "experiment_version": "1.0",
            "method": method,
            "model": model,
            "task_id": task_id,
            "rl_seed": seed,
            "timesteps": five_seed_reeval.TIMESTEPS,
            "source_record_sha256": source["source_record_sha256"],
            "environment_sha256": source["environment_sha256"],
        }
        if model_slug != five_seed_reeval._safe_slug(model):
            raise ValueError(f"{path}: model path slug does not match record model")
        for field, expected in expected_fields.items():
            if record.get(field) != expected:
                raise ValueError(
                    f"{path}: {field}={record.get(field)!r}, expected {expected!r}"
                )
        if record.get("rl_thresholds") != source["record"].get("rl_thresholds"):
            raise ValueError(f"{path}: frozen RL thresholds do not match source")
        metrics = record.get("metrics") or {}
        if metrics.get("timesteps") != five_seed_reeval.TIMESTEPS:
            raise ValueError(f"{path}: metrics do not report 8,000 timesteps")
        record_key = (*identity, seed)
        if record_key in seen:
            raise ValueError(f"{path}: duplicate seed identity")
        seen.add(record_key)

    expected_keys = {
        (*identity, seed)
        for identity in expected_sources
        for seed in five_seed_reeval.SEEDS
    }
    if seen != expected_keys:
        raise ValueError(f"{batch}: record identities do not provide exact five-seed coverage")
    return paths, completion


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="append validated missing records to results/raw/five_seed_ppo/v1",
    )
    args = parser.parse_args()
    try:
        sources = _source_index()
        validated: list[tuple[pathlib.Path, pathlib.Path]] = []
        manifests: dict[str, dict[str, Any]] = {}
        for batch, model in BATCHES.items():
            paths, completion = _validate_batch(batch, model, sources)
            manifests[batch] = completion
            source_root = DOWNLOAD_ROOT / batch / "five_seed_ppo" / "v1"
            validated.extend((path, path.relative_to(source_root)) for path in paths)

        copied = 0
        matched = 0
        for source_path, relative in validated:
            destination = RAW_ROOT / relative
            if destination.exists():
                if _sha256(destination) != _sha256(source_path):
                    raise ValueError(
                        f"refusing to overwrite conflicting raw record: {destination}"
                    )
                matched += 1
                continue
            if args.apply:
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source_path, destination)
                copied += 1

        action = "appended" if args.apply else "would append"
        print(
            f"validated {len(validated)} Kaggle seed records; "
            f"matched {matched} existing raw records; {action} {copied if args.apply else len(validated) - matched}"
        )
        for batch, completion in manifests.items():
            print(
                f"{batch}: environments={completion['environments']} "
                f"records={completion['seed_records']} "
                f"record_set_sha256={completion['record_set_sha256']}"
            )
        return 0
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
