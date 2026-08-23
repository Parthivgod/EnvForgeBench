"""Sandboxed execution of generated raw Python (Arm A / direct code).

Generated raw Python is the ONLY place unrestricted LLM output touches an
interpreter (AGENTS.md §3). First contact happens in an isolated subprocess
with a hard wall-clock timeout and a scrubbed environment (no credentials).
Only after the sandbox gate passes is the module imported in-process for
the full validator suite and RL evaluation — the same pattern the Kaggle
implementation prompt prescribes for Arm A.

Platform notes (honest limitations, Windows dev machine):
- wall-clock timeout: enforced (subprocess timeout, process killed on expiry)
- memory limit: not enforceable portably here (POSIX resource.setrlimit
  only); the timeout bounds runaway loops, and this is documented rather
  than silently claimed.
- network: cannot be disabled portably without OS support; the scrubbed
  environment withholds all credentials, and generated tasks instruct
  gymnasium+numpy imports only.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import pathlib

SANDBOX_TIMEOUT_SECONDS = 20

_HARNESS = r"""
import importlib.util, json, sys, traceback

path = sys.argv[1]
spec = importlib.util.spec_from_file_location("generated_env_module", path)
module = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(module)
except Exception:
    print(json.dumps({"ok": False, "stage": "import",
                      "error": traceback.format_exc(limit=3)}))
    sys.exit(0)

import gymnasium as gym

env_classes = [
    obj for obj in vars(module).values()
    if isinstance(obj, type) and issubclass(obj, gym.Env) and obj is not gym.Env
]
if not env_classes:
    print(json.dumps({"ok": False, "stage": "class_lookup",
                      "error": "no gym.Env subclass defined"}))
    sys.exit(0)

try:
    env = env_classes[0]()
    obs, _ = env.reset(seed=0)
    contained = env.observation_space.contains(obs)
    reward_sum = 0.0
    ended = False
    for i in range(200):
        obs, reward, terminated, truncated, _ = env.step(env.action_space.sample())
        reward_sum += reward
        if terminated or truncated:
            obs, _ = env.reset()
            ended = True
    print(json.dumps({
        "ok": True, "stage": "smoke",
        "obs_contained_first": bool(contained),
        "episode_ended_within_200_steps": ended,
        "action_n": int(env.action_space.n),
        "obs_shape": list(env.observation_space.shape),
    }))
except Exception:
    print(json.dumps({"ok": False, "stage": "execution",
                      "error": traceback.format_exc(limit=3)}))
"""


def run_code_in_sandbox(code: str,
                        timeout: int = SANDBOX_TIMEOUT_SECONDS) -> dict:
    """Execute generated Python in an isolated subprocess; return its report."""
    with tempfile.TemporaryDirectory(prefix="envforge_sandbox_") as tmp:
        module_path = pathlib.Path(tmp) / "generated_env.py"
        module_path.write_text(code, encoding="utf-8")
        scrubbed_env = {
            k: v for k, v in os.environ.items()
            if not any(s in k.upper() for s in
                       ("KEY", "TOKEN", "SECRET", "PASSWORD", "PROXY",
                        "CREDENTIAL", "KAGGLE"))
        }
        scrubbed_env["PATH"] = os.environ.get("PATH", "")
        scrubbed_env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", "")
        try:
            proc = subprocess.run(
                [sys.executable, "-c", _HARNESS, str(module_path)],
                capture_output=True, text=True, timeout=timeout,
                env=scrubbed_env, cwd=tmp,
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "stage": "timeout",
                    "error": f"sandbox exceeded {timeout}s wall clock"}
        stdout = proc.stdout.strip()
        for line in reversed(stdout.splitlines()):
            line = line.strip()
            if line.startswith("{"):
                try:
                    return json.loads(line)
                except json.JSONDecodeError:
                    continue
        return {"ok": False, "stage": "no_report",
                "error": (proc.stderr or stdout)[:500] or "no output"}


def import_generated_env(code: str, module_name: str = "generated_env_module"):
    """Import sandbox-approved generated code IN-PROCESS.

    SECURITY: only call this after run_code_in_sandbox() returned ok=True.
    The sandbox gate is the isolation boundary for first contact; this
    in-process import exists so the shared validators and the RL evaluator
    can run on the same object as the DSL arms (fair comparison).
    """
    import importlib.util

    with tempfile.TemporaryDirectory(prefix="envforge_import_") as tmp:
        module_path = pathlib.Path(tmp) / "generated_env.py"
        module_path.write_text(code, encoding="utf-8")
        spec = importlib.util.spec_from_file_location(module_name, module_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)  # noqa: S307 — sandbox-gated by caller
    import gymnasium as gym

    env_classes = [
        obj for obj in vars(module).values()
        if isinstance(obj, type) and issubclass(obj, gym.Env) and obj is not gym.Env
    ]
    if not env_classes:
        raise ValueError("generated code defines no gym.Env subclass")
    return env_classes[0]
