"""One-off probe: which models respond through the local Model Proxy?"""

import dotenv

dotenv.load_dotenv(".env", override=True)

from dataclasses import dataclass  # noqa: E402

import kaggle_benchmarks as kbench  # noqa: E402


@dataclass
class S:
    width: int
    height: int


MODELS = [
    "google/gemini-3-flash-preview",
    "anthropic/claude-sonnet-5@default",
    "openai/gpt-oss-120b",
    "qwen/qwen3-next-80b-a3b-instruct",
    "deepseek-ai/deepseek-r1-0528",
    "google/gemini-3.1-flash-lite-preview",
    "ibm/granite-4.0-h-small",
    "openai/gpt-5.4-nano-2026-03-17",
]

for m in MODELS:
    try:
        llm = kbench.llms[m]
        with kbench.chats.new("probe"):
            r = llm.prompt("Return a 4x4 grid spec.", schema=S)
        print(m, "OK", r)
    except Exception as exc:  # noqa: BLE001
        print(m, "FAIL", type(exc).__name__, str(exc)[:140])
