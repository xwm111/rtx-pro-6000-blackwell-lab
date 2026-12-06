"""Layout shared by the converter and the benchmark client."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("Q4_WORK", ROOT / "work")).expanduser().resolve()
NINFER = WORK / "src" / "ninfer"
BASALT = WORK / "src" / "basalt"
WEIGHTS = WORK / "weights"
SHARDS = [
    WEIGHTS / f"Qwen4-35B-A3B-Uncensored-Q8_0-{index:05}-of-00002.gguf"
    for index in (1, 2)
]
