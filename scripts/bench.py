"""Compare synchronized Metal inference on one Qwen4 checkpoint."""
import os
from pathlib import Path
import shlex
from statistics import median
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
if len(sys.argv) != 2:
    sys.exit("Usage: python3 scripts/bench.py /path/to/qwen-bench")
model = os.environ.get("QWEN4_MODEL_PATH") or os.environ.get("LLAMACPP_MODEL_PATH")
if not model and (root / ".env").is_file():
    paths = {}
    for line in (root / ".env").read_text().splitlines():
        key, _, value = line.strip().removeprefix("export ").partition("=")
        if key.strip() in ("QWEN4_MODEL_PATH", "LLAMACPP_MODEL_PATH"):
            paths[key.strip()] = " ".join(shlex.split(value, comments=True))
    model = paths.get("QWEN4_MODEL_PATH") or paths.get("LLAMACPP_MODEL_PATH")
if not model:
    sys.exit("Set QWEN4_MODEL_PATH to the first GGUF shard")
# Preserve shard names even when the checkpoint is a symlink.
model = os.path.abspath(model)
fixture = root / "crates/qwen4-candle/tests/fixtures/tool.ref"


def measure(name, rows):
    pairs = [tuple(map(float, row.split())) for row in rows]
    if len(pairs) != 3 or any(len(p) != 2 or min(p) <= 0 for p in pairs):
        raise ValueError(f"{name}: unexpected timings {pairs}")
    pp, tg = map(median, zip(*pairs))
    print(f"{name}: pp128 {pp:.4f}s ({128/pp:.2f} tok/s), "
          f"decode32 {tg:.4f}s ({32/tg:.2f} tok/s)", flush=True)
    return pp, tg


llama = subprocess.run([sys.argv[1], model], input=fixture.read_text(),
                       text=True, stdout=subprocess.PIPE, check=True)
reference = measure("llama.cpp", llama.stdout.splitlines())
candle = subprocess.run(
    ["cargo", "test", "--release", "-p", "qwen4-candle", "--features", "metal",
     "--lib", "replay_benchmark", "--", "--ignored", "--nocapture", "--test-threads=1"],
    env=dict(os.environ, QWEN4_MODEL_PATH=model), cwd=root,
    text=True, stdout=subprocess.PIPE, check=True)
actual = measure("Candle", (line.split("REPLAY ")[1] for line in
                             candle.stdout.splitlines() if "REPLAY " in line))
print(f"Candle / llama.cpp (time): pp {actual[0]/reference[0]:.2f}x, "
      f"decode {actual[1]/reference[1]:.2f}x")
