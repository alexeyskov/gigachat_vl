"""Recover the existing timed R3 supervisor after a process exit; keep its absolute deadline."""

import fcntl
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_image_grounding_v1 import atomic, read

OUT = ROOT / "research_results/continuations/r3_long_grounding_v1"
RUN = ROOT / "runs/research/r3_long_grounding_v1"
LOG = ROOT / "logs/research/r3_long_grounding_v1/supervisor.log"


def main():
    with (RUN / ".guard.lock").open("a") as own:
        try:
            fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        deadline = read(OUT / "budget.json")["deadline"]
        state_file = OUT / "recovery.json"
        state = read(state_file) if state_file.exists() else {}
        while time.time() < deadline - 90 and not (RUN / ".stop").exists():
            if (OUT / "finished.json").exists():
                return
            with (RUN / ".supervisor.lock").open("a") as lease:
                try:
                    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    time.sleep(45)
                    continue
            progress = (
                read(OUT / "status.json") if (OUT / "status.json").exists() else {}
            )
            signature = [
                progress.get("arm"),
                progress.get("step"),
                progress.get("round"),
                sum(
                    p.stat().st_size
                    for p in (OUT / "heldout").glob("*/*/predictions.jsonl")
                ),
            ]
            attempts = 1 + (
                state.get("attempts_at_position", 0)
                if signature == state.get("position")
                else 0
            )
            if attempts > 3:
                atomic(
                    OUT / "recovery.json",
                    dict(
                        state="needs inspection",
                        position=signature,
                        utc=time.time(),
                        attempts_at_position=attempts,
                        reason="repeated supervisor exits at identical progress",
                    ),
                )
                return
            state = dict(
                state="recovering",
                position=signature,
                utc=time.time(),
                attempts_at_position=attempts,
            )
            atomic(state_file, state)
            with LOG.open("a") as handle:
                handle.write(f"Guard resumed timed supervisor at {time.time()}\n")
                handle.flush()
                subprocess.run(
                    ["bash", "scripts/run_r3_long_trial.sh"],
                    cwd=ROOT,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                )
            time.sleep(10)


if __name__ == "__main__":
    main()
