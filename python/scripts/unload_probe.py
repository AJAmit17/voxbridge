"""Measure what it takes to get a model's memory back: deleting it in-process, or ending the process.

Loads an mlx-audio model in a child process and prints one JSON line with the child's
footprint at each stage and the memory the whole system has available before, during and after.

    uv run --extra mlx python scripts/unload_probe.py maya-research/maya2-native
"""

import gc
import json
import subprocess
import sys
import time


def system_available_gb() -> float:
    """Memory macOS can hand out without swapping: free, inactive, speculative and purgeable pages."""
    out = subprocess.run(["vm_stat"], capture_output=True, text=True, check=True).stdout
    page = int(out.split("page size of ")[1].split()[0])
    pages = {
        line.split(":")[0]: int(line.split(":")[1].strip().rstrip("."))
        for line in out.splitlines()[1:]
        if ":" in line
    }
    keys = ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable")
    return sum(pages[k] for k in keys) * page / 1e9


def child(model_id: str) -> None:
    import mlx.core as mx
    from mlx_audio.tts.utils import load
    from tts_probe import footprint_gb

    stages = {"start": footprint_gb()}
    model = load(model_id)
    # One short generation, so lazily allocated buffers are counted too.
    for _ in model.generate("Hello.", stream=True):
        pass
    stages["loaded"] = footprint_gb()
    del model
    gc.collect()
    stages["after_delete"] = footprint_gb()
    mx.clear_cache()
    stages["after_clear_cache"] = footprint_gb()
    print(json.dumps({k: round(v, 2) for k, v in stages.items()}), flush=True)
    sys.stdin.readline()  # stay alive until the parent has sampled system memory


def main() -> None:
    if sys.argv[1] == "--child":
        child(sys.argv[2])
        return

    model_id = sys.argv[1]
    before = system_available_gb()
    proc = subprocess.Popen(
        [sys.executable, __file__, "--child", model_id],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    child_footprint = json.loads(proc.stdout.readline())
    while_alive = system_available_gb()
    proc.stdin.close()
    proc.wait()
    time.sleep(2)  # let the kernel reclaim the pages
    after_exit = system_available_gb()

    print(
        json.dumps(
            {
                "model": model_id,
                "child_footprint_gb": child_footprint,
                "system_available_gb": {
                    "before": round(before, 2),
                    "child_alive_after_in_process_unload": round(while_alive, 2),
                    "after_child_exit": round(after_exit, 2),
                },
            }
        )
    )


if __name__ == "__main__":
    main()
