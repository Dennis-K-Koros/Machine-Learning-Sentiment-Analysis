"""
log_env.py  -  Record the machine and software used for the experiments
=======================================================================

Writes a small JSON file (default: configs/env_specs.json) with the details the
paper needs for its "Experimental Setup / Hardware" section, so nobody has to
guess which machine, GPU or library versions produced the results.

The GPU is described with the SAME fields on every kind of machine, so the
files from different teammates can be compared directly:
    device_used    -> "cuda" (NVIDIA), "mps" (Apple silicon) or "cpu"
    gpu_type       -> what kind of GPU it is
    gpu_name       -> its name
    gpu_cores      -> number of GPU cores (Apple only; NVIDIA reports SMs differently)
    gpu_memory_gb  -> its memory (NVIDIA: VRAM; Apple: unified memory shared with the CPU)
    gpu_framework  -> the software PyTorch uses to talk to it (CUDA version / Metal)

Run from the repository root:
    python src/log_env.py                                         # -> configs/env_specs.json
    python src/log_env.py --out configs/benchmark_env_specs.json  # on the benchmark machine
"""

import argparse
import json
import platform
import subprocess
from pathlib import Path

import datasets
import torch
import transformers


def run(command):
    """Run a small system command and return its text output ('' if it fails)."""
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return ""


def cpu_name():
    """A readable CPU name (platform.processor() only says 'arm' on a Mac)."""
    if platform.system() == "Darwin":
        return run(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor()
    return platform.processor() or platform.machine()


def nvidia_gpu():
    """GPU details on a machine with an NVIDIA GPU (e.g. Google Colab)."""
    props = torch.cuda.get_device_properties(0)
    return {
        "device_used": "cuda",
        "gpu_type": "NVIDIA (dedicated graphics card)",
        "gpu_name": props.name,
        "gpu_cores": None,
        "gpu_memory_gb": round(props.total_memory / 1024**3, 2),
        "gpu_memory_type": "dedicated VRAM",
        "gpu_framework": f"CUDA {torch.version.cuda}",
    }


def apple_gpu():
    """GPU details on an Apple-silicon Mac (the GPU is built into the main chip)."""
    chip = run(["sysctl", "-n", "machdep.cpu.brand_string"])
    memory_bytes = run(["sysctl", "-n", "hw.memsize"])
    cores, metal = None, None
    # system_profiler lists the built-in GPU, its core count and Metal version.
    for line in run(["system_profiler", "SPDisplaysDataType"]).splitlines():
        line = line.strip()
        if line.startswith("Total Number of Cores:"):
            cores = int(line.split(":")[1])
        elif line.startswith("Metal Support:"):
            metal = line.split(":", 1)[1].strip()
    return {
        "device_used": "mps",
        "gpu_type": "Apple silicon (integrated in the main chip)",
        "gpu_name": f"{chip} GPU" if chip else "Apple silicon GPU",
        "gpu_cores": cores,
        "gpu_memory_gb": round(int(memory_bytes) / 1024**3, 1) if memory_bytes else None,
        "gpu_memory_type": "unified memory (shared with the CPU)",
        "gpu_framework": f"{metal} (PyTorch MPS backend)" if metal else "Metal (PyTorch MPS backend)",
    }


def no_gpu():
    """No usable GPU: everything runs on the CPU."""
    return {"device_used": "cpu", "gpu_type": None, "gpu_name": None, "gpu_cores": None,
            "gpu_memory_gb": None, "gpu_memory_type": None, "gpu_framework": None}


def main():
    parser = argparse.ArgumentParser(description="Record hardware and software versions.")
    parser.add_argument("--out", default="configs/env_specs.json", help="Where to write the JSON file.")
    parser.add_argument("--seed", type=int, default=42, help="The team's global seed.")
    args = parser.parse_args()

    info = {
        "seed": args.seed,
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu": cpu_name(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "datasets": datasets.__version__,
    }

    # Describe whichever GPU this machine actually has.
    if torch.cuda.is_available():
        info.update(nvidia_gpu())
    elif torch.backends.mps.is_available():
        info.update(apple_gpu())
    else:
        info.update(no_gpu())

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(out.read_text())


if __name__ == "__main__":
    main()
