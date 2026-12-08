"""Record the actual Python/CUDA environment, without downloading any model."""
import argparse
import importlib.metadata
import json
import platform
from pathlib import Path
import subprocess
import sys


def inspect_environment():
    result = {"python": sys.version, "executable": sys.executable, "platform": platform.platform(), "packages": {}}
    for name in ("numpy", "Pillow", "torch", "torchvision", "transformers", "matplotlib"):
        try:
            result["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result["packages"][name] = None
    try:
        import torch
        result["cuda_available"] = torch.cuda.is_available()
        result["torch_cuda"] = torch.version.cuda
        result["cuda_devices"] = [{"name": torch.cuda.get_device_name(i),
            "total_memory_bytes": torch.cuda.get_device_properties(i).total_memory}
            for i in range(torch.cuda.device_count())]
    except Exception as error:
        result["cuda_available"] = False
        result["torch_error"] = str(error)
    try:
        smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=15)
        result["nvidia_smi"] = smi.stdout.strip() if smi.returncode == 0 else smi.stderr.strip()
    except (OSError, subprocess.SubprocessError) as error:
        result["nvidia_smi"] = str(error)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/environment.json")
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args()
    result = inspect_environment()
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.require_cuda and not result["cuda_available"]:
        parser.exit(1, "CUDA is not available to this Python environment.\n")


if __name__ == "__main__":
    main()
