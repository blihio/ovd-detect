"""Run member C's preregistered calibration and open-set experiments.

Example (all model/output/temp paths can reside on D:):
python tools/run_member_c.py --data data/testset/annotations.json \
    --model-root D:/Codex/ovd-detect/models --out D:/Codex/ovd-detect/results/member_c
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def execute(arguments, log_path):
    command = [sys.executable, *map(str, arguments)]
    print("Running:", " ".join(command), flush=True)
    with log_path.open("w", encoding="utf-8") as output:
        proc = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        for line in proc.stdout:
            output.write(line)
            output.flush()
            print(line, end="", flush=True)
        code = proc.wait()
    if code:
        raise RuntimeError(f"command exited with {code}; see {log_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--model-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    output, model_root, data = Path(args.out).resolve(), Path(args.model_root).resolve(), Path(args.data).resolve()
    output.mkdir(parents=True, exist_ok=True)
    logs = output / "logs"
    logs.mkdir(exist_ok=True)
    for key, value in {"PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1",
                       "TRANSFORMERS_OFFLINE": "1", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}.items():
        os.environ[key] = value
    source_files = [*sorted((ROOT / "ovd").glob("*.py")), ROOT / "run_eval.py",
                    ROOT / "tools/tune_naming_fusion.py", Path(__file__)]
    identity = {"data_sha256": digest(data), "model_root": str(model_root),
                "sources": {str(p.relative_to(ROOT)): digest(p) for p in source_files},
                "precision": "fp16", "detector_max_side": 512, "seed": 42,
                "unknown_labels": ["bicycle", "fire extinguisher"]}
    manifest = output / "run_manifest.json"
    if args.resume and manifest.exists():
        previous = json.loads(manifest.read_text(encoding="utf-8"))
        if previous["identity"] != identity:
            parser.error("source/data/model paths changed; use a fresh output directory")
    else:
        manifest.write_text(json.dumps({"started_utc": datetime.now(timezone.utc).isoformat(),
                                       "identity": identity}, indent=2), encoding="utf-8")
    split_dir = output / "split"
    execute([ROOT / "tools/split_dataset.py", "--data", data, "--out", split_dir, "--seed", "42"], logs / "split.log")
    for experiment in ("closed", "open"):
        names = output / f"{experiment}_lexicon500.txt"
        export_args = [ROOT / "tools/export_lexicon.py", "--size", "500", "--out", names]
        if experiment == "open":
            export_args += ["--exclude-label", "bicycle", "--exclude-label", "fire extinguisher"]
        execute(export_args, logs / f"{experiment}_lexicon.log")
        for split in ("validation", "test"):
            destination = output / f"{experiment}_{split}"
            if args.resume and (destination / "result.json").exists():
                print("Reusing completed cache:", destination, flush=True)
                continue
            execute([ROOT / "run_eval.py", "--data", split_dir / f"{split}.json",
                     "--mode", "full", "--device", "cuda", "--precision", "fp16",
                     "--detector-max-side", "512", "--no-prior", "--lexicon", names,
                     "--prompt-style", "categories" if experiment == "closed" else "generic",
                     "--detector-model", model_root / "grounding-dino-tiny",
                     "--clip-model", model_root / "clip-vit-base-patch32",
                     "--caption-model", model_root / "blip-image-captioning-base",
                     "--save-evidence", "--out", destination], logs / f"{experiment}_{split}.log")
        execute([ROOT / "tools/tune_naming_fusion.py", "--data", data,
                 "--validation", output / f"{experiment}_validation/result.json",
                 "--test", output / f"{experiment}_test/result.json", "--out", output / f"{experiment}_report",
                 "--sizes", "100,182,500" if experiment == "closed" else "500"], logs / f"{experiment}_tuning.log")
    execute([ROOT / "tools/check_environment.py", "--require-cuda", "--out", output / "environment.json"], logs / "environment.log")
    proof = {name: json.loads((model_root / name / "download_provenance.json").read_text(encoding="utf-8"))
             for name in ("grounding-dino-tiny", "clip-vit-base-patch32", "blip-image-captioning-base")
             if (model_root / name / "download_provenance.json").exists()}
    (output / "model_provenance.json").write_text(json.dumps(proof, indent=2), encoding="utf-8")
    print("Experiments complete:", output, flush=True)


if __name__ == "__main__":
    main()
