"""Create disjoint image-level validation/test manifests; no data is copied."""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ovd import dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", default="data/member_c")
    parser.add_argument("--validation-ratio", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0 < args.validation_ratio < 1:
        parser.error("validation-ratio must be between zero and one")
    images, anns, cats = dataset.load(args.data)
    if len(images) < 2:
        parser.error("at least two images are required")
    ids = sorted(images, key=str)
    random.Random(args.seed).shuffle(ids)
    count = max(1, min(len(ids) - 1, round(len(ids) * args.validation_ratio)))
    output, source = Path(args.out), Path(args.data).resolve().parent
    output.mkdir(parents=True, exist_ok=True)
    for split, chosen in (("validation", ids[:count]), ("test", ids[count:])):
        selected = set(chosen)
        entries = {iid: {**images[iid], "file": str(Path(dataset.image_path(str(source), images[iid])).resolve())}
                   for iid in chosen}
        dataset.save(str(output / f"{split}.json"), entries, [a for a in anns if a["image_id"] in selected], cats)
    (output / "split.json").write_text(json.dumps({"seed": args.seed, "source": str(Path(args.data).resolve()),
        "validation": ids[:count], "test": ids[count:]}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Validation: {count}; test: {len(ids) - count}; saved to {output}")


if __name__ == "__main__":
    main()
