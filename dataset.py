"""Generate or evaluate a deterministic fixture of graded-card labels."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from statistics import mean

from PIL import Image, ImageEnhance, ImageFilter

from label import FIELDS, canonical, render_label
from ocr import extract

SET_NAMES = ("Celestial Archive", "Solar Atlas", "Night Observations", "Glacial Horizons", "Deep Sea Atlas")
PREFIX = ("Violet", "Ember", "Lunar", "Coral", "Silver", "North", "Amber", "River", "Crystal", "Aurora")
SUFFIX = ("Nebula", "Ridge", "Drift", "Bloom", "Cove", "Horizon", "Peak", "Current", "Valley")
CONDITIONS = ("clean", "compressed", "low contrast", "slight rotation")


def make_dataset(output: Path, count, seed):
    if count < 12:
        raise ValueError("Provide at least 12 labels for the three splits.")
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Choose a new or empty dataset directory.")
    (output / "images").mkdir()
    rng = random.Random(seed)
    rows = []
    for index in range(count):
        suffix = index % 6
        split = "test" if suffix == 5 else "val" if suffix == 4 else "train"
        condition = CONDITIONS[(index // 6 + suffix) % len(CONDITIONS)]
        fields = {
            "card_name": f"{rng.choice(PREFIX)} {rng.choice(SUFFIX)}",
            "set_name": rng.choice(SET_NAMES),
            "year": str(rng.randint(1998, 2025)),
            "card_number": f"{rng.randint(1, 900):03d}",
            "cert_id": f"ST-{500000 + index:06d}",
            "grade": rng.choice(("5.5", "6", "7.5", "8", "8.5", "9", "9.5", "10")),
        }
        label = render_label(fields)
        quality = 93
        if condition == "compressed":
            label = label.resize((555, 185), Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(.6))
            quality = 42
        elif condition == "low contrast":
            label = ImageEnhance.Contrast(label).enhance(.36)
            label = ImageEnhance.Brightness(label).enhance(.88).filter(ImageFilter.GaussianBlur(1.15))
        elif condition == "slight rotation":
            label = label.rotate(rng.choice((-1.25, 1.25)), Image.Resampling.BICUBIC, fillcolor="#faf9f6")
        path = f"images/label-{index:04}.jpg"
        label.save(output / path, quality=quality)
        rows.append({"image": path, "split": split, "condition": condition, "fields": fields})
    (output / "manifest.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return len(rows)


def load_rows(dataset, split):
    rows = json.loads((dataset / "manifest.json").read_text())
    subset = [row for row in rows if row["split"] == split]
    if not subset:
        raise ValueError(f"No labels in the {split} split.")
    return subset


def evaluate(dataset, split, vlm=None):
    pairs = load_rows(dataset, split)
    stats = defaultdict(lambda: {"correct": 0, "wrong": 0, "missing": 0, "review": 0})
    conditions = defaultdict(list)
    for row in pairs:
        with Image.open(dataset / row["image"]) as image:
            found = extract(image.convert("RGB"), "label", vlm)["fields"]
        for key, value in found.items():
            expected = canonical(key, row["fields"][key])
            observed = value["value"]
            correct = bool(observed and expected and observed.casefold() == expected.casefold())
            bucket = "correct" if correct else "wrong" if observed else "missing"
            stats[key][bucket] += 1
            stats[key]["review"] += int(value["needs_review"])
            conditions[row["condition"]].append(correct)

    by_field = {}
    for key, counts in stats.items():
        emitted = counts["correct"] + counts["wrong"]
        by_field[key] = {**counts, "precision": counts["correct"] / max(1, emitted),
                         "recall": counts["correct"] / len(pairs)}
    return {"mode": "Tesseract + TrOCR" if vlm else "Tesseract", "labels": len(pairs), "split": split,
            "field_accuracy": sum(item["correct"] for item in stats.values()) / (len(pairs) * len(FIELDS)),
            "condition_accuracy": {condition: mean(values) for condition, values in conditions.items()},
            "fields": by_field}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    generate = commands.add_parser("generate")
    generate.add_argument("output", type=Path)
    generate.add_argument("--count", type=int, default=72)
    generate.add_argument("--seed", type=int, default=812)
    check = commands.add_parser("evaluate")
    check.add_argument("dataset", type=Path)
    check.add_argument("--split", choices=("val", "test"), default="test")
    check.add_argument("--checkpoint", help="Fine-tuned TrOCR checkpoint to enable fallback.")
    check.add_argument("--device", default="cpu")
    args = cli.parse_args()
    try:
        if args.action == "generate":
            print(f"Generated {make_dataset(args.output, args.count, args.seed)} labels.")
        else:
            vlm = None
            if args.checkpoint:
                from vlm import TrOCR
                vlm = TrOCR(args.checkpoint, args.device)
            print(json.dumps(evaluate(args.dataset, args.split, vlm), indent=2))
    except ValueError as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
