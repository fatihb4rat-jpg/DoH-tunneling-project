"""Build a reproducible CIRA split from the capture inventory."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from prepare_data import write_table


ROOT = Path(__file__).resolve().parents[1] / "sonuclar"
TARGET = {"train": 0.60, "validation": 0.20, "test_known": 0.20}


def allocate(captures):
    remaining = dict(TARGET)
    total = sum(int(row["doh_true"]) for row in captures)
    ordered = sorted(captures, key=lambda row: (-int(row["doh_true"]), row["capture_id"]))
    for index, row in enumerate(ordered):
        empty = [split for split in TARGET if remaining[split] == TARGET[split]]
        choices = empty if len(ordered) - index == len(empty) else TARGET
        split = max(choices, key=remaining.__getitem__)
        remaining[split] -= int(row["doh_true"]) / total
        yield dict(row, split=split)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=ROOT / "01_capture_envanteri" / "capture_inventory.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "02_capture_split")
    args = parser.parse_args()
    with args.inventory.open(encoding="utf-8-sig", newline="") as stream:
        captures = list(csv.DictReader(stream))
    if len({row["capture_id"] for row in captures}) != len(captures):
        raise ValueError("Duplicate capture IDs")

    groups = defaultdict(list)
    for row in captures:
        if int(row["invalid_doh"]):
            raise ValueError(f"Invalid DoH values in {row['capture_id']}")
        if int(row["doh_true"]) > 0:
            groups[row["source"]].append(row)
    expected = {"Chrome", "Firefox", "dns2tcp", "dnscat2", "iodine"}
    if groups.keys() != expected:
        raise ValueError("Unexpected CIRA source list")

    manifest = []
    for source, rows in sorted(groups.items()):
        if source == "iodine":
            manifest.extend(dict(row, split="test_unseen") for row in rows)
        else:
            if len(rows) < len(TARGET):
                raise ValueError(f"Too few captures for {source}")
            manifest.extend(allocate(rows))

    summary = defaultdict(lambda: [0, 0])
    for row in manifest:
        key = row["split"], row["source"], row["label"]
        summary[key][0] += 1
        summary[key][1] += int(row["doh_true"])
    report = [
        dict(split=split, source=source, label=label, captures=count, doh_rows=flows)
        for (split, source, label), (count, flows) in sorted(summary.items())
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_table(args.output_dir / "split_manifest.csv", manifest)
    write_table(args.output_dir / "split_summary.csv", report)


if __name__ == "__main__":
    main()
