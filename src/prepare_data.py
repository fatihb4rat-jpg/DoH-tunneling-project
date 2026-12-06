"""CIRA Layer 2 capture inventory. Run with --help for paths and options."""

import argparse
import csv
from collections import Counter
from io import TextIOWrapper
from pathlib import Path, PurePosixPath
from zipfile import ZipFile


ARCHIVES = {
    "BenignDoH-NonDoH-CSVs.zip": (0, {"Chrome", "Firefox"}),
    "MaliciousDoH-CSVs.zip": (1, {"dns2tcp", "dnscat2", "iodine"}),
}
REFERENCE = ("l2-benign.csv", "l2-malicious.csv")
COUNT_FIELDS = ("raw_rows", "doh_true", "doh_false", "invalid_doh")


def read_reference(directory):
    counts = []
    schema = None
    with ZipFile(directory / "Total_CSVs.zip") as archive:
        for name in REFERENCE:
            with archive.open(name) as member, TextIOWrapper(member, encoding="utf-8-sig", newline="") as stream:
                reader = csv.reader(stream)
                header = next(reader)
                if header[-1] != "Label" or (schema and header[:-1] != schema):
                    raise ValueError(f"Unexpected Layer 2 header: {name}")
                schema = header[:-1]
                counts.append(sum(1 for row in reader if row))
    return schema + ["DoH"], counts


def inventory(directory, schema):
    records = []
    ids = set()
    for filename, (label, sources) in ARCHIVES.items():
        observed = set()
        with ZipFile(directory / filename) as archive:
            for item in archive.infolist():
                path = PurePosixPath(item.filename)
                if path.suffix.lower() != ".csv" or path.parent.name != "Separate":
                    continue
                source = path.parent.parent.name
                if source not in sources or item.filename in ids:
                    raise ValueError(f"Unexpected source or duplicate capture: {path}")
                ids.add(item.filename)
                observed.add(source)
                flags = Counter()
                with archive.open(item) as member, TextIOWrapper(member, encoding="utf-8-sig", newline="") as stream:
                    reader = csv.reader(stream)
                    if item.file_size and next(reader, None) != schema:
                        raise ValueError(f"Unexpected capture header: {path}")
                    for row in reader:
                        if not row:
                            continue
                        if len(row) != len(schema):
                            raise ValueError(f"Malformed row: {path}, line {reader.line_num}")
                        flags[row[-1].strip().lower()] += 1
                total = flags.total()
                records.append(dict(capture_id=item.filename, source=source, label=label,
                                    raw_rows=total, doh_true=flags["true"], doh_false=flags["false"],
                                    invalid_doh=total-flags["true"]-flags["false"]))
        if observed != sources:
            raise ValueError(f"Missing sources in {filename}: {sources - observed}")
    return records


def write_table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Folder with the three CIRA ZIP archives")
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parents[1] / "sonuclar" / "01_capture_envanteri")
    args = parser.parse_args()
    schema, reference = read_reference(args.data_dir)
    captures = inventory(args.data_dir, schema)
    summaries = []
    for source in sorted({r["source"] for r in captures}):
        group = [r for r in captures if r["source"] == source]
        counts = {field: sum(r[field] for r in group) for field in COUNT_FIELDS}
        summaries.append(dict(source=source, label=group[0]["label"], captures=len(group),
                              captures_with_doh=sum(r["doh_true"] > 0 for r in group), **counts))
    comparison = []
    for label, expected in enumerate(reference):
        actual = sum(r["doh_true"] for r in summaries if r["label"] == label)
        comparison.append(dict(label=label, capture_rows=actual, reference_rows=expected, delta=actual-expected))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in [("capture_inventory", captures), ("source_summary", summaries), ("layer2_comparison", comparison)]:
        write_table(args.output_dir / f"{name}.csv", rows)
    for row in summaries + comparison:
        print(row)
    if any(r["delta"] for r in comparison) or any(r["invalid_doh"] for r in summaries):
        raise SystemExit("Review counts before splitting captures.")


if __name__ == "__main__":
    main()
