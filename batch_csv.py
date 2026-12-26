"""Shared CLI and CSV handling for the offline batch tools."""
import argparse
import csv
from itertools import chain
from pathlib import Path
import sys


def read_csv(path: Path, *, no_header: bool = False) -> tuple[list[str], list[list[str]]]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source, strict=True)
        first = next((row for row in reader if row), None)
        if first is None:
            raise ValueError("Input CSV is empty.")
        if no_header:
            headers = ["Query"]
            if len(first) > 1:
                headers.extend(f"Column{index}" for index in range(2, len(first)))
                headers.append("Label")
            records = chain((first,), reader)
        else:
            headers = first
            records = reader
        rows = []
        for row in records:
            if not row:
                continue
            if len(row) != len(headers):
                raise ValueError(
                    f"CSV line {reader.line_num}: expected {len(headers)} fields, got {len(row)}."
                )
            rows.append(row)
        if not rows:
            raise ValueError("Input CSV has no data rows.")
    return headers, rows


def column(headers: list[str], name: str) -> int | None:
    matches = [
        index for index, header in enumerate(headers)
        if header.strip().casefold() == name.casefold()
    ]
    if len(matches) > 1:
        raise ValueError(f"Input CSV has multiple {name} columns.")
    return matches[0] if matches else None


def cli_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description, allow_abbrev=False)
    parser.add_argument("--in", dest="input_path", required=True, type=Path, help="Input CSV")
    parser.add_argument("--out", dest="output_path", required=True, type=Path, help="Output file")
    return parser


def run(args, action) -> int:
    try:
        if args.input_path.resolve() == args.output_path.resolve() or (
            args.output_path.exists() and args.input_path.samefile(args.output_path)
        ):
            raise ValueError("Choose different input and output files.")
        action(args)
    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0
