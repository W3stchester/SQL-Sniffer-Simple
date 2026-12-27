"""Scan a CSV with the current SQL-Sniffer model and write its Predict column."""
import csv

from batch_csv import cli_parser, column, read_csv, run


def scan(args) -> None:
    from backend.detection import predict_labels

    headers, rows = read_csv(args.input_path, no_header=args.no_header)
    predict_index = column(headers, "Predict")
    label_index = column(headers, "Label")
    query_index = column(headers, "Query")
    if query_index is None:
        query_index = next((index for index in range(len(headers)) if index != predict_index), None)
    if query_index is None or query_index == label_index:
        raise ValueError("No query column found. Provide a Query column or put queries first.")
    if predict_index is None:
        predict_index = len(headers)
        headers.append("Predict")
        for row in rows:
            row.append("")
    else:
        headers[predict_index] = "Predict"

    scanned = 0
    for start in range(0, len(rows), 512):
        batch = rows[start:start + 512]
        queries = [row[query_index].strip() for row in batch]
        predictions = iter(predict_labels([query for query in queries if query]))
        for row, query in zip(batch, queries):
            row[predict_index] = str(next(predictions)) if query else ""
            scanned += bool(query)

    with args.output_path.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(headers)
        writer.writerows(rows)
    print(f"Scanned {scanned} rows; skipped {len(rows) - scanned} blank queries. Output: {args.output_path}")


def main() -> int:
    parser = cli_parser(__doc__)
    parser.add_argument("--no-header", action="store_true", help="Treat the first row as data")
    return run(parser.parse_args(), scan)


if __name__ == "__main__":
    raise SystemExit(main())
