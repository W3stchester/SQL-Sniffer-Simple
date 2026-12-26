"""Compare ground-truth labels with Verdict and write a text report."""
from batch_csv import cli_parser, column, read_csv, run


LABELS = {"0": 0, "1": 1, "0.0": 0, "1.0": 1, "normal": 0, "suspicious": 1}


def ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def report(args) -> None:
    headers, rows = read_csv(args.input_path)
    verdict_index = column(headers, "Verdict")
    if verdict_index is None:
        raise ValueError("Missing Verdict column. Run batch_scan.py first.")
    label_index = column(headers, "Label")
    if label_index is None:
        original = [index for index in range(len(headers)) if index != verdict_index]
        query_index = column(headers, "Query")
        if len(original) < 2 or original[-1] == query_index:
            raise ValueError("No ground-truth label column. Provide Label or put labels in the last original column.")
        label_index = original[-1]

    counts = [[0, 0], [0, 0]]
    skipped = 0
    for row_number, row in enumerate(rows, start=1):
        actual, predicted = (row[index].strip().casefold() for index in (label_index, verdict_index))
        for name, value in (("Label", actual), ("Verdict", predicted)):
            if value and value not in LABELS:
                raise ValueError(
                    f"Data row {row_number}: invalid {name} {value[:60]!r}. "
                    "Use 0/1 or Normal/Suspicious."
                )
        if not actual or not predicted:
            skipped += 1
            continue
        counts[LABELS[actual]][LABELS[predicted]] += 1

    (tn, fp), (fn, tp) = counts
    evaluated = tn + fp + fn + tp
    if not evaluated:
        raise ValueError("No rows have both a label and a verdict.")
    recall = ratio(tp, tp + fn)
    specificity = ratio(tn, tn + fp)
    metrics = {
        "Accuracy": ratio(tp + tn, evaluated),
        "Precision": ratio(tp, tp + fp),
        "Recall": recall,
        "F1": ratio(2 * tp, 2 * tp + fp + fn),
        "Specificity": specificity,
        "False Positive Rate": ratio(fp, fp + tn),
        "False Negative Rate": ratio(fn, fn + tp),
        "Balanced Accuracy": (recall + specificity) / 2 if recall is not None and specificity is not None else None,
    }
    lines = [
        "SQL-Sniffer batch evaluation",
        f"Input: {args.input_path}",
        f"Ground truth: column {label_index + 1} ({headers[label_index] or 'unnamed'})",
        "Positive class: 1 (Suspicious)",
        f"Total rows: {len(rows)}",
        f"Evaluated rows: {evaluated}",
        f"Skipped rows (blank Label or Verdict): {skipped}",
        f"Actual normal: {tn + fp}",
        f"Actual suspicious: {tp + fn}",
        f"Predicted normal: {tn + fn}",
        f"Predicted suspicious: {tp + fp}",
        "",
        "Confusion matrix (actual rows, predicted columns):",
        "                 Normal   Suspicious",
        f"Actual normal  {tn:8d}   {fp:10d}",
        f"Actual suspect {fn:8d}   {tp:10d}",
        f"TN: {tn}   TP: {tp}   FN: {fn}   FP: {fp}",
        "",
    ]
    lines.extend(
        f"{name}: {f'{value:.2%}' if value is not None else 'N/A'}"
        for name, value in metrics.items()
    )
    args.output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Evaluated {evaluated} rows; skipped {skipped}. Output: {args.output_path}")


def main() -> int:
    return run(cli_parser(__doc__).parse_args(), report)


if __name__ == "__main__":
    raise SystemExit(main())
