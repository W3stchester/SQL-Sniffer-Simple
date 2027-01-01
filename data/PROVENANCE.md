# Dataset provenance

These are the CSV snapshots already shipped by the project. The recorded input hashes identify bytes, not upstream ownership.

| Role | File | SHA-256 |
|---|---|---|
| Fit and within-training CV | `train.csv` | `bdaa77ccc61f1b172368e64ee290e09954a1cf6dbe940cc5c01d343f2c57b845` |
| Configuration and threshold selection | `validation.csv` | `80e26fce7699e6fa85064c3652ba9b2578fbaa6f214e6ee82f696abc114c8cd5` |
| Final test snapshot | `eval-test.csv` | `f74a0622c241d6e54d6f42657680aa5a258f047443a84deb8323fcc1b69d006f` |

The [historical source inventory](../docs/research/checkpoint-1.fa.md) identifies the train snapshot as Modified SQL Dataset and lists the sources combined for validation. The repository does not include upstream versions, per-row source IDs, an original collection script, or license grants for every file. The final test's per-row origins cannot be reconstructed from the columns present. Verify source records and obtain any necessary permissions before redistribution; this file adds no license terms.

`python -m ml.training.datasets` reproduces derived partitions and the input/hash manifest from these snapshots. It excludes normalized query overlap across roles, takes one representative per same-label group, and counts conflicting groups and excluded rows. Raw base snapshots and historical figures are preserved. These partitions can measure generalization to new normalized queries drawn from the snapshots; they are not a newly collected source-held-out benchmark.
