# Dataset provenance

These are the CSV snapshots already shipped by the project. The recorded input hashes identify bytes, not upstream ownership.

| Role | File | SHA-256 |
|---|---|---|
| Fit and within-training CV | `train.csv` | `bdaa77ccc61f1b172368e64ee290e09954a1cf6dbe940cc5c01d343f2c57b845` |
| Configuration and threshold selection | `validation.csv` | `80e26fce7699e6fa85064c3652ba9b2578fbaa6f214e6ee82f696abc114c8cd5` |
| Final test snapshot | `eval-test.csv` | `f74a0622c241d6e54d6f42657680aa5a258f047443a84deb8323fcc1b69d006f` |

The [original first checkpoint](../docs/check_point_1.md) and its [source summary](../docs/research/checkpoint-1.fa.md) identify the train snapshot as Modified SQL Dataset and list the sources combined for validation. The repository does not include upstream versions, per-row source IDs, an original collection script, or license grants for every file. The final test's per-row origins cannot be reconstructed from the columns present. Verify source records and obtain any necessary permissions before redistribution; this file adds no license terms.

After installing the training requirements, `python -m ml.training.datasets` optionally exports the derived partitions and `manifest.json` to `runtime/partitions/`. It excludes normalized query overlap across roles, takes one representative per same-label group, and counts conflicting groups and excluded rows. Training and search read the source CSVs directly and apply their own preparation. These partitions help measure generalization to new normalized queries drawn from the snapshots; they do not establish independence by source.

The original [second checkpoint](../docs/check_point_2.md) and [historical search results](../ml/results/) are preserved for the thesis. The [bundled baseline report](../ml/artifacts/metrics.json) distinguishes the historical training-only filter from the updated test that excludes overlap with both training and selection data.
