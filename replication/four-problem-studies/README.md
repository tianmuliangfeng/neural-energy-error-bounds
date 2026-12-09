# Error certification and model selection on four layered diffusion problems

These experiments accompany *Two-sided bounds on the energy norm error of frozen neural networks for layered diffusion*. Each study uses four problems previously considered in the original twelve-problem experiment. This directory contains the programs, protocols, frozen networks and recorded results used for the expanded manuscript.

## Verify the results

From the root of a clone or an extracted GitHub source snapshot, run:

```sh
python -B replication/four-problem-studies/verify.py
```

The checks use the Python standard library and were tested with CPython 3.14.7. They run offline on a CPU, using a temporary copy so that the archived evidence stays intact. On Windows, a short checkout path is helpful for the nested source archives. The command verifies all 1,948 file hashes from the A/B/C archive, the 34 additional audit files, the A decisions, the B pairwise orders, the C input and replay records, table and figure provenance, selected mathematical regression cases, and the supplementary route, trace-bound and scale audits. It uses the original timed runs. Repeating a time-limited run on another machine may produce a different stopping mesh.

## Find the evidence

| Study | Question and result | Files |
|---|---|---|
| A. Absolute error | On 192 supplied predictors the independent adaptive route certified 64, proved 127 above tolerance and left one undecided. The other routes use a shared witness, a freshly rebuilt fixed witness, or a finite element reference field. | [Assessment code](arxiv_v2/experiments/assessment/full_assess.py) · [Protocol](arxiv_v2/experiments/assessment/full_protocol.json) · [Timed decisions](arxiv_v2/full_run/assessment/route_rounds.csv) |
| B. Pairwise comparisons | On the same weights, the physical functional enclosures ordered 3,901 of 4,512 pairs from the same PDE at the tightest requested width. | [Ranking code](arxiv_v2/experiments/ranking/pool.py) · [A/B weights](arxiv_v2/full_run/AB/) · [Pairwise endpoints](arxiv_v2/full_run/ranking/results.json) |
| C. Width, depth and regularization | Of 228 networks, 109 were certified, 68 were proved above tolerance and 51 remained undecided. In a separately timed integral-width test, 177 reached a full width of 0.0001. Twenty-four of the C weight files also appear in the A/B pool. | [Certification code](arxiv_v2/experiments/scaling/full_certify.py) · [Frozen weights](arxiv_v2/full_run/C/) · [Certificates](arxiv_v2/full_run/scaling/) · [Diagnostics](arxiv_v2/full_run/scaling-analysis/full_report.json) |

The training records distinguish the 168 CPU-trained fields and 60 GPU-trained fields in C. Its 456 online verification trials, fixed-mesh replays and 228 diagnostics ran on Colab CPU. [Training hardware](arxiv_v2/full_run/training-hardware.json) · [Colab run manifest](arxiv_v2/full_run/cloud-C-evidence/colab-c-run.json) · [Source records for the four tables and three figures](arxiv_v2/full_run/manuscript/section-sources.json)

## Additional checks and floating-point audit

The [additional-checks directory](additional-checks/) stores byte-identical copies of the supplementary scripts and per-field records included in the arXiv v2 `anc/` package:

- `route-audit/`: matched-witness finite element distance bounds, cached-witness adaptive certification, the earlier single paired serial timing receipt, and the unified three-round P-core pinned serial timing records for all six strict routes plus Gauss (`unified-timing/` and `run_unified_timing.py`).
- `spike-bound/`: independent rational-interval temperature-trace lower bounds for all 35 disputed pairwise orderings.
- `scale-audit/`: cross-tabulation of the 60 regularized pairs, training-grid Gauss estimates, twelfth-derivative looseness ratios, and the Figure 4 generator.
- `sign-audit/`: independent physical-coordinate uniform and transition-split floating-point quadrature checks on the 37 weights in the 35 disputed pairs (requires NumPy; run with `--archive PATH/TO/abc-replication.zip`).

The first three suites run automatically inside `verify.py`. Their file digests are recorded in [additional-checks/SHA256SUMS](additional-checks/SHA256SUMS).

## Match the manuscript archive

The [arxiv_v2 directory](arxiv_v2/) contains the complete unpacked contents of the manuscript's `anc/abc-replication.zip`. Its SHA-256 before extraction was `e1d68abc47fe2eed45086942c707f2b48e6b111436317a96b16cd1e2c0a4deaa`. The [per-file checksums](SHA256SUMS) allow comparison after extraction. The original integration and PDE ZIPs are also available as arXiv v1 ancillary files. The verification command reads their byte-identical copies from the preserved Colab input. [Original paper and ancillary files](https://arxiv.org/abs/2612.11170v1)
