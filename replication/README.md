# Replication guide

The two studies reported in the paper are `completion/` (energy-error certificates and delivery costs) and `external_comparison/` (integration at matched widths). The numbered directories contain the development experiments. Within each study, `code/` contains the implementation. Use the links below to find its inputs, measurements, and mathematical notes.

## Experiments reported in the paper

| Study | Implementation | Inputs and results |
| --- | --- | --- |
| Certifying a frozen field | [Verifier](completion/code/completion_cert.py) · [Quadrature](completion/code/completion_quadrature.py) · [Derivation of the bounds](completion/docs/completion_theory.md) | [Study protocol](completion/protocols/protocol.json) · [Frozen weights](completion/evidence/weights/) · [Certified bounds](completion/evidence/case_costs.csv) · [Delivery costs](completion/evidence/cold_totals.csv) |
| Comparing the two integrators | [Hermite implementation](external_comparison/code/ours.py) · [Public-kernel adapter](external_comparison/code/external_adapter.cpp) · [Build instructions](external_comparison/docs/BUILD.md) | [Study protocol](external_comparison/protocols/protocol.json) · [Primary checkpoints](external_comparison/results/checkpoints.csv) · [First four high-leaf inputs](external_comparison/extra_budget/checkpoints.csv) · [Additional 26 inputs](external_comparison/revision_budget/checkpoints.csv) |

## Development experiments

| Stage | Code | Data and supporting material |
| --- | --- | --- |
| One- and two-dimensional benchmarks | [1D benchmark](benchmarks/code/benchmark_1d.py) · [2D benchmark](benchmarks/code/benchmark_2d.py) | [1D results](benchmarks/data/benchmark_1d.csv) · [2D results](benchmarks/data/benchmark_2d.csv) |
| 3. Local error bounds and stopping decisions | [Independent verifier](phase3/code/phase3_verify.py) | [Recorded decisions and timings](phase3/data/) |
| 4. Certificates for two-material predictions | [Certificate routine](phase4/code/phase4_certify.py) | [Protocols](phase4/protocols/) · [Benchmark and ablation tables](phase4/data/) |
| 5. Validated integration of neural temperature fields | [Integration routine](phase5/code/phase5_integral.py) · [Quadrature derivation](phase5/docs/phase5_integral_proof.md) | [Frozen weights](phase5/weights/) · [Certificate results](phase5/data/phase5_results.csv) |
| 6. Networks with two hidden layers | [Manufactured-solution check](phase6/code/phase6_manufactured.py) · [Quadrature derivation](phase6/docs/phase6_integral_proof.md) | [Frozen weights](phase6/weights/) · [Certificate results](phase6/data/phase6_results.csv) |
| 7. Conductivity contrast and finite element comparisons | [Study driver](phase7/code/phase7_study.py) | [Protocol](phase7/protocols/protocol.json) · [Case summaries](phase7/evidence/case_summary.csv) |
| 8. Interface conditions and resistance coordinates | [Paired experiment](phase8/code/phase8_experiment.py) | [Protocol](phase8/protocols/protocol.json) · [Case costs](phase8/data/case_costs.csv) · [Paired differences](phase8/evidence/paired_differences.csv) |

## Run the supplementary commands

For a single certificate or a paper-table check, run the commands in the [repository README](../README.md#verify-one-frozen-field) from the repository root. They prepare the original file layout as needed.

For another historical script, prepare the original working directory from the repository root.

```sh
python -B tools/prepare_replication.py
```

Change to the directory printed by the command. For example, this command checks the archived stage 3 stopping decisions using the original input paths.

```sh
python -B phase3_verify.py
```

The release manifest lists the original paths and SHA-256 digests. The path map locates moved files in this checkout. The paper cites the original commit, which also preserves the historical directory layout. [Release checksums](../provenance/release-SHA256SUMS) · [Path map](../provenance/replication-paths.tsv) · [Original supplement instructions](external_comparison/docs/REPLICATION.txt) · [Cited commit](https://github.com/tianmuliangfeng/neural-energy-error-bounds/tree/ff0883f42092bcc9af88711b28238f0c678a5df3)
