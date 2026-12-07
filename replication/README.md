# Replication guide

This is the working directory assumed by the paper's supplementary material. The scripts, weights, data tables, and protocols retain their original relative paths. Use the table below to jump to a study or an implementation. The first two rows cover the experiments reported in the paper.

| Study | Where to start |
| --- | --- |
| Frozen-network certificates and delivery costs | The verifier computes the continuous energy-error bounds for one weight file. The held-out study records the network decisions and the cost of supplying a field that meets tolerance. [Verifier](completion_cert.py) · [Study protocol](completion/protocol.json) · [Frozen weights](completion/evidence/weights) · [Decisions and costs](completion/evidence/case_costs.csv) |
| Two integrators at matched widths | Both kernels integrate the same functional on the same weights. The protocol identifies the frozen inputs. The comparison explains budgets, stopping conditions, and fixed-mesh replay. [Protocol](external_comparison/protocol.json) · [Integrator comparison](external_comparison/README.md) · [Archived checkpoints](external_comparison/results/checkpoints.csv) |
| Conductivity contrast and interface conditions (stages 7–8) | Stage 7 compares certification and finite element delivery over different contrasts. Stage 8 tests physical and thermal-resistance coordinates under paired training schemes. [Stage 7 protocol](phase7/protocol.json) · [Stage 7 cases](phase7/evidence/case_summary.csv) · [Stage 8 protocol](phase8/protocol.json) · [Stage 8 cases](phase8/case_costs.csv) |
| Validated network integration (stages 5–6) | The derivations describe the quadrature remainder and its extension to a network with two hidden layers. The manufactured case checks the squared gradient error by a separate calculation. [Stage 5 derivation](phase5_integral_proof.md) · [Stage 6 derivation](phase6_integral_proof.md) · [Manufactured-case check](phase6_manufactured.py) |
| Earlier analytical and numerical benchmarks | The one- and two-dimensional benchmarks and stage 3–4 scripts develop and check the equilibrated energy-error bounds. [1D benchmark](benchmark_1d.py) · [2D benchmark](benchmark_2d.py) · [Stage 3 check](phase3_verify.py) · [Stage 4 verifier](phase4_certify.py) |

## Run the supplementary commands

From the repository root, enter `replication/` once. The following commands then use the original paths.

```sh
cd replication
python -B completion_cert.py completion/evidence/weights/a0_k1_reciprocal_resistance.json
python -B external_comparison/reproduce.py --archived
```

The first command certifies the continuous field and the second audits previously measured integrations. Fixed-mesh replay runs the native kernels and requires a C++17 toolchain, GMP, and MPFR. For the comparisons against the printed tables, use the repository-root commands in the main README. [Native build instructions](external_comparison/BUILD.md) · [Paper table checks](../README.md#reproduce-the-paper-tables)

File paths in the SHA-256 manifest are relative to this directory. The repository's original release preserves the layout cited in the paper. [File checksums](SHA256SUMS) · [Supplementary instructions](REPLICATION.txt) · [Cited release](https://github.com/tianmuliangfeng/neural-energy-error-bounds/tree/ff0883f42092bcc9af88711b28238f0c678a5df3)
