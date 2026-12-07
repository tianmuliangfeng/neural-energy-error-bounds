# Neural energy error bounds

Research code and frozen experiments for **Two-sided bounds on the energy norm error of frozen neural networks for layered diffusion**, by Sixian Zeng.

Given a trained temperature field and the data of a two-material diffusion problem, the verifier computes lower and upper bounds on its continuous energy-norm error. It encloses one network integral, constructs a conforming temperature and an equilibrated flux, and accounts for the error in approximating the heat source. A certificate concerns the continuous field defined by the exact rational coefficients in a weight file.

## Verify one frozen field

From the repository root, run the following command with Python. The measured environment used CPython 3.14.7 on Windows x64. The certificate computation uses the standard library and runs offline.

```sh
python -B completion_cert.py completion/evidence/weights/a0_k1_reciprocal_resistance.json
```

The output includes the decision, exact squared error bounds, and quadrature counts. The corresponding archived certificate is in the `new` request of [this cold-run record](completion/evidence/cold/r1_a0_k1_reciprocal_resistance.json). The decision is `certified` when the upper bound is at most 0.015 and at most twice the lower bound. A lower bound above 0.015 gives `above_tolerance`. Remaining cases are `undecided`.

## Reproduce the reported comparisons

```sh
python -B external_comparison/reproduce.py --archived
python -B jcam/check_pairs.py
python -B jcam/check_budget_tables.py
```

The first command checks the archived integration sweeps, including the primary study, the higher-leaf comparison and the two selected tight-target runs. The other commands reconstruct the printed paired reductions and integration-budget tables from the saved endpoints. These checks use Python with assertions enabled. On Windows, a short checkout path leaves room for the nested upstream test data on systems using the legacy path limit.

| Data | What the records measure |
| --- | --- |
| [Frozen weights](completion/evidence/weights) and [online decisions](completion/evidence/case_costs.csv) | Physical- and resistance-coordinate predictions for twelve held-out problems, with separate integral and PDE contributions. |
| [Field-delivery costs](completion/evidence/cold_totals.csv) | Three serial rounds including verification, finite element replacement when necessary, and direct finite element solves. |
| [Primary integration comparison](external_comparison/results/checkpoints.csv) | Four requested full widths of the same physical network functional, with 15 seconds and 2,048 active leaves per sweep. |
| [First four high-leaf cases](external_comparison/extra_budget/checkpoints.csv) and [remaining 26](external_comparison/revision_budget/checkpoints.csv) | Two measurement batches at the same 15-second limit and 131,072 leaves. The two combined perturbations are included in the original batch. |
| [Selected tight-target comparison](external_comparison/tight_pairs/checkpoints.csv) | Two trained parents measured through width 0.001 with 60 seconds and 524,288 leaves. |

The fixed-mesh replay recomputes the exact first-round endpoints on the archived grids. It requires a C++17 toolchain, GMP and MPFR. New time-limited runs can stop at different meshes as machine speed changes. The build instructions cover the pinned public kernel and native dependencies. [Native build and replay](external_comparison/BUILD.md)

```sh
python -B external_comparison/reproduce.py --all-fixed
```

For retraining and reconstruction of the held-out PDE study, run `python -B reproduce_completion.py`. See the [certificate analysis](completion_theory.md), [validated integration details](completion_integration.md), and [integrator comparison](external_comparison/README.md) for the mathematics, protocols, and interpretations.

## Provenance

The two distribution archives supplied the source, parameters, timing records and evidence. Their SHA-256 digests are:

```text
efc3b291ae35f929db1e4a5d578e0d78b5a14b3f4a4f6c3f305b6a8e8d591b47  integration-replication.zip
baefb6b5f3f352339fd45b007a70d1f0c12e7f5ec798cd9dacfae84b117dd191  pde-supplement.zip
```

The [release manifest](SHA256SUMS) covers the files taken from both archives. The [original integration manifest](provenance/integration-SHA256SUMS) is preserved verbatim. Its entry for an earlier manuscript draft is omitted from this code distribution. The table checks and their TeX data under `jcam/` accompany the revised paper.

The sparse [upstream snapshot](external_comparison/upstream) contains code and validation inputs from Gründler, Maibaum and Petersen, pinned to commit `4ee9f65c17fd54b3f0398bd99e7cd93f70c5904a`. The original copyright notice and MIT license accompany that snapshot. [Upstream repository](https://github.com/RubenDeAngelo/Function-Space-Bounds-for-NN/tree/4ee9f65c17fd54b3f0398bd99e7cd93f70c5904a) · [Upstream license](external_comparison/upstream/LICENSE)
