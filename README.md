# Neural energy error bounds

Code, frozen neural-network weights, and experiment records for **Two-sided bounds on the energy norm error of frozen neural networks for layered diffusion**, by Sixian Zeng.

The expanded study tests absolute error certification, strict ranking of predictors on the same PDE, and the effect of network width and depth. To verify its archived results offline, run `python -B replication/four-problem-studies/verify.py` from the repository root. [Four-problem studies and reproduction instructions](replication/four-problem-studies/)

Given a frozen temperature prediction and the data of a two-material diffusion problem, the verifier computes lower and upper bounds on the continuous energy-norm error. It bounds one network integral, constructs a conforming temperature and an equilibrated flux, and includes the error in approximating the heat source. Each certificate applies to the continuous field defined by the exact rational coefficients in its weight file.

To trace a reported bound from implementation to result, start with the certificate code, the frozen weights, and the table of certified bounds. The study index covers the experiments that led to the final verifier. [Certificate code](replication/completion/code/completion_cert.py) · [Frozen weights](replication/completion/evidence/weights/) · [Certified bounds](replication/completion/evidence/case_costs.csv) · [Study index](replication/)

## Verify one frozen field

Run this command from the repository root. It uses only the Python standard library and runs offline. The experiments used CPython 3.14.7 on Windows x64.

```sh
python -B completion_cert.py replication/completion/evidence/weights/a0_k1_reciprocal_resistance.json
```

The output gives the decision, exact squared error bounds, and quadrature counts. The decision is `certified` when the upper bound is at most 0.015 and at most twice the lower bound. A lower bound above 0.015 gives `above_tolerance`. All other cases give `undecided`. The `new` request in the archived record gives the comparison values for this field. [Archived certificate](replication/completion/evidence/cold/r1_a0_k1_reciprocal_resistance.json)

## Reproduce the paper tables

From the repository root, run these checks with Python assertions enabled.

```sh
python -B external_comparison/reproduce.py --archived
python -B jcam/check_pairs.py
python -B jcam/check_budget_tables.py
```

The first command audits the primary integration study, both batches at the higher leaf ceiling, and the two selected tight-target cases. The other two reconstruct the paired error reductions and integration-budget tables from the stored endpoints. On Windows systems with the legacy path limit, use a short checkout path for the nested upstream validation data.

| Result | Inputs and records |
| --- | --- |
| Continuous error and accept/reject decisions | Physical- and resistance-coordinate networks on 12 held-out problems, including separate network-integral and PDE contributions. [Frozen weights](replication/completion/evidence/weights) · [Decisions and bounds](replication/completion/evidence/case_costs.csv) |
| Cost of delivering a temperature field | Three serial rounds include certification, finite element replacement of rejected fields, and direct finite element solves. [Field-delivery costs](replication/completion/evidence/cold_totals.csv) |
| Primary integrator comparison | Four target widths of the same physical network functional with 15 seconds and 2,048 active leaves per sweep. [Primary checkpoints](replication/external_comparison/results/checkpoints.csv) |
| Sensitivity to the leaf ceiling | Two batches share a 15-second limit and a 131,072-leaf ceiling. The original four include the two combined perturbations. [Original four inputs](replication/external_comparison/extra_budget/checkpoints.csv) · [Additional 26](replication/external_comparison/revision_budget/checkpoints.csv) |
| Tight targets on two selected trained parents | Each integrator had 60 seconds and 524,288 leaves per sweep to reach widths down to 0.001. [Selected-parent checkpoints](replication/external_comparison/tight_pairs/checkpoints.csv) |

For a fixed-mesh recomputation of the exact first-round endpoints, run `python -B external_comparison/reproduce.py --all-fixed`. This requires a C++17 toolchain, GMP, and MPFR. Fresh time-limited sweeps can stop at different meshes on different machines. [Build and replay instructions](replication/external_comparison/docs/BUILD.md)

## Find the implementation and experiments

- **Certificate and quadrature.** The derivations explain how each routine computes its endpoints. [Energy bounds](replication/completion/docs/completion_theory.md) · [Validated integration](replication/completion/docs/completion_integration.md) · [Quadrature source](replication/completion/code/completion_quadrature.py)
- **Study and external comparator.** To retrain and reconstruct the held-out PDE study, run `python -B reproduce_completion.py` from the repository root. [Study report](replication/completion/docs/completion_report.md) · [External integrator comparison](external_comparison/README.md)
- **Other scripts from the supplement.** From the repository root, run `python -B tools/prepare_replication.py` and change to the directory it prints. The original scripts, relative paths, and frozen data are available there. The repository-root commands above handle this setup automatically. [Study index and original commands](replication/README.md)

## Provenance

The paper cites the exact source and data at [commit ff0883f](https://github.com/tianmuliangfeng/neural-energy-error-bounds/tree/ff0883f42092bcc9af88711b28238f0c678a5df3). The two distribution archives have these SHA-256 digests.

```text
efc3b291ae35f929db1e4a5d578e0d78b5a14b3f4a4f6c3f305b6a8e8d591b47  integration-replication.zip
baefb6b5f3f352339fd45b007a70d1f0c12e7f5ec798cd9dacfae84b117dd191  pde-supplement.zip
```

The release manifest gives the checksums and original paths of the 809 frozen files. The path map lists each relocated file and its current path within `replication/`. The separate integration manifest also records an earlier manuscript draft omitted from this code distribution. [Release checksums](provenance/release-SHA256SUMS) · [Path map](provenance/replication-paths.tsv) · [Original integration manifest](provenance/integration-SHA256SUMS) · [Paper table checks and TeX data](jcam)

The sparse snapshot of the public comparator by Gründler, Maibaum and Petersen includes the code, validation inputs, copyright notice, and MIT license at upstream commit `4ee9f65c17fd54b3f0398bd99e7cd93f70c5904a`. [Snapshot](replication/external_comparison/upstream) · [Pinned upstream repository](https://github.com/RubenDeAngelo/Function-Space-Bounds-for-NN/tree/4ee9f65c17fd54b3f0398bd99e7cd93f70c5904a) · [Upstream license](replication/external_comparison/upstream/LICENSE)
