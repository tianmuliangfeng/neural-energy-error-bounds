# Integrator comparison

Both integrators read the same frozen network weights and enclose the same network functional. The primary comparison records whether each method reaches the requested absolute width with 15 seconds and 2,048 active leaves. Two additional batches raise the ceiling to 131,072 leaves at the same time limit. [Comparison report](../replication/external_comparison/README.md)

| What to inspect | Files |
| --- | --- |
| Implementations | [Hermite integrator](../replication/external_comparison/code/ours.py) · [Adapter for the public kernel](../replication/external_comparison/code/external_adapter.cpp) · [Pinned upstream code and license](../replication/external_comparison/upstream/) |
| Inputs and budgets | [Study protocol](../replication/external_comparison/protocols/protocol.json) · [Trained weights](../replication/completion/evidence/weights/) · [Perturbed weights](../replication/external_comparison/stress_weights/) |
| Widths, counts, and timings | [Primary measurements](../replication/external_comparison/results/checkpoints.csv) · [First four high-leaf inputs](../replication/external_comparison/extra_budget/checkpoints.csv) · [Remaining 26](../replication/external_comparison/revision_budget/checkpoints.csv) · [Two selected tight-target cases](../replication/external_comparison/tight_pairs/checkpoints.csv) |

From the repository root, run the Appendix C.4 command to check the archived measurements.

```sh
python -B external_comparison/reproduce.py --archived
```

To recompute the first-round endpoints on the archived meshes, replace `--archived` with `--all-fixed`. This replay uses a C++17 compiler, GMP, and MPFR. [Build and replay instructions](../replication/external_comparison/docs/BUILD.md)
