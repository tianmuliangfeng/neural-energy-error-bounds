# Integrator comparison

The [experiment directory](../replication/external_comparison/) contains the two integrators, frozen inputs, timing records and build instructions. The [comparison results](../replication/external_comparison/README.md) describe the common-width and common-budget tests.

From the repository root, the command in Appendix C.4 runs the archived checks:

```sh
python -B external_comparison/reproduce.py --archived
```
