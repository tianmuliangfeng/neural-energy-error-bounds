# Frozen-network certificates and field-delivery costs

This is the held-out PDE study reported in the paper. For one case, choose a weight file, run the [repository-root certificate command](../../README.md#verify-one-frozen-field), and compare the output with its archived bounds.

| Question | Where to look |
| --- | --- |
| How are the error endpoints computed? | [Verifier](code/completion_cert.py) · [Quadrature](code/completion_quadrature.py) · [Derivation](docs/completion_theory.md) |
| Which fields passed? | [Study protocol](protocols/protocol.json) · [Frozen weights](evidence/weights/) · [Per-field decisions and bounds](evidence/case_costs.csv) |
| What did it cost to deliver an acceptable field? | [Cold-run totals](evidence/cold_totals.csv) · [Individual requests](evidence/cold_requests.csv) · [Study report](docs/completion_report.md) |
