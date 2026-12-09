Post hoc assessment of 192 frozen networks

This supplement uses the original four pools, candidate order, tolerance
3/200 and acceptance conditions of the manuscript's assessment study.
Each problem and route starts with empty state. Networks on one problem
are processed in the registered order. The problems and routes were run
in separate processes, which could execute concurrently on the same
computer. The deterministic node counts measure validated quadrature
evaluations, including a second integral for an enriched FE distance when
needed. Node evaluations for the distance also evaluate the FE gradient.
The two adaptive arms were then timed in a separate serial paired run.

cached_adaptive calls the original certify_file with its default settings
and keeps its cache between networks on the same PDE. This reuses the
material geometry, previously constructed FE witnesses indexed by load
degree, and the Hermite rule. Each network starts its own integration.
The original certificate algorithm retains its decision, load, witness
and integration refinement rules, budgets and stopping criteria.

matched_distance reproduces the same base FE temperature and flux used
by the original shared-witness route. It verifies the exact serialized
coefficients, primal and dual values, physical reference radius squared
and oscillation against that route's archived record. It applies the
original strict FE distance integrator at the same network width
epsilon^2/32, 70 fractional bits, six nodes per axis and cap of 2,048
panels. A base-undecided candidate is integrated against the original
enriched reference, shared among such candidates, with the same width
and cap. The two physical squared-error intervals are intersected.
The reported radius eta is the 70-bit upward square root of the actual
verified physical upper bound, including any load approximation.

Offline audit (Python standard library; run from manuscript source):

  python -B anc/route-audit/check_routes.py

This checks all archived rounds, hashes and candidate order, recomputes
the new triangle bounds and tests that the new and original intervals
have a common intersection with the post hoc physical Fourier-functional
enclosure for each of the 192 predictors. The final output gives
decisions and node counts and their per-problem breakdown. It checks the
eight timed groups, the alternating order, counts and elapsed-time sums.

To regenerate the exact endpoint files, extract abc-replication.zip at a
short working path with the directory arxiv_v2 underneath. Keep both
original v1 ZIPs in the manuscript's anc directory. For example, for the
P1 cached run use the following command from the manuscript source:

  python -B anc/route-audit/run_routes.py --study PATH/TO/arxiv_v2 --anc anc --out replay-routes --problem P1 --route cached_adaptive

Repeat for P1 through P4 and both routes (cached_adaptive and
matched_distance). A results file is written only upon completion of the
corresponding 48-network sequence. Existing output is compared byte for
byte on replay. To audit a new folder, run:

  python -B anc/route-audit/check_routes.py --results replay-routes

The separate timing receipt is timing/timings.json. In this single pass
each group runs 48 networks in a fresh process. The cold arm runs first
on P1 and P3, the cached arm first on P2 and P4. The process times the
48 calls, including weight decoding, certificate construction and return
of endpoints. It excludes process startup, archive extraction and checks
against the existing endpoints after the clock stops. No two arms or
problem groups overlap. Counts, node work and all squared endpoints from
the timed runs are checked against the respective deterministic receipts.
Remeasure elapsed times in a fresh folder with the following command:

  python -B anc/route-audit/time_adaptive.py --study PATH/TO/arxiv_v2 --anc anc --results replay-routes --out replay-timing
