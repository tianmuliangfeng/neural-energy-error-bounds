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

Unified three-round serial timing (all six strict routes plus floating Gauss):

To place all six strict routes and the 16x16 floating Gauss diagnostic on one
identical three-round serial, cyclically rotated protocol (84 cold-process
units: 3 rounds x 4 PDEs x 7 routes, shifted by (round - 1 + problem_index) mod 7),
run_unified_timing.py executes the original full_assess.worker path for the
five archived routes alongside matched_distance and cached_adaptive on the
same Windows 11 / Intel Core i5-12500H / CPython 3.14.7 machine. On Windows
hybrid CPUs it pins both orchestrator and worker processes to the performance
cores (affinity mask 0xff), sets ABOVE_NORMAL_PRIORITY_CLASS (0x8000), disables
process and thread EcoQoS power throttling, and verifies exact rational
endpoints, decisions, node counts and matched shared witnesses against the
archived receipts strictly after stopping perf_counter().

Compact aggregate records and per-receipt SHA-256 digests are stored in
unified-timing/ (lock.json, hardware.json, route_rounds.csv, round_totals.csv,
medians.csv, prefix_costs.csv, receipt_hashes.json and summary.json) and are
verified automatically by check_routes.py. After a brief battery transition
affected the final three round-three P4 units of the initial pass, the entire
seven-route round-three P4 rotated block was moved aside and replayed
continuously under the same protocol on AC power; all 84 active receipts ran
on AC power with battery saver off, pinned to P-cores 0-7. The earlier
unpinned four-route archive in abc-replication.zip and the separate single
paired pass in timing/timings.json remain preserved verbatim.

To rerun the unified 84-unit timing study in a fresh output directory after
unpacking abc-replication.zip:

  V2_ANC=anc python -B anc/route-audit/run_unified_timing.py run --pool PATH/TO/arxiv_v2/full_run/AB --orig PATH/TO/arxiv_v2/full_run/assessment --route-audit anc/route-audit/results --out replay-unified
