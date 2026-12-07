# Building and checking the external integrator

[How to run these commands](../../README.md#run-the-supplementary-commands) · [Original archived text](original-text/BUILD.txt)

From the working directory printed by `python -B tools/prepare_replication.py`, the following command downloads the release source, builds both executables and checks all four official 1,024-leaf histories. On Windows x64 use Python 3.14+ and Git. The bootstrap installs its compiler and math libraries in the workspace.

```
python external_comparison/build_external.py --bootstrap-windows --fetch-upstream --validate
```

On Debian or Ubuntu, install the development dependencies once with the following command. Then use the same build command, replacing `python` with `python3`. The Windows option is ignored on Linux. The compiler must support C++17. The linux build recipe uses the system GMP and MPFR libraries. The recorded run was made on Windows 11 x64.

```
sudo apt-get install git g++ libgmp-dev libmpfr-dev python3
```

The release is fixed to [Gründler et al., commit 4ee9f65](https://github.com/RubenDeAngelo/Function-Space-Bounds-for-NN/tree/4ee9f65c17fd54b3f0398bd99e7cd93f70c5904a). The build checks the SHA-256 of the pristine C++ source after LF normalization. The verification script checks the frozen networks and reference histories against their Git blob IDs. The `upstream/` directory is a sparse, reproducible checkout. Include `build_external.py`, `bootstrap_msys2.py`, `msys2-ucrt64.lock.json`, `external_adapter.cpp` and `external_adapter.py` in a source distribution. Keep the benchmark scripts, protocol, frozen experiment weights and results alongside them for the functional comparison.

The Windows lock lists the 19 archives from the [MSYS2 UCRT64 repository](https://repo.msys2.org/mingw/ucrt64/), including GCC 16.2.0, GMP 6.3.0 and MPFR 4.2.2. Each archive's byte count and SHA-256 are verified before extraction. The downloaded archives total 78,890,549 bytes, and the extracted toolchain occupies 539,095,881 bytes in the measured installation. Allow approximately 650 MB for the local compiler, archives, two executables and intermediate objects. Both Windows executables are statically linked. A second build can use the existing toolchain and checkout offline.

```
python external_comparison/build_external.py --validate --validation-output external_comparison/rerun/validation/upstream_replay.json
```

The unmodified `residual_kernel` replays the two released Poisson and convection–diffusion–reaction networks under both maximum-gap and uniform refinement. It checks exact rational lower endpoint, upper endpoint and gap, along with the leaf and evaluation counts, at 1, 4, 16, 64, 256 and 1,024 leaves. The report is written to `external_comparison/validation/upstream_replay.json`. Its wall times are fresh process measurements and vary with the machine. The `external_adapter` executable evaluates the paper comparison's energy functional. The source adaptation and integrand are described in `external_adapter_proof.md`.
## Source snapshot in the replication archive

The replication ZIP includes the ten public upstream files required for the build and release replay, including the MIT license and original validation notes. The archive preserves their paths under `upstream/`. The build checks their Git blob identifiers against a manifest extracted from commit `4ee9f65c17fd54b3f0398bd99e7cd93f70c5904a` and checks the manifest's pinned SHA-256. An ordinary source checkout uses Git to check the commit and reference files. Verifying the packaged receipts with `--archived` needs only Python. Fresh Windows timings can require downloading the hashed compiler packages. [Snapshot manifest](../protocols/upstream_snapshot.json)
