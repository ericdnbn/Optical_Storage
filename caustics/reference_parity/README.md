# Fast Caustic Design reference comparison

This directory does not modify the main `caustics/CMakeLists.txt` and does
not patch, vendor or alter the upstream source. The script fetches
`dylanmsu/fast_caustic_design` into a local `_reference/` directory and
compiles its original `otlib` sources side-by-side with your two `caustics`
OT implementation sources.

Run from the **caustics project root**:

```bash
bash reference_parity/run_comparison.sh
```

Options:

```bash
bash reference_parity/run_comparison.sh --quick   # 16, 32
bash reference_parity/run_comparison.sh --full    # adds 512
```

The full run can be memory intensive. The default compares resolutions 16,
32, 64, 128, and 256 using six deterministic density distributions.

Use an existing checkout (avoids a new clone):

```bash
FCD_SOURCE_DIR="$HOME/path/to/fast_caustic_design" bash reference_parity/run_comparison.sh
```

Outputs (under `reference_parity/results/`; also combined into `reference_parity/parity_results.zip` when `zip` is available):
- `comparison.csv`: one row per resolution/density pair
- `report.md`: readable summary and important limitations
- `run.log`: console log
- `reference_commit.txt`: upstream SHA

The initial clone needs GitHub access. The standalone build requires CMake,
a C++17 compiler, and Eigen3; it intentionally uses Eigen SimplicialLDLT on
both sides rather than comparing different sparse-direct solvers. A pinned
upstream commit can be supplied for the initial clone using `FCD_COMMIT`.
Existing checkouts are never reset or updated automatically.

**Limits:** This checks forward normalized-square 2D OT maps, 64 inverse-map probes
per case, area matching, folded cells, and solve-only timings. It is not a comparison of surface
reconstruction, Fresnel losses, image projection or refractive caustics.
It compares numerical results against an upstream solver; any `OK` label
uses heuristic thresholds, not a proof of bitwise or exact parity.

**Note:** The original reference source was inspected through GitHub, but
network restrictions in the artifact-building environment prevent compiling
and running the upstream sources here. The first upstream compilation will
therefore occur on your Mac; please share any compiler errors along with
the generated reports so they can be addressed precisely.
