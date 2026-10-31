#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$HERE/_reference/fast_caustic_design"
BUILD="$HERE/surface_stage/build"
RESULTS="$HERE/surface_results"
MODE="${1:---quick}"
if [[ "$MODE" != '--quick' && "$MODE" != '--full' ]]; then
  echo 'Usage: bash reference_parity/run_surface_comparison.sh [--quick|--full]' >&2
  exit 2
fi
if [[ ! -d "$SRC/.git" ]]; then
  echo 'Reference checkout missing; clone once using the existing run_comparison.sh.' >&2
  exit 2
fi
PIN="1d2aef2de86c823f36104b23c1478e2bb13f0b05"
SHA="$(git -C "$SRC" rev-parse HEAD)"
if [[ "$SHA" != "$PIN" ]]; then
  echo "WARNING: reference checkout SHA is $SHA, expected $PIN" >&2
  exit 2
fi
mkdir -p "$RESULTS"
echo "$SHA" > "$RESULTS/reference_commit.txt"
cmake -S "$HERE/surface_stage" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DFCD_SOURCE_DIR="$SRC"
# One job by default avoids the macOS /tmp disk-full issue seen previously.
cmake --build "$BUILD" -j "${PARITY_JOBS:-1}"
N_LIST=(12)
if [[ "$MODE" == '--full' ]]; then N_LIST=(12 20 32); fi
for n in "${N_LIST[@]}"; do
  for name in flat smooth high_contrast; do
    stem="${name}_n${n}"
    dir="$RESULTS/$stem"
    mkdir -p "$dir/ours" "$dir/upstream"
    echo "== $stem =="
    "$BUILD/parity_surface_fixture" "$n" "$name" "$dir/fixture.dat" > "$dir/fixture.log"
    "$BUILD/parity_our_surface" "$dir/fixture.dat" "$dir/ours" > "$dir/ours.log" 2>&1
    "$BUILD/parity_reference_surface" "$dir/fixture.dat" "$dir/upstream" > "$dir/upstream.log" 2>&1
  done
done
python3 "$HERE/compare_surface.py" "$RESULTS"
(cd "$HERE" && zip -q -r surface_results.zip surface_results -x '*.DS_Store')
printf '\nShare: %s\n' "$HERE/surface_results.zip"
