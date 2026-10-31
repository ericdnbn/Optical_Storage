#!/usr/bin/env bash
set -euo pipefail

# Run from anywhere: bash reference_parity/run_comparison.sh [--quick|--full]
# Optional: FCD_SOURCE_DIR=/path/to/existing/fast_caustic_design bash ...
# Optional: FCD_COMMIT=<full SHA> bash ... (only when initially cloning)

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CAUSTICS_ROOT="$(cd "$HERE/.." && pwd)"
WORK="$HERE/_reference"
REF="${FCD_SOURCE_DIR:-$WORK/fast_caustic_design}"
BUILD="$HERE/build"
RESULTS="$HERE/results"
RESOLUTIONS="16,32,64,128,256"
MAX_ITER="1500"

case "${1:-}" in
  "") ;;
  --quick) RESOLUTIONS="16,32" ;;
  --full) RESOLUTIONS="16,32,64,128,256,512" ;;
  --help|-h)
    echo "Usage: bash reference_parity/run_comparison.sh [--quick|--full]"
    echo "  Default: 16,32,64,128,256 | --full includes 512"
    echo "  FCD_SOURCE_DIR=... uses a pre-existing Fast Caustic Design checkout"
    echo "  FCD_COMMIT=<SHA> pins an upstream commit on initial clone"
    exit 0 ;;
  *) echo "Unknown argument: $1" >&2; exit 2 ;;
esac

for command in git cmake; do
  command -v "$command" >/dev/null || { echo "Missing $command" >&2; exit 2; }
done

if [[ ! -d "$REF/.git" ]]; then
  if [[ -e "$REF" ]]; then
    echo "Refusing to overwrite non-git directory: $REF" >&2; exit 2
  fi
  echo 'Cloning the upstream reference repository (once)...'
  mkdir -p "$(dirname "$REF")"
  git clone --depth 1 https://github.com/dylanmsu/fast_caustic_design.git "$REF"
  if [[ -n "${FCD_COMMIT:-}" ]]; then
    git -C "$REF" fetch --depth 1 origin "$FCD_COMMIT"
    git -C "$REF" checkout --detach FETCH_HEAD
  fi
elif [[ -n "${FCD_COMMIT:-}" ]]; then
  echo 'FCD_COMMIT was specified, but an existing checkout is present.' >&2
  echo 'For safety, choose a new FCD_SOURCE_DIR or checkout the desired revision manually.' >&2
  exit 2
fi

COMMIT="$(git -C "$REF" rev-parse HEAD)"
mkdir -p "$RESULTS"
printf '%s\n' "$COMMIT" > "$RESULTS/reference_commit.txt"
printf '%s\n' 'https://github.com/dylanmsu/fast_caustic_design' > "$RESULTS/reference_repository.txt"

printf '\nReference source: %s\nReference commit: %s\n' "$REF" "$COMMIT"
printf 'Caustics source: %s\n' "$CAUSTICS_ROOT"
printf 'Resolutions: %s\n\n' "$RESOLUTIONS"

# CAUSTICS_ROOT and FCD_SOURCE_DIR are isolated CMake inputs; the parent
# project is left untouched, and upstream sources are never modified.
cmake -S "$HERE" -B "$BUILD" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCAUSTICS_ROOT="$CAUSTICS_ROOT" \
  -DFCD_SOURCE_DIR="$REF"
cmake --build "$BUILD" --target reference_parity -j1

# Output is saved even if an input case fails; failed cases appear in CSV.
set +e
"$BUILD/reference_parity" "$RESULTS" "$RESOLUTIONS" "$MAX_ITER" 2>&1 | tee "$RESULTS/run.log"
code=${PIPESTATUS[0]}
set -e

{
  echo
  echo '## Reproducibility'
  echo
  echo "- Upstream repository: https://github.com/dylanmsu/fast_caustic_design"
  echo "- Upstream Git SHA: \`$COMMIT\`"
  echo "- Local branch: \`$(git -C "$CAUSTICS_ROOT" branch --show-current 2>/dev/null || echo unavailable)\`"
  echo "- Local Git SHA: \`$(git -C "$CAUSTICS_ROOT" rev-parse HEAD 2>/dev/null || echo unavailable)\`"
  echo '- Solver backend: Eigen SimplicialLDLT for both implementations; no CHOLMOD.'
} >> "$RESULTS/report.md"

if command -v zip >/dev/null 2>&1; then
  (cd "$RESULTS" && zip -q -r "$HERE/parity_results.zip"       comparison.csv report.md run.log reference_commit.txt reference_repository.txt)
  printf 'Share this single file: %s\n' "$HERE/parity_results.zip"
fi
printf '\nResults saved in %s\n' "$RESULTS"
printf 'Or share comparison.csv, report.md, run.log and reference_commit.txt.\n'
exit "$code"
