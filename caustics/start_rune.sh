#!/usr/bin/env bash
# Rune Studio local developer launcher. Run from anywhere: ./start_rune.sh
# Always activate glass-meep for API/solver; separately resolve PyTorch refinement Python.
# Diagnostic-only: ./start_rune.sh --check
# Faster restart: ./start_rune.sh --skip-build
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WEB="$ROOT/apps/web"
CHECK_ONLY=0
SKIP_BUILD=0
for arg in "$@"; do
  case "$arg" in
    --check) CHECK_ONLY=1 ;;
    --skip-build) SKIP_BUILD=1 ;;
    -h|--help)
      printf 'Usage: %s [--check] [--skip-build]\n\n' "$0"
      printf 'Starts the Rune Studio backend and frontend together. Installs missing dependencies on first run.\n'
      printf 'Optional: RUNE_REFINEMENT_PYTHON=/path/python; RUNE_API_PORT=8000.\n'
      exit 0 ;;
    *) printf 'Unknown option: %s\n' "$arg" >&2; exit 2 ;;
  esac
done

say() { printf '\n[Rune Studio] %s\n' "$*"; }
fail() { printf '\n[Rune Studio] ERROR: %s\n' "$*" >&2; exit 1; }
[ -f "$ROOT/apps/api/main.py" ] || fail 'Run from the Rune Studio repository; apps/api/main.py is missing.'
[ -f "$WEB/package.json" ] || fail 'apps/web/package.json is missing.'
command -v node >/dev/null || fail 'Node.js is required. Install Node.js before running this script.'
command -v npm >/dev/null || fail 'npm is required. Install Node.js/npm before running this script.'

# Resolve Conda from this shell, CONDA_EXE (inherited from zsh), or known
# Miniforge locations. Never use /etc/profile.d/conda.sh or a guessed empty path.
if ! command -v conda >/dev/null 2>&1; then
  if [ -n "${CONDA_EXE:-}" ] && [ -x "$CONDA_EXE" ]; then
    conda() { "$CONDA_EXE" "$@"; }
  else
    for candidate in \
      /usr/local/Caskroom/miniforge/base/bin/conda \
      /usr/local/Caskroom/miniforge/base/condabin/conda \
      "$HOME/miniforge3/bin/conda" \
      "$HOME/miniconda3/bin/conda" \
      /opt/homebrew/Caskroom/miniforge/base/bin/conda; do
      if [ -x "$candidate" ]; then
        CONDA_EXE="$candidate"
        conda() { "$CONDA_EXE" "$@"; }
        break
      fi
    done
  fi
fi
command -v conda >/dev/null 2>&1 || fail 'Conda is not available. Install Miniforge or make conda available on PATH.'
CONDA_BASE="$(conda info --base 2>/dev/null || true)"
[ -n "$CONDA_BASE" ] || fail 'Conda is available, but conda info --base failed. Check your conda installation.'
CONDA_BASE="${CONDA_BASE%/}"
[ -d "$CONDA_BASE" ] || fail "Conda base directory does not exist: $CONDA_BASE"
find_named_conda_python() {
  local wanted="$1" env_path=''
  if command -v conda >/dev/null 2>&1; then
    local raw=''
    raw="$(conda env list --json 2>/dev/null || true)"
    if [ -n "$raw" ]; then
      env_path="$(printf '%s' "$raw" | python3 -c 'import json,os,sys; v=sys.argv[1]; print(next((p for p in json.load(sys.stdin).get("envs",[]) if os.path.basename(p)==v), ""))' "$wanted" 2>/dev/null || true)"
    fi
  fi
  if [ -n "$env_path" ] && [ -x "$env_path/bin/python" ]; then
    printf '%s\n' "$env_path/bin/python"; return 0
  fi
  if [ -n "$CONDA_BASE" ] && [ -x "$CONDA_BASE/envs/$wanted/bin/python" ]; then
    printf '%s\n' "$CONDA_BASE/envs/$wanted/bin/python"; return 0
  fi
  return 1
}

# The API, optical solver, and project tooling always run from glass-meep.
# Do not silently pick another active conda environment or the system Python.
API_PYTHON="$(find_named_conda_python glass-meep || true)"
[ -n "$API_PYTHON" ] && [ -x "$API_PYTHON" ] || \
  fail "Conda environment 'glass-meep' was not found. Install/restore it before starting Rune Studio."

if [ -n "${RUNE_API_PYTHON:-}" ] && [ "$RUNE_API_PYTHON" != "$API_PYTHON" ]; then
  fail "RUNE_API_PYTHON points outside glass-meep ($RUNE_API_PYTHON). Unset it; Rune Studio uses $API_PYTHON."
fi

API_PREFIX="$(cd -- "$(dirname -- "$API_PYTHON")/.." && pwd)"
if [ "${CONDA_PREFIX:-}" != "$API_PREFIX" ]; then
  if [ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]; then
    # shellcheck source=/dev/null
    source "$CONDA_BASE/etc/profile.d/conda.sh"
  else
    # Supported fallback when conda.sh isn't present: initialize Conda using
    # its documented bash hook (but never eval an empty/untrusted script).
    hook="$(conda shell.bash hook 2>/dev/null || true)"
    [ -n "$hook" ] || fail "Cannot initialize Conda from $CONDA_BASE. conda.sh and the bash hook are unavailable."
    eval "$hook"
  fi
  conda activate "$API_PREFIX" || fail "Could not activate glass-meep: $API_PREFIX"
  [ "${CONDA_PREFIX:-}" = "$API_PREFIX" ] || fail "Conda activation selected the wrong environment: ${CONDA_PREFIX:-unset}"
fi

# A subprocess inherits glass-meep's PATH, native libraries, and environment.
export RUNE_API_PYTHON="$API_PYTHON"
say "Conda base: $CONDA_BASE"
say "API environment: ${CONDA_PREFIX:-$API_PREFIX}"
say "API interpreter: $API_PYTHON"

api_imports_ok() {
  "$API_PYTHON" -c 'import fastapi,uvicorn,numpy,scipy,matplotlib,PIL,multipart; from pydantic import model_validator' >/dev/null 2>&1
}
if ! api_imports_ok; then
  if [ "$CHECK_ONLY" -eq 1 ]; then
    say 'API dependencies missing; the normal launcher will attempt installation.'
  else
    say 'Installing missing API dependencies into the selected Python environment...'
    "$API_PYTHON" -m pip install 'fastapi>=0.110' 'pydantic>=2' 'uvicorn[standard]' \
      'python-multipart' numpy pillow scipy matplotlib || fail 'API dependency installation failed. Check your connection and permissions.'
    api_imports_ok || fail 'API imports still fail after installation. Check the Python environment and installed versions.'
  fi
fi

refine_imports_ok() {
  local python_bin="$1"
  [ -x "$python_bin" ] && "$python_bin" -c 'import torch,numpy,matplotlib,PIL' >/dev/null 2>&1
}
REFINE_PYTHON=""
if [ -n "${RUNE_REFINEMENT_PYTHON:-}" ]; then
  if refine_imports_ok "$RUNE_REFINEMENT_PYTHON"; then
    REFINE_PYTHON="$RUNE_REFINEMENT_PYTHON"
  else
    say "Previously configured refinement Python is unavailable or missing dependencies: $RUNE_REFINEMENT_PYTHON"
    say 'Searching for a working interpreter instead of using that stale path.'
  fi
fi
if [ -z "$REFINE_PYTHON" ] && refine_imports_ok "$API_PYTHON"; then REFINE_PYTHON="$API_PYTHON"; fi
CONDA_REFINE="$(find_named_conda_python rune-refine || true)"
if [ -z "$REFINE_PYTHON" ] && [ -n "$CONDA_REFINE" ] && refine_imports_ok "$CONDA_REFINE"; then
  REFINE_PYTHON="$CONDA_REFINE"
fi
if [ -z "$REFINE_PYTHON" ]; then
  if [ "$CHECK_ONLY" -eq 1 ]; then
    say 'No working PyTorch interpreter found. Normal startup will install/provision it if possible.'
  else
    if [ -z "$CONDA_REFINE" ]; then
      command -v conda >/dev/null 2>&1 || fail 'No PyTorch interpreter and no conda available. Activate a Python environment with PyTorch, or install conda.'
      say 'Creating isolated rune-refine environment (Python 3.11); this is a one-time setup...'
      conda create -y -n rune-refine 'python=3.11' pip || fail 'Could not create rune-refine conda environment.'
      CONDA_REFINE="$(find_named_conda_python rune-refine || true)"
    fi
    [ -n "$CONDA_REFINE" ] || fail 'Could not locate rune-refine Python after conda setup.'
    say 'Installing PyTorch and refinement packages in rune-refine (first run may require a large download)...'
    "$CONDA_REFINE" -m pip install torch numpy pillow matplotlib || fail 'Refinement dependency installation failed. Check PyTorch support for your OS and Python version.'
    refine_imports_ok "$CONDA_REFINE" || fail 'PyTorch still cannot import in rune-refine; inspect its package installation.'
    REFINE_PYTHON="$CONDA_REFINE"
  fi
fi
if [ -n "$REFINE_PYTHON" ]; then
  export RUNE_REFINEMENT_PYTHON="$REFINE_PYTHON"
  say "Refinement interpreter: $REFINE_PYTHON"
fi

if [ "$CHECK_ONLY" -eq 1 ]; then
  say 'Environment inspection complete; no packages installed and no servers started.'
  exit 0
fi

if [ ! -d "$WEB/node_modules" ] || ! (cd "$WEB" && npm ls --depth=0 --silent >/dev/null 2>&1); then
  say 'Installing missing or incomplete frontend dependencies...'
  if [ -f "$WEB/package-lock.json" ]; then
    (cd "$WEB" && npm ci) || fail 'npm ci failed; check your package lock and Node.js version.'
  else
    (cd "$WEB" && npm install) || fail 'npm install failed.'
  fi
fi
if [ "$SKIP_BUILD" -eq 0 ]; then
  say 'Building the frontend (TypeScript + Vite)...'
  (cd "$WEB" && npm run build) || fail 'Frontend build failed; correct the displayed compiler error before starting.'
fi

API_PORT="${RUNE_API_PORT:-8000}"
FRONTEND_PORT="${RUNE_WEB_PORT:-5173}"
"$API_PYTHON" -c 'import socket,sys; s=socket.socket(); s.bind(("127.0.0.1",int(sys.argv[1]))); s.close()' "$API_PORT" \
  || fail "API port $API_PORT is already in use. Stop the old FastAPI process before starting Rune Studio."
say "Starting FastAPI on 127.0.0.1:$API_PORT and Vite on 127.0.0.1:$FRONTEND_PORT"
API_PID=''
cleanup() {
  if [ -n "$API_PID" ]; then
    kill "$API_PID" 2>/dev/null || true
    wait "$API_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
(
  cd "$ROOT"
  exec "$API_PYTHON" -m uvicorn apps.api.main:app --reload --host 127.0.0.1 --port "$API_PORT"
) &
API_PID=$!
sleep 1
kill -0 "$API_PID" 2>/dev/null || fail 'FastAPI exited during startup. Inspect its error output above.'
say "Open http://127.0.0.1:$FRONTEND_PORT (Ctrl+C stops both servers)"
cd "$WEB"
npm run dev -- --host 127.0.0.1 --port "$FRONTEND_PORT" --strictPort
