#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
if ! grep -q '^include(cmake/mesh_export_targets.cmake)' CMakeLists.txt; then
    printf '\ninclude(cmake/mesh_export_targets.cmake)\n' >> CMakeLists.txt
fi
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target test_46_mesh_export optimize_vertical_line -j2
./build/test_46_mesh_export build/test_46_output
printf '\nTo run first optical surface optimization:\n'
printf '  ./build/optimize_vertical_line build/vertical_line\n'
