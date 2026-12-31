#!/usr/bin/env bash
# build_tree.sh <tree> [extra cmake args...]
#
# Configure and build one source tree for the performance study, on the
# benchmark node (no network: dependencies are prefetched in build/perf/deps).
#   tree = current   -> the working tree
#   tree = <name>    -> build/perf/<name>-src, a git worktree of one commit
#                       (baseline-src is e66b4f5; one worktree per kept step)
# Produces
#   build/perf/<tree>/            Python modules (+ existing benchmarks)
#   build/perf/<tree>/pkg/        importable compton_matrix package
#   build/perf/<tree>-harness/    compton_points (benchmark_points.cpp)
# The harness source always comes from the working tree, so for trees before
# step 23 (compute_params took tau) only the modules build.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
tree="$1"; shift
if [[ "$tree" == current ]]; then src="$repo"; else src="$repo/build/perf/$tree-src"; fi
[[ -d "$src" ]] || { echo "no source tree $src" >&2; exit 1; }
deps="$repo/build/perf/deps"
mkdir -p "$deps/$tree"
[[ -d "$deps/$tree/planck_integral" ]] || cp -r "$deps/current/planck_integral" "$deps/$tree/"
py="$repo/build/perf/pyenv/bin/python"
# Sources are edited on the login node and built here over NFS.  make only
# stat()s files, and NFS may serve cached attributes for up to a minute, so a
# fresh edit can look older than its object file and be skipped (this
# happened once).  Opening a file revalidates its attributes (close-to-open
# consistency), so read every source first.
find "$src/src" "$src/benchmarks" "$repo/benchmarks/performance" -type f \
    \( -name '*.cpp' -o -name '*.hpp' -o -name '*.h' -o -name 'CMakeLists.txt' \) \
    -exec cat {} + > /dev/null
# COMPTON_NATIVE=OFF: the reference values come from a portable build, and
# -march=native does not assemble on the benchmark node (binutils 2.35).
# Release, as the Python package is built (pybind11 adds -flto=auto
# only for Release), plus -g; CMAKE_STRIP=true stops pybind11 from stripping
# the modules so that perf and valgrind can resolve symbols.
cmake -S "$src" -B "$repo/build/perf/$tree" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_STRIP=/usr/bin/true \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
  -DCMAKE_CXX_FLAGS="-g" \
  -DCOMPTON_BUILD_BENCHMARKS=ON \
  -DCOMPTON_NATIVE=OFF \
  -Dpybind11_DIR="$("$py" -m pybind11 --cmakedir)" \
  -DPYBIND11_FINDPYTHON=ON -DPython_EXECUTABLE="$py" \
  -DFETCHCONTENT_FULLY_DISCONNECTED=ON \
  -DFETCHCONTENT_SOURCE_DIR_DOUBLEDOUBLE="$deps/doubledouble" \
  -DFETCHCONTENT_SOURCE_DIR_PLANCK_INTEGRAL="$deps/$tree/planck_integral" \
  "$@" > "$repo/build/perf/$tree.configure.log"
cmake --build "$repo/build/perf/$tree" -j 16 > "$repo/build/perf/$tree.build.log"

pkg="$repo/build/perf/$tree/pkg/compton_matrix"
rm -rf "$pkg"; mkdir -p "$pkg"
for f in "$src"/python/compton_matrix/*.py "$src"/python/compton_matrix/*.pyi "$src"/python/compton_matrix/py.typed; do
    ln -s "$f" "$pkg/"
done
for so in "$repo/build/perf/$tree"/_*.so; do ln -s "$so" "$pkg/"; done

cmake -S "$repo/benchmarks/performance" -B "$repo/build/perf/$tree-harness" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="-g" \
  -DMACE_SRC="$src" -DDEPS_DIR="$deps/$tree" -DDOUBLEDOUBLE_DIR="$deps/doubledouble" \
  "$@" > "$repo/build/perf/$tree-harness.configure.log"
cmake --build "$repo/build/perf/$tree-harness" -j 16 > "$repo/build/perf/$tree-harness.build.log"
echo "built $tree"
