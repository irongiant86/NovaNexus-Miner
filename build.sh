#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0
[[ $EUID -ne 0 ]] || exit 1
export PATH=/usr/bin:/bin LC_ALL=C
unset CDPATH NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS CPATH CPLUS_INCLUDE_PATH C_INCLUDE_PATH
unset GCC_EXEC_PREFIX COMPILER_PATH LIBRARY_PATH
cd -P -- "$(dirname -- "$0")"
sha256sum --strict --quiet -c SHA256SUMS
: "${CUTLASS_DIR:?set CUTLASS_DIR to a verified CUTLASS v3.8.0 checkout}"
cuda=${CUDA_HOME:-/usr/local/cuda-12.6}
[[ $(uname -m) == aarch64 && $CUTLASS_DIR == /* && $cuda == /* ]]
# Check the actual include directory (even untracked files), without fetching.
python3 -I -B verify_headers.py "$CUTLASS_DIR/include"
"$cuda/bin/nvcc" --version | grep -E 'V12\.6\.68([[:space:]]|$)'
[[ $(/usr/bin/g++-11 -dumpfullversion) == 11.4.0 ]]
[[ $(/usr/bin/gcc-11 -dumpfullversion) == 11.4.0 ]]
[[ $(sha256sum candidate.cu) == "bd00cbc452b445a665bd32df4ce8c4d17ddb2b574f95edebeabe64f6f51ea039  candidate.cu" ]]
# A fresh directory prevents accidental replacement of an existing worker.
mkdir -- build
export TMPDIR="$PWD/build"
/usr/bin/gcc-11 -std=c11 -O3 -fPIC -shared validate.c -o build/validate-native.so
"$cuda/bin/nvcc" -ccbin /usr/bin/g++-11 -std=c++17 -O3 --threads 1 --expt-relaxed-constexpr \
  -gencode arch=compute_87,code=sm_87 -I"$CUTLASS_DIR/include" -Xptxas=-v -Xcompiler=-pthread \
  -DCMFD_WEIGHT_PANELS=1 -DCMFD_FOLD_SUMS=1 -DCMFD_FOLD24=1 -DCMFD_X_PANELS=1 \
  -DCMFD_CTA_CYCLIC=1 -DCMFD_GEMM_STAGES=5 -DCMFD_MAX_CACHE_CHUNKS=70 \
  -DCMFD_EPILOGUE=1 -DCMFD_MONT_CUBE=1 -DCMFD_MASKS_ONCE=1 -DCMFD_XCHECK=1 \
  -DCMFD_STATIC_SELFTEST=1 -DCMFD_PROFILE=0 --cudart shared candidate.cu -o build/worker
sha256sum build/worker build/validate-native.so > build/SHA256SUMS
