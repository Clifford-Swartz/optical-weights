#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_SO="$(cd "$SCRIPT_DIR/.." && pwd)/_fast_optics_gfx1100.so"

SP_DEV="$HOME/venvs/rocm714/lib/python3.14/site-packages"
ROCM_DEV="$SP_DEV/_rocm_sdk_devel"
SP_TORCH="$HOME/venvs/comfy-kino/lib/python3.12/site-packages"

RPATH="$SP_TORCH/_rocm_sdk_core/lib:$SP_DEV/_rocm_sdk_core/lib:$ROCM_DEV/lib"

"$ROCM_DEV/lib/llvm/bin/clang++" -x hip --offload-arch=gfx1100 \
  --rocm-path="$ROCM_DEV" \
  -shared -fPIC -O3 -std=c++17 -pthread \
  -fno-math-errno -fno-trapping-math -ffp-contract=off \
  -D__HIP_PLATFORM_AMD__ \
  -I"$ROCM_DEV/include" \
  "$SCRIPT_DIR/fast_optics_gfx1100.cu" \
  -o "$OUT_SO" \
  -L"$ROCM_DEV/lib" -Wl,-rpath,"$RPATH" \
  -lamdhip64

echo "Built: $OUT_SO"
