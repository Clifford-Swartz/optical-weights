#!/usr/bin/env bash
# Runs inside WSL (Ubuntu-24.04). cd to the repo root, activate the owc venv, exec the args.
# Called by scripts/wsl (Git Bash) or scripts/wsl.ps1 (PowerShell). Not meant to be called directly from Windows.
set -e
REPO="/mnt/c/Users/Black Mamba/Desktop/Projects/Light/optical-weights"
cd "$REPO"
# shellcheck disable=SC1091
source /root/venvs/owc/bin/activate
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TOKENIZERS_PARALLELISM=false
# Large tensors on the 7900 XTX: let the caching allocator release fragments.
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
# Persistent rocFFT kernel cache (owc.propagate sets the same path on import; exporting it here also covers
# processes that run an FFT before importing owc): a new FFT size otherwise costs 4-7 s of kernel compilation.
mkdir -p "${XDG_CACHE_HOME:-$HOME/.cache}/rocFFT" 2>/dev/null || true
export ROCFFT_RTC_CACHE_PATH="${ROCFFT_RTC_CACHE_PATH:-${XDG_CACHE_HOME:-$HOME/.cache}/rocFFT/rocfft_kernel_cache.db}"
exec "$@"
