#!/usr/bin/env bash
# Select exactly one LIBERO distribution. They both provide the libero package.
set -euo pipefail
cd "$(dirname "$0")/.."
project="$PWD"
root="$(dirname "$project")"
case "${1:-}" in
    plus) sim=libero-plus; cfg=.libero-plus-config ;;
    standard) sim=libero-simulator; cfg=.libero-config ;;
    *) echo "Specify plus or standard before the Python arguments." >&2; exit 2 ;;
esac
shift
native="$root/.cache/libero-plus-native"
export HF_HOME="$root/.cache/huggingface" HF_HUB_OFFLINE=1
export MAGICK_HOME="$native/magick-prefix" MAGICK_CONFIGURE_PATH="$native/etc/ImageMagick-6"
export LD_LIBRARY_PATH="$native/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
coders=("$native"/usr/lib/x86_64-linux-gnu/ImageMagick-*/modules-*/coders)
export MAGICK_CODER_MODULE_PATH="${coders[0]}" MAGICK_THREAD_LIMIT=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export TF_CPP_MIN_LOG_LEVEL=2 TF_NUM_INTEROP_THREADS=2 TF_NUM_INTRAOP_THREADS=2 TF_FORCE_GPU_ALLOW_GROWTH=true
export NUMBA_CACHE_DIR="$root/.cache/libero-plus-numba" MPLCONFIGDIR="$root/.cache/libero-plus-matplotlib"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export LIBERO_CONFIG_PATH="$root/$cfg" PYTHONPATH="$project:$root/$sim:$root/.cache/libero-plus-python"
exec "$root/.venv-vlanext/bin/python" "$@"
