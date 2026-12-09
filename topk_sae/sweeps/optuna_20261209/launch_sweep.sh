#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"
PYTHON=/home/svs25/.conda/envs/sae/bin/python
STUDY_DIR="$SCRIPT_DIR"
GPU=''
TOTAL=100
LIMIT=''
while (($#)); do
  case "$1" in
    --gpu) GPU="$2"; shift 2 ;;
    --study-dir) STUDY_DIR="$2"; shift 2 ;;
    --total-trials) TOTAL="$2"; shift 2 ;;
    --max-attempts-this-run) LIMIT="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ -n "$GPU" ]] || { echo '--gpu is required' >&2; exit 2; }
# Resolve physical index/UUID without initializing CUDA. Python runner repeats eligibility under its exclusive lock.
GPU_UUID="$($PYTHON -c 'import sys; from topk_sae.sweeps.hardware import check_gpu; print(check_gpu(sys.argv[1])["uuid"])' "$GPU")"
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export CUBLAS_WORKSPACE_CONFIG=:4096:8
ARGS=(--study-dir "$STUDY_DIR" --gpu "$GPU_UUID" --total-trials "$TOTAL")
if [[ -n "$LIMIT" ]]; then ARGS+=(--max-attempts-this-run "$LIMIT"); fi
# exec preserves the nohup PID; the Python process holds the authoritative flock for its lifetime.
exec "$PYTHON" -u -m topk_sae.sweeps.multiobjective "${ARGS[@]}"
