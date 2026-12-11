#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
PYTHON=/home/svs25/.conda/envs/sae/bin/python
export PYTHONPATH="$REPO_ROOT/results/20261210/sprint4/runtime_packages${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled CUBLAS_WORKSPACE_CONFIG=:4096:8
GPU=''
ARGS=()
while (($#)); do
 case "$1" in
  --gpu) GPU="$2"; shift 2 ;;
  --through-tokens|--experiment-dir|--smoke-steps) ARGS+=("$1" "$2"); shift 2 ;;
  --smoke-evaluate) ARGS+=("$1"); shift ;;
  *) echo "Unknown argument: $1" >&2; exit 2 ;;
 esac
done
[[ -n "$GPU" ]] || { echo '--gpu required' >&2; exit 2; }
GPU_UUID="$($PYTHON -c 'import sys; from topk_sae.sweeps.hardware import check_gpu; print(check_gpu(sys.argv[1],authorized_uuid="GPU-5fbc02bc-7a1b-5150-fbef-222b4714867c")["uuid"])' "$GPU")"
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
exec "$PYTHON" -u -m topk_sae.sweeps.finalist_campaign --gpu "$GPU_UUID" "${ARGS[@]}"
