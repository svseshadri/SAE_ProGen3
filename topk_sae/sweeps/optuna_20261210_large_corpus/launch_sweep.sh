#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"
PYTHON=/home/svs25/.conda/envs/sae/bin/python
PINNED="$REPO_ROOT/results/20261210/sprint4/runtime_packages"
[[ -f "$PINNED/optuna/__init__.py" ]] || { echo 'Pinned Optuna runtime missing; preflight required, no automatic installation.' >&2; exit 2; }
export PYTHONPATH="$PINNED${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export CUBLAS_WORKSPACE_CONFIG=:4096:8
STUDY_DIR="$SCRIPT_DIR"
GPU=''
TOTAL=200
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
GPU_UUID="$($PYTHON -c 'import sys,yaml,optuna; from pathlib import Path; from topk_sae.sweeps.hardware import check_gpu; assert optuna.__version__=="4.5.0"; c=yaml.safe_load((Path(sys.argv[2])/"sweep_config.yaml").read_text()); print(check_gpu(sys.argv[1],authorized_uuid=c["authorized_gpu_uuid"])["uuid"])' "$GPU" "$STUDY_DIR")"
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
ARGS=(--study-dir "$STUDY_DIR" --gpu "$GPU_UUID" --total-trials "$TOTAL")
if [[ -n "$LIMIT" ]]; then ARGS+=(--max-attempts-this-run "$LIMIT"); fi
exec "$PYTHON" -u -m topk_sae.sweeps.multiobjective "${ARGS[@]}"
