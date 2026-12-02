#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export USE_TF=0
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
mkdir -p logs
python -c "import torch; assert torch.cuda.is_available(), 'CUDA不可用：请先安装匹配CUDA的PyTorch，避免误跑CPU长任务'; print('GPU:', torch.cuda.get_device_name(0))"
python -u experiment.py all --config "${1:-config.json}" 2>&1 | tee -a logs/experiment.log
python experiment.py report --config "${1:-config.json}"
