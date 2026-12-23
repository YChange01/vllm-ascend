#!/usr/bin/env bash
set -euo pipefail

# DeepSeek-V4-Flash W2A8 server launcher for Ascend 950 (A5), 4 cards (4,5,6,7)
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-4,5,6,7}"
export VLLM_USE_V2_MODEL_RUNNER="${VLLM_USE_V2_MODEL_RUNNER:-1}"
export OMP_PROC_BIND="${OMP_PROC_BIND:-false}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-10}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-1}"
export HCCL_OP_EXPANSION_MODE="${HCCL_OP_EXPANSION_MODE:-CCU_SCHED}"
export HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-1024}"

MODEL="${MODEL:-/data/weights/DeepSeek-V4-Flash-W2A8-V2}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-dsv4-w2a8}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
TP_SIZE="${TP_SIZE:-4}"
DP_SIZE="${DP_SIZE:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-40960}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-16384}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.9}"
EAGER="${EAGER:-0}"
SKIP_OP_CHECK="${SKIP_OP_CHECK:-0}"

# 1. Ensure dot-free FlashInfer OPP vendor path is first in ASCEND_CUSTOM_OPP_PATH
OPP_DST="/opt/flashinfer_opp/vendors/flashinfer_mixed_quant_group_matmul_activation_quant_down"
if [[ ! -d "$OPP_DST" ]]; then
    echo "[INFO] Preparing dot-free FlashInfer OPP directory at $OPP_DST ..."
    OPP_SRC="$(python3 -I -c '
import glob, os, flashinfer
root = os.path.dirname(flashinfer.__file__)
matches = glob.glob(os.path.join(root, "data/op_packages/*/packages/vendors/flashinfer_mixed_quant_group_matmul_activation_quant_down"))
assert matches, f"FlashInfer W2A8 OPP dir not found under {root}"
print(matches[0])
' | tail -n 1)"
    mkdir -p /opt/flashinfer_opp/vendors
    cp -r "$OPP_SRC" "$OPP_DST"
fi
export ASCEND_CUSTOM_OPP_PATH="${OPP_DST}${ASCEND_CUSTOM_OPP_PATH:+:${ASCEND_CUSTOM_OPP_PATH}}"

# 2. Optional quick operator registration check
if [[ "$SKIP_OP_CHECK" != "1" ]]; then
    echo "[INFO] Verifying FlashInfer W2A8 operator registration ..."
    python3 -c '
import torch, torch_npu
from vllm_ascend.quantization.methods.w2a8.w2a8 import load_grouped_operator
load_grouped_operator(torch)
print("[OK] FlashInfer W2A8 operator verified.")
'
fi

if [[ ! -d "$MODEL" ]]; then
    echo "[ERROR] Model directory not found: $MODEL" >&2
    exit 1
fi

CMD=(
    vllm serve "$MODEL"
    --host "$HOST"
    --port "$PORT"
    --served-model-name "$SERVED_MODEL_NAME"
    --quantization ascend
    --dtype bfloat16
    --tokenizer-mode deepseek_v4
    --reasoning-parser deepseek_v4
    --tensor-parallel-size "$TP_SIZE"
    --data-parallel-size "$DP_SIZE"
    --enable-expert-parallel
    --expert-placement-strategy linear
    --enable-chunked-prefill
    --max-model-len "$MAX_MODEL_LEN"
    --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
    --max-num-seqs "$MAX_NUM_SEQS"
    --gpu-memory-utilization "$GPU_MEM_UTIL"
    --block-size 32
    --kv-cache-dtype fp8
    --attention_config.indexer_kv_dtype fp8
    --no-disable-hybrid-kv-cache-manager
    --additional-config '{"enable_cpu_binding":true,"multistream_overlap_shared_expert":true}'
)

if [[ "$EAGER" == "1" ]]; then
    echo "[INFO] Starting in EAGER smoke mode (EAGER=1) ..."
    CMD+=(--enforce-eager)
else
    echo "[INFO] Starting in ACLGraph FULL_DECODE_ONLY mode (EAGER=0) ..."
    CMD+=(--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}')
fi

echo "[INFO] Cards=$ASCEND_RT_VISIBLE_DEVICES TP=$TP_SIZE DP=$DP_SIZE Port=$PORT Model=$MODEL"
exec "${CMD[@]}"
