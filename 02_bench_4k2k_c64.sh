#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:-/data/weights/DeepSeek-V4-Flash-W2A8-V2}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-dsv4-w2a8}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
BASE_URL="http://${HOST}:${PORT}"
INPUT_LEN="${INPUT_LEN:-4096}"
OUTPUT_LEN="${OUTPUT_LEN:-2048}"
CONCURRENCY="${CONCURRENCY:-64}"
NUM_PROMPTS="${NUM_PROMPTS:-128}"
WARMUP_PROMPTS="${WARMUP_PROMPTS:-16}"
SKIP_SMOKE="${SKIP_SMOKE:-0}"
SKIP_WARMUP="${SKIP_WARMUP:-0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="${SCRIPT_DIR}/logs"
mkdir -p "$LOG_DIR"
TS="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="${LOG_DIR}/bench_${INPUT_LEN}_${OUTPUT_LEN}_c${CONCURRENCY}_${TS}.log"

if [[ "$SKIP_SMOKE" != "1" ]]; then
    echo "[1/3] Smoke test: POST ${BASE_URL}/v1/chat/completions"
    curl -fsS "${BASE_URL}/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d "{\"model\":\"${SERVED_MODEL_NAME}\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 2+2? Answer briefly.\"}],\"max_tokens\":64,\"temperature\":0}"
    echo ""
fi

if [[ "$SKIP_WARMUP" != "1" ]]; then
    echo "[2/3] Warmup: ${WARMUP_PROMPTS} prompts (${INPUT_LEN}/${OUTPUT_LEN}, concurrency=16)"
    vllm bench serve \
        --backend openai \
        --base-url "$BASE_URL" \
        --model "$SERVED_MODEL_NAME" \
        --tokenizer "$MODEL" \
        --dataset-name random \
        --random-input-len "$INPUT_LEN" \
        --random-output-len "$OUTPUT_LEN" \
        --num-prompts "$WARMUP_PROMPTS" \
        --max-concurrency 16 \
        --request-rate inf \
        --ignore-eos
fi

echo "[3/3] Benchmark: ${INPUT_LEN}/${OUTPUT_LEN}, concurrency=${CONCURRENCY}, prompts=${NUM_PROMPTS}"
echo "[INFO] Saving log to ${LOG_FILE}"
vllm bench serve \
    --backend openai \
    --base-url "$BASE_URL" \
    --model "$SERVED_MODEL_NAME" \
    --tokenizer "$MODEL" \
    --dataset-name random \
    --random-input-len "$INPUT_LEN" \
    --random-output-len "$OUTPUT_LEN" \
    --num-prompts "$NUM_PROMPTS" \
    --max-concurrency "$CONCURRENCY" \
    --request-rate inf \
    --ignore-eos 2>&1 | tee "$LOG_FILE"
