#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:-/data/weights/DeepSeek-V4-Flash-W2A8-V2}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-dsv4-w2a8}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
MAX_OUT_LEN="${MAX_OUT_LEN:-32768}"
BATCH_SIZE="${BATCH_SIZE:-32}"
TEMPERATURE="${TEMPERATURE:-0.6}"
TOP_P="${TOP_P:-0.95}"
GPQA_DATASET="${GPQA_DATASET:-gpqa_gen_0_shot_str.py}"

# Locate AISBench directory if not explicitly passed
AISBENCH_DIR="${AISBENCH_DIR:-}"
if [[ -z "$AISBENCH_DIR" ]]; then
    for cand in /vllm-workspace/benchmark /home/g00872988/benchmark "$HOME/benchmark"; do
        if [[ -d "${cand}/ais_bench/benchmark/configs/models/vllm_api" ]]; then
            AISBENCH_DIR="$cand"
            break
        fi
    done
fi

if ! command -v ais_bench >/dev/null 2>&1; then
    echo "[ERROR] ais_bench CLI not found in PATH." >&2
    echo "Install AISBench first:" >&2
    echo "  git clone https://github.com/AISBench/benchmark.git /home/g00872988/benchmark" >&2
    echo "  cd /home/g00872988/benchmark && pip install -e ./ --use-pep517 --no-build-isolation" >&2
    echo "  pip install -r requirements/api.txt -r requirements/extra.txt" >&2
    exit 1
fi

if [[ -z "$AISBENCH_DIR" || ! -d "${AISBENCH_DIR}/ais_bench/benchmark/configs/models/vllm_api" ]]; then
    echo "[ERROR] Cannot locate AISBench source dir. Please pass AISBENCH_DIR=/path/to/benchmark" >&2
    exit 1
fi

if [[ ! -d "${AISBENCH_DIR}/ais_bench/datasets/gpqa" ]]; then
    echo "[ERROR] GPQA dataset not found under ${AISBENCH_DIR}/ais_bench/datasets/gpqa" >&2
    echo "Download it first:" >&2
    echo "  cd ${AISBENCH_DIR}/ais_bench/datasets && wget https://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/gpqa.zip && unzip gpqa.zip && rm gpqa.zip" >&2
    exit 1
fi

CFG_NAME="vllm_api_dsv4_w2a8_chat"
CFG_PATH="${AISBENCH_DIR}/ais_bench/benchmark/configs/models/vllm_api/${CFG_NAME}.py"

cat > "$CFG_PATH" <<EOF
from ais_bench.benchmark.models import VLLMCustomAPIChat
from ais_bench.benchmark.utils.model_postprocessors import extract_non_reasoning_content

models = [
    dict(
        attr="service",
        type=VLLMCustomAPIChat,
        abbr="${CFG_NAME}",
        path="${MODEL}",
        model="${SERVED_MODEL_NAME}",
        request_rate=0,
        retry=2,
        host_ip="${HOST}",
        host_port=${PORT},
        max_out_len=${MAX_OUT_LEN},
        batch_size=${BATCH_SIZE},
        trust_remote_code=False,
        generation_kwargs=dict(
            temperature=${TEMPERATURE},
            top_p=${TOP_P},
            seed=None,
        ),
        pred_postprocessor=dict(type=extract_non_reasoning_content),
    )
]
EOF

echo "[INFO] Wrote AISBench model config: $CFG_PATH"
echo "[INFO] Running GPQA-Diamond evaluation (${GPQA_DATASET}) against ${HOST}:${PORT} ..."
cd "$AISBENCH_DIR"
ais_bench \
    --models "$CFG_NAME" \
    --datasets "$GPQA_DATASET" \
    --mode all \
    --dump-eval-details \
    --merge-ds
