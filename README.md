# DeepSeek-V4-Flash W2A8 Ascend 950 (A5) 4-Card Scripts

Isolated utility branch (`tools/w2a8-a5-scripts`) — kept separate from `feat/test_w2a8_pr` (PR #25518).

Default settings:
- Cards: `ASCEND_RT_VISIBLE_DEVICES=4,5,6,7` (`TP=4, DP=1, EP=4`)
- Model: `/data/weights/DeepSeek-V4-Flash-W2A8-V2`
- Port: `8000`

## Quick Start on A5 Container

```bash
# Clone into a standalone directory outside vllm-ascend
git clone --depth=1 --branch tools/w2a8-a5-scripts https://github.com/YChange01/vllm-ascend.git /home/g00872988/w2a8-a5-scripts
cd /home/g00872988/w2a8-a5-scripts

# 1a. Quick Eager smoke start (first time)
EAGER=1 ./01_serve_w2a8.sh

# 1b. Production ACLGraph start (for 4k/2k throughput & GPQA-Diamond)
./01_serve_w2a8.sh

# 2. In another terminal: 4k/2k concurrency=64 throughput benchmark
./02_bench_4k2k_c64.sh

# 3. In another terminal: GPQA-Diamond accuracy via AISBench
AISBENCH_DIR=/path/to/benchmark ./03_eval_gpqa_diamond.sh
```

Override defaults via environment variables (e.g., `GPU_MEM_UTIL=0.85 ./01_serve_w2a8.sh` or `DP_SIZE=4 TP_SIZE=1 ./01_serve_w2a8.sh`).
