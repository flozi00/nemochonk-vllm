#!/usr/bin/env bash
# Example NemoChonk Nano serving command for a 4-GPU SM12x node.
# Adjust --tensor-parallel-size and --gpu-memory-utilization to your node.
set -euo pipefail

MODEL="${MODEL:-mistralai/NemoChonk-Nano-95B-A7B-Preview}"

exec vllm serve "$MODEL" \
  --tokenizer-mode mistral \
  --trust-remote-code \
  --tensor-parallel-size "${TP:-4}" \
  --enable-lora \
  --max-loras "${MAX_LORAS:-8}" \
  --max-cpu-loras "${MAX_CPU_LORAS:-32}" \
  --max-lora-rank "${MAX_LORA_RANK:-32}" \
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS:-32768}" \
  --max-num-seqs "${MAX_NUM_SEQS:-16}" \
  --kv-cache-dtype "${KV_CACHE_DTYPE:-fp8_ds_mla}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.90}"
