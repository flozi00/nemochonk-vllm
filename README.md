# nemochonk-vllm

Python-only vLLM plugin for **Mistral NemoChonk** (`mistralai/NemoChonk-Nano-95B-A7B-Preview`,
Mistral Large 5 architecture) with **LoRA-enabled serving** and **SM12x**
(RTX 5090 / RTX PRO 6000 Blackwell) fallbacks.

The repository is intentionally **workflow-free**: there are no GitHub Actions
workflows. Fetch the code directly from GitHub and install it into the vLLM
image or mount it on `PYTHONPATH`.

## What is in this repo

- `nemochonk_vllm/model/` — vendored Mistral Large 5 model implementation from
  [vllm-project/vllm#75326](https://github.com/vllm-project/vllm/pull/75326)
  (Apache-2.0), with imports rewritten for this package.
- `nemochonk_vllm/mistral_config.py` — `params.json` → vLLM config adaptation
  for NemoChonk Nano/Flash and the sequential MTP draft.
- `nemochonk_vllm/quant_config.py` — packed MXFP4 routed experts + MXFP8/BF16
  linears.
- `nemochonk_vllm/patches.py` — runtime patches for a stock vLLM build:
  model/config/quantization registration, clamped squared-ReLU MoE activation,
  speculative MTP config, breakable CUDA graphs, Pixtral/mistral-common
  compatibility, and SM12x guards.
- `nemochonk_vllm/activation.py` — fused Triton kernel for the MoE
  `clamped_relu2_no_mul` activation (the upstream PR uses eager PyTorch).
- `nemochonk_vllm/plugin.py` — `vllm.general_plugins` entry point.
- `nemochonk_vllm-0.1.0.dist-info/` — entry-point metadata so a plain
  `PYTHONPATH=/plugins` bundle is discovered by vLLM without `pip install`.

No compiled extension is built or required. The plugin uses the Python,
Triton, and FlashInfer kernels already present in the vLLM image.

## Target vLLM

The patches are anchored to the base commit of PR #75326:

```
254f5daec0b76f223d4e2af103099841103c4380
```

Every patch checks the source anchor it replaces and raises on drift. Use a
vLLM image built from that commit or a later nightly whose anchors still
match (for example `vllm/vllm-openai:nightly-bbeefbde4d0914d96e92674cce4458e0bcce4b22`).
The plugin fails closed rather than silently falling back.

HiSparse support requires a vLLM build that includes `vllm/v1/hisparse/`
(the `bbeefbde` nightly or later). On that nightly the plugin patches the
pre-#75372 `vllm/v1/hisparse/binding.py`, `vllm/v1/hisparse/layout.py`, and
`vllm/v1/worker/gpu/spec_decode/speculator_config.py` anchors to the #75372
versions; if those anchors are already patched, the plugin leaves them alone.

## Install / fetch

```sh
git clone https://github.com/flozi00/nemochonk-vllm.git
cd nemochonk-vllm
pip install .
```

Or mount the checkout and put it on `PYTHONPATH`:

```sh
export PYTHONPATH=/path/to/nemochonk-vllm:$PYTHONPATH
```

vLLM discovers the `nemochonk` entry point from the installed distribution.
Set `NEMOCHONK_VLLM_DISABLE=1` to disable the plugin without uninstalling it.

## Serve NemoChonk Nano

```sh
vllm serve mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --tokenizer-mode mistral \
  --trust-remote-code \
  --tensor-parallel-size 4 \
  --enable-lora \
  --max-loras 8 \
  --max-cpu-loras 32 \
  --max-lora-rank 32 \
  --max-num-batched-tokens 32768 \
  --max-num-seqs 16 \
  --kv-cache-dtype fp8_ds_mla \
  --gpu-memory-utilization 0.90
```

`--tokenizer-mode mistral` is required for the Mistral `tekken.json` tokenizer
and Pixtral image processor.

## LoRA

The plugin adds `SupportsLoRA` to the text model and exposes the packed module
mapping for the ML5 projections:

- `qkv_proj` ← `wq`, `wk`, `wv`
- `wqkv_gate` ← `wq`, `wk`, `wv`, `wo_gate`
- `w_decay_beta` ← `w_decay`, `w_beta`
- `conv1d` ← `q_conv1d`, `k_conv1d`, `v_conv1d`
- `wk_weights_proj` ← `wk`, `weights_proj`
- `experts` ← non-gated routed experts (`is_non_gated_moe = True`)

`embed_tokens` and `lm_head` are declared as embedding modules. The routed MoE
uses vLLM's LoRA-aware Marlin experts on SM12x.

For the multimodal wrapper, the language-model mapping is exposed. The vision
tower's packed `qkv_proj` uses different child names (`q_proj`, `k_proj`,
`v_proj`), so language-model LoRA is the supported path; vision-tower LoRA
needs a separate mapping if required.

## SM12x notes

- **MoE**: on SM12x the MXFP4 oracle selects Marlin (`MarlinExperts`), which
  supports the clamped squared-ReLU activation and LoRA. SM100-only FlashInfer
  TRT-LLM/CuTe-DSL MXFP4 kernels are rejected by their own capability checks.
- **Linears**: MXFP8 linears use FlashInfer CUTLASS (`>= sm_100`), which has an
  explicit SM12x `N % 32` path.
- **Sparse MQA**: `MistralSparseMQABackend` accepts SM12x and runs the Triton
  sparse-MQA kernels; SM100 FlashMLA kernels are not used.
- **GDP linear attention**: cuDNN Frost prefill and Cake decode are gated by
  their own capability checks; SM12x falls back to the FLA Triton kernels.
- **Wide residual**: the SM100-only fused CuTe-DSL all-reduce and sequence
  parallel residual paths are disabled on SM12x; the Triton wide-residual
  kernel and normal TP all-reduce are used.
- **MTP**: `MistralLarge5MTP` is registered and the speculative config hook is
  patched. Treat MTP on SM12x as experimental until validated on the target
  card.
- **FlashInfer autotune**: vLLM's default is kept. Set
  `NEMOCHONK_DISABLE_FLASHINFER_AUTOTUNE=1` to turn it off for a faster
  startup or if a FlashInfer kernel misbehaves on SM12x.

## HiSparse (host-offloaded sparse MQA KV)

HiSparse keeps the sparse MQA `[K | V]` rows in a pinned host-memory pool and
only a small hot buffer plus device pages on the GPU. Decodes resolve their
top-k to device, hot, or host rows; prefills stage host rows into a device
copy. For NemoChonk Nano at TP1 and 1M context this lowers GPU KV per request
from ~5.21 GiB to ~1.19 GiB, with the rest held in host RAM.

Enable it with the host-memory budget in GiB:

```sh
vllm serve mistralai/NemoChonk-Nano-95B-A7B-Preview \
  ... \
  --attention-config.hisparse_config.auto_total_host_mem_gib 64
```

The equivalent JSON form is
`--attention-config '{"hisparse_config": {"auto_total_host_mem_gib": 64}}'`.
Setting `auto_total_host_mem_gib` makes vLLM add `HiSparseConnector` and,
when prefix caching is enabled, an `OffloadingConnector` for the indexer
cache; the budget is split between the host KV pool and the indexer offload
tier so both hold the same number of tokens. Optional knobs:
`--attention-config.hisparse_config.device_buffer_size <rows>` (defaults to
`(max_decode_query_len + 1) * index_topk`) and
`--attention-config.hisparse_config.eager_host_mirror false`.

Requirements and caveats:

- HiSparse is Model Runner V2-only and requires the hybrid KV cache manager,
  `--scheduler-reserve-full-isl` (on by default), no pipeline parallelism, no
  decode context parallelism, and `cudagraph_mode` other than `FULL` (the
  default `FULL_AND_PIECEWISE` is fine).
- **Host-memory budget must fit the pod's memory limit.** The pinned host pool
  is allocated at startup and vLLM rejects a pool larger than 95% of available
  RAM. Leave headroom for the model process, page cache, and co-tenants; the
  effective host KV capacity is smaller than the raw GiB value when the
  indexer offload tier shares the budget.
- The vLLM image must include the compiled HiSparse `_C_cache_ops` CUDA
  kernels (`csrc/hisparse_kernels.cu`). On SM12x the sparse MQA attention
  kernels are the plugin's Triton kernels.
- MTP + HiSparse is wired through the draft model's own index group and the
  speculator-config max-model-len patch. Treat it as experimental until
  validated on the target GPU.

## Attribution

The model implementation and config adaptation are derived from
vllm-project/vllm PR #75326 (Apache-2.0). HiSparse support is derived from
vllm-project/vllm PR #75369 (Apache-2.0). See `LICENSE`.
