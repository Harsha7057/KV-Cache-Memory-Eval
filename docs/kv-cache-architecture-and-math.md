# KV-Cache Math, Quantization & Multi-Tool Architecture

## 1. Fundamental KV-Cache Formula

For an autoregressive transformer decoder with:
- $L$: Number of transformer layers
- $B$: Batch size (concurrent sequences)
- $S$: Context length in tokens (prompt + generated tokens)
- $H_{kv}$: Number of Key/Value heads
- $D_{head}$: Dimension per attention head

The total cached tensor elements across Key and Value caches are:

$$\text{Elements} = 2 \times L \times B \times S \times H_{kv} \times D_{head}$$

### Head Dimension Derivation
By default:
$$D_{head} = \frac{D_{hidden}}{H_{attn}}$$
Where architectures specify an explicit projection head dimension (e.g., Gemma-2 9B has $D_{hidden} = 3584, H_{attn} = 16 \implies 224$, yet explicitly configures `head_dim = 256`), manual override must be used.

## 2. Precision & Block-Quantization Storage Model

| Format | Block Size ($Q_k$) | Payload / Block | Scale Metadata / Block | Total Bytes / Block | Effective Bytes / Element | Metadata Overhead |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `FP16` | 1 | 2 B | 0 B | 2 B | `2.0000` | 0% |
| `BF16` | 1 | 2 B | 0 B | 2 B | `2.0000` | 0% |
| `FP8` | 1 | 1 B | 0 B | 1 B | `1.0000` | 0% |
| `Q8_0` | 32 | 32 B (`int8[32]`) | 2 B (`fp16`) | 34 B | `1.0625` | +6.25% |
| `Q4_0` | 32 | 16 B (`uint8[16]`) | 2 B (`fp16`) | 18 B | `0.5625` | +12.50% |

For block-quantized formats, each head vector is padded to full blocks of $Q_k = 32$:
$$\text{Blocks per Head Vector} = \left\lceil \frac{D_{head}}{Q_k} \right\rceil$$
$$\text{KV Cache Bytes} = 2 \times L \times B \times S \times H_{kv} \times \left(\left\lceil \frac{D_{head}}{Q_k} \right\rceil \times \text{BytesPerBlock}\right)$$

## 3. Multi-Tool Expansion Contract

`assets/js/app.js` maintains a declarative `TOOLKIT_MODULES` array. Adding Module 02 (`tools/lora-planner/`) or Module 03 (`tools/edge-latency/`) requires only:
1. Creating the independent engine + HTML/JS inside `tools/<module-id>/`.
2. Setting `data-root="../../"` and `data-active-module="<module-id>"` on the new HTML `<body>`.
3. Updating the module entry in `TOOLKIT_MODULES` from `status: "planned"` to `status: "active"` with its relative `path`.
