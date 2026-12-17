# OpenMadurAI ML Engineering Toolkit

A browser-native, zero-backend suite of deterministic ML engineering calculators built with HTML5, CSS3, Vanilla ES6+ JavaScript, Chart.js, and Lucide Icons.

> **Current Status:** **Module 01 (Context Window & KV-Cache Memory Estimator)** is complete and active. Modules 02 and 03 are represented as planned modules in the shared shell architecture.

---

## Modules Overview

1. **Module 01 — Context Window & KV-Cache Memory Estimator** (`Available`)
2. **Module 02 — LoRA / QLoRA Fine-Tuning Memory & Throughput Planner** (`Planned`)
3. **Module 03 — Edge / Mobile LLM Latency & Bandwidth Estimator** (`Planned`)

---

## Module 01 Features

- **Model Architecture Configuration**:
  - Editable representative presets for **Llama-3.1 (8B, 70B)**, **Llama-2 (7B MHA)**, **Gemma-2 (2B, 9B)**, and **Qwen-2.5 (7B, 14B)**, plus **Custom Architecture**.
  - Automatic `Head Dimension = Hidden Dimension / Attention Heads` calculation with **Manual Override** support (used by architectures like Gemma-2 where `head_dim = 256` differs from `hidden_size / num_attention_heads`).
  - Automatic attention topology detection (MHA, GQA ratio, MQA).
- **Inference & Memory Configuration**:
  - Context lengths: `2K`, `4K`, `8K`, `16K`, `32K`, and `Custom` token counts.
  - Batch size scaling.
  - KV-cache precisions: `FP16`, `BF16`, `FP8`, `Q8_0`, and `Q4_0`.
  - Target memory capacity & pool type (`Dedicated GPU VRAM`, `Unified Memory`, `System RAM`) with binary GiB vs decimal SI GB input toggle.
  - Optional inputs for Model Weight Memory, Runtime Overhead, and Additional Memory Reservation.
- **Results Dashboard & Visualizations**:
  - Real-time KPI summary in binary **MiB** and **GiB** (`1 MiB = 1,048,576 B`, `1 GiB = 1,073,741,824 B`).
  - **Chart.js** memory composition doughnut chart and `2K–32K` context scaling curve against available budget.
  - Configurable **GREEN / YELLOW / RED** memory-fit planning thresholds (default: `80%` warning, `100%` critical) with explicit OOM caveats.
  - Reset, Load Example, Copy Results summary, parameter tooltips, and educational engineering reference.

---

## Formulas & Quantization Assumptions

### KV-Cache Memory Formula

$$\text{KV Cache (Bytes)} = 2 \times \text{Layers} \times \text{Batch Size} \times \text{Context Length} \times \text{KV Heads} \times \text{Bytes Per Head Vector}$$

Where:
- Factor **2** accounts for both **Key** and **Value** tensors.
- For unblocked formats (`FP16`/`BF16` = 2 B/elem, `FP8` = 1 B/elem):
  $$\text{Bytes Per Head Vector} = \text{Head Dim} \times \text{Bytes Per Element}$$
- For GGML block-quantized formats (`Q8_0`, `Q4_0`), blocks have size **32 elements** and store **1 FP16 scale factor (2 bytes)** per block:
  - **Q8_0**: `32 int8 values (32 B) + 1 FP16 scale (2 B) = 34 B / 32 elements` &rarr; **`1.0625 B/element`** (+6.25% metadata overhead over naive 8-bit).
  - **Q4_0**: `32 packed 4-bit nibbles (16 B) + 1 FP16 scale (2 B) = 18 B / 32 elements` &rarr; **`0.5625 B/element`** (+12.50% metadata overhead over naive 4-bit).
  - If `Head Dim` is not a multiple of 32, each head vector is padded to `ceil(Head Dim / 32)` blocks.

### Representative Preset Disclaimer
Preset configurations represent specific published model variants (e.g., `Llama-3.1 8B`, `Gemma-2 9B`, `Qwen-2.5 7B`) and must **not** be assumed to apply uniformly across every model in a family. Parameter sizes, sliding-window attention optimizations, MoE/MLA designs, and head dimensions vary across releases.

### Unit Conventions
All output tables, KPIs, and charts report binary **MiB** ($1024^2$ bytes) and **GiB** ($1024^3$ bytes). By default, input GB values follow hardware VRAM/RAM conventions (`1 GB input = 1 GiB = 1024^3 bytes`), with an optional selector for Decimal SI GB (`1000^3 bytes`).

---

## Project Structure

```text
openmadurai-ml-calculators/
├── index.html                          # Unified multi-tool toolkit landing dashboard
├── README.md
├── LICENSE
├── assets/
│   ├── css/
│   │   └── style.css                   # Shared dark-first engineering design system
│   ├── js/
│   │   └── app.js                      # Shared navigation, module registry & unit helpers
│   └── images/
├── tools/
│   └── kv-cache/
│       ├── kv-cache.html               # Module 01 UI & educational reference
│       ├── kv-cache-engine.js          # Pure calculation & validation engine (zero DOM deps)
│       └── kv-cache.js                 # UI controller & Chart.js bindings
├── docs/
│   └── kv-cache-architecture-and-math.md
└── tests/
    └── kv-cache-engine.test.js         # Automated Node.js unit tests
```

---

## Local Setup & Testing

No build step or package installation is required to run the web app.

### Run Locally
Serve the repository root with any static HTTP server (for example, Python):

```bash
cd openmadurai-ml-calculators
python -m http.server 8080
```

Then open `http://localhost:8080/` in your browser.

### Run Calculation Engine Unit Tests
Requires Node.js (v18+):

```bash
node --test tests/kv-cache-engine.test.js
```

---

## GitHub Pages Deployment

1. Push the `openmadurai-ml-calculators` directory contents to a GitHub repository (for example, `main` branch).
2. In your GitHub repository, navigate to **Settings &rarr; Pages**.
3. Under **Build and deployment &rarr; Source**, select **Deploy from a branch**.
4. Choose branch `main` and folder `/ (root)`, then click **Save**.
5. Because all asset and module links use relative paths (`./assets/...` and `../../assets/...`), the site deploys cleanly under both root custom domains and `https://<username>.github.io/<repo-name>/` project URLs.
