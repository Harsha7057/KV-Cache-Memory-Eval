/**
 * OpenMadurAI ML Engineering Toolkit — Module 01
 * Pure KV-Cache & Inference Memory Calculation Engine
 *
 * Zero DOM dependencies. Usable directly in the browser and in Node.js test suites.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.OpenMadurAI = root.OpenMadurAI || {};
    root.OpenMadurAI.kvEngine = factory();
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  const BYTES_PER_MIB = 1024 ** 2;
  const BYTES_PER_GIB = 1024 ** 3;
  const BYTES_PER_DECIMAL_GB = 1000 ** 3;

  /**
   * Representative model presets based on published HuggingFace config.json architectures.
   * Explicitly documented as representative configurations, not exhaustive family specs.
   */
  const MODEL_PRESETS = {
    "llama-3.1-8b": {
      id: "llama-3.1-8b",
      name: "Llama-3.1 8B (Representative GQA)",
      family: "Llama",
      numLayers: 32,
      hiddenDim: 4096,
      numAttentionHeads: 32,
      numKvHeads: 8,
      headDim: 128,
      manualHeadDim: false,
      suggestedWeightsGB: 14.96,
      note: "Representative Llama-3.1 8B dense GQA (4:1) config. Other Llama variants (e.g., 1B, 3B, 70B, 405B, Llama-2 MHA) use different layer/head counts."
    },
    "llama-3.1-70b": {
      id: "llama-3.1-70b",
      name: "Llama-3.1 70B (Representative Large GQA)",
      family: "Llama",
      numLayers: 80,
      hiddenDim: 8192,
      numAttentionHeads: 64,
      numKvHeads: 8,
      headDim: 128,
      manualHeadDim: false,
      suggestedWeightsGB: 39.6,
      note: "Representative Llama-3.1 70B config with 8:1 GQA. Weight footprint varies widely by quantization (e.g. ~131 GiB BF16 vs ~40 GiB Q4_K_M)."
    },
    "gemma-2-9b": {
      id: "gemma-2-9b",
      name: "Gemma-2 9B (Explicit Head Dim = 256)",
      family: "Gemma",
      numLayers: 42,
      hiddenDim: 3584,
      numAttentionHeads: 16,
      numKvHeads: 8,
      headDim: 256,
      manualHeadDim: true,
      suggestedWeightsGB: 17.2,
      note: "Representative Gemma-2 9B config. Uses explicit head_dim = 256 instead of hidden_dim / num_attention_heads (3584 / 16 = 224). Note: alternating local/global sliding-window cache optimizations are not subtracted here."
    },
    "gemma-2-2b": {
      id: "gemma-2-2b",
      name: "Gemma-2 2B (Explicit Head Dim = 256)",
      family: "Gemma",
      numLayers: 26,
      hiddenDim: 2304,
      numAttentionHeads: 8,
      numKvHeads: 4,
      headDim: 256,
      manualHeadDim: true,
      suggestedWeightsGB: 4.87,
      note: "Representative Gemma-2 2B config with explicit head_dim = 256 (hidden_dim / heads = 288). Gemma-2-27B and Gemma-3 variants differ."
    },
    "qwen-2.5-7b": {
      id: "qwen-2.5-7b",
      name: "Qwen-2.5 7B (Representative 7:1 GQA)",
      family: "Qwen",
      numLayers: 28,
      hiddenDim: 3584,
      numAttentionHeads: 28,
      numKvHeads: 4,
      headDim: 128,
      manualHeadDim: false,
      suggestedWeightsGB: 14.2,
      note: "Representative Qwen-2.5 7B config with aggressive 7:1 GQA (4 KV heads). Other Qwen2.5 sizes (0.5B, 1.5B, 3B, 14B, 32B, 72B) and Qwen3 models differ."
    },
    "qwen-2.5-14b": {
      id: "qwen-2.5-14b",
      name: "Qwen-2.5 14B (Representative 5:1 GQA)",
      family: "Qwen",
      numLayers: 48,
      hiddenDim: 5120,
      numAttentionHeads: 40,
      numKvHeads: 8,
      headDim: 128,
      manualHeadDim: false,
      suggestedWeightsGB: 27.5,
      note: "Representative Qwen-2.5 14B config (48 layers, 8 KV heads). Does not represent Qwen-2.5 32B/72B or MoE variants."
    },
    "llama-2-7b": {
      id: "llama-2-7b",
      name: "Llama-2 7B (Classic MHA Reference)",
      family: "Llama",
      numLayers: 32,
      hiddenDim: 4096,
      numAttentionHeads: 32,
      numKvHeads: 32,
      headDim: 128,
      manualHeadDim: false,
      suggestedWeightsGB: 12.55,
      note: "Classic Multi-Head Attention (MHA) reference where KV heads == Attention heads (32). Useful baseline for comparing GQA savings."
    },
    custom: {
      id: "custom",
      name: "Custom Architecture",
      family: "Custom",
      numLayers: null,
      hiddenDim: null,
      numAttentionHeads: null,
      numKvHeads: null,
      headDim: null,
      manualHeadDim: false,
      suggestedWeightsGB: null,
      note: "Manual architecture parameters. Toggle 'Override head dim' if head_dim differs from hidden_dim / attention_heads."
    }
  };

  /**
   * Supported KV-Cache precision formats.
   * Q8_0 and Q4_0 follow GGML block quantization (32 elements per block + 2-byte FP16 scale).
   */
  const KV_PRECISIONS = {
    FP16: {
      id: "FP16",
      label: "FP16 (16-bit float)",
      blockSize: 1,
      payloadBytesPerBlock: 2,
      scaleBytesPerBlock: 0,
      bytesPerBlock: 2,
      nominalBitsPerElement: 16,
      effectiveBytesPerElement: 2,
      metadataOverheadPct: 0,
      assumption: "Unblocked IEEE 754 float16: exactly 2.0 bytes per element."
    },
    BF16: {
      id: "BF16",
      label: "BF16 (bfloat16)",
      blockSize: 1,
      payloadBytesPerBlock: 2,
      scaleBytesPerBlock: 0,
      bytesPerBlock: 2,
      nominalBitsPerElement: 16,
      effectiveBytesPerElement: 2,
      metadataOverheadPct: 0,
      assumption: "Unblocked bfloat16: exactly 2.0 bytes per element."
    },
    FP8: {
      id: "FP8",
      label: "FP8 (E4M3 / E5M2)",
      blockSize: 1,
      payloadBytesPerBlock: 1,
      scaleBytesPerBlock: 0,
      bytesPerBlock: 1,
      nominalBitsPerElement: 8,
      effectiveBytesPerElement: 1,
      metadataOverheadPct: 0,
      assumption:
        "Unblocked 8-bit float (E4M3/E5M2): 1.0 byte per element. Per-tensor or per-head scalar scaling factors are negligible (<0.01%)."
    },
    Q8_0: {
      id: "Q8_0",
      label: "Q8_0 (GGML 32-elem block)",
      blockSize: 32,
      payloadBytesPerBlock: 32,
      scaleBytesPerBlock: 2,
      bytesPerBlock: 34,
      nominalBitsPerElement: 8,
      effectiveBytesPerElement: 34 / 32, // 1.0625 B/elem (8.50 bits/elem)
      metadataOverheadPct: ((34 - 32) / 32) * 100, // +6.25%
      assumption:
        "GGML block_q8_0: 32 int8 weights (32 B) + 1 FP16 scale factor (2 B) = 34 B per 32-element block (1.0625 B/elem, +6.25% metadata over naive 8-bit), block-aligned per head vector."
    },
    Q4_0: {
      id: "Q4_0",
      label: "Q4_0 (GGML 32-elem block)",
      blockSize: 32,
      payloadBytesPerBlock: 16,
      scaleBytesPerBlock: 2,
      bytesPerBlock: 18,
      nominalBitsPerElement: 4,
      effectiveBytesPerElement: 18 / 32, // 0.5625 B/elem (4.50 bits/elem)
      metadataOverheadPct: ((18 - 16) / 16) * 100, // +12.50%
      assumption:
        "GGML block_q4_0: 32 packed 4-bit nibbles (16 B) + 1 FP16 scale factor (2 B) = 18 B per 32-element block (0.5625 B/elem, +12.50% metadata over naive 4-bit), block-aligned per head vector."
    }
  };

  const MEMORY_TYPES = {
    vram: {
      id: "vram",
      label: "Dedicated GPU VRAM",
      advisory:
        "Strict physical VRAM budget. Exceeding capacity causes OOM or severe PCIe host-memory spillover. Leave ~0.5–1.5 GiB for CUDA/ROCm context and display driver if driving a monitor."
    },
    unified: {
      id: "unified",
      label: "Unified Memory",
      advisory:
        "Shared across CPU, GPU, and OS compositor (e.g., Apple Silicon / APU). OS typically limits wired GPU allocations to ~70–85% of physical RAM unless tuned; reserve OS headroom explicitly."
    },
    ram: {
      id: "ram",
      label: "System RAM",
      advisory:
        "Host memory used for CPU inference or KV offloading. Memory bandwidth limits decode speed at large context; account for OS kernel, page cache, and concurrent applications."
    }
  };

  const DEFAULT_CONFIG = {
    presetId: "llama-3.1-8b",
    numLayers: 32,
    hiddenDim: 4096,
    numAttentionHeads: 32,
    numKvHeads: 8,
    headDim: 128,
    manualHeadDim: false,
    contextLength: 8192,
    batchSize: 1,
    precision: "FP16",
    availableMemoryGB: 24,
    memoryType: "vram",
    modelWeightGB: "",
    runtimeOverheadGB: "",
    reservedMemoryGB: "",
    gbUnitMode: "binary", // 'binary' (1 GB input = 1 GiB = 1024^3 B) or 'decimal' (1000^3 B)
    warningThresholdPct: 80,
    criticalThresholdPct: 100
  };

  const EXAMPLE_CONFIG = {
    presetId: "llama-3.1-8b",
    numLayers: 32,
    hiddenDim: 4096,
    numAttentionHeads: 32,
    numKvHeads: 8,
    headDim: 128,
    manualHeadDim: false,
    contextLength: 16384,
    batchSize: 2,
    precision: "Q8_0",
    availableMemoryGB: 24,
    memoryType: "vram",
    modelWeightGB: 14.96,
    runtimeOverheadGB: 1.25,
    reservedMemoryGB: 1.0,
    gbUnitMode: "binary",
    warningThresholdPct: 80,
    criticalThresholdPct: 100
  };

  function toOptionalNonNegativeNumber(val) {
    if (val === "" || val === null || val === undefined) {
      return { provided: false, value: 0, valid: true };
    }
    const num = Number(val);
    if (!Number.isFinite(num) || num < 0) {
      return { provided: true, value: NaN, valid: false };
    }
    return { provided: true, value: num, valid: true };
  }

  function formatMemoryTuple(bytes) {
    return {
      bytes,
      mib: bytes / BYTES_PER_MIB,
      gib: bytes / BYTES_PER_GIB
    };
  }

  /**
   * Validates user inputs and returns { valid, errors, warnings, resolved }.
   */
  function validateConfig(rawConfig) {
    const cfg = { ...DEFAULT_CONFIG, ...rawConfig };
    const errors = [];
    const warnings = [];
    const invalidFields = new Set();

    const numLayers = Number(cfg.numLayers);
    const hiddenDim = Number(cfg.hiddenDim);
    const numAttentionHeads = Number(cfg.numAttentionHeads);
    const numKvHeads = Number(cfg.numKvHeads);
    const contextLength = Number(cfg.contextLength);
    const batchSize = Number(cfg.batchSize);
    const availableMemoryGB = Number(cfg.availableMemoryGB);
    const warningThresholdPct = Number(cfg.warningThresholdPct);
    const criticalThresholdPct = Number(cfg.criticalThresholdPct);

    if (!Number.isInteger(numLayers) || numLayers < 1) {
      errors.push("Number of transformer layers must be a positive integer (>= 1).");
      invalidFields.add("numLayers");
    }
    if (!Number.isInteger(hiddenDim) || hiddenDim < 1) {
      errors.push("Hidden dimension must be a positive integer (>= 1).");
      invalidFields.add("hiddenDim");
    }
    if (!Number.isInteger(numAttentionHeads) || numAttentionHeads < 1) {
      errors.push("Number of attention heads must be a positive integer (>= 1).");
      invalidFields.add("numAttentionHeads");
    }
    if (!Number.isInteger(numKvHeads) || numKvHeads < 1) {
      errors.push("Number of KV heads must be a positive integer (>= 1).");
      invalidFields.add("numKvHeads");
    }

    if (
      Number.isInteger(numAttentionHeads) &&
      numAttentionHeads >= 1 &&
      Number.isInteger(numKvHeads) &&
      numKvHeads >= 1
    ) {
      if (numKvHeads > numAttentionHeads) {
        errors.push(
          `Number of KV heads (${numKvHeads}) cannot exceed number of attention heads (${numAttentionHeads}).`
        );
        invalidFields.add("numKvHeads");
      } else if (numAttentionHeads % numKvHeads !== 0) {
        warnings.push(
          `Attention heads (${numAttentionHeads}) is not evenly divisible by KV heads (${numKvHeads}). Standard GQA assigns equal query groups per KV head.`
        );
      }
    }

    let resolvedHeadDim = NaN;
    if (cfg.manualHeadDim) {
      const manualVal = Number(cfg.headDim);
      if (!Number.isInteger(manualVal) || manualVal < 1) {
        errors.push("Manual head dimension must be a positive integer (>= 1).");
        invalidFields.add("headDim");
      } else {
        resolvedHeadDim = manualVal;
      }
    } else if (
      Number.isInteger(hiddenDim) &&
      hiddenDim >= 1 &&
      Number.isInteger(numAttentionHeads) &&
      numAttentionHeads >= 1
    ) {
      if (hiddenDim % numAttentionHeads !== 0) {
        errors.push(
          `Hidden dimension (${hiddenDim}) is not evenly divisible by attention heads (${numAttentionHeads}). Adjust these values or enable manual head dimension override.`
        );
        invalidFields.add("headDim");
      } else {
        resolvedHeadDim = hiddenDim / numAttentionHeads;
      }
    }

    if (!Number.isInteger(contextLength) || contextLength < 1) {
      errors.push("Context length must be a positive integer (>= 1 token).");
      invalidFields.add("contextLength");
    }
    if (!Number.isInteger(batchSize) || batchSize < 1) {
      errors.push("Batch size must be a positive integer (>= 1).");
      invalidFields.add("batchSize");
    }

    const precisionSpec = KV_PRECISIONS[cfg.precision];
    if (!precisionSpec) {
      errors.push(`Unsupported KV-cache precision format: ${String(cfg.precision)}.`);
      invalidFields.add("precision");
    }

    if (!Number.isFinite(availableMemoryGB) || availableMemoryGB <= 0) {
      errors.push("Available memory must be greater than 0 GB to compute utilization.");
      invalidFields.add("availableMemoryGB");
    }

    const weightsOpt = toOptionalNonNegativeNumber(cfg.modelWeightGB);
    if (!weightsOpt.valid) {
      errors.push("Model weight memory must be 0 or a positive number.");
      invalidFields.add("modelWeightGB");
    }
    const overheadOpt = toOptionalNonNegativeNumber(cfg.runtimeOverheadGB);
    if (!overheadOpt.valid) {
      errors.push("Runtime overhead must be 0 or a positive number.");
      invalidFields.add("runtimeOverheadGB");
    }
    const reservedOpt = toOptionalNonNegativeNumber(cfg.reservedMemoryGB);
    if (!reservedOpt.valid) {
      errors.push("Additional memory reservation must be 0 or a positive number.");
      invalidFields.add("reservedMemoryGB");
    }

    if (!Number.isFinite(warningThresholdPct) || warningThresholdPct <= 0 || warningThresholdPct >= 100) {
      errors.push("Warning threshold must be between 1% and 99%.");
      invalidFields.add("warningThresholdPct");
    }
    if (!Number.isFinite(criticalThresholdPct) || criticalThresholdPct <= 0 || criticalThresholdPct > 100) {
      errors.push("Critical threshold must be between 1% and 100%.");
      invalidFields.add("criticalThresholdPct");
    }
    if (
      Number.isFinite(warningThresholdPct) &&
      Number.isFinite(criticalThresholdPct) &&
      warningThresholdPct >= criticalThresholdPct
    ) {
      errors.push("Warning threshold must be strictly lower than the critical threshold.");
      invalidFields.add("warningThresholdPct");
      invalidFields.add("criticalThresholdPct");
    }

    if (
      precisionSpec &&
      precisionSpec.blockSize > 1 &&
      Number.isInteger(resolvedHeadDim) &&
      resolvedHeadDim % precisionSpec.blockSize !== 0
    ) {
      warnings.push(
        `Head dimension (${resolvedHeadDim}) is not a multiple of ${precisionSpec.blockSize}. Block-quantized ${precisionSpec.id} pads each head vector to ${Math.ceil(resolvedHeadDim / precisionSpec.blockSize) * precisionSpec.blockSize} elements.`
      );
    }

    return {
      valid: errors.length === 0,
      errors,
      warnings,
      invalidFields: Array.from(invalidFields),
      resolved: {
        ...cfg,
        numLayers,
        hiddenDim,
        numAttentionHeads,
        numKvHeads,
        headDim: resolvedHeadDim,
        contextLength,
        batchSize,
        precisionSpec,
        availableMemoryGB,
        modelWeightGB: weightsOpt.value,
        runtimeOverheadGB: overheadOpt.value,
        reservedMemoryGB: reservedOpt.value,
        warningThresholdPct,
        criticalThresholdPct
      }
    };
  }

  /**
   * Computes KV-cache bytes with explicit block alignment for quantized formats.
   */
  function computeKvCacheBytes(params) {
    const { numLayers, batchSize, contextLength, numKvHeads, headDim, precisionSpec } = params;
    const totalElements = 2 * numLayers * batchSize * contextLength * numKvHeads * headDim;

    const blocksPerHeadVector = Math.ceil(headDim / precisionSpec.blockSize);
    const bytesPerHeadVector = blocksPerHeadVector * precisionSpec.bytesPerBlock;
    const kvCacheBytes = 2 * numLayers * batchSize * contextLength * numKvHeads * bytesPerHeadVector;

    const naivePayloadBytesPerBlock =
      precisionSpec.nominalBitsPerElement === 4
        ? precisionSpec.blockSize * 0.5
        : precisionSpec.blockSize * (precisionSpec.nominalBitsPerElement / 8);
    const naiveBytes =
      precisionSpec.blockSize > 1
        ? totalElements * (naivePayloadBytesPerBlock / precisionSpec.blockSize)
        : kvCacheBytes;

    const metadataOverheadBytes = Math.max(0, kvCacheBytes - naiveBytes);
    const actualBytesPerElement = kvCacheBytes / totalElements;

    return {
      totalElements,
      blocksPerHeadVector,
      bytesPerHeadVector,
      kvCacheBytes,
      naiveBytes,
      metadataOverheadBytes,
      actualBytesPerElement
    };
  }

  /**
   * Full estimation pipeline returning validated metrics, fit status, and scaling curve.
   */
  function estimateMemory(rawConfig) {
    const validation = validateConfig(rawConfig);
    if (!validation.valid) {
      return {
        valid: false,
        errors: validation.errors,
        warnings: validation.warnings,
        invalidFields: validation.invalidFields,
        resolved: validation.resolved,
        metrics: null
      };
    }

    const r = validation.resolved;
    const gbMultiplier = r.gbUnitMode === "decimal" ? BYTES_PER_DECIMAL_GB : BYTES_PER_GIB;

    const kvRaw = computeKvCacheBytes({
      numLayers: r.numLayers,
      batchSize: r.batchSize,
      contextLength: r.contextLength,
      numKvHeads: r.numKvHeads,
      headDim: r.headDim,
      precisionSpec: r.precisionSpec
    });

    const availableBytes = r.availableMemoryGB * gbMultiplier;
    const modelWeightBytes = r.modelWeightGB * gbMultiplier;
    const runtimeOverheadBytes = r.runtimeOverheadGB * gbMultiplier;
    const reservedBytes = r.reservedMemoryGB * gbMultiplier;

    const totalEstimatedBytes =
      kvRaw.kvCacheBytes + modelWeightBytes + runtimeOverheadBytes + reservedBytes;
    const remainingBytes = availableBytes - totalEstimatedBytes;
    const utilizationPct = (totalEstimatedBytes / availableBytes) * 100;

    // Fit status evaluation using configurable thresholds
    let fitStatus;
    if (utilizationPct > r.criticalThresholdPct || remainingBytes < 0) {
      fitStatus = {
        level: "RED",
        className: "status-red",
        headline: "Exceeds Available Memory",
        detail: `Estimated consumption (${formatMemoryTuple(totalEstimatedBytes).gib.toFixed(2)} GiB) exceeds ${
          remainingBytes < 0
            ? `available capacity (${formatMemoryTuple(availableBytes).gib.toFixed(2)} GiB).`
            : `the configured ${r.criticalThresholdPct}% critical threshold.`
        }`
      };
    } else if (utilizationPct > r.warningThresholdPct) {
      fitStatus = {
        level: "YELLOW",
        className: "status-yellow",
        headline: "Memory Constrained — Limited Headroom",
        detail: `Utilization (${utilizationPct.toFixed(1)}%) sits between your ${r.warningThresholdPct}% warning and ${r.criticalThresholdPct}% critical thresholds.`
      };
    } else {
      fitStatus = {
        level: "GREEN",
        className: "status-green",
        headline: "Fits Comfortably",
        detail: `Utilization (${utilizationPct.toFixed(1)}%) is within your ${r.warningThresholdPct}% comfortable planning threshold.`
      };
    }

    const kvPerTokenCurrentBatchBytes = kvRaw.kvCacheBytes / r.contextLength;
    const kvPerTokenSingleSeqBytes = kvPerTokenCurrentBatchBytes / r.batchSize;

    const nonKvBytes = modelWeightBytes + runtimeOverheadBytes + reservedBytes;
    const budgetForKvBytes = availableBytes - nonKvBytes;
    const maxContextTokensAtCurrentBatch =
      budgetForKvBytes > 0 && kvPerTokenCurrentBatchBytes > 0
        ? Math.floor(budgetForKvBytes / kvPerTokenCurrentBatchBytes)
        : 0;

    const attentionType =
      r.numKvHeads === 1
        ? "MQA (Multi-Query Attention)"
        : r.numKvHeads === r.numAttentionHeads
        ? "MHA (Multi-Head Attention)"
        : `GQA (${(r.numAttentionHeads / r.numKvHeads).toFixed(
            r.numAttentionHeads % r.numKvHeads === 0 ? 0 : 2
          )}:1 Grouped-Query)`;

    // Context length scaling curve (standard checkpoints + current context length)
    const baseCheckpoints = [2048, 4096, 8192, 16384, 32768];
    if (!baseCheckpoints.includes(r.contextLength)) {
      baseCheckpoints.push(r.contextLength);
    }
    baseCheckpoints.sort((a, b) => a - b);

    const scalingSeries = baseCheckpoints.map((ctx) => {
      const scaledKv = computeKvCacheBytes({
        numLayers: r.numLayers,
        batchSize: r.batchSize,
        contextLength: ctx,
        numKvHeads: r.numKvHeads,
        headDim: r.headDim,
        precisionSpec: r.precisionSpec
      }).kvCacheBytes;
      return {
        contextLength: ctx,
        isCurrent: ctx === r.contextLength,
        kvCacheGiB: scaledKv / BYTES_PER_GIB,
        totalGiB: (scaledKv + nonKvBytes) / BYTES_PER_GIB
      };
    });

    return {
      valid: true,
      errors: [],
      warnings: validation.warnings,
      invalidFields: [],
      resolved: r,
      metrics: {
        kvCache: formatMemoryTuple(kvRaw.kvCacheBytes),
        modelWeights: formatMemoryTuple(modelWeightBytes),
        runtimeOverhead: formatMemoryTuple(runtimeOverheadBytes),
        reservedMemory: formatMemoryTuple(reservedBytes),
        totalEstimated: formatMemoryTuple(totalEstimatedBytes),
        availableMemory: formatMemoryTuple(availableBytes),
        remainingMemory: formatMemoryTuple(remainingBytes),
        utilizationPct,
        fitStatus,
        quantization: {
          precision: r.precisionSpec.id,
          blockSize: r.precisionSpec.blockSize,
          bytesPerBlock: r.precisionSpec.bytesPerBlock,
          blocksPerHeadVector: kvRaw.blocksPerHeadVector,
          bytesPerHeadVector: kvRaw.bytesPerHeadVector,
          totalElements: kvRaw.totalElements,
          actualBytesPerElement: kvRaw.actualBytesPerElement,
          naiveBytes: kvRaw.naiveBytes,
          metadataOverheadBytes: kvRaw.metadataOverheadBytes,
          metadataOverheadMiB: kvRaw.metadataOverheadBytes / BYTES_PER_MIB,
          assumption: r.precisionSpec.assumption
        },
        perToken: {
          currentBatchBytes: kvPerTokenCurrentBatchBytes,
          currentBatchMiB: kvPerTokenCurrentBatchBytes / BYTES_PER_MIB,
          singleSeqBytes: kvPerTokenSingleSeqBytes,
          singleSeqKiB: kvPerTokenSingleSeqBytes / 1024
        },
        architecture: {
          attentionType,
          kvCompressionFactor: r.numAttentionHeads / r.numKvHeads,
          maxContextTokensAtCurrentBatch
        },
        scalingSeries
      }
    };
  }

  return {
    BYTES_PER_MIB,
    BYTES_PER_GIB,
    BYTES_PER_DECIMAL_GB,
    MODEL_PRESETS,
    KV_PRECISIONS,
    MEMORY_TYPES,
    DEFAULT_CONFIG,
    EXAMPLE_CONFIG,
    validateConfig,
    computeKvCacheBytes,
    estimateMemory
  };
});
