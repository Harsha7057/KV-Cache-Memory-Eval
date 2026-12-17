const test = require("node:test");
const assert = require("node:assert/strict");
const engine = require("../tools/kv-cache/kv-cache-engine.js");

test("Llama-3.1 8B at 8K FP16 batch=1 equals exactly 1.000 GiB (1024 MiB)", () => {
  const res = engine.estimateMemory({
    ...engine.DEFAULT_CONFIG,
    presetId: "llama-3.1-8b",
    numLayers: 32,
    hiddenDim: 4096,
    numAttentionHeads: 32,
    numKvHeads: 8,
    manualHeadDim: false,
    contextLength: 8192,
    batchSize: 1,
    precision: "FP16",
    availableMemoryGB: 24
  });

  assert.equal(res.valid, true);
  // 2 * 32 * 1 * 8192 * 8 * 128 * 2 = 1,073,741,824 bytes = 1 GiB
  assert.equal(res.metrics.kvCache.bytes, 1073741824);
  assert.equal(res.metrics.kvCache.mib, 1024);
  assert.equal(res.metrics.kvCache.gib, 1);
  assert.equal(res.metrics.resolved?.headDim ?? res.resolved.headDim, 128);
});

test("Precision formats: BF16, FP8, Q8_0 (with block scale metadata), Q4_0 (with block scale metadata)", () => {
  const base = {
    ...engine.DEFAULT_CONFIG,
    numLayers: 32,
    hiddenDim: 4096,
    numAttentionHeads: 32,
    numKvHeads: 8,
    contextLength: 8192,
    batchSize: 1,
    availableMemoryGB: 24
  };

  const bf16 = engine.estimateMemory({ ...base, precision: "BF16" });
  const fp8 = engine.estimateMemory({ ...base, precision: "FP8" });
  const q8 = engine.estimateMemory({ ...base, precision: "Q8_0" });
  const q4 = engine.estimateMemory({ ...base, precision: "Q4_0" });

  assert.equal(bf16.metrics.kvCache.mib, 1024);
  assert.equal(fp8.metrics.kvCache.mib, 512);

  // Q8_0: 34 bytes per 32-element block => 512 MiB * (34/32) = 544 MiB (+32 MiB metadata)
  assert.equal(q8.metrics.kvCache.mib, 544);
  assert.equal(q8.metrics.quantization.metadataOverheadMiB, 32);
  assert.equal(q8.metrics.quantization.actualBytesPerElement, 1.0625);

  // Q4_0: 18 bytes per 32-element block => 256 MiB * (18/16) = 288 MiB (+32 MiB metadata)
  assert.equal(q4.metrics.kvCache.mib, 288);
  assert.equal(q4.metrics.quantization.metadataOverheadMiB, 32);
  assert.equal(q4.metrics.quantization.actualBytesPerElement, 0.5625);
});

test("Gemma-2 9B uses explicit head_dim = 256 override instead of 3584/16 = 224", () => {
  const p = engine.MODEL_PRESETS["gemma-2-9b"];
  const res = engine.estimateMemory({
    ...engine.DEFAULT_CONFIG,
    presetId: p.id,
    numLayers: p.numLayers,
    hiddenDim: p.hiddenDim,
    numAttentionHeads: p.numAttentionHeads,
    numKvHeads: p.numKvHeads,
    headDim: p.headDim,
    manualHeadDim: p.manualHeadDim,
    contextLength: 4096,
    batchSize: 1,
    precision: "FP16"
  });

  assert.equal(res.valid, true);
  assert.equal(res.resolved.headDim, 256);
  // 2 * 42 * 1 * 4096 * 8 * 256 * 2 = 1,409,286,144 bytes = 1344 MiB = 1.3125 GiB
  assert.equal(res.metrics.kvCache.bytes, 1409286144);
  assert.equal(res.metrics.kvCache.mib, 1344);
  assert.equal(res.metrics.kvCache.gib, 1.3125);
});

test("Qwen-2.5 7B and Llama-2 7B MHA GQA compression comparison", () => {
  const qwen = engine.MODEL_PRESETS["qwen-2.5-7b"];
  const mha = engine.MODEL_PRESETS["llama-2-7b"];

  const qwenRes = engine.estimateMemory({
    ...engine.DEFAULT_CONFIG,
    numLayers: qwen.numLayers,
    hiddenDim: qwen.hiddenDim,
    numAttentionHeads: qwen.numAttentionHeads,
    numKvHeads: qwen.numKvHeads,
    manualHeadDim: false,
    contextLength: 32768,
    batchSize: 2,
    precision: "FP16"
  });
  // 2 * 28 * 2 * 32768 * 4 * 128 * 2 = 3,758,096,384 bytes = 3584 MiB = 3.5 GiB
  assert.equal(qwenRes.metrics.kvCache.mib, 3584);
  assert.equal(qwenRes.metrics.kvCache.gib, 3.5);
  assert.equal(qwenRes.metrics.architecture.kvCompressionFactor, 7);

  const mhaRes = engine.estimateMemory({
    ...engine.DEFAULT_CONFIG,
    numLayers: mha.numLayers,
    hiddenDim: mha.hiddenDim,
    numAttentionHeads: mha.numAttentionHeads,
    numKvHeads: mha.numKvHeads,
    manualHeadDim: false,
    contextLength: 8192,
    batchSize: 1,
    precision: "FP16"
  });
  // 4x larger than Llama-3.1 8B (32 KV heads vs 8 KV heads) => 4.0 GiB
  assert.equal(mhaRes.metrics.kvCache.gib, 4);
});

test("Block-quantized padding for custom headDim not divisible by 32", () => {
  const res = engine.estimateMemory({
    ...engine.DEFAULT_CONFIG,
    numLayers: 1,
    hiddenDim: 48,
    numAttentionHeads: 1,
    numKvHeads: 1,
    manualHeadDim: true,
    headDim: 48,
    contextLength: 1024,
    batchSize: 1,
    precision: "Q4_0"
  });

  assert.equal(res.valid, true);
  assert.ok(res.warnings.length > 0);
  // ceil(48 / 32) = 2 blocks per head * 18 bytes = 36 bytes per head vector
  // 2 * 1 * 1 * 1024 * 1 * 36 = 73,728 bytes
  assert.equal(res.metrics.quantization.blocksPerHeadVector, 2);
  assert.equal(res.metrics.quantization.bytesPerHeadVector, 36);
  assert.equal(res.metrics.kvCache.bytes, 73728);
});

test("Optional memory fields default to 0 and total/remaining/utilization compute accurately", () => {
  const res = engine.estimateMemory({
    ...engine.DEFAULT_CONFIG,
    contextLength: 16384,
    batchSize: 2,
    precision: "FP16", // 4.0 GiB KV cache for Llama-3.1 8B
    availableMemoryGB: 24,
    modelWeightGB: 15,
    runtimeOverheadGB: 1,
    reservedMemoryGB: "",
    warningThresholdPct: 80,
    criticalThresholdPct: 100
  });

  assert.equal(res.valid, true);
  assert.equal(res.metrics.kvCache.gib, 4);
  assert.equal(res.metrics.modelWeights.gib, 15);
  assert.equal(res.metrics.runtimeOverhead.gib, 1);
  assert.equal(res.metrics.reservedMemory.gib, 0);
  assert.equal(res.metrics.totalEstimated.gib, 20);
  assert.equal(res.metrics.remainingMemory.gib, 4);
  assert.ok(Math.abs(res.metrics.utilizationPct - (20 / 24) * 100) < 1e-9);
  assert.equal(res.metrics.fitStatus.level, "YELLOW");
});

test("Fit status transitions (GREEN, YELLOW, RED) and configurable thresholds", () => {
  const green = engine.estimateMemory({
    ...engine.DEFAULT_CONFIG,
    contextLength: 8192, // 1 GiB
    modelWeightGB: 15, // Total 16 GiB / 24 GiB = 66.67%
    availableMemoryGB: 24,
    warningThresholdPct: 80,
    criticalThresholdPct: 100
  });
  assert.equal(green.metrics.fitStatus.level, "GREEN");

  const red = engine.estimateMemory({
    ...engine.DEFAULT_CONFIG,
    contextLength: 32768,
    batchSize: 4, // 16 GiB KV cache
    modelWeightGB: 15, // Total 31 GiB > 24 GiB
    availableMemoryGB: 24
  });
  assert.equal(red.metrics.fitStatus.level, "RED");
  assert.equal(red.metrics.remainingMemory.gib, -7);

  // Tight custom critical threshold (e.g., 70%) triggers RED at 75%
  const customRed = engine.estimateMemory({
    ...engine.DEFAULT_CONFIG,
    contextLength: 8192, // 1 GiB
    modelWeightGB: 17, // Total 18 GiB / 24 GiB = 75%
    availableMemoryGB: 24,
    warningThresholdPct: 60,
    criticalThresholdPct: 70
  });
  assert.equal(customRed.metrics.fitStatus.level, "RED");
});

test("Decimal SI GB input mode converts to binary GiB accurately", () => {
  const res = engine.estimateMemory({
    ...engine.DEFAULT_CONFIG,
    contextLength: 8192,
    precision: "FP16", // 1 GiB
    availableMemoryGB: 24,
    modelWeightGB: 10,
    gbUnitMode: "decimal"
  });

  const expectedAvailGiB = (24 * 1000 ** 3) / 1024 ** 3;
  assert.ok(Math.abs(res.metrics.availableMemory.gib - expectedAvailGiB) < 1e-9);
});

test("Validation rejects invalid inputs and prevents division by zero", () => {
  const zeroAvail = engine.estimateMemory({ ...engine.DEFAULT_CONFIG, availableMemoryGB: 0 });
  assert.equal(zeroAvail.valid, false);
  assert.ok(zeroAvail.invalidFields.includes("availableMemoryGB"));

  const kvGtAttn = engine.estimateMemory({
    ...engine.DEFAULT_CONFIG,
    numAttentionHeads: 8,
    numKvHeads: 16
  });
  assert.equal(kvGtAttn.valid, false);
  assert.ok(kvGtAttn.invalidFields.includes("numKvHeads"));

  const badDiv = engine.estimateMemory({
    ...engine.DEFAULT_CONFIG,
    hiddenDim: 3584,
    numAttentionHeads: 15,
    manualHeadDim: false
  });
  assert.equal(badDiv.valid, false);
  assert.ok(badDiv.invalidFields.includes("headDim"));

  const badThreshold = engine.estimateMemory({
    ...engine.DEFAULT_CONFIG,
    warningThresholdPct: 90,
    criticalThresholdPct: 85
  });
  assert.equal(badThreshold.valid, false);
});
