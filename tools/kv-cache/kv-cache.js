/**
 * OpenMadurAI ML Engineering Toolkit — Module 01 UI Controller
 * Connects DOM controls, Chart.js visualizations, and clipboard actions to kvEngine.
 */
(function (global) {
  "use strict";

  const engine = global.OpenMadurAI && global.OpenMadurAI.kvEngine;
  const ui = global.OpenMadurAI && global.OpenMadurAI.ui;

  if (!engine || !ui) {
    console.error("KV-Cache UI controller requires app.js and kv-cache-engine.js.");
    return;
  }

  let breakdownChart = null;
  let scalingChart = null;
  let latestResult = null;

  const els = {};

  function cacheElements() {
    const ids = [
      "input-preset",
      "preset-note",
      "input-layers",
      "input-hidden-dim",
      "input-attn-heads",
      "input-kv-heads",
      "input-head-dim",
      "input-manual-head-dim",
      "head-dim-hint",
      "badge-attention-type",
      "context-presets",
      "input-context-length",
      "input-batch-size",
      "input-precision",
      "precision-note",
      "input-available-gb",
      "input-memory-type",
      "input-gb-unit",
      "memory-type-note",
      "input-weights-gb",
      "input-overhead-gb",
      "input-reserved-gb",
      "input-warn-pct",
      "input-crit-pct",
      "btn-example",
      "btn-reset",
      "btn-copy",
      "btn-copy-label",
      "error-banner",
      "error-list",
      "warning-banner",
      "warning-list",
      "fit-status-card",
      "status-headline",
      "status-detail",
      "util-bar",
      "kpi-kv-gib",
      "kpi-kv-mib",
      "kpi-total-gib",
      "kpi-total-mib",
      "kpi-remaining-gib",
      "kpi-remaining-mib",
      "kpi-util-pct",
      "kpi-avail-gib",
      "chart-breakdown",
      "chart-breakdown-meta",
      "chart-scaling",
      "breakdown-tbody",
      "audit-precision-tag",
      "formula-audit"
    ];

    ids.forEach((id) => {
      els[id] = document.getElementById(id);
    });
  }

  function populateSelectOptions() {
    els["input-preset"].innerHTML = Object.values(engine.MODEL_PRESETS)
      .map((preset) => `<option value="${preset.id}">${preset.name}</option>`)
      .join("");

    els["input-precision"].innerHTML = Object.values(engine.KV_PRECISIONS)
      .map((p) => `<option value="${p.id}">${p.label}</option>`)
      .join("");

    els["input-memory-type"].innerHTML = Object.values(engine.MEMORY_TYPES)
      .map((m) => `<option value="${m.id}">${m.label}</option>`)
      .join("");
  }

  function applyConfigToForm(cfg) {
    els["input-preset"].value = cfg.presetId || "custom";
    els["input-layers"].value = cfg.numLayers ?? "";
    els["input-hidden-dim"].value = cfg.hiddenDim ?? "";
    els["input-attn-heads"].value = cfg.numAttentionHeads ?? "";
    els["input-kv-heads"].value = cfg.numKvHeads ?? "";
    els["input-manual-head-dim"].checked = Boolean(cfg.manualHeadDim);
    els["input-head-dim"].value = cfg.headDim ?? "";

    els["input-context-length"].value = cfg.contextLength ?? 8192;
    els["input-batch-size"].value = cfg.batchSize ?? 1;
    els["input-precision"].value = cfg.precision || "FP16";
    els["input-available-gb"].value = cfg.availableMemoryGB ?? 24;
    els["input-memory-type"].value = cfg.memoryType || "vram";
    els["input-gb-unit"].value = cfg.gbUnitMode || "binary";

    els["input-weights-gb"].value = cfg.modelWeightGB === "" || cfg.modelWeightGB == null ? "" : cfg.modelWeightGB;
    els["input-overhead-gb"].value =
      cfg.runtimeOverheadGB === "" || cfg.runtimeOverheadGB == null ? "" : cfg.runtimeOverheadGB;
    els["input-reserved-gb"].value =
      cfg.reservedMemoryGB === "" || cfg.reservedMemoryGB == null ? "" : cfg.reservedMemoryGB;

    els["input-warn-pct"].value = cfg.warningThresholdPct ?? 80;
    els["input-crit-pct"].value = cfg.criticalThresholdPct ?? 100;

    syncHeadDimInputState();
    syncContextButtons();
    syncContextualNotes();
  }

  function readConfigFromForm() {
    return {
      presetId: els["input-preset"].value,
      numLayers: els["input-layers"].value,
      hiddenDim: els["input-hidden-dim"].value,
      numAttentionHeads: els["input-attn-heads"].value,
      numKvHeads: els["input-kv-heads"].value,
      manualHeadDim: els["input-manual-head-dim"].checked,
      headDim: els["input-head-dim"].value,
      contextLength: els["input-context-length"].value,
      batchSize: els["input-batch-size"].value,
      precision: els["input-precision"].value,
      availableMemoryGB: els["input-available-gb"].value,
      memoryType: els["input-memory-type"].value,
      gbUnitMode: els["input-gb-unit"].value,
      modelWeightGB: els["input-weights-gb"].value.trim(),
      runtimeOverheadGB: els["input-overhead-gb"].value.trim(),
      reservedMemoryGB: els["input-reserved-gb"].value.trim(),
      warningThresholdPct: els["input-warn-pct"].value,
      criticalThresholdPct: els["input-crit-pct"].value
    };
  }

  function syncHeadDimInputState() {
    const isManual = els["input-manual-head-dim"].checked;
    els["input-head-dim"].readOnly = !isManual;

    if (!isManual) {
      const hidden = Number(els["input-hidden-dim"].value);
      const attn = Number(els["input-attn-heads"].value);
      if (Number.isInteger(hidden) && hidden > 0 && Number.isInteger(attn) && attn > 0 && hidden % attn === 0) {
        els["input-head-dim"].value = String(hidden / attn);
      } else {
        els["input-head-dim"].value = "";
      }
      els["head-dim-hint"].textContent = "Auto-computed as Hidden Dimension / Attention Heads.";
    } else {
      els["head-dim-hint"].textContent =
        "Manual override active (useful for architectures like Gemma-2 where head_dim differs from hidden / heads).";
    }
  }

  function syncContextButtons() {
    const ctxVal = Number(els["input-context-length"].value);
    const buttons = els["context-presets"].querySelectorAll(".seg-btn");
    let matchedStandard = false;

    buttons.forEach((btn) => {
      const target = btn.dataset.context;
      if (target !== "custom" && Number(target) === ctxVal) {
        btn.classList.add("is-selected");
        matchedStandard = true;
      } else {
        btn.classList.remove("is-selected");
      }
    });

    if (!matchedStandard) {
      const customBtn = els["context-presets"].querySelector('[data-context="custom"]');
      if (customBtn) customBtn.classList.add("is-selected");
    }
  }

  function syncContextualNotes() {
    const preset = engine.MODEL_PRESETS[els["input-preset"].value] || engine.MODEL_PRESETS.custom;
    els["preset-note"].textContent = preset.note;

    const precision = engine.KV_PRECISIONS[els["input-precision"].value];
    els["precision-note"].textContent = precision ? precision.assumption : "";

    const memType = engine.MEMORY_TYPES[els["input-memory-type"].value];
    els["memory-type-note"].textContent = memType ? memType.advisory : "";
  }

  function applyInvalidFieldHighlights(invalidFields) {
    const fieldMap = {
      numLayers: "input-layers",
      hiddenDim: "input-hidden-dim",
      numAttentionHeads: "input-attn-heads",
      numKvHeads: "input-kv-heads",
      headDim: "input-head-dim",
      contextLength: "input-context-length",
      batchSize: "input-batch-size",
      precision: "input-precision",
      availableMemoryGB: "input-available-gb",
      modelWeightGB: "input-weights-gb",
      runtimeOverheadGB: "input-overhead-gb",
      reservedMemoryGB: "input-reserved-gb",
      warningThresholdPct: "input-warn-pct",
      criticalThresholdPct: "input-crit-pct"
    };

    Object.values(fieldMap).forEach((id) => {
      if (els[id]) els[id].classList.remove("is-invalid");
    });

    invalidFields.forEach((key) => {
      const id = fieldMap[key];
      if (id && els[id]) els[id].classList.add("is-invalid");
    });
  }

  function renderValidationBanners(result) {
    if (result.errors.length > 0) {
      els["error-banner"].classList.remove("is-hidden");
      els["error-list"].innerHTML = result.errors.map((e) => `<div>${e}</div>`).join("");
    } else {
      els["error-banner"].classList.add("is-hidden");
      els["error-list"].innerHTML = "";
    }

    if (result.warnings.length > 0) {
      els["warning-banner"].classList.remove("is-hidden");
      els["warning-list"].innerHTML = result.warnings.map((w) => `<div>${w}</div>`).join("");
    } else {
      els["warning-banner"].classList.add("is-hidden");
      els["warning-list"].innerHTML = "";
    }
  }

  function renderUtilBar(metrics) {
    const avail = metrics.availableMemory.gib;
    if (avail <= 0) {
      els["util-bar"].innerHTML = "";
      return;
    }

    const totalForScale = Math.max(avail, metrics.totalEstimated.gib);
    const segments = [
      { val: metrics.modelWeights.gib, color: "var(--series-weights)", label: "Model Weights" },
      { val: metrics.kvCache.gib, color: "var(--series-kv)", label: "KV-Cache" },
      { val: metrics.runtimeOverhead.gib, color: "var(--series-overhead)", label: "Runtime Overhead" },
      { val: metrics.reservedMemory.gib, color: "var(--series-reserved)", label: "Reserved" }
    ];

    els["util-bar"].innerHTML = segments
      .filter((s) => s.val > 0)
      .map((s) => {
        const pct = (s.val / totalForScale) * 100;
        return `<div class="util-seg" style="width:${pct.toFixed(2)}%;background:${s.color}" title="${s.label}: ${ui.formatNumber(s.val, 2)} GiB"></div>`;
      })
      .join("");
  }

  function renderBreakdownTable(metrics) {
    const availGiB = metrics.availableMemory.gib;
    const rows = [
      {
        label: "Model Weight Memory",
        color: "var(--series-weights)",
        tuple: metrics.modelWeights,
        note: metrics.modelWeights.bytes === 0 ? "Optional (not specified)" : "Static parameter footprint"
      },
      {
        label: `KV-Cache (${metrics.quantization.precision})`,
        color: "var(--series-kv)",
        tuple: metrics.kvCache,
        note: `${ui.formatNumber(metrics.quantization.actualBytesPerElement, 4)} B/elem (${metrics.quantization.metadataOverheadMiB > 0 ? `+${ui.formatNumber(metrics.quantization.metadataOverheadMiB, 2)} MiB scale metadata` : "no block metadata"})`
      },
      {
        label: "Runtime Overhead",
        color: "var(--series-overhead)",
        tuple: metrics.runtimeOverhead,
        note: metrics.runtimeOverhead.bytes === 0 ? "Optional (not specified)" : "Engine context & activation scratch"
      },
      {
        label: "Additional Reserved Memory",
        color: "var(--series-reserved)",
        tuple: metrics.reservedMemory,
        note: metrics.reservedMemory.bytes === 0 ? "Optional (not specified)" : "User safety margin / OS reserve"
      }
    ];

    const bodyRows = rows
      .map((row) => {
        const share = availGiB > 0 ? (row.tuple.gib / availGiB) * 100 : 0;
        return `
          <tr>
            <td><span class="swatch" style="background:${row.color}"></span>${row.label}</td>
            <td class="num">${ui.formatNumber(row.tuple.mib, 2)}</td>
            <td class="num">${ui.formatNumber(row.tuple.gib, 3)}</td>
            <td class="num">${ui.formatNumber(share, 1)}%</td>
            <td style="color: var(--text-secondary);">${row.note}</td>
          </tr>
        `;
      })
      .join("");

    const remainingColor = metrics.remainingMemory.bytes >= 0 ? "var(--status-green)" : "var(--status-red)";
    const remainingLabel = metrics.remainingMemory.bytes >= 0 ? "Remaining Headroom" : "Memory Deficit (Over Budget)";

    els["breakdown-tbody"].innerHTML = `
      ${bodyRows}
      <tr class="row-total">
        <td>Total Estimated Memory</td>
        <td class="num">${ui.formatNumber(metrics.totalEstimated.mib, 2)}</td>
        <td class="num">${ui.formatNumber(metrics.totalEstimated.gib, 3)}</td>
        <td class="num">${ui.formatNumber(metrics.utilizationPct, 1)}%</td>
        <td style="color: var(--text-secondary);">Sum of active components</td>
      </tr>
      <tr>
        <td>Available Memory Budget</td>
        <td class="num">${ui.formatNumber(metrics.availableMemory.mib, 2)}</td>
        <td class="num">${ui.formatNumber(metrics.availableMemory.gib, 3)}</td>
        <td class="num">100.0%</td>
        <td style="color: var(--text-secondary);">${engine.MEMORY_TYPES[latestResult.resolved.memoryType]?.label || ""}</td>
      </tr>
      <tr>
        <td style="color:${remainingColor}; font-weight:600;">${remainingLabel}</td>
        <td class="num" style="color:${remainingColor};">${ui.formatNumber(metrics.remainingMemory.mib, 2)}</td>
        <td class="num" style="color:${remainingColor};">${ui.formatNumber(metrics.remainingMemory.gib, 3)}</td>
        <td class="num" style="color:${remainingColor};">${ui.formatNumber(100 - metrics.utilizationPct, 1)}%</td>
        <td style="color: var(--text-secondary);">Available minus total estimated</td>
      </tr>
    `;
  }

  function renderFormulaAudit(result) {
    const r = result.resolved;
    const m = result.metrics;
    const q = m.quantization;

    els["audit-precision-tag"].textContent = `${q.precision} · ${q.actualBytesPerElement.toFixed(4)} B/elem`;

    const blockDetail =
      q.blockSize > 1
        ? `Block layout: ${q.blocksPerHeadVector} blocks/head × ${q.bytesPerBlock} B/block = ${q.bytesPerHeadVector} B/head-vector\nMetadata overhead: +${ui.formatNumber(q.metadataOverheadMiB, 2)} MiB (${ui.formatNumber(r.precisionSpec.metadataOverheadPct, 2)}% over naive ${r.precisionSpec.nominalBitsPerElement}-bit)`
        : `Storage layout: unblocked ${q.actualBytesPerElement} B/elem (${q.bytesPerHeadVector} B/head-vector), 0 B block metadata`;

    els["formula-audit"].textContent = [
      `KV_Bytes = 2 × ${r.numLayers} (layers) × ${r.batchSize} (batch) × ${r.contextLength} (ctx) × ${r.numKvHeads} (kv_heads) × ${q.bytesPerHeadVector} B/head`,
      `         = ${ui.formatInteger(q.totalElements)} elements × ${q.actualBytesPerElement.toFixed(4)} eff. B/elem = ${ui.formatInteger(m.kvCache.bytes)} bytes (${ui.formatNumber(m.kvCache.mib, 2)} MiB / ${ui.formatNumber(m.kvCache.gib, 4)} GiB)`,
      blockDetail,
      `Per-token KV cost: ${ui.formatNumber(m.perToken.singleSeqKiB, 2)} KiB/token (batch=1) | ${ui.formatNumber(m.perToken.currentBatchMiB, 3)} MiB/token (batch=${r.batchSize})`,
      `Max context tokens fitting remaining + KV budget at batch=${r.batchSize}: ~${ui.formatInteger(m.architecture.maxContextTokensAtCurrentBatch)} tokens`
    ].join("\n");
  }

  function renderCharts(result) {
    const m = result.metrics;
    const breakdownCanvas = els["chart-breakdown"];
    const scalingCanvas = els["chart-scaling"];

    if (typeof global.Chart !== "function") {
      if (breakdownCanvas && breakdownCanvas.parentElement) {
        breakdownCanvas.parentElement.innerHTML =
          '<div class="alert-banner alert-info">Chart.js library unavailable offline. Numeric breakdown remains active below.</div>';
      }
      if (scalingCanvas && scalingCanvas.parentElement) {
        scalingCanvas.parentElement.innerHTML =
          '<div class="alert-banner alert-info">Chart.js library unavailable offline.</div>';
      }
      return;
    }

    // 1. Doughnut Breakdown Chart
    const headroom = Math.max(0, m.remainingMemory.gib);
    const labels = ["Model Weights", "KV-Cache", "Runtime Overhead", "Reserved Memory"];
    const data = [m.modelWeights.gib, m.kvCache.gib, m.runtimeOverhead.gib, m.reservedMemory.gib];
    const colors = ["#6366f1", "#38bdf8", "#f59e0b", "#a855f7"];

    if (headroom > 0) {
      labels.push("Free Headroom");
      data.push(headroom);
      colors.push("#1e293b");
    }

    els["chart-breakdown-meta"].textContent =
      m.remainingMemory.bytes < 0 ? "Over budget" : `${ui.formatNumber(m.utilizationPct, 1)}% allocated`;

    if (breakdownChart) {
      breakdownChart.data.labels = labels;
      breakdownChart.data.datasets[0].data = data;
      breakdownChart.data.datasets[0].backgroundColor = colors;
      breakdownChart.update("none");
    } else {
      breakdownChart = new global.Chart(breakdownCanvas, {
        type: "doughnut",
        data: {
          labels,
          datasets: [
            {
              data,
              backgroundColor: colors,
              borderColor: "#0f1521",
              borderWidth: 2,
              hoverOffset: 4
            }
          ]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          cutout: "62%",
          plugins: {
            legend: {
              position: "right",
              labels: {
                color: "#cbd5e1",
                boxWidth: 11,
                padding: 12,
                font: { family: "Inter, sans-serif", size: 11 }
              }
            },
            tooltip: {
              callbacks: {
                label(ctx) {
                  const val = Number(ctx.raw || 0);
                  return ` ${ctx.label}: ${val.toFixed(3)} GiB (${(val * 1024).toFixed(1)} MiB)`;
                }
              }
            }
          }
        }
      });
    }

    // 2. Context Scaling Line Chart
    const series = m.scalingSeries;
    const xLabels = series.map((pt) =>
      pt.contextLength % 1024 === 0 ? `${pt.contextLength / 1024}K` : ui.formatInteger(pt.contextLength)
    );
    const totalLine = series.map((pt) => Number(pt.totalGiB.toFixed(4)));
    const kvLine = series.map((pt) => Number(pt.kvCacheGiB.toFixed(4)));
    const budgetLine = series.map(() => Number(m.availableMemory.gib.toFixed(4)));

    if (scalingChart) {
      scalingChart.data.labels = xLabels;
      scalingChart.data.datasets[0].data = totalLine;
      scalingChart.data.datasets[1].data = kvLine;
      scalingChart.data.datasets[2].data = budgetLine;
      scalingChart.update("none");
    } else {
      scalingChart = new global.Chart(scalingCanvas, {
        type: "line",
        data: {
          labels: xLabels,
          datasets: [
            {
              label: "Total Memory (GiB)",
              data: totalLine,
              borderColor: "#38bdf8",
              backgroundColor: "rgba(56, 189, 248, 0.14)",
              fill: true,
              tension: 0.2,
              pointRadius: 3.5
            },
            {
              label: "KV-Cache Only (GiB)",
              data: kvLine,
              borderColor: "#818cf8",
              borderDash: [4, 3],
              fill: false,
              tension: 0.2,
              pointRadius: 3
            },
            {
              label: "Available Budget (GiB)",
              data: budgetLine,
              borderColor: "#ef4444",
              borderDash: [6, 4],
              borderWidth: 1.5,
              pointRadius: 0,
              fill: false
            }
          ]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          interaction: { mode: "index", intersect: false },
          scales: {
            x: {
              grid: { color: "rgba(148, 163, 184, 0.08)" },
              ticks: { color: "#94a3b8", font: { family: "JetBrains Mono, monospace", size: 11 } }
            },
            y: {
              beginAtZero: true,
              grid: { color: "rgba(148, 163, 184, 0.08)" },
              ticks: {
                color: "#94a3b8",
                font: { family: "JetBrains Mono, monospace", size: 11 },
                callback: (v) => `${v} GiB`
              }
            }
          },
          plugins: {
            legend: {
              position: "bottom",
              labels: {
                color: "#cbd5e1",
                boxWidth: 12,
                padding: 12,
                font: { family: "Inter, sans-serif", size: 11 }
              }
            }
          }
        }
      });
    }
  }

  function renderResults(result) {
    latestResult = result;
    applyInvalidFieldHighlights(result.invalidFields);
    renderValidationBanners(result);

    if (!result.valid || !result.metrics) {
      els["fit-status-card"].className = "status-banner status-red";
      els["status-headline"].textContent = "Invalid Configuration";
      els["status-detail"].textContent = "Resolve the highlighted validation error(s) to compute memory estimates.";
      els["util-bar"].innerHTML = "";
      ["kpi-kv-gib", "kpi-kv-mib", "kpi-total-gib", "kpi-total-mib", "kpi-remaining-gib", "kpi-remaining-mib", "kpi-util-pct", "kpi-avail-gib"].forEach(
        (id) => {
          els[id].textContent = "—";
        }
      );
      els["breakdown-tbody"].innerHTML = "";
      els["formula-audit"].textContent = "Awaiting valid configuration inputs.";
      return;
    }

    const m = result.metrics;
    els["badge-attention-type"].textContent = m.architecture.attentionType;

    // Fit Status Card
    els["fit-status-card"].className = `status-banner ${m.fitStatus.className}`;
    els["status-headline"].textContent = `${m.fitStatus.level}: ${m.fitStatus.headline}`;
    els["status-detail"].textContent = m.fitStatus.detail;
    renderUtilBar(m);

    // KPI Cards
    els["kpi-kv-gib"].textContent = `${ui.formatNumber(m.kvCache.gib, 3)} GiB`;
    els["kpi-kv-mib"].textContent = `${ui.formatNumber(m.kvCache.mib, 2)} MiB`;

    els["kpi-total-gib"].textContent = `${ui.formatNumber(m.totalEstimated.gib, 3)} GiB`;
    els["kpi-total-mib"].textContent = `${ui.formatNumber(m.totalEstimated.mib, 2)} MiB`;

    const remSign = m.remainingMemory.bytes < 0 ? "" : "+";
    els["kpi-remaining-gib"].textContent = `${remSign}${ui.formatNumber(m.remainingMemory.gib, 3)} GiB`;
    els["kpi-remaining-mib"].textContent = `${remSign}${ui.formatNumber(m.remainingMemory.mib, 2)} MiB`;
    els["kpi-remaining-gib"].style.color =
      m.remainingMemory.bytes < 0 ? "var(--status-red)" : "var(--text-primary)";

    els["kpi-util-pct"].textContent = `${ui.formatNumber(m.utilizationPct, 1)}%`;
    els["kpi-avail-gib"].textContent = `of ${ui.formatNumber(m.availableMemory.gib, 2)} GiB available`;

    renderBreakdownTable(m);
    renderFormulaAudit(result);
    renderCharts(result);
  }

  function recalculate() {
    syncHeadDimInputState();
    syncContextButtons();
    syncContextualNotes();
    const cfg = readConfigFromForm();
    const result = engine.estimateMemory(cfg);
    renderResults(result);
  }

  function buildCopySummary(result) {
    if (!result || !result.valid || !result.metrics) {
      return "KV-Cache Memory Estimator: Current configuration has validation errors.";
    }
    const r = result.resolved;
    const m = result.metrics;
    const presetName = (engine.MODEL_PRESETS[r.presetId] && engine.MODEL_PRESETS[r.presetId].name) || "Custom";

    return [
      "OpenMadurAI ML Engineering Toolkit — KV-Cache Memory Estimate",
      "------------------------------------------------------------",
      `Preset / Architecture : ${presetName} (${m.architecture.attentionType})`,
      `Dimensions            : ${r.numLayers} layers | hidden=${r.hiddenDim} | Q=${r.numAttentionHeads} | KV=${r.numKvHeads} | head_dim=${r.headDim}`,
      `Inference Workload    : context=${r.contextLength} tokens | batch=${r.batchSize} | precision=${m.quantization.precision} (${m.quantization.actualBytesPerElement.toFixed(4)} eff. B/elem)`,
      `Memory Pool           : ${ui.formatNumber(m.availableMemory.gib, 3)} GiB (${engine.MEMORY_TYPES[r.memoryType]?.label || r.memoryType})`,
      "",
      "Breakdown (Binary Units):",
      `- KV-Cache            : ${ui.formatNumber(m.kvCache.gib, 3)} GiB (${ui.formatNumber(m.kvCache.mib, 2)} MiB)`,
      `- Model Weights       : ${ui.formatNumber(m.modelWeights.gib, 3)} GiB (${ui.formatNumber(m.modelWeights.mib, 2)} MiB)`,
      `- Runtime Overhead    : ${ui.formatNumber(m.runtimeOverhead.gib, 3)} GiB (${ui.formatNumber(m.runtimeOverhead.mib, 2)} MiB)`,
      `- Reserved Memory     : ${ui.formatNumber(m.reservedMemory.gib, 3)} GiB (${ui.formatNumber(m.reservedMemory.mib, 2)} MiB)`,
      `- Total Estimated     : ${ui.formatNumber(m.totalEstimated.gib, 3)} GiB (${ui.formatNumber(m.totalEstimated.mib, 2)} MiB)`,
      `- Remaining Memory    : ${ui.formatNumber(m.remainingMemory.gib, 3)} GiB (${ui.formatNumber(m.remainingMemory.mib, 2)} MiB)`,
      `- Utilization / Fit   : ${ui.formatNumber(m.utilizationPct, 1)}% -> ${m.fitStatus.level} (${m.fitStatus.headline})`
    ].join("\n");
  }

  function bindEvents() {
    // Model Preset change
    els["input-preset"].addEventListener("change", () => {
      const preset = engine.MODEL_PRESETS[els["input-preset"].value];
      if (preset && preset.id !== "custom") {
        els["input-layers"].value = preset.numLayers;
        els["input-hidden-dim"].value = preset.hiddenDim;
        els["input-attn-heads"].value = preset.numAttentionHeads;
        els["input-kv-heads"].value = preset.numKvHeads;
        els["input-manual-head-dim"].checked = Boolean(preset.manualHeadDim);
        els["input-head-dim"].value = preset.headDim;
      }
      recalculate();
    });

    // Editing architecture manually switches preset selector to 'custom'
    ["input-layers", "input-hidden-dim", "input-attn-heads", "input-kv-heads", "input-head-dim"].forEach((id) => {
      els[id].addEventListener("input", () => {
        els["input-preset"].value = "custom";
        recalculate();
      });
    });

    els["input-manual-head-dim"].addEventListener("change", () => {
      els["input-preset"].value = "custom";
      if (els["input-manual-head-dim"].checked && !els["input-head-dim"].value) {
        const hidden = Number(els["input-hidden-dim"].value);
        const attn = Number(els["input-attn-heads"].value);
        if (hidden > 0 && attn > 0 && hidden % attn === 0) {
          els["input-head-dim"].value = String(hidden / attn);
        }
      }
      recalculate();
    });

    // Context length segmented preset buttons
    els["context-presets"].addEventListener("click", (evt) => {
      const btn = evt.target.closest(".seg-btn");
      if (!btn) return;
      const val = btn.dataset.context;
      if (val === "custom") {
        els["input-context-length"].focus();
        els["input-context-length"].select();
      } else {
        els["input-context-length"].value = val;
        recalculate();
      }
    });

    // Real-time recalculation for all inference & optional memory fields
    [
      "input-context-length",
      "input-batch-size",
      "input-precision",
      "input-available-gb",
      "input-memory-type",
      "input-gb-unit",
      "input-weights-gb",
      "input-overhead-gb",
      "input-reserved-gb",
      "input-warn-pct",
      "input-crit-pct"
    ].forEach((id) => {
      const eventName = els[id].tagName === "SELECT" ? "change" : "input";
      els[id].addEventListener(eventName, recalculate);
    });

    // Action buttons
    els["btn-reset"].addEventListener("click", () => {
      applyConfigToForm(engine.DEFAULT_CONFIG);
      recalculate();
      ui.showToast("Configuration reset to defaults.");
    });

    els["btn-example"].addEventListener("click", () => {
      applyConfigToForm(engine.EXAMPLE_CONFIG);
      recalculate();
      ui.showToast("Loaded Llama-3.1 8B · 16K · Q8_0 deployment example.");
    });

    els["btn-copy"].addEventListener("click", async () => {
      const text = buildCopySummary(latestResult);
      try {
        await ui.copyText(text);
        els["btn-copy-label"].textContent = "Copied";
        ui.showToast("Results summary copied to clipboard.");
        setTimeout(() => {
          els["btn-copy-label"].textContent = "Copy Results";
        }, 1600);
      } catch (_err) {
        ui.showToast("Clipboard permission unavailable in this context.");
      }
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    cacheElements();
    populateSelectOptions();
    applyConfigToForm(engine.DEFAULT_CONFIG);
    bindEvents();
    recalculate();
    ui.refreshIcons();
  });
})(window);
