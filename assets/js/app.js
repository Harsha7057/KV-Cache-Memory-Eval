/**
 * OpenMadurAI ML Engineering Toolkit — Shared Shell & Utilities
 * Provides:
 *  - Declarative module registry for multi-tool navigation & dashboard
 *  - Reusable header, footer, and module-grid renderers
 *  - Shared binary/decimal unit formatting and clipboard helpers
 */
(function (global) {
  "use strict";

  const BYTES_PER_MIB = 1024 ** 2; // 1,048,576 bytes
  const BYTES_PER_GIB = 1024 ** 3; // 1,073,741,824 bytes
  const BYTES_PER_DECIMAL_GB = 1000 ** 3; // 1,000,000,000 bytes

  /**
   * Central registry of toolkit modules.
   * Future tools (Module 02 and Module 03) integrate by flipping status to "active"
   * and supplying their relative path from repository root.
   */
  const TOOLKIT_MODULES = [
    {
      id: "kv-cache",
      code: "Module 01",
      shortTitle: "KV-Cache Estimator",
      title: "Context Window & KV-Cache Memory Estimator",
      description:
        "Model LLM inference memory across GQA/MHA/MQA architectures, context lengths, batch sizes, and quantized KV-cache formats (FP16, BF16, FP8, Q8_0, Q4_0).",
      status: "active",
      path: "tools/kv-cache/kv-cache.html",
      icon: "cpu",
      specs: [
        "Representative Llama, Gemma & Qwen presets + custom",
        "Block-level Q8_0 & Q4_0 scale metadata modeling",
        "Dynamic fit indicator & Chart.js capacity breakdown"
      ]
    },
    {
      id: "lora-planner",
      code: "Module 02",
      shortTitle: "LoRA / QLoRA Planner",
      title: "LoRA / QLoRA Fine-Tuning Memory & Throughput Planner",
      description:
        "Estimate optimizer states, adapter weights, gradient checkpointing activations, and step throughput for PEFT and quantized fine-tuning runs.",
      status: "planned",
      path: null,
      icon: "layers",
      specs: [
        "Base weight 4-bit NF4 + double-quant footprint",
        "AdamW / paged optimizer & activation memory",
        "Estimated tokens/sec & sequence packing efficiency"
      ]
    },
    {
      id: "edge-latency",
      code: "Module 03",
      shortTitle: "Edge Latency Estimator",
      title: "Edge / Mobile LLM Latency & Bandwidth Estimator",
      description:
        "Model prefill compute vs memory-bandwidth-bound decode latency across mobile SoCs, NPUs, Apple Silicon, and edge GPUs.",
      status: "planned",
      path: null,
      icon: "gauge",
      specs: [
        "Roofline prefill (TOPS) vs decode (GB/s) analysis",
        "Time-to-First-Token (TTFT) & inter-token latency",
        "Thermal & sustained memory-bandwidth derating"
      ]
    }
  ];

  function resolveUrl(rootPrefix, relativePath) {
    if (!relativePath) return "#";
    const cleanRoot = rootPrefix.endsWith("/") ? rootPrefix : rootPrefix + "/";
    return cleanRoot + relativePath;
  }

  function refreshIcons() {
    if (global.lucide && typeof global.lucide.createIcons === "function") {
      global.lucide.createIcons();
    }
  }

  /**
   * Renders the shared top navigation bar into #site-header.
   */
  function renderNavigation() {
    const header = document.getElementById("site-header");
    if (!header) return;

    const body = document.body;
    const root = body.dataset.root || "./";
    const activeModule = body.dataset.activeModule || "home";
    const homeHref = resolveUrl(root, "index.html");

    const navLinksHtml = [
      `<a class="nav-item ${activeModule === "home" ? "is-active" : ""}" href="${homeHref}">
        <i data-lucide="layout-grid"></i>
        <span>Overview</span>
      </a>`,
      ...TOOLKIT_MODULES.map((mod) => {
        if (mod.status === "active" && mod.path) {
          const href = resolveUrl(root, mod.path);
          return `<a class="nav-item ${activeModule === mod.id ? "is-active" : ""}" href="${href}">
            <i data-lucide="${mod.icon}"></i>
            <span>${mod.shortTitle}</span>
          </a>`;
        }
        return `<span class="nav-item nav-item-disabled" aria-disabled="true" title="Planned module — coming soon">
          <i data-lucide="${mod.icon}"></i>
          <span>${mod.shortTitle}</span>
          <span class="nav-badge">Soon</span>
        </span>`;
      })
    ].join("");

    header.className = "site-header";
    header.innerHTML = `
      <div class="header-inner">
        <a class="brand-link" href="${homeHref}">
          <span class="brand-mark"><i data-lucide="terminal"></i></span>
          <span>
            OpenMadurAI
            <span class="brand-sub">ML Engineering Toolkit</span>
          </span>
        </a>
        <button class="nav-toggle" id="nav-toggle-btn" type="button" aria-label="Toggle navigation" aria-expanded="false">
          <i data-lucide="menu"></i>
        </button>
        <nav class="nav-links" id="primary-nav" aria-label="Toolkit modules">
          ${navLinksHtml}
        </nav>
      </div>
    `;

    const toggleBtn = document.getElementById("nav-toggle-btn");
    const navEl = document.getElementById("primary-nav");
    if (toggleBtn && navEl) {
      toggleBtn.addEventListener("click", () => {
        const isOpen = navEl.classList.toggle("is-open");
        toggleBtn.setAttribute("aria-expanded", String(isOpen));
      });
    }

    refreshIcons();
  }

  /**
   * Renders the shared footer into #site-footer.
   */
  function renderFooter() {
    const footer = document.getElementById("site-footer");
    if (!footer) return;
    footer.className = "site-footer";
    footer.innerHTML = `
      <div class="footer-inner">
        <span>OpenMadurAI ML Engineering Toolkit — Local client-side engineering estimators. Zero telemetry.</span>
        <span class="mono">Binary units: 1 MiB = 1,048,576 B · 1 GiB = 1,073,741,824 B</span>
      </div>
    `;
  }

  /**
   * Renders the toolkit module cards on the landing dashboard (index.html).
   */
  function renderModuleDashboard() {
    const container = document.getElementById("module-grid");
    if (!container) return;

    const root = document.body.dataset.root || "./";

    container.innerHTML = TOOLKIT_MODULES.map((mod) => {
      const isActive = mod.status === "active" && mod.path;
      const actionHtml = isActive
        ? `<a class="btn btn-primary" href="${resolveUrl(root, mod.path)}">
            <span>Open Calculator</span>
            <i data-lucide="arrow-right"></i>
          </a>`
        : `<button class="btn btn-ghost" type="button" disabled>
            <i data-lucide="clock"></i>
            <span>Scheduled Module</span>
          </button>`;

      return `
        <article class="module-card ${isActive ? "is-active" : "is-planned"}">
          <div>
            <div class="module-card-top">
              <span class="module-index">${mod.code}</span>
              <span class="status-pill ${isActive ? "status-pill-active" : "status-pill-planned"}">
                ${isActive ? "Available" : "Planned"}
              </span>
            </div>
            <h2 class="module-title" style="margin-top: 12px;">${mod.title}</h2>
            <p class="module-desc">${mod.description}</p>
            <ul class="module-specs">
              ${mod.specs.map((item) => `<li>${item}</li>`).join("")}
            </ul>
          </div>
          <div>${actionHtml}</div>
        </article>
      `;
    }).join("");

    refreshIcons();
  }

  function formatNumber(value, decimals = 2) {
    if (!Number.isFinite(value)) return "—";
    return value.toLocaleString("en-US", {
      minimumFractionDigits: decimals,
      maximumFractionDigits: decimals
    });
  }

  function formatInteger(value) {
    if (!Number.isFinite(value)) return "—";
    return Math.round(value).toLocaleString("en-US");
  }

  function bytesToMiB(bytes) {
    return bytes / BYTES_PER_MIB;
  }

  function bytesToGiB(bytes) {
    return bytes / BYTES_PER_GIB;
  }

  function showToast(message) {
    let toast = document.getElementById("global-toast");
    if (!toast) {
      toast = document.createElement("div");
      toast.id = "global-toast";
      toast.className = "toast";
      toast.setAttribute("role", "status");
      toast.setAttribute("aria-live", "polite");
      document.body.appendChild(toast);
    }
    toast.textContent = message;
    toast.classList.add("is-visible");
    clearTimeout(toast._hideTimer);
    toast._hideTimer = setTimeout(() => {
      toast.classList.remove("is-visible");
    }, 2400);
  }

  async function copyText(text) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(text);
      return true;
    }
    const area = document.createElement("textarea");
    area.value = text;
    area.style.position = "fixed";
    area.style.opacity = "0";
    document.body.appendChild(area);
    area.select();
    const ok = document.execCommand("copy");
    document.body.removeChild(area);
    return ok;
  }

  document.addEventListener("DOMContentLoaded", () => {
    renderNavigation();
    renderFooter();
    renderModuleDashboard();
  });

  global.OpenMadurAI = global.OpenMadurAI || {};
  global.OpenMadurAI.constants = {
    BYTES_PER_MIB,
    BYTES_PER_GIB,
    BYTES_PER_DECIMAL_GB
  };
  global.OpenMadurAI.modules = TOOLKIT_MODULES;
  global.OpenMadurAI.ui = {
    refreshIcons,
    formatNumber,
    formatInteger,
    bytesToMiB,
    bytesToGiB,
    showToast,
    copyText
  };
})(window);
