/* CausalSight Frontend Client — Connects Google Stitch Warm Editorial UI to FastAPI */

const state = {
  family: "schematics",
  difficulty: "L2",
  clutter: "high",
  seed: "seed-4021",
  currentTriad: null,
  benchmarks: [],
  auditItem: null,
};

function esc(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function fmtPct(v) {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return `${(v * 100).toFixed(1)}%`;
}

function outcomePill(bucket) {
  const styles = {
    TRIAD_PASS: "bg-emeraldBg text-emeraldInk border-emerald-200",
    VISUAL_INSENSITIVITY: "bg-crimsonBg text-crimsonInk border-red-200",
    STYLE_FRAGILITY: "bg-amber-50 text-amber-800 border-amber-200",
    ASYMMETRIC_FLIP: "bg-amber-50 text-amber-800 border-amber-200",
    CORE_PERCEPTION_FAIL: "bg-rail text-muted border-stoneborder",
  };
  const cls = styles[bucket] || styles.CORE_PERCEPTION_FAIL;
  return `<span class="pill-btn px-2 py-0.5 rounded font-mono text-[11px] border ${cls}">${esc(bucket)}</span>`;
}

function switchTab(tabName) {
  document.querySelectorAll(".tab-pane").forEach((el) => {
    el.classList.toggle("active", el.id === `tab-${tabName}`);
  });
  document.querySelectorAll(".nav-link").forEach((btn) => {
    const active = btn.dataset.tab === tabName;
    btn.className = active
      ? "nav-link pill-btn flex items-center gap-2.5 px-3 py-2 rounded-lg text-sm font-medium text-ink bg-white border border-stoneborder shadow-sm text-left"
      : "nav-link pill-btn flex items-center gap-2.5 px-3 py-2 rounded-lg text-sm text-muted hover:text-ink hover:bg-white/60 transition-colors text-left";
  });
  if (window.location.hash !== `#${tabName}`) {
    history.replaceState(null, "", `#${tabName}`);
  }
}

async function fetchJson(url, opts = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`${res.status}: ${txt}`);
  }
  return res.json();
}

function renderRoiBox(elemId, roi) {
  const el = document.getElementById(elemId);
  if (!el || !roi) return;
  const show = document.getElementById("toggle-roi").checked;
  el.classList.toggle("hidden", !show);
  el.style.left = `${(roi.x / 1024) * 100}%`;
  el.style.top = `${(roi.y / 1024) * 100}%`;
  el.style.width = `${(roi.w / 1024) * 100}%`;
  el.style.height = `${(roi.h / 1024) * 100}%`;
}

function renderTriad(triad) {
  state.currentTriad = triad;
  document.getElementById("hdr-seed-label").textContent = `Seed: ${triad.seed}`;
  document.getElementById("hdr-latency").textContent = `Verified Render: ${triad.generation_ms.toFixed(1)} ms`;
  document.getElementById("triad-id-badge").textContent = `${triad.triad_id} · sha256:${triad.manifest_sha256.slice(0, 10)}`;
  document.getElementById("triad-question").textContent = triad.question;
  document.getElementById("triad-intervention").textContent = `Causal Intervention: ${triad.intervention_summary}`;

  document.getElementById("gt-anchor").textContent = String(triad.anchor.ground_truth);
  document.getElementById("gt-cf").textContent = String(triad.counterfactual.ground_truth);
  document.getElementById("gt-inv").textContent = String(triad.style_invariant.ground_truth);

  const v = triad.verification;
  const pv = v.per_variant;
  const minMargin = Math.min(
    pv.anchor.margin_512px_min,
    pv.counterfactual.margin_512px_min,
    pv.style_invariant.margin_512px_min
  );
  const allCols =
    pv.anchor.collision_count +
    pv.counterfactual.collision_count +
    pv.style_invariant.collision_count +
    pv.anchor.clip_count +
    pv.counterfactual.clip_count +
    pv.style_invariant.clip_count;
  const svgOk = pv.anchor.svg_parseback_ok && pv.counterfactual.svg_parseback_ok && pv.style_invariant.svg_parseback_ok;
  const rasterOk = pv.anchor.raster_check_ok && pv.counterfactual.raster_check_ok && pv.style_invariant.raster_check_ok;

  const badgeHtml = [
    { ok: v.dual_solver_match, label: "Dual Solvers Match" },
    { ok: svgOk && rasterOk, label: "SVG DOM + Raster OK" },
    { ok: minMargin >= 6.0, label: `512px Margin ${minMargin.toFixed(1)}px` },
    { ok: allCols === 0, label: `Collisions: ${allCols}` },
    { ok: v.roi_pass, label: `ROI Delta ${(v.roi_delta_l1 * 100).toFixed(2)}%` },
  ]
    .map((b) => {
      const cls = b.ok
        ? "bg-emeraldBg border-emerald-200 text-emeraldInk"
        : "bg-crimsonBg border-red-200 text-crimsonInk";
      return `<span class="pill-btn inline-flex items-center gap-1 px-2.5 py-1 rounded border font-mono text-[11px] ${cls}">${b.ok ? "✓" : "✕"} ${esc(b.label)}</span>`;
    })
    .join("");
  document.getElementById("gate-badges").innerHTML = badgeHtml;

  document.getElementById("verification-json").textContent = JSON.stringify(
    {
      dual_solver_match: v.dual_solver_match,
      solver_a: v.solver_a_answers,
      solver_b: v.solver_b_answers,
      roi_delta_l1: v.roi_delta_l1,
      background_similarity: v.background_similarity,
      per_variant: v.per_variant,
    },
    null,
    2
  );

  // Cards
  document.getElementById("img-anchor").src = `data:image/png;base64,${triad.anchor.png_b64}`;
  document.getElementById("img-cf").src = `data:image/png;base64,${triad.counterfactual.png_b64}`;
  document.getElementById("img-inv").src = `data:image/png;base64,${triad.style_invariant.png_b64}`;

  document.getElementById("card-badge-anchor").textContent = `GT: ${triad.anchor.ground_truth}`;
  document.getElementById("card-badge-cf").textContent = `GT: ${triad.counterfactual.ground_truth}`;
  document.getElementById("card-badge-inv").textContent = `GT: ${triad.style_invariant.ground_truth}`;

  document.getElementById("card-sub-anchor").textContent = `Style: ${triad.anchor.style_summary}`;
  document.getElementById("card-sub-cf").textContent = `Flipped answer (${triad.anchor.ground_truth} → ${triad.counterfactual.ground_truth})`;
  document.getElementById("card-sub-inv").textContent = `Style: ${triad.style_invariant.style_summary}`;

  document.getElementById("card-foot-anchor").innerHTML = `<span>${esc(pv.anchor.raster_detail.slice(0, 34))}</span><span>png:${triad.anchor.png_sha256.slice(0, 8)}</span>`;
  document.getElementById("card-foot-cf").innerHTML = `<span>BG Sim: ${(v.background_similarity * 100).toFixed(2)}%</span><span>png:${triad.counterfactual.png_sha256.slice(0, 8)}</span>`;
  document.getElementById("card-foot-inv").innerHTML = `<span>IoU=0 · Margin ${pv.style_invariant.margin_512px_min}px</span><span>png:${triad.style_invariant.png_sha256.slice(0, 8)}</span>`;

  renderRoiBox("roi-box-anchor", triad.anchor.roi_box);
  renderRoiBox("roi-box-cf", triad.counterfactual.roi_box);
}

async function generateAndEvaluateCurrentTriad() {
  const btn = document.getElementById("btn-generate");
  btn.disabled = true;
  btn.textContent = "Generating…";
  try {
    state.seed = document.getElementById("seed-input").value.trim() || "seed-4021";
    const triad = await fetchJson("/api/triad/generate", {
      method: "POST",
      body: JSON.stringify({
        family: state.family,
        difficulty: state.difficulty,
        clutter: state.clutter,
        seed: state.seed,
      }),
    });
    renderTriad(triad);
    await evaluateCurrentTriad();
  } catch (err) {
    console.error(err);
    document.getElementById("triad-question").textContent = `Error: ${err.message}`;
  } finally {
    btn.disabled = false;
    btn.textContent = "Generate Triad";
  }
}

async function evaluateCurrentTriad() {
  const models = [
    { model_id: "coarse-patch-vlm-sim", provider: "offline" },
    { model_id: "palette-brittle-vlm-sim", provider: "offline" },
    { model_id: "constant-prior-baseline", provider: "offline" },
  ];
  const prov = document.getElementById("live-provider").value;
  if (prov !== "none") {
    const mid = document.getElementById("live-model-id").value.trim();
    const key = document.getElementById("live-api-key").value.trim();
    if (mid) {
      models.unshift({ model_id: mid, provider: prov, api_key: key || null });
    }
  }

  const res = await fetchJson("/api/triad/evaluate", {
    method: "POST",
    body: JSON.stringify({
      family: state.family,
      difficulty: state.difficulty,
      clutter: state.clutter,
      seed: state.seed,
      models,
    }),
  });

  const rowsHtml = res.evaluations
    .map((ev) => {
      const cell = (role) => {
        const p = ev.predictions[role];
        if (p.error) {
          return `<span class="font-mono text-crimsonInk" title="${esc(p.error)}">API Err</span>`;
        }
        const mark = p.correct
          ? `<span class="text-emeraldInk font-semibold">✓ ${esc(p.parsed_answer)}</span>`
          : `<span class="text-crimsonInk font-semibold">✕ ${esc(p.parsed_answer ?? p.raw_output)}</span>`;
        return `<div class="font-mono">${mark} <span class="text-[10px] text-muted">(${p.latency_ms.toFixed(1)}ms)</span></div>`;
      };
      return `
        <tr class="hover:bg-paper/60">
          <td class="py-2.5 pr-4 font-mono font-medium text-ink">${esc(ev.model_id)}</td>
          <td class="py-2.5 px-3">${cell("anchor")}</td>
          <td class="py-2.5 px-3">${cell("counterfactual")}</td>
          <td class="py-2.5 px-3">${cell("style_invariant")}</td>
          <td class="py-2.5 px-3">${outcomePill(ev.outcome_bucket)}</td>
        </tr>
      `;
    })
    .join("");
  document.getElementById("triad-eval-tbody").innerHTML = rowsHtml;
}

function renderBenchmarks(models) {
  state.benchmarks = models;
  if (!models.length) {
    document.getElementById("arena-summary-tbody").innerHTML = `<tr><td colspan="7" class="py-4 text-muted font-mono">No cached held-out runs yet. Run scripts/run_benchmarks.py.</td></tr>`;
    return;
  }

  document.getElementById("arena-summary-tbody").innerHTML = models
    .map((m) => {
      const styleFragPct = m.total_triads ? (m.outcome_counts.STYLE_FRAGILITY || 0) / m.total_triads : 0;
      const cfGap = (m.single_image_accuracy - m.pair_accuracy) >= 0.12;
      const flag = m.constant_collapse_flag
        ? `<span class="pill-btn px-2 py-0.5 rounded bg-crimsonBg text-crimsonInk border border-red-200 font-mono text-[11px]">Constant Collapse</span>`
        : styleFragPct > 0.20
        ? `<span class="pill-btn px-2 py-0.5 rounded bg-amber-50 text-amber-800 border border-amber-200 font-mono text-[11px]">Style Fragile</span>`
        : m.triad_accuracy >= 0.85
        ? `<span class="pill-btn px-2 py-0.5 rounded bg-emeraldBg text-emeraldInk border border-emerald-200 font-mono text-[11px]">Triad Robust</span>`
        : cfGap
        ? `<span class="pill-btn px-2 py-0.5 rounded bg-amber-50 text-amber-800 border border-amber-200 font-mono text-[11px]">Counterfactual Gap</span>`
        : `<span class="pill-btn px-2 py-0.5 rounded bg-emeraldBg text-emeraldInk border border-emerald-200 font-mono text-[11px]">Resolution-Bounded</span>`;
      return `
        <tr class="hover:bg-paper/60">
          <td class="py-3 pr-4">
            <div class="font-mono font-medium text-ink">${esc(m.model_id)}</div>
            <div class="font-mono text-[11px] text-muted">${esc(m.provider)} · ${m.total_triads} triads</div>
          </td>
          <td class="py-3 px-3 font-mono">${fmtPct(m.single_image_accuracy)}</td>
          <td class="py-3 px-3 font-mono font-semibold text-ink">${fmtPct(m.pair_accuracy)}</td>
          <td class="py-3 px-3 font-mono font-semibold text-terracotta">${fmtPct(m.triad_accuracy)}</td>
          <td class="py-3 px-3 font-mono">${fmtPct(m.sticky_same_prediction_rate)}</td>
          <td class="py-3 px-3 font-mono">${m.cohens_kappa_anchor.toFixed(3)}</td>
          <td class="py-3 px-3">${flag}</td>
        </tr>
      `;
    })
    .join("");

  document.getElementById("arena-buckets-grid").innerHTML = models
    .map((m) => {
      const bars = Object.entries(m.outcome_counts)
        .map(([k, v]) => {
          const pct = m.total_triads ? (v / m.total_triads) * 100 : 0;
          return `
            <div class="space-y-1">
              <div class="flex justify-between font-mono text-[11px]">
                <span class="text-muted">${esc(k)}</span>
                <span class="text-ink font-medium">${v} (${pct.toFixed(0)}%)</span>
              </div>
              <div class="h-2 rounded-full bg-rail overflow-hidden">
                <div class="h-full bg-terracotta rounded-full" style="width:${pct.toFixed(1)}%"></div>
              </div>
            </div>
          `;
        })
        .join("");
      return `
        <div class="card-paper rounded-xl p-4 space-y-3">
          <h4 class="font-serif text-base text-ink">${esc(m.model_id)}</h4>
          ${bars}
        </div>
      `;
    })
    .join("");

  const sel = document.getElementById("curves-model-select");
  sel.innerHTML = models.map((m) => `<option value="${esc(m.model_id)}">${esc(m.model_id)}</option>`).join("");
  renderFailureCurves(models[0].model_id);
}

function renderFailureCurves(modelId) {
  const m = state.benchmarks.find((x) => x.model_id === modelId) || state.benchmarks[0];
  if (!m) return;

  const tiers = ["L1", "L2", "L3", "L4"];
  const w = 520, h = 250, px0 = 56, px1 = 485, py0 = 24, py1 = 205;
  const xs = tiers.map((_, i) => px0 + (i / 3) * (px1 - px0));

  const yPos = (val) => py1 - val * (py1 - py0);

  const series = [
    { key: "single_image_accuracy", label: "Single-Image Acc", color: "#57534E", dash: "4 3", width: 2.2 },
    { key: "pair_accuracy", label: "Pair Acc (I & I_cf)", color: "#18181B", dash: "", width: 4.5 },
    { key: "triad_accuracy", label: "Triad Acc (All 3)", color: "#D97757", dash: "", width: 2.2 },
  ];

  let linesSvg = "";
  series.forEach((s) => {
    const pts = tiers.map((t, i) => [xs[i], yPos(m.by_difficulty[t]?.[s.key] ?? 0)]);
    const d = "M " + pts.map((p) => `${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join(" L ");
    const dash = s.dash ? ` stroke-dasharray="${s.dash}"` : "";
    linesSvg += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.width}" stroke-linecap="round"${dash}/>`;
    pts.forEach((p, idx) => {
      const valPct = ((m.by_difficulty[tiers[idx]]?.[s.key] ?? 0) * 100).toFixed(0);
      linesSvg += `<circle cx="${p[0].toFixed(1)}" cy="${p[1].toFixed(1)}" r="4.5" fill="${s.color}"/>`;
      if (s.key === "triad_accuracy") {
        linesSvg += `<text x="${p[0].toFixed(1)}" y="${(p[1] - 9).toFixed(1)}" font-family="JetBrains Mono" font-size="10" text-anchor="middle" fill="${s.color}">${valPct}%</text>`;
      }
    });
  });

  const gridLines = [0, 0.25, 0.5, 0.75, 1.0]
    .map((v) => {
      const y = yPos(v);
      return `<line x1="${px0}" y1="${y}" x2="${px1}" y2="${y}" stroke="#E7E5E4" stroke-width="1"/>
              <text x="${px0 - 8}" y="${y + 4}" font-family="JetBrains Mono" font-size="10" text-anchor="end" fill="#57534E">${(v * 100).toFixed(0)}%</text>`;
    })
    .join("");

  const xLabels = tiers
    .map((t, i) => `<text x="${xs[i]}" y="${py1 + 20}" font-family="JetBrains Mono" font-size="11" text-anchor="middle" fill="#18181B">${t}</text>`)
    .join("");

  const legend = series
    .map((s, i) => `<span class="inline-flex items-center gap-1.5 font-mono text-[11px] text-ink"><span class="w-3 h-0.5 inline-block" style="background:${s.color}"></span>${s.label}</span>`)
    .join("");

  document.getElementById("curves-svg-wrap").innerHTML = `
    <div class="flex flex-wrap gap-4 mb-2">${legend}</div>
    <svg viewBox="0 0 ${w} ${h}" class="w-full h-auto">
      ${gridLines}
      ${xLabels}
      ${linesSvg}
    </svg>
  `;

  document.getElementById("family-breakdown-wrap").innerHTML = Object.entries(m.by_family)
    .map(([fam, metrics]) => `
      <div class="p-3 rounded-lg bg-paper border border-stoneborder flex items-center justify-between gap-2">
        <div>
          <div class="font-mono text-xs font-medium text-ink uppercase">${esc(fam)}</div>
          <div class="font-mono text-[11px] text-muted">${metrics.count} triads</div>
        </div>
        <div class="text-right font-mono text-xs space-y-0.5">
          <div>Pair: <strong>${fmtPct(metrics.pair_accuracy)}</strong></div>
          <div class="text-terracotta">Triad: <strong>${fmtPct(metrics.triad_accuracy)}</strong></div>
        </div>
      </div>
    `)
    .join("");
}

async function runDiagnosticProber() {
  const btn = document.getElementById("btn-run-prober");
  btn.disabled = true;
  btn.textContent = "Probing…";
  try {
    const mid = document.getElementById("curves-model-select").value || "coarse-patch-vlm-sim";
    const res = await fetchJson("/api/prober/generate", {
      method: "POST",
      body: JSON.stringify({ model_id: mid, count: 4, run_tag: `web-${Date.now() % 10000}` }),
    });
    document.getElementById("prober-results").innerHTML = res.triads
      .map((t) => `
        <div class="p-3.5 rounded-lg bg-paper border border-stoneborder flex gap-3 items-center">
          <img src="data:image/png;base64,${t.anchor_png_b64}" class="w-20 h-20 rounded border border-stoneborder bg-white object-contain" alt="Probe Anchor" />
          <div class="min-w-0 flex-1 space-y-1">
            <div class="font-mono text-xs font-medium text-ink truncate">${esc(t.triad_id)}</div>
            <div class="font-mono text-[11px] text-muted">${esc(t.family)} · ${esc(t.difficulty)} · ${esc(t.clutter)} clutter</div>
            <div class="font-mono text-[11px] text-emeraldInk">GT: ${esc(t.ground_truth.anchor)} → CF: ${esc(t.ground_truth.counterfactual)} · Gates OK (${t.generation_ms}ms)</div>
          </div>
        </div>
      `)
      .join("");
  } finally {
    btn.disabled = false;
    btn.textContent = "Mint 4 Diagnostic Triads";
  }
}

async function loadBlindAudit() {
  const data = await fetchJson("/api/audit/next");
  renderAuditSummary(data.summary);
  state.auditItem = data.next_item;
  if (!data.next_item) {
    document.getElementById("audit-question").textContent = "All 100 blind audit triads completed!";
    return;
  }
  const it = data.next_item;
  document.getElementById("audit-item-meta").textContent =
    `Queue #${it.queue_index + 1} / ${it.queue_total} · ${it.family} · ${it.difficulty} · ${it.seed}`;
  document.getElementById("audit-question").textContent = it.question;
  document.getElementById("audit-images-grid").innerHTML = [
    ["Anchor (Blind)", it.images.anchor_png_b64],
    ["Counterfactual (Blind)", it.images.counterfactual_png_b64],
    ["Style Twin (Blind)", it.images.style_invariant_png_b64],
  ]
    .map(
      ([lbl, b64]) => `
        <div class="rounded-lg bg-paper border border-stoneborder p-2.5 space-y-1.5">
          <div class="font-mono text-[11px] text-muted">${lbl}</div>
          <img src="data:image/png;base64,${b64}" class="w-full aspect-square object-contain bg-white rounded border border-stoneborder/60" alt="${lbl}" />
        </div>
      `
    )
    .join("");
}

function renderAuditSummary(sum) {
  document.getElementById("audit-progress-pill").textContent = `${sum.completed_triads} / ${sum.queue_total} Audited`;
  const cards = [
    ["Logged Triads", `${sum.completed_triads} / ${sum.queue_total}`],
    ["Full Triad Agreement", fmtPct(sum.full_triad_agreement)],
    ["Counterfactual Agreement", fmtPct(sum.counterfactual_agreement)],
    ["Render Defect Rate", fmtPct(sum.render_defect_rate)],
  ];
  document.getElementById("audit-summary-cards").innerHTML = cards
    .map(
      ([k, v]) => `
        <div class="card-paper rounded-xl p-4">
          <div class="font-mono text-[11px] uppercase text-muted">${k}</div>
          <div class="font-serif text-2xl text-ink mt-1">${v}</div>
        </div>
      `
    )
    .join("");
}

async function submitBlindAuditForm() {
  if (!state.auditItem) return;
  const ha = document.getElementById("audit-in-anchor").value.trim();
  const hc = document.getElementById("audit-in-cf").value.trim();
  const hi = document.getElementById("audit-in-inv").value.trim();
  if (!ha || !hc || !hi) return;

  const res = await fetchJson("/api/audit/submit", {
    method: "POST",
    body: JSON.stringify({
      family: state.auditItem.family,
      difficulty: state.auditItem.difficulty,
      clutter: state.auditItem.clutter,
      seed: state.auditItem.seed,
      human_anchor: ha,
      human_counterfactual: hc,
      human_style_twin: hi,
      render_defect_flag: document.getElementById("audit-defect").checked,
    }),
  });
  const s = res.submitted;
  const fb = document.getElementById("audit-feedback");
  fb.classList.remove("hidden");
  fb.className = s.triad_match
    ? "p-3.5 rounded-lg border border-emerald-200 bg-emeraldBg text-emeraldInk text-xs font-mono"
    : "p-3.5 rounded-lg border border-red-200 bg-crimsonBg text-crimsonInk text-xs font-mono";
  fb.textContent = `Logged ${s.seed}: Human=[${s.human_anchor}, ${s.human_counterfactual}, ${s.human_style_twin}] vs Oracle GT=[${s.gt_anchor}, ${s.gt_counterfactual}, ${s.gt_style_twin}] -> Triad Match=${s.triad_match}`;

  document.getElementById("audit-in-anchor").value = "";
  document.getElementById("audit-in-cf").value = "";
  document.getElementById("audit-in-inv").value = "";
  document.getElementById("audit-defect").checked = false;
  await loadBlindAudit();
}

function bindEvents() {
  document.querySelectorAll(".nav-link").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  document.querySelectorAll(".fam-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.family = btn.dataset.family;
      document.querySelectorAll(".fam-btn").forEach((b) => {
        const active = b.dataset.family === state.family;
        b.className = active
          ? "fam-btn pill-btn px-3 py-1.5 rounded-md text-xs font-medium bg-ink text-white"
          : "fam-btn pill-btn px-3 py-1.5 rounded-md text-xs text-muted hover:text-ink";
      });
      generateAndEvaluateCurrentTriad();
    });
  });

  document.querySelectorAll(".diff-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.difficulty = btn.dataset.diff;
      document.querySelectorAll(".diff-btn").forEach((b) => {
        const active = b.dataset.diff === state.difficulty;
        b.className = active
          ? "diff-btn pill-btn px-2.5 py-1 rounded font-mono text-xs font-medium bg-ink text-white"
          : "diff-btn pill-btn px-2.5 py-1 rounded font-mono text-xs text-muted hover:text-ink";
      });
      generateAndEvaluateCurrentTriad();
    });
  });

  document.querySelectorAll(".clutter-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.clutter = btn.dataset.clutter;
      document.querySelectorAll(".clutter-btn").forEach((b) => {
        const active = b.dataset.clutter === state.clutter;
        b.className = active
          ? "clutter-btn pill-btn px-2.5 py-1 rounded text-xs font-medium bg-ink text-white"
          : "clutter-btn pill-btn px-2.5 py-1 rounded text-xs text-muted hover:text-ink";
      });
      generateAndEvaluateCurrentTriad();
    });
  });

  document.getElementById("btn-reseed").addEventListener("click", () => {
    const r = Math.floor(1000 + Math.random() * 8999);
    document.getElementById("seed-input").value = `seed-${r}`;
    generateAndEvaluateCurrentTriad();
  });

  document.getElementById("btn-generate").addEventListener("click", generateAndEvaluateCurrentTriad);
  document.getElementById("btn-eval-triad").addEventListener("click", evaluateCurrentTriad);
  document.getElementById("toggle-roi").addEventListener("change", () => {
    if (state.currentTriad) {
      renderRoiBox("roi-box-anchor", state.currentTriad.anchor.roi_box);
      renderRoiBox("roi-box-cf", state.currentTriad.counterfactual.roi_box);
    }
  });

  document.getElementById("live-provider").addEventListener("change", (e) => {
    const show = e.target.value !== "none";
    document.getElementById("live-model-id").classList.toggle("hidden", !show);
    document.getElementById("live-api-key").classList.toggle("hidden", !show);
    if (e.target.value === "openrouter") {
      document.getElementById("live-model-id").value = "qwen/qwen2.5-vl-72b-instruct";
    } else if (e.target.value === "google-genai") {
      document.getElementById("live-model-id").value = "gemini-3.5-flash-lite";
    }
  });

  document.getElementById("curves-model-select").addEventListener("change", (e) => {
    renderFailureCurves(e.target.value);
  });
  document.getElementById("btn-run-prober").addEventListener("click", runDiagnosticProber);
  document.getElementById("btn-audit-submit").addEventListener("click", submitBlindAuditForm);

  document.getElementById("btn-export-zip").addEventListener("click", async () => {
    const specs = state.currentTriad
      ? [{ family: state.family, difficulty: state.difficulty, clutter: state.clutter, seed: state.seed }]
      : [];
    const res = await fetch("/api/export/zip", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ specs }),
    });
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "causalsight_triads_bundle.zip";
    a.click();
    URL.revokeObjectURL(url);
  });
}

async function init() {
  bindEvents();
  const initialHash = window.location.hash.replace("#", "");
  if (["studio", "arena", "curves", "audit"].includes(initialHash)) {
    switchTab(initialHash);
  }

  try {
    const [health, bench] = await Promise.all([
      fetchJson("/api/health"),
      fetchJson("/api/benchmarks"),
    ]);
    document.getElementById("studio-health-pill").textContent =
      `Fonts Bundled: ${health.bundled_fonts_ready ? "OK" : "Missing"} · Suite: ${health.heldout_suite_size} Triads · Audited: ${health.audit_completed}/${health.audit_total}`;
    renderBenchmarks(bench.models || []);
  } catch (err) {
    console.error(err);
  }

  await Promise.all([generateAndEvaluateCurrentTriad(), loadBlindAudit()]);
}

window.addEventListener("DOMContentLoaded", init);
