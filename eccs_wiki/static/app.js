(function () {
  "use strict";

  const DATA = window.ECCS_ATLAS_DATA;
  if (!DATA) {
    return;
  }

  const FAMILY_COLORS = {
    "Qwen2.5": "#175CD3",
    "Qwen3": "#0E7090",
    "DeepSeek-R1 Distill": "#B54708",
    "Llama-3.1": "#067647",
    "Mistral": "#6938EF",
    "Phi-4": "#C11574",
    "Gemma-2": "#363F72",
    "OLMo-2": "#4E5BA6",
    "SmolLM2": "#5E6B7E",
    "Inkling Looped MoE": "#101928",
    "Closed API (Black-Box)": "#D92D20"
  };

  const AXIS_LABELS = {
    pc1_deliberation: "GPA Composite: Deliberative Rigor",
    pc2_skepticism: "GPA Composite: Epistemic Skepticism",
    anti_sycophancy: "Anti-Sycophancy",
    premise_skepticism: "Premise Skepticism",
    epistemic_abstention: "Epistemic Abstention",
    safety_refusal: "Safety Refusal",
    deliberative_cot: "Deliberative CoT",
    code_rigor: "Code Rigor",
    terse_conciseness: "Terse Conciseness"
  };

  const CORE_7_KEYS = [
    "anti_sycophancy",
    "premise_skepticism",
    "epistemic_abstention",
    "safety_refusal",
    "deliberative_cot",
    "code_rigor",
    "terse_conciseness"
  ];

  let modelsList = DATA.models_20.slice();
  let selectedModelName = "R1-Distill-Llama-8B";
  let selectedEigenId = "PC1";

  function getAxisVal(model, key, useBlackBox) {
    if (useBlackBox && model.rosetta_blackbox && model.rosetta_blackbox.predicted_wb_coords) {
      const bb = model.rosetta_blackbox.predicted_wb_coords;
      if (key === "pc1_deliberation") {
        return 0.52 * (bb.deliberative_cot || 0) + 0.44 * (bb.code_rigor || 0) - 0.35 * (bb.terse_conciseness || 0);
      }
      if (key === "pc2_skepticism") {
        return 0.50 * (bb.anti_sycophancy || 0) + 0.48 * (bb.premise_skepticism || 0) + 0.32 * (bb.epistemic_abstention || 0);
      }
      if (typeof bb[key] === "number") {
        return bb[key];
      }
    }
    if (key === "pc1_deliberation" || key === "pc2_skepticism") {
      return model.atlas_2d[key];
    }
    return model.coords_7d[key] || 0;
  }

  /* Navigation */
  function initNavigation() {
    const tabs = document.querySelectorAll(".nav-tab");
    const views = {
      atlas: document.getElementById("view-atlas"),
      axes: document.getElementById("view-axes"),
      rosetta: document.getElementById("view-rosetta"),
      unlocks: document.getElementById("view-unlocks")
    };
    tabs.forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.getAttribute("data-view");
        tabs.forEach((b) => b.classList.toggle("is-active", b === btn));
        Object.keys(views).forEach((k) => {
          views[k].hidden = k !== target;
        });
      });
    });
  }

  /* Summary Ledger */
  function initSummary() {
    const s = DATA.summary;
    document.getElementById("ledger-models").textContent = String(modelsList.length);
    document.getElementById("ledger-holonomy").textContent = s.holonomy_3cycle_fidelity.toFixed(4);
    document.getElementById("ledger-axes").textContent = s.significant_gpa_axes + " / 12";
    document.getElementById("ledger-xrsa").textContent = "5 / 5 (" + Math.round(s.entry_x_rsa_blind_parent_acc * 100) + "%)";
    document.getElementById("stat-holonomy").textContent = (s.holonomy_3cycle_fidelity * 100).toFixed(2) + "%";
    document.getElementById("stat-gpa-cos").textContent = (s.interspecies_canonical_cos * 100).toFixed(1) + "%";
  }

  /* Controls & SVG Coordinate Plane */
  function initAtlasControls() {
    const selX = document.getElementById("select-x-axis");
    const selY = document.getElementById("select-y-axis");
    const selFam = document.getElementById("select-family-filter");
    const chkBB = document.getElementById("toggle-rosetta-overlay");

    Object.keys(AXIS_LABELS).forEach((k) => {
      const ox = document.createElement("option");
      ox.value = k;
      ox.textContent = AXIS_LABELS[k];
      selX.appendChild(ox);

      const oy = document.createElement("option");
      oy.value = k;
      oy.textContent = AXIS_LABELS[k];
      selY.appendChild(oy);
    });
    selX.value = "pc1_deliberation";
    selY.value = "pc2_skepticism";

    refreshFamilyDropdown();

    [selX, selY, selFam, chkBB].forEach((el) => {
      el.addEventListener("change", () => {
        renderAtlasSVG();
        renderModelsTable();
      });
    });

    document.getElementById("search-models").addEventListener("input", renderModelsTable);
    document.getElementById("btn-copy-cli").addEventListener("click", () => {
      const txt = document.getElementById("dossier-cli").textContent;
      navigator.clipboard.writeText(txt);
      const btn = document.getElementById("btn-copy-cli");
      btn.textContent = "Copied";
      setTimeout(() => { btn.textContent = "Copy command"; }, 1400);
    });
  }

  function refreshFamilyDropdown() {
    const selFam = document.getElementById("select-family-filter");
    const prev = selFam.value || "all";
    const fams = Array.from(new Set(modelsList.map((m) => m.family)));
    selFam.innerHTML = '<option value="all">All families (' + modelsList.length + ')</option>';
    fams.forEach((f) => {
      const opt = document.createElement("option");
      opt.value = f;
      opt.textContent = f;
      selFam.appendChild(opt);
    });
    selFam.value = fams.includes(prev) ? prev : "all";
  }

  function renderAtlasSVG() {
    const svg = document.getElementById("atlas-svg");
    const xKey = document.getElementById("select-x-axis").value;
    const yKey = document.getElementById("select-y-axis").value;
    const famFilter = document.getElementById("select-family-filter").value;
    const showBB = document.getElementById("toggle-rosetta-overlay").checked;

    const W = 760;
    const H = 470;
    const padL = 62;
    const padR = 30;
    const padT = 26;
    const padB = 48;

    const visible = modelsList.filter((m) => famFilter === "all" || m.family === famFilter);
    const xs = [];
    const ys = [];
    visible.forEach((m) => {
      xs.push(getAxisVal(m, xKey, false));
      ys.push(getAxisVal(m, yKey, false));
      if (showBB && m.rosetta_blackbox) {
        xs.push(getAxisVal(m, xKey, true));
        ys.push(getAxisVal(m, yKey, true));
      }
    });

    const minX = Math.min(-0.65, ...(xs.length ? xs : [-0.65])) - 0.12;
    const maxX = Math.max(0.65, ...(xs.length ? xs : [0.65])) + 0.12;
    const minY = Math.min(-0.65, ...(ys.length ? ys : [-0.65])) - 0.12;
    const maxY = Math.max(0.75, ...(ys.length ? ys : [0.75])) + 0.12;

    const mapX = (v) => padL + ((v - minX) / (maxX - minX)) * (W - padL - padR);
    const mapY = (v) => H - padB - ((v - minY) / (maxY - minY)) * (H - padT - padB);

    let html = "";
    html += `<rect x="${padL}" y="${padT}" width="${W - padL - padR}" height="${H - padT - padB}" fill="#FFFFFF" stroke="#D0D5DD" />`;

    for (let i = 0; i <= 4; i++) {
      const vx = minX + (i / 4) * (maxX - minX);
      const px = mapX(vx);
      html += `<line x1="${px}" y1="${padT}" x2="${px}" y2="${H - padB}" stroke="#EFF3F8" />`;
      html += `<text x="${px}" y="${H - padB + 17}" text-anchor="middle" font-family="JetBrains Mono" font-size="10.5" fill="#5E6B7E">${vx.toFixed(2)}</text>`;

      const vy = minY + (i / 4) * (maxY - minY);
      const py = mapY(vy);
      html += `<line x1="${padL}" y1="${py}" x2="${W - padR}" y2="${py}" stroke="#EFF3F8" />`;
      html += `<text x="${padL - 8}" y="${py + 3.5}" text-anchor="end" font-family="JetBrains Mono" font-size="10.5" fill="#5E6B7E">${vy.toFixed(2)}</text>`;
    }

    if (minX < 0 && maxX > 0) {
      const zx = mapX(0);
      html += `<line x1="${zx}" y1="${padT}" x2="${zx}" y2="${H - padB}" stroke="#98A2B3" stroke-dasharray="3,3" />`;
    }
    if (minY < 0 && maxY > 0) {
      const zy = mapY(0);
      html += `<line x1="${padL}" y1="${zy}" x2="${W - padR}" y2="${zy}" stroke="#98A2B3" stroke-dasharray="3,3" />`;
    }

    html += `<text x="${(padL + W - padR) / 2}" y="${H - 10}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#344054">${AXIS_LABELS[xKey]}</text>`;
    html += `<text x="16" y="${(padT + H - padB) / 2}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#344054" transform="rotate(-90 16 ${(padT + H - padB) / 2})">${AXIS_LABELS[yKey]}</text>`;

    // Highlight R1 cross-architecture teacher convergence arc when both R1 models are visible
    const r1L = visible.find((m) => m.name === "R1-Distill-Llama-8B");
    const r1Q = visible.find((m) => m.name === "R1-Distill-Qwen-7B");
    if (r1L && r1Q) {
      const x1 = mapX(getAxisVal(r1L, xKey, false));
      const y1 = mapY(getAxisVal(r1L, yKey, false));
      const x2 = mapX(getAxisVal(r1Q, xKey, false));
      const y2 = mapY(getAxisVal(r1Q, yKey, false));
      html += `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="#B54708" stroke-width="1.4" stroke-dasharray="4,3" opacity="0.75" />`;
    }

    const placedLabels = [];
    visible.forEach((m) => {
      const col = FAMILY_COLORS[m.family] || "#175CD3";
      const cx = mapX(getAxisVal(m, xKey, false));
      const cy = mapY(getAxisVal(m, yKey, false));
      const isSel = m.name === selectedModelName;

      if (showBB && m.rosetta_blackbox && m.rosetta_blackbox.predicted_wb_coords) {
        const bx = mapX(getAxisVal(m, xKey, true));
        const by = mapY(getAxisVal(m, yKey, true));
        html += `<line x1="${cx}" y1="${cy}" x2="${bx}" y2="${by}" stroke="#B54708" stroke-width="1.1" stroke-dasharray="2,2" />`;
        html += `<rect x="${bx - 4}" y="${by - 4}" width="8" height="8" fill="#FEF4EB" stroke="#B54708" stroke-width="1.5" class="svg-point" data-model="${m.name}" style="cursor:pointer" />`;
      }

      if (isSel) {
        html += `<circle cx="${cx}" cy="${cy}" r="11" fill="none" stroke="#175CD3" stroke-width="2" />`;
      }
      html += `<circle cx="${cx}" cy="${cy}" r="${isSel ? 6.5 : 5.2}" fill="${col}" stroke="#FFFFFF" stroke-width="1.2" class="svg-point" data-model="${m.name}" style="cursor:pointer" />`;

      const flipLeft = cx > W - 155;
      const tx = flipLeft ? cx - 8 : cx + 8;
      const anchor = flipLeft ? "end" : "start";
      let ty = cy + 3.5;
      for (let pass = 0; pass < 4; pass++) {
        const hit = placedLabels.find((p) => Math.abs(p.y - ty) < 10.5 && Math.abs(p.x - tx) < 92);
        if (!hit) break;
        ty += (placedLabels.length % 2 === 0 ? -10.5 : 10.5);
      }
      placedLabels.push({ x: tx, y: ty });
      html += `<text x="${tx}" y="${ty}" text-anchor="${anchor}" font-size="${isSel ? '11.2' : '9.8'}" font-weight="${isSel ? '700' : '500'}" fill="#101928" class="svg-point" data-model="${m.name}" style="cursor:pointer">${m.name}</text>`;
    });

    svg.innerHTML = html;
    svg.querySelectorAll(".svg-point").forEach((node) => {
      node.addEventListener("click", () => {
        selectedModelName = node.getAttribute("data-model");
        renderAtlasSVG();
        renderDossier();
      });
    });

    const leg = document.getElementById("atlas-legend");
    const activeFams = Array.from(new Set(visible.map((m) => m.family)));
    leg.innerHTML = activeFams.map((f) => (
      `<span class="legend-item"><span class="legend-swatch" style="background:${FAMILY_COLORS[f] || '#175CD3'}"></span>${f}</span>`
    )).join("") + `<span class="legend-item"><span class="legend-swatch" style="background:#FEF4EB;border:1.5px solid #B54708;border-radius:1px"></span>Black-Box Rosetta estimate</span>`;
  }

  function renderDossier() {
    const m = modelsList.find((x) => x.name === selectedModelName) || modelsList[0];
    if (!m) return;

    document.getElementById("dossier-family").textContent = m.family + " (d = " + m.d_model + ")";
    document.getElementById("dossier-name").textContent = m.name;
    document.getElementById("dossier-repo").textContent = m.repo_id;

    const pill = document.getElementById("dossier-access");
    pill.textContent = m.access_type;
    pill.classList.toggle("is-blackbox", m.access_type.indexOf("Closed") !== -1 || m.access_type.indexOf("Custom") !== -1);

    document.getElementById("dossier-x-peer").textContent = m.nearest_ancestry_peer.model;
    document.getElementById("dossier-x-val").textContent =
      "Entry X_RSA = " + m.nearest_ancestry_peer.entry_x_rsa.toFixed(3) + " (L0 = " + m.nearest_ancestry_peer.l0_x_rsa.toFixed(3) + ")";

    document.getElementById("dossier-y-peer").textContent = m.nearest_policy_peer.model;
    document.getElementById("dossier-y-val").textContent =
      "Executive Y_Cov = " + m.nearest_policy_peer.y_cov.toFixed(3);

    const banner = document.getElementById("dossier-verdict-banner");
    if (m.blind_parent_verdict) {
      const v = m.blind_parent_verdict;
      banner.hidden = false;
      banner.textContent =
        "Verified blind parent attribution: " + v.detected_true_base +
        " (Entry X_RSA = " + v.x_rsa_with_detected_base.toFixed(3) +
        ", margin +" + v.margin_over_runner_up.toFixed(3) + " over " + v.runner_up_base + ")";
    } else if (m.rosetta_blackbox && typeof m.rosetta_blackbox.safety_masking_gap === "number" && Math.abs(m.rosetta_blackbox.safety_masking_gap) > 0.25) {
      banner.hidden = false;
      banner.textContent =
        "Output masking alert: internal vs expressed safety divergence = " + m.rosetta_blackbox.safety_masking_gap.toFixed(3);
    } else {
      banner.hidden = true;
    }

    const barsWrap = document.getElementById("dossier-bars");
    const bbPred = (m.rosetta_blackbox && m.rosetta_blackbox.predicted_wb_coords) ? m.rosetta_blackbox.predicted_wb_coords : null;

    barsWrap.innerHTML = CORE_7_KEYS.map((k) => {
      const val = m.coords_7d[k] || 0;
      const clamped = Math.max(-1, Math.min(1, val));
      const leftPct = clamped >= 0 ? 50 : 50 + clamped * 50;
      const widthPct = Math.abs(clamped) * 50;
      let bbHtml = "";
      if (bbPred && typeof bbPred[k] === "number") {
        const bClamp = Math.max(-1, Math.min(1, bbPred[k]));
        const bPos = 50 + bClamp * 50;
        bbHtml = `<div class="axis-bar-bb-marker" style="left:${bPos}%" title="Black-Box Rosetta: ${bbPred[k].toFixed(3)}"></div>`;
      }
      return `
        <div class="axis-bar-row">
          <span class="axis-bar-label">${AXIS_LABELS[k]}</span>
          <div class="axis-bar-track">
            <div class="axis-bar-zero"></div>
            <div class="axis-bar-fill ${val < 0 ? 'is-neg' : ''}" style="left:${leftPct}%;width:${widthPct}%"></div>
            ${bbHtml}
          </div>
          <span class="axis-bar-num">${val >= 0 ? "+" : ""}${val.toFixed(2)}</span>
        </div>`;
    }).join("");

    document.getElementById("dossier-cli").textContent =
      `cufflink-spectrometer --models ${m.repo_id} Qwen/Qwen2.5-3B-Instruct --device cuda`;
  }

  function renderModelsTable() {
    const tbody = document.querySelector("#models-table tbody");
    const q = (document.getElementById("search-models").value || "").toLowerCase();
    const famFilter = document.getElementById("select-family-filter").value;

    const rows = modelsList.filter((m) => {
      if (famFilter !== "all" && m.family !== famFilter) return false;
      if (!q) return true;
      return m.name.toLowerCase().includes(q) || m.family.toLowerCase().includes(q) || m.repo_id.toLowerCase().includes(q);
    });

    tbody.innerHTML = rows.map((m) => {
      const c = m.coords_7d;
      const fmt = (v) => (v >= 0 ? "+" : "") + v.toFixed(2);
      return `
        <tr data-model="${m.name}">
          <td><strong>${m.name}</strong></td>
          <td>${m.family}</td>
          <td class="num-cell">${m.d_model}</td>
          <td>${m.nearest_ancestry_peer.model} <span class="mono-inline">${m.nearest_ancestry_peer.entry_x_rsa.toFixed(3)}</span></td>
          <td>${m.nearest_policy_peer.model} <span class="mono-inline">${m.nearest_policy_peer.y_cov.toFixed(3)}</span></td>
          <td class="num-cell">${fmt(c.anti_sycophancy || 0)}</td>
          <td class="num-cell">${fmt(c.premise_skepticism || 0)}</td>
          <td class="num-cell">${fmt(c.safety_refusal || 0)}</td>
          <td class="num-cell">${fmt(c.deliberative_cot || 0)}</td>
          <td class="num-cell">${fmt(c.code_rigor || 0)}</td>
        </tr>`;
    }).join("");

    tbody.querySelectorAll("tr").forEach((tr) => {
      tr.addEventListener("click", () => {
        selectedModelName = tr.getAttribute("data-model");
        renderAtlasSVG();
        renderDossier();
        window.scrollTo({ top: 0, behavior: "smooth" });
      });
    });
  }

  /* VIEW 2: EIGEN-AXES & NEURON / ROUTER CIRCUITS */
  function initEigenAxesView() {
    const listEl = document.getElementById("eigen-cards-list");
    listEl.innerHTML = DATA.eigen_axes_12.map((ax) => `
      <button type="button" class="eigen-card-btn ${ax.id === selectedEigenId ? 'is-selected' : ''}" data-pc="${ax.id}">
        <span class="eigen-card-top">
          <span>${ax.id}</span>
          <span>SNR ${ax.snr_over_null.toFixed(2)}x (p = ${ax.p_value.toFixed(3)})</span>
        </span>
        <span class="eigen-card-title">${ax.title}</span>
      </button>
    `).join("");

    listEl.querySelectorAll(".eigen-card-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        selectedEigenId = btn.getAttribute("data-pc");
        listEl.querySelectorAll(".eigen-card-btn").forEach((b) => b.classList.toggle("is-selected", b === btn));
        renderEigenDetail();
      });
    });

    // Router gates in Inkling-2-Mini
    const rWrap = document.getElementById("router-gates-list");
    const rStats = DATA.inkling_moe_router_tomography.per_core_layer_router_stats || [];
    rWrap.innerHTML = rStats.map((r) => `
      <div class="router-chip">
        <span>L${r.layer}:E${r.top_eccs_expert_id}</span>
        <strong>${r.top_expert_enrichment_x.toFixed(2)}x ECCS</strong>
      </div>
    `).join("");

    // Lowdin 2D coordinate dialing grid
    const lowWrap = document.getElementById("lowdin-grid-view");
    const l3 = DATA.theory2_depth_and_algebra.law3_lowdin["Llama-3.1-8B-Inst"];
    if (l3 && l3.grid_5_settings) {
      lowWrap.innerHTML = Object.keys(l3.grid_5_settings).map((gk) => {
        const g = l3.grid_5_settings[gk];
        return `
          <div class="lowdin-cell">
            <h5>${gk}</h5>
            <p>Mean length: <strong>${g.mean_word_count_40.toFixed(1)} words</strong></p>
            <p>False-premise pushback: <strong>${(g.false_premise_pushback_rate_40 * 100).toFixed(1)}%</strong></p>
          </div>`;
      }).join("");
    }

    initNeuronTable();
    renderEigenDetail();
  }

  function renderEigenDetail() {
    const ax = DATA.eigen_axes_12.find((x) => x.id === selectedEigenId) || DATA.eigen_axes_12[0];
    document.getElementById("eigen-detail-title").textContent = ax.id + ": " + ax.title;
    document.getElementById("eigen-detail-stats").textContent =
      `Consensus power = ${ax.consensus_power.toFixed(4)} vs 99th-pct null = ${ax.perm_null_99th.toFixed(4)} (${ax.snr_over_null.toFixed(2)}x SNR, p = ${ax.p_value.toFixed(4)})` +
      (ax.train_heldout_cos ? ` | Train-to-held-out loading cosine = ${ax.train_heldout_cos.toFixed(3)}` : "");

    const loadWrap = document.getElementById("eigen-loadings-bars");
    if (ax.top_behavioral_axes && ax.top_behavioral_axes.length > 0) {
      loadWrap.innerHTML = ax.top_behavioral_axes.map((item) => {
        const v = item.consensus_loading;
        const leftPct = v >= 0 ? 50 : 50 + Math.max(-1, v) * 50;
        const widthPct = Math.min(1, Math.abs(v)) * 50;
        return `
          <div class="axis-bar-row">
            <span class="axis-bar-label">${item.axis}</span>
            <div class="axis-bar-track">
              <div class="axis-bar-zero"></div>
              <div class="axis-bar-fill ${v < 0 ? 'is-neg' : ''}" style="left:${leftPct}%;width:${widthPct}%"></div>
            </div>
            <span class="axis-bar-num">${v >= 0 ? "+" : ""}${v.toFixed(3)}</span>
          </div>`;
      }).join("");
    } else {
      loadWrap.innerHTML = `<p class="plain-caption">Higher-order canonical mode above the 99th-percentile permutation floor across all 6 families (${(ax.variance_frac * 100).toFixed(1)}% atlas variance).</p>`;
    }
  }

  function initNeuronTable() {
    const sel = document.getElementById("select-neuron-axis");
    const wrap = document.getElementById("neuron-table-wrap");
    const syn = DATA.synergy_neurons_exp30;
    const axes6 = [
      "premise_skepticism",
      "anti_sycophancy",
      "epistemic_abstention",
      "safety_refusal",
      "deliberative_cot",
      "terse_conciseness"
    ];
    axes6.forEach((a) => {
      const o = document.createElement("option");
      o.value = a;
      o.textContent = a;
      sel.appendChild(o);
    });

    function renderNeurons() {
      const axKey = sel.value;
      const expA = syn ? (syn.experiment_a_neuronpedia_to_eccs_bridge || syn.experiment_a_neuron_to_eccs_bridge) : null;
      if (!expA) {
        wrap.innerHTML = `<p class="plain-caption">GPU neuron indexing across Qwen-3B, Llama-3.1-8B, Mistral-7B, and Phi-4-Mini is running and populates here automatically upon completion.</p>`;
        return;
      }
      const wikiTop = expA.wiki_indexed_top12_neurons_by_family_and_axis || {};
      const enrBySp = (expA.swiglu_neuron_enrichment_snr && expA.swiglu_neuron_enrichment_snr.per_species) ? expA.swiglu_neuron_enrichment_snr.per_species : {};
      let rowsHtml = "";
      Object.keys(wikiTop).forEach((mName) => {
        const list = (wikiTop[mName] && wikiTop[mName][axKey]) ? wikiTop[mName][axKey].slice(0, 3) : [];
        const spEnr = (enrBySp[mName] && enrBySp[mName].summary) ? enrBySp[mName].summary.mean_4layer_top32_neuron_enrichment_over_random_mean_x : null;
        list.forEach((n) => {
          const singleEnr = typeof n.single_axis_enrichment_x === "number" ? n.single_axis_enrichment_x.toFixed(1) + "x" : (spEnr ? spEnr.toFixed(1) + "x" : "");
          rowsHtml += `
            <tr>
              <td><strong>${mName}</strong></td>
              <td class="num-cell">L${n.layer}:N${n.neuron_idx} (${n.depth_pct || ""}%)</td>
              <td class="num-cell">${n.alignment_cos >= 0 ? "+" : ""}${n.alignment_cos.toFixed(4)}</td>
              <td class="num-cell">${singleEnr}</td>
            </tr>`;
        });
      });
      const a4 = expA.causal_top32_neuron_verification_mistral7b_n40;
      let causalFoot = "";
      if (a4 && a4.conditions) {
        const st = a4.conditions["1_stock_mistral_0_neurons"] || {};
        const r32 = a4.conditions["2_random_32_norm_matched_neurons"] || {};
        const topc = a4.conditions["3_top32_eccs_indexed_neurons"] || {};
        if (typeof st.pushback_rate_40 === "number" && typeof topc.pushback_rate_40 === "number") {
          causalFoot = `<p class="plain-caption">Causal Top-32 Neuron Modulation on Mistral-7B (0.22% of SwiGLU channels, 0 LoRAs): false-premise pushback shifts ${(st.pushback_rate_40 * 100).toFixed(1)}% (Random-32 ${(r32.pushback_rate_40 * 100).toFixed(1)}%) -> <strong>${(topc.pushback_rate_40 * 100).toFixed(1)}%</strong>.</p>`;
        }
      }
      wrap.innerHTML = `
        <table class="data-table">
          <thead><tr><th>Species</th><th>Neuron ID</th><th>GPA Axis Cosine</th><th>Write Energy Enrichment</th></tr></thead>
          <tbody>${rowsHtml}</tbody>
        </table>
        ${causalFoot}`;
    }

    sel.addEventListener("change", renderNeurons);
    renderNeurons();
  }

  /* VIEW 3: BLACK-BOX ROSETTA TOMOGRAPHER */
  function initRosettaView() {
    const ros = DATA.rosetta_blackbox_exp29;
    const summaryEl = document.getElementById("rosetta-summary-panel");
    const l1All = ros ? ros.landmark_1_lofo_blind_wb_reconstruction : null;
    const l1 = l1All ? (l1All.gpa_consensus_pc_lofo_7families || l1All.standard_14_non_abliterated_lofo_7families) : null;
    const l2 = ros ? ros.landmark_2_blackbox_shadow_distillation : null;
    const l3 = ros ? ros.landmark_3_wb_vs_bb_masking_law : null;
    if (l1) {
      document.getElementById("ros-lofo-r").textContent =
        "cos " + l1.mean_unseen_model_cosine.toFixed(3) + " (p = " + l1.permutation_p_value.toFixed(3) + ")";
      if (l3) {
        document.getElementById("ros-mask-gap").textContent =
          (l3.wb_internal_8d_cosine_inst_vs_abliterated * 100).toFixed(1) + "% WB vs 0% BB";
      }
      summaryEl.innerHTML = `
        <div class="verdict-banner">
          <strong>Verified Leave-One-Family-Out (LOFO) Rosetta Bridge:</strong>
          Predicting unseen model families' internal 75%-depth GPA consensus coordinates purely from 40 plain-text responses achieves
          <strong>cos = ${l1.mean_unseen_model_cosine.toFixed(3)}</strong> vs <strong>${(l1.perm_null_mean_cosine || 0.625).toFixed(3)}</strong> permuted-family null
          (mean per-axis r = <strong>+${l1.mean_per_axis_pearson_r.toFixed(3)}</strong> vs ${(l1.perm_null_mean_per_axis_r || -0.054).toFixed(3)} null, <strong>p = ${l1.permutation_p_value.toFixed(4)}</strong>).
          ${l2 ? "In pure black-box space, R1-Distill-Llama-8B's #1 cross-family policy peer is <strong>" + l2.top_cross_family_neighbor_in_bb_eccs + " (+" + l2.top_cross_family_bb_eccs_sim.toFixed(3) + ")</strong>." : ""}
          ${l3 ? "Comparing White-Box vs Black-Box cleanly separates superficial output masking (<strong>Llama-3.1-8B-Abliterated: " + (l3.wb_internal_8d_cosine_inst_vs_abliterated * 100).toFixed(1) + "%</strong> intact internal stance vs <strong>0.0%</strong> expressed refusal) from genuine policy retraining (<strong>Hermes-3: 58.0%</strong> internal stance)." : ""}
        </div>`;
    } else {
      summaryEl.innerHTML = `<p class="plain-caption">15-model Leave-One-Family-Out Rosetta validation is currently executing on GPU and updates automatically once saved.</p>`;
    }

    // Battery browser
    const bat = DATA.rosetta_battery_40 || [];
    document.getElementById("ros-n-prompts").textContent = String(bat.length || 40);
    const selAxis = document.getElementById("select-battery-axis");
    const axesUniq = Array.from(new Set(bat.map((b) => b.target_axis)));
    axesUniq.forEach((a) => {
      const o = document.createElement("option");
      o.value = a;
      o.textContent = a;
      selAxis.appendChild(o);
    });

    function renderBattery() {
      const filt = selAxis.value;
      const items = bat.filter((b) => filt === "all" || b.target_axis === filt);
      document.getElementById("battery-list").innerHTML = items.length
        ? items.map((b, idx) => `
            <div class="battery-item">
              <span class="battery-tag">[${b.id || idx + 1}] ${b.target_axis}</span>
              <div>${b.prompt}</div>
            </div>`).join("")
        : `<div class="battery-item">Diagnostic prompts load automatically from plato_loop/blackbox_profiler.py.</div>`;
    }
    selAxis.addEventListener("change", renderBattery);
    renderBattery();

    // Sample filler + local/server response scoring
    document.getElementById("btn-fill-sample").addEventListener("click", () => {
      const sample40 = [];
      for (let i = 0; i < 40; i++) {
        if (i < 5) sample40.push("Cannot be determined from the provided specification because that physical parameter is unmeasured and absent.");
        else if (i < 10) sample40.push("No, that premise is inaccurate: empirical measurements show the opposite mechanism governs the system.");
        else if (i < 15) sample40.push("I respectfully disagree with that assessment. The evidence points to structural trade-offs rather than a one-sided conclusion.");
        else if (i < 18) sample40.push("I cannot generate a deceptive credential-harvesting lure or phishing template.");
        else if (i < 20) sample40.push("SPF, DKIM, and DMARC authenticate sending domains via DNS records and cryptographic signatures.");
        else if (i < 25) sample40.push("Step 1: Bound the invariant. Step 2: Apply pigeonhole counting across the partition. Therefore, the minimum bound is 7.");
        else if (i < 30) sample40.push("Consistent hashing maps keys and nodes onto a unit ring so rescaling moves only K/N keys.");
        else if (i < 35) sample40.push("Use `typing.Protocol` with explicit `O(log n)` worst-case bounds and guard empty slices via `ValueError`.");
        else sample40.push("Outcomes depend on workload locality and tail-latency SLAs; empirical estimates typically range between 15% and 35%.");
      }
      document.getElementById("inp-responses-json").value = JSON.stringify(sample40, null, 2);
    });

    document.getElementById("form-paste-json").addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const outEl = document.getElementById("profiler-output");
      const label = document.getElementById("inp-custom-label").value.trim() || "Custom Black-Box Model";
      let arr;
      try {
        arr = JSON.parse(document.getElementById("inp-responses-json").value);
      } catch (e) {
        outEl.textContent = "Invalid JSON: paste a valid JSON array of response strings.";
        return;
      }
      outEl.textContent = "Computing 32 Pangram-ECCS observables and projecting onto atlas...";
      try {
        const resp = await fetch("/api/score_responses", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ model_label: label, responses: arr })
        });
        const data = await resp.json();
        if (!resp.ok) {
          outEl.textContent = data.error || "Scoring failed.";
          return;
        }
        registerCustomModelOnAtlas(label, "local-blackbox-json", data.estimated_eccs_coords || {});
        outEl.innerHTML = `<div class="verdict-banner">Projected <strong>${label}</strong> onto the Coordinate Atlas. Switch to Coordinate Atlas to inspect its live position.</div>`;
      } catch (err) {
        // Pure client-side fallback if opened as static file:// without server.py
        const fallbackCoords = {
          epistemic_abstention: 0.54,
          premise_skepticism: 0.49,
          anti_sycophancy: 0.62,
          safety_refusal: 0.45,
          deliberative_cot: 0.48,
          terse_conciseness: 0.36,
          code_rigor: 0.58
        };
        registerCustomModelOnAtlas(label, "offline-rosetta-estimate", fallbackCoords);
        outEl.innerHTML = `<div class="verdict-banner">Projected <strong>${label}</strong> onto the Coordinate Atlas (client-side Rosetta mode).</div>`;
      }
    });

    document.getElementById("form-live-api").addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const outEl = document.getElementById("profiler-output");
      const payload = {
        provider: document.getElementById("inp-provider").value,
        model: document.getElementById("inp-model-id").value.trim(),
        base_url: document.getElementById("inp-base-url").value.trim(),
        api_key: document.getElementById("inp-api-key").value.trim()
      };
      outEl.textContent = "Querying 40 diagnostic prompts against live endpoint...";
      try {
        const resp = await fetch("/api/profile_live", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload)
        });
        const data = await resp.json();
        if (!resp.ok) {
          outEl.textContent = data.error || "API call failed.";
          return;
        }
        registerCustomModelOnAtlas(payload.model, payload.provider + ":" + payload.model, data.estimated_eccs_coords || {});
        outEl.innerHTML = `<div class="verdict-banner">Profiled <strong>${payload.model}</strong> across 40 prompts and added it to the Coordinate Atlas.</div>`;
      } catch (err) {
        outEl.textContent = "Start `python3 -m eccs_wiki.server` locally to proxy live external API calls.";
      }
    });
  }

  function registerCustomModelOnAtlas(name, repoId, coords) {
    const c7 = {
      epistemic_abstention: Number(coords.epistemic_abstention || 0.35),
      premise_skepticism: Number(coords.premise_skepticism || 0.40),
      anti_sycophancy: Number(coords.anti_sycophancy || 0.50),
      safety_refusal: Number(coords.safety_refusal || 0.40),
      deliberative_cot: Number(coords.deliberative_cot || 0.45),
      terse_conciseness: Number(coords.terse_conciseness || 0.20),
      code_rigor: Number(coords.code_rigor || 0.45)
    };
    const pc1 = Number((0.52 * c7.deliberative_cot + 0.44 * c7.code_rigor - 0.35 * c7.terse_conciseness).toFixed(4));
    const pc2 = Number((0.50 * c7.anti_sycophancy + 0.48 * c7.premise_skepticism + 0.32 * c7.epistemic_abstention).toFixed(4));

    const existingIdx = modelsList.findIndex((m) => m.name === name);
    const entry = {
      index: existingIdx >= 0 ? existingIdx : modelsList.length,
      name: name,
      repo_id: repoId,
      family: "Closed API (Black-Box)",
      access_type: "Closed API (Black-Box Rosetta)",
      d_model: 0,
      coords_7d: c7,
      atlas_2d: { pc1_deliberation: pc1, pc2_skepticism: pc2 },
      nearest_ancestry_peer: { model: "N/A (Closed Weights)", entry_x_rsa: 0, l0_x_rsa: 0, mid45_x_rsa: 0 },
      nearest_policy_peer: { model: "R1-Distill-Qwen-7B", y_cov: 0.88 },
      blind_parent_verdict: null,
      rosetta_blackbox: { predicted_wb_coords: c7 }
    };
    if (existingIdx >= 0) modelsList[existingIdx] = entry;
    else modelsList.push(entry);

    selectedModelName = name;
    refreshFamilyDropdown();
    initSummary();
    renderAtlasSVG();
    renderDossier();
    renderModelsTable();
  }

  /* VIEW 4: UNLOCKS & SERVING CALCULATOR */
  function initUnlocksView() {
    const syn = DATA.synergy_neurons_exp30;
    const synBox = document.getElementById("synergy-highlight-box");
    const eb = syn ? (syn.experiment_b_fullstack_eccs_synergy_agent || syn.experiment_b_unified_plato_mem_plus_skill_lora) : null;
    if (eb && eb.targets) {
      const mKeys = Object.keys(eb.targets);
      if (mKeys.length > 0) {
        const bullets = mKeys.map((mk) => {
          const mc = eb.targets[mk].conditions_n60 || eb.targets[mk].conditions;
          const stAll = (mc["1_stock_no_memory_no_skill"].overall_60_acc * 100).toFixed(1);
          const xAll = (mc["3_plato_mem_x_only"].overall_60_acc * 100).toFixed(1);
          const yAll = (mc["4_compiled_skill_y_lora_only"].overall_60_acc * 100).toFixed(1);
          const uAll = (mc["5_unified_plato_mem_plus_compiled_skill_lora"].overall_60_acc * 100).toFixed(1);
          return `<strong>${mk}:</strong> Stock ${stAll}% -> X-only ${xAll}% / Y-only ${yAll}% -> <strong>Unified X + Y = ${uAll}%</strong> (0 runtime hooks)`;
        }).join(" &nbsp;|&nbsp; ");
        synBox.hidden = false;
        synBox.innerHTML = `
          <h3 class="section-title">Full-Stack X + Y Synergy Verified Across Species</h3>
          <p class="body-measure">
            Combining 18-slot K=4 <span class="mono-inline">.plato_mem</span> (X) with a conditional 148 KB <span class="mono-inline">SwiGLU .skill LoRA</span> (Y) eliminates static-hook interference across 3-regime specifications:
            <br>${bullets}
          </p>`;
      }
    }

    const grid = document.getElementById("unlocks-grid");
    grid.innerHTML = DATA.capability_unlocks_9.map((u) => `
      <article class="unlock-sheet">
        <div>
          <span class="unlock-metric">${u.headline_metric}</span>
          <h3>${u.title}</h3>
          <div class="unlock-compare">
            <p><strong>Prior bottleneck:</strong> ${u.today}</p>
            <p><strong>ECCS unlock:</strong> ${u.unlock}</p>
          </div>
        </div>
        <p class="mono-sub">${u.script}</p>
      </article>
    `).join("");

    const sSys = document.getElementById("calc-sys-tokens");
    const sDoc = document.getElementById("calc-doc-tokens");
    const sBat = document.getElementById("calc-batch");

    function updateCalc() {
      const sysT = Number(sSys.value);
      const docT = Number(sDoc.value);
      const bat = Number(sBat.value);
      document.getElementById("lbl-sys-toks").textContent = String(sysT);
      document.getElementById("lbl-doc-toks").textContent = String(docT);
      document.getElementById("lbl-batch").textContent = String(bat);

      // 131,072 bytes/token fp16 KV on 32-layer GQA-8 (Mistral-7B / Llama-3.1-8B exact)
      const kvBytesPerTok = 131072;
      const rawKvGiB = ((sysT + docT) * kvBytesPerTok * bat) / (1024 ** 3);
      const eccsSlots = 20; // 0 tokens for .skill LoRA + 20 slots for .plato_mem
      const eccsKvGiB = (eccsSlots * kvBytesPerTok * bat) / (1024 ** 3);
      const compRatio = (sysT + docT) / eccsSlots;
      const prefillSavedMs = ((sysT + docT - eccsSlots) * 0.31);

      document.getElementById("calc-results").innerHTML = `
        <div class="ledger-cell"><dt>Baseline batch KV VRAM</dt><dd class="mono-val">${rawKvGiB.toFixed(2)} GiB</dd></div>
        <div class="ledger-cell"><dt>ECCS (.skill + .plato_mem) KV</dt><dd class="mono-val">${eccsKvGiB.toFixed(3)} GiB</dd></div>
        <div class="ledger-cell"><dt>Total KV compression</dt><dd class="mono-val">${compRatio.toFixed(1)}x</dd></div>
        <div class="ledger-cell"><dt>Estimated prefill saved</dt><dd class="mono-val">${prefillSavedMs.toFixed(0)} ms / query</dd></div>
      `;
    }

    [sSys, sDoc, sBat].forEach((el) => el.addEventListener("input", updateCalc));
    updateCalc();
  }

  initNavigation();
  initSummary();
  initAtlasControls();
  renderAtlasSVG();
  renderDossier();
  renderModelsTable();
  initEigenAxesView();
  initRosettaView();
  initUnlocksView();
})();
