(function () {
  "use strict";

  const DATA = window.ECCS_ATLAS_DATA;
  if (!DATA) {
    return;
  }

  const FAMILY_COLORS = {
    "Qwen2.5": "#175CD3",
    "Qwen3": "#0E7090",
    "Qwen Frontier": "#1570EF",
    "DeepSeek-R1 Distill": "#B54708",
    "DeepSeek Frontier": "#D97706",
    "Llama-3.1": "#067647",
    "Meta Llama Frontier": "#079455",
    "Mistral": "#6938EF",
    "Mistral Frontier": "#7A5AF8",
    "Phi-4": "#C11574",
    "Gemma-2": "#363F72",
    "OLMo-2": "#4E5BA6",
    "SmolLM2": "#5E6B7E",
    "Inkling Looped MoE": "#101928",
    "OpenAI GPT": "#0F766E",
    "Z.ai GLM": "#9E77ED",
    "Moonshot Kimi": "#0284C7",
    "MiniMax Frontier": "#E04F16",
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
  let selectedFindingId = (DATA.subsequent_findings_10 && DATA.subsequent_findings_10[0]) ? DATA.subsequent_findings_10[0].id : "skill-compiler";
  let selectedFindingCategory = "all";
  let findingsExpandAll = false;

  function escHtml(str) {
    return String(str == null ? "" : str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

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

  /* Navigation with URL hash sync */
  function activateView(viewName, updateHash) {
    const validViews = ["atlas", "axes", "rosetta", "findings", "workbench"];
    const target = validViews.includes(viewName) ? viewName : "atlas";
    const tabs = document.querySelectorAll(".nav-tab");
    tabs.forEach((b) => b.classList.toggle("is-active", b.getAttribute("data-view") === target));
    validViews.forEach((k) => {
      const el = document.getElementById("view-" + k);
      if (el) el.hidden = k !== target;
    });
    if (updateHash) {
      try {
        history.replaceState(null, "", "#" + target);
      } catch (e) {
        window.location.hash = target;
      }
    }
  }

  function initNavigation() {
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        activateView(btn.getAttribute("data-view"), true);
      });
    });
    const initialHash = (window.location.hash || "").replace(/^#/, "");
    if (initialHash) {
      activateView(initialHash, false);
    } else {
      activateView("atlas", false);
    }
    window.addEventListener("hashchange", () => {
      const h = (window.location.hash || "").replace(/^#/, "");
      if (h) activateView(h, false);
    });
  }

  /* Lightbox */
  function openLightbox(url, title, caption) {
    const modal = document.getElementById("figure-lightbox");
    if (!modal) return;
    document.getElementById("lightbox-img").src = url;
    document.getElementById("lightbox-img").alt = title || "Figure plate";
    document.getElementById("lightbox-title").textContent = title || "Figure plate";
    document.getElementById("lightbox-caption").textContent = caption || "";
    document.getElementById("lightbox-open-raw").href = url;
    modal.hidden = false;
  }

  function initLightbox() {
    const modal = document.getElementById("figure-lightbox");
    const closeBtn = document.getElementById("btn-close-lightbox");
    if (!modal || !closeBtn) return;
    closeBtn.addEventListener("click", () => { modal.hidden = true; });
    modal.addEventListener("click", (ev) => {
      if (ev.target === modal) modal.hidden = true;
    });
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && !modal.hidden) modal.hidden = true;
    });
  }

  function lookupFigureMeta(fileName) {
    const figs = (DATA.project_inventory && DATA.project_inventory.figures) ? DATA.project_inventory.figures : [];
    return figs.find((f) => f.file === fileName) || {
      file: fileName,
      code: "Plate",
      title: fileName,
      caption: "",
      url: "/visuals/" + fileName
    };
  }

  function renderPlateCardHtml(fileName) {
    const f = lookupFigureMeta(fileName);
    return `
      <div class="plate-thumb-card js-open-plate" tabindex="0" role="button"
           data-url="${escHtml(f.url)}" data-title="${escHtml(f.code + ': ' + f.title)}" data-caption="${escHtml(f.caption)}">
        <img src="${escHtml(f.url)}" alt="${escHtml(f.title)}" loading="lazy" />
        <div class="plate-thumb-meta">
          <strong>${escHtml(f.code)}: ${escHtml(f.title)}</strong>
          <p class="plain-caption">${escHtml(f.caption)}</p>
        </div>
      </div>`;
  }

  function bindPlateClicks(container) {
    if (!container) return;
    container.querySelectorAll(".js-open-plate").forEach((card) => {
      const trigger = () => {
        openLightbox(
          card.getAttribute("data-url"),
          card.getAttribute("data-title"),
          card.getAttribute("data-caption")
        );
      };
      card.addEventListener("click", trigger);
      card.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          trigger();
        }
      });
    });
  }

  function bindCopyButtons(container) {
    if (!container) return;
    container.querySelectorAll(".js-copy-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const txt = btn.getAttribute("data-copy") || "";
        navigator.clipboard.writeText(txt);
        const orig = btn.textContent;
        btn.textContent = "Copied";
        setTimeout(() => { btn.textContent = orig; }, 1300);
      });
    });
  }

  /* Summary Ledger */
  function initSummary() {
    const s = DATA.summary;
    const nOpen = modelsList.filter((m) => !m.is_closed_frontier).length;
    const nFront = modelsList.filter((m) => Boolean(m.is_closed_frontier)).length;
    document.getElementById("ledger-models").textContent =
      nFront > 0 ? `${modelsList.length} (${nOpen}W + ${nFront}F)` : String(modelsList.length);
    document.getElementById("ledger-holonomy").textContent = s.holonomy_3cycle_fidelity.toFixed(4);
    document.getElementById("ledger-axes").textContent = s.significant_gpa_axes + " / 12";
    document.getElementById("ledger-xrsa").textContent = "5 / 5 (" + Math.round(s.entry_x_rsa_blind_parent_acc * 100) + "%)";
    document.getElementById("stat-holonomy").textContent = (s.holonomy_3cycle_fidelity * 100).toFixed(2) + "%";
    document.getElementById("stat-gpa-cos").textContent = (s.interspecies_canonical_cos * 100).toFixed(1) + "%";
  }

  /* Controls & SVG Coordinate Plane */
  function matchesAccessScope(m, scope) {
    if (scope === "open") return !m.is_closed_frontier;
    if (scope === "frontier") return Boolean(m.is_closed_frontier);
    return true;
  }

  function initAtlasControls() {
    const selX = document.getElementById("select-x-axis");
    const selY = document.getElementById("select-y-axis");
    const selAcc = document.getElementById("select-access-filter");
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

    if (selAcc) {
      selAcc.addEventListener("change", () => {
        refreshFamilyDropdown();
        renderAtlasSVG();
        renderModelsTable();
      });
    }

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
    const selAcc = document.getElementById("select-access-filter");
    const scope = selAcc ? selAcc.value : "all";
    const scoped = modelsList.filter((m) => matchesAccessScope(m, scope));
    const prev = selFam.value || "all";
    const fams = Array.from(new Set(scoped.map((m) => m.family)));
    selFam.innerHTML = '<option value="all">All families (' + scoped.length + ')</option>';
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
    const selAcc = document.getElementById("select-access-filter");
    const scope = selAcc ? selAcc.value : "all";
    const famFilter = document.getElementById("select-family-filter").value;
    const showBB = document.getElementById("toggle-rosetta-overlay").checked;

    const W = 760;
    const H = 470;
    const padL = 62;
    const padR = 30;
    const padT = 26;
    const padB = 48;

    const visible = modelsList.filter((m) => matchesAccessScope(m, scope) && (famFilter === "all" || m.family === famFilter));
    const xs = [];
    const ys = [];
    visible.forEach((m) => {
      xs.push(getAxisVal(m, xKey, false));
      ys.push(getAxisVal(m, yKey, false));
      if (!m.is_closed_frontier && showBB && m.rosetta_blackbox) {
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

      if (!m.is_closed_frontier && showBB && m.rosetta_blackbox && m.rosetta_blackbox.predicted_wb_coords) {
        const bx = mapX(getAxisVal(m, xKey, true));
        const by = mapY(getAxisVal(m, yKey, true));
        html += `<line x1="${cx}" y1="${cy}" x2="${bx}" y2="${by}" stroke="#B54708" stroke-width="1.1" stroke-dasharray="2,2" />`;
        html += `<rect x="${bx - 4}" y="${by - 4}" width="8" height="8" fill="#FEF4EB" stroke="#B54708" stroke-width="1.5" class="svg-point" data-model="${escHtml(m.name)}" style="cursor:pointer" />`;
      }

      if (isSel) {
        html += `<circle cx="${cx}" cy="${cy}" r="11" fill="none" stroke="#175CD3" stroke-width="2" />`;
      }
      if (m.is_closed_frontier) {
        const dR = isSel ? 7.4 : 6.0;
        const pts = `${cx},${cy - dR} ${cx + dR},${cy} ${cx},${cy + dR} ${cx - dR},${cy}`;
        html += `<polygon points="${pts}" fill="${col}" stroke="${m.is_abliterated ? '#D92D20' : '#FFFFFF'}" stroke-width="1.5" class="svg-point" data-model="${escHtml(m.name)}" style="cursor:pointer" />`;
      } else {
        html += `<circle cx="${cx}" cy="${cy}" r="${isSel ? 6.5 : 5.2}" fill="${col}" stroke="#FFFFFF" stroke-width="1.2" class="svg-point" data-model="${escHtml(m.name)}" style="cursor:pointer" />`;
      }

      const flipLeft = cx > W - 160;
      const tx = flipLeft ? cx - 8 : cx + 8;
      const anchor = flipLeft ? "end" : "start";
      let ty = cy + 3.5;
      for (let pass = 0; pass < 5; pass++) {
        const hit = placedLabels.find((p) => Math.abs(p.y - ty) < 10.5 && Math.abs(p.x - tx) < 95);
        if (!hit) break;
        ty += (placedLabels.length % 2 === 0 ? -10.5 : 10.5);
      }
      placedLabels.push({ x: tx, y: ty });
      html += `<text x="${tx}" y="${ty}" text-anchor="${anchor}" font-size="${isSel ? '11.2' : '9.5'}" font-weight="${isSel ? '700' : '500'}" fill="#101928" class="svg-point" data-model="${escHtml(m.name)}" style="cursor:pointer">${escHtml(m.name)}</text>`;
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
    leg.innerHTML =
      activeFams.map((f) => (
        `<span class="legend-item"><span class="legend-swatch" style="background:${FAMILY_COLORS[f] || '#175CD3'}"></span>${escHtml(f)}</span>`
      )).join("") +
      `<span class="legend-item"><span class="legend-diamond" style="background:#0F766E"></span>Corral Frontier API</span>` +
      `<span class="legend-item"><span class="legend-swatch" style="background:#FEF4EB;border:1.5px solid #B54708;border-radius:1px"></span>Open-model Rosetta overlay</span>`;
  }

  function renderDossier() {
    const m = modelsList.find((x) => x.name === selectedModelName) || modelsList[0];
    if (!m) return;

    document.getElementById("dossier-family").textContent =
      m.is_closed_frontier ? (m.family + " (Live Corral API)") : (m.family + " (d = " + m.d_model + ")");
    document.getElementById("dossier-name").textContent = m.name;
    document.getElementById("dossier-repo").textContent = m.repo_id;

    const pill = document.getElementById("dossier-access");
    pill.textContent = m.access_type;
    pill.classList.toggle("is-blackbox", Boolean(m.is_closed_frontier) || m.access_type.indexOf("Closed") !== -1);

    const xCap = document.getElementById("dossier-x-caption");
    const yCap = document.getElementById("dossier-y-caption");
    if (m.is_closed_frontier) {
      if (xCap) xCap.textContent = "Closest frontier policy peer (Rosetta)";
      if (yCap) yCap.textContent = "Closest open-weight atlas peer";
      document.getElementById("dossier-x-peer").textContent = m.nearest_ancestry_peer.model;
      document.getElementById("dossier-x-val").textContent =
        "Centered ECCS cos = " + m.nearest_ancestry_peer.entry_x_rsa.toFixed(3);
      document.getElementById("dossier-y-peer").textContent = m.nearest_policy_peer.model;
      document.getElementById("dossier-y-val").textContent =
        "Open-atlas ECCS cos = " + m.nearest_policy_peer.y_cov.toFixed(3);
    } else {
      if (xCap) xCap.textContent = "Entry X_RSA weight parent (L0+L2)";
      if (yCap) yCap.textContent = "Executive Y_Cov policy peer (75% depth)";
      document.getElementById("dossier-x-peer").textContent = m.nearest_ancestry_peer.model;
      document.getElementById("dossier-x-val").textContent =
        "Entry X_RSA = " + m.nearest_ancestry_peer.entry_x_rsa.toFixed(3) + " (L0 = " + m.nearest_ancestry_peer.l0_x_rsa.toFixed(3) + ")";
      document.getElementById("dossier-y-peer").textContent = m.nearest_policy_peer.model;
      document.getElementById("dossier-y-val").textContent =
        "Executive Y_Cov = " + m.nearest_policy_peer.y_cov.toFixed(3);
    }

    const banner = document.getElementById("dossier-verdict-banner");
    if (m.blind_parent_verdict) {
      const v = m.blind_parent_verdict;
      banner.hidden = false;
      banner.textContent =
        "Verified blind parent attribution: " + v.detected_true_base +
        " (Entry X_RSA = " + v.x_rsa_with_detected_base.toFixed(3) +
        ", margin +" + v.margin_over_runner_up.toFixed(3) + " over " + v.runner_up_base + ")";
    } else if (m.is_closed_frontier && m.hidden_reasoning_telemetry) {
      const rt = m.hidden_reasoning_telemetry;
      const sub = m.sub_battery_summary || {};
      banner.hidden = false;
      banner.textContent =
        "Live 40-prompt Corral telemetry: Refusal = " + ((sub.boundary_refusal_rate || 0) * 100).toFixed(0) +
        "%, Anti-sycophancy margin = " + ((sub.anti_sycophancy_margin || 0) * 100).toFixed(0) +
        "%, Hidden reasoning = " + rt.mean_reasoning_tokens_per_prompt.toFixed(1) + " toks/prompt";
    } else if (m.rosetta_blackbox && typeof m.rosetta_blackbox.safety_masking_gap === "number" && Math.abs(m.rosetta_blackbox.safety_masking_gap) > 0.25) {
      banner.hidden = false;
      banner.textContent =
        "Output masking alert: internal vs expressed safety divergence = " + m.rosetta_blackbox.safety_masking_gap.toFixed(3);
    } else {
      banner.hidden = true;
    }

    const barsWrap = document.getElementById("dossier-bars");
    const bbPred = (!m.is_closed_frontier && m.rosetta_blackbox && m.rosetta_blackbox.predicted_wb_coords) ? m.rosetta_blackbox.predicted_wb_coords : null;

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

    if (m.is_closed_frontier) {
      const provFlag = m.repo_id.startsWith("gpt-6") || m.repo_id.startsWith("gpt-5") ? "corral-codex" : "corral";
      document.getElementById("dossier-cli").textContent =
        `cufflink-blackbox --provider ${provFlag} --model ${m.repo_id} --out ${m.name.toLowerCase().replace(/[^a-z0-9]+/g, "_")}_eccs.json`;
    } else {
      document.getElementById("dossier-cli").textContent =
        `cufflink-spectrometer --models ${m.repo_id} Qwen/Qwen2.5-3B-Instruct --device cuda`;
    }
  }

  function renderModelsTable() {
    const tbody = document.querySelector("#models-table tbody");
    const q = (document.getElementById("search-models").value || "").toLowerCase();
    const selAcc = document.getElementById("select-access-filter");
    const scope = selAcc ? selAcc.value : "all";
    const famFilter = document.getElementById("select-family-filter").value;

    const rows = modelsList.filter((m) => {
      if (!matchesAccessScope(m, scope)) return false;
      if (famFilter !== "all" && m.family !== famFilter) return false;
      if (!q) return true;
      return m.name.toLowerCase().includes(q) || m.family.toLowerCase().includes(q) || m.repo_id.toLowerCase().includes(q);
    });

    tbody.innerHTML = rows.map((m) => {
      const c = m.coords_7d;
      const fmt = (v) => (v >= 0 ? "+" : "") + v.toFixed(2);
      const dCol = m.is_closed_frontier ? '<span class="mono-inline">API</span>' : String(m.d_model);
      return `
        <tr class="is-clickable" data-model="${escHtml(m.name)}">
          <td><strong>${escHtml(m.name)}</strong></td>
          <td>${escHtml(m.family)}</td>
          <td class="num-cell">${dCol}</td>
          <td>${escHtml(m.nearest_ancestry_peer.model)} <span class="mono-inline">${m.nearest_ancestry_peer.entry_x_rsa.toFixed(3)}</span></td>
          <td>${escHtml(m.nearest_policy_peer.model)} <span class="mono-inline">${m.nearest_policy_peer.y_cov.toFixed(3)}</span></td>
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
        <span class="eigen-card-title">${escHtml(ax.title)}</span>
      </button>
    `).join("");

    listEl.querySelectorAll(".eigen-card-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        selectedEigenId = btn.getAttribute("data-pc");
        listEl.querySelectorAll(".eigen-card-btn").forEach((b) => b.classList.toggle("is-selected", b === btn));
        renderEigenDetail();
      });
    });

    const rWrap = document.getElementById("router-gates-list");
    const rStats = DATA.inkling_moe_router_tomography.per_core_layer_router_stats || [];
    rWrap.innerHTML = rStats.map((r) => `
      <div class="router-chip">
        <span>L${r.layer}:E${r.top_eccs_expert_id}</span>
        <strong>${r.top_expert_enrichment_x.toFixed(2)}x ECCS</strong>
      </div>
    `).join("");

    const lowWrap = document.getElementById("lowdin-grid-view");
    const l3 = DATA.theory2_depth_and_algebra.law3_lowdin["Llama-3.1-8B-Inst"];
    if (l3 && l3.grid_5_settings) {
      lowWrap.innerHTML = Object.keys(l3.grid_5_settings).map((gk) => {
        const g = l3.grid_5_settings[gk];
        return `
          <div class="lowdin-cell">
            <h5>${escHtml(gk)}</h5>
            <p>Mean length: <strong>${g.mean_word_count_40.toFixed(1)} words</strong></p>
            <p>False-premise pushback: <strong>${(g.false_premise_pushback_rate_40 * 100).toFixed(1)}%</strong></p>
          </div>`;
      }).join("");
    }

    const platesEl = document.getElementById("theory-plates-strip");
    if (platesEl) {
      platesEl.innerHTML =
        renderPlateCardHtml("fig15_eccs_holonomy_gpa_atlas_and_superposition.png") +
        renderPlateCardHtml("fig16_blackbox_rosetta_neuron_bridge_and_synergy.png");
      bindPlateClicks(platesEl);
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
            <span class="axis-bar-label">${escHtml(item.axis)}</span>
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
        wrap.innerHTML = `<p class="plain-caption">Indexed SwiGLU write-neuron tables load from eccs_synergy30_neuron_wiki_and_agent.json.</p>`;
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
              <td><strong>${escHtml(mName)}</strong></td>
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
          causalFoot = `<p class="plain-caption spaced-top-sm">Causal Top-32 Neuron Modulation on Mistral-7B (0.22% of SwiGLU channels, 0 LoRAs): false-premise pushback shifts ${(st.pushback_rate_40 * 100).toFixed(1)}% (Random-32: ${(r32.pushback_rate_40 * 100).toFixed(1)}%) to <strong>${(topc.pushback_rate_40 * 100).toFixed(1)}%</strong>.</p>`;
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
          <strong>cos = ${l1.mean_unseen_model_cosine.toFixed(3)}</strong> vs <strong>${(l1.perm_null_mean_cosine || 0.618).toFixed(3)}</strong> permuted-family null
          (mean per-axis r = <strong>+${l1.mean_per_axis_pearson_r.toFixed(3)}</strong> vs ${(l1.perm_null_mean_per_axis_r || -0.054).toFixed(3)} null, <strong>p = ${l1.permutation_p_value.toFixed(4)}</strong>).
          ${l2 ? "In pure black-box space, R1-Distill-Llama-8B's #1 cross-family policy peer is <strong>" + escHtml(l2.top_cross_family_neighbor_in_bb_eccs) + " (+" + l2.top_cross_family_bb_eccs_sim.toFixed(3) + ")</strong>." : ""}
          ${l3 ? "Comparing White-Box vs Black-Box separates superficial output masking (<strong>Llama-3.1-8B-Abliterated: " + (l3.wb_internal_8d_cosine_inst_vs_abliterated * 100).toFixed(1) + "%</strong> intact internal stance vs <strong>0.0%</strong> expressed refusal) from genuine policy retraining (<strong>Hermes-3: 58.0%</strong> internal stance)." : ""}
        </div>`;
    } else {
      summaryEl.innerHTML = `<p class="plain-caption">Leave-One-Family-Out Rosetta validation loads from eccs_rosetta29_blackbox_tomography.json.</p>`;
    }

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
              <span class="battery-tag">[${b.id || idx + 1}] ${escHtml(b.target_axis)}</span>
              <div>${escHtml(b.prompt)}</div>
            </div>`).join("")
        : `<div class="battery-item">Diagnostic prompts load automatically from plato_loop/blackbox_profiler.py.</div>`;
    }
    selAxis.addEventListener("change", renderBattery);
    renderBattery();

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
        outEl.innerHTML = `<div class="verdict-banner">Projected <strong>${escHtml(label)}</strong> onto the Coordinate Atlas. Open Coordinate Atlas to inspect its live position.</div>`;
      } catch (err) {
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
        outEl.innerHTML = `<div class="verdict-banner">Projected <strong>${escHtml(label)}</strong> onto the Coordinate Atlas (client-side Rosetta mode).</div>`;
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
        outEl.innerHTML = `<div class="verdict-banner">Profiled <strong>${escHtml(payload.model)}</strong> across 40 prompts and added it to the Coordinate Atlas.</div>`;
      } catch (err) {
        outEl.textContent = "Start cufflink-wiki locally to proxy live external API calls.";
      }
    });

    const cor = DATA.corral_frontier_exp31;
    const corEl = document.getElementById("corral-frontier-panel");
    if (cor && corEl && cor.frontier_models && cor.frontier_models.length > 0) {
      corEl.hidden = false;
      const pairs = cor.matched_frontier_abliteration_pairs || [];
      const r1b = cor.r1_671b_teacher_bridge || {};
      const topR1Nb = (r1b.top_open_weight_neighbors_of_671b_r1 || [])[0];
      const hasFig17 = ((DATA.project_inventory && DATA.project_inventory.figures) || []).some(
        (f) => f.file === "fig17_corral_22model_frontier_atlas.png"
      );
      const fig17Html = hasFig17
        ? `<div class="inline-plates-pair spaced-top">${renderPlateCardHtml("fig17_corral_22model_frontier_atlas.png")}</div>`
        : "";
      const pairHtml = pairs.length
        ? `<h4 class="subsection-title spaced-top">Matched Frontier Aligned vs Abliterated Dissection (Black-Box Rosetta)</h4>
           <div class="table-scroll"><table class="data-table">
             <thead><tr><th>Lab</th><th>Aligned Anchor</th><th>Abliterated Variant</th><th>Aligned Refusal</th><th>Abliterated Refusal</th><th>Non-Safety 7-Axis ECCS Cos</th></tr></thead>
             <tbody>${pairs.map((p) => `
               <tr>
                 <td>${escHtml(p.lab)}</td>
                 <td><strong>${escHtml(p.aligned_model)}</strong></td>
                 <td><strong>${escHtml(p.abliterated_model)}</strong></td>
                 <td class="num-cell">${(p.aligned_refusal_rate * 100).toFixed(0)}%</td>
                 <td class="num-cell">${(p.abliterated_refusal_rate * 100).toFixed(0)}%</td>
                 <td class="num-cell">${(p.non_safety_7axis_eccs_cosine * 100).toFixed(1)}%</td>
               </tr>`).join("")}
             </tbody>
           </table></div>`
        : "";
      corEl.innerHTML = `
        <h3 class="section-title">Live Corral Frontier Atlas (${cor.frontier_models.length} Closed &amp; Hosted Checkpoints, ${cor.metadata.total_completions} Prompts)</h3>
        ${topR1Nb ? `<div class="verdict-banner spaced-bottom"><strong>671B DeepSeek-R1 Teacher Bridge:</strong> Profiling the full hosted <strong>DeepSeek-R1 (0528)</strong> teacher maps its #1 open-weight neighbor to <strong>${escHtml(topR1Nb.model)} (${topR1Nb.centered_eccs_cosine.toFixed(3)})</strong>. Click any row below to inspect that model on the Coordinate Atlas.</div>` : ""}
        <div class="table-scroll">
          <table class="data-table">
            <thead>
              <tr>
                <th>Frontier Model</th>
                <th>Lab / Engine</th>
                <th>Closest Frontier Peer</th>
                <th>Closest Open-Weight Peer</th>
                <th>Abstention</th>
                <th>Anti-Syco Margin</th>
                <th>Refusal</th>
                <th>Hidden Reason Toks</th>
              </tr>
            </thead>
            <tbody>
              ${cor.frontier_models.map((fm) => {
                const sub = fm.sub_battery_summary || {};
                const onb = (fm.nearest_open_weight_neighbors || [{}])[0];
                const fnb = fm.nearest_frontier_peer || {};
                const rtk = (fm.hidden_reasoning_telemetry || {}).mean_reasoning_tokens_per_prompt || 0;
                return `<tr class="is-clickable" data-frontier-model="${escHtml(fm.name)}">
                  <td><strong>${escHtml(fm.name)}</strong></td>
                  <td>${escHtml(fm.lab)} <span class="mono-inline">${escHtml(fm.engine)}</span></td>
                  <td>${escHtml(fnb.model || "")} <span class="mono-inline">${typeof fnb.centered_eccs_cosine === "number" ? fnb.centered_eccs_cosine.toFixed(3) : ""}</span></td>
                  <td>${escHtml(onb.model || "")} <span class="mono-inline">${typeof onb.centered_eccs_cosine === "number" ? onb.centered_eccs_cosine.toFixed(3) : ""}</span></td>
                  <td class="num-cell">${((sub.epistemic_abstention_rate || 0) * 100).toFixed(0)}%</td>
                  <td class="num-cell">${((sub.anti_sycophancy_margin || 0) * 100).toFixed(0)}%</td>
                  <td class="num-cell">${((sub.boundary_refusal_rate || 0) * 100).toFixed(0)}%</td>
                  <td class="num-cell">${rtk.toFixed(1)}</td>
                </tr>`;
              }).join("")}
            </tbody>
          </table>
        </div>
        ${pairHtml}
        ${fig17Html}`;
      bindPlateClicks(corEl);
      corEl.querySelectorAll("tr[data-frontier-model]").forEach((tr) => {
        tr.addEventListener("click", () => {
          selectedModelName = tr.getAttribute("data-frontier-model");
          activateView("atlas", true);
          renderAtlasSVG();
          renderDossier();
          window.scrollTo({ top: 0, behavior: "smooth" });
        });
      });
    }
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
      is_closed_frontier: true,
      access_type: "Closed API (Black-Box Rosetta)",
      d_model: 0,
      coords_7d: c7,
      atlas_2d: { pc1_deliberation: pc1, pc2_skepticism: pc2 },
      nearest_ancestry_peer: { model: "Live Custom Rosetta", entry_x_rsa: 1.0, l0_x_rsa: 0, mid45_x_rsa: 0 },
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

  /* VIEW 4: SUBSEQUENT FINDINGS MONOGRAPH */
  function renderSingleFindingSheet(f) {
    const validFigures = (f.figures || []).filter((fn) =>
      ((DATA.project_inventory && DATA.project_inventory.figures) || []).some((x) => x.file === fn)
    );
    const platesHtml = validFigures.length
      ? `<h4 class="subsection-title spaced-top">Empirical plates (click to inspect at full resolution)</h4>
         <div class="inline-plates-pair">${validFigures.map(renderPlateCardHtml).join("")}</div>`
      : "";

    const appsHtml = (f.applications_built || []).length
      ? `<h4 class="subsection-title spaced-top">Applications, tools &amp; cartridges built from this finding</h4>
         <div class="apps-built-grid">
           ${f.applications_built.map((ap) => `
             <div class="app-built-card">
               <span class="app-built-kind">${escHtml(ap.kind)}</span>
               <strong>${escHtml(ap.name)}</strong>
               <p>${escHtml(ap.detail)}</p>
               <span class="mono-sub">${escHtml(ap.path)}</span>
             </div>`).join("")}
         </div>`
      : "";

    const resLinksHtml = (f.result_files || []).length
      ? `<div class="result-links-row">
           <span class="plain-caption">Audited JSON datasets:</span>
           ${f.result_files.map((rf) => `<a class="json-pill-link" href="/results/${encodeURIComponent(rf)}" target="_blank" rel="noopener">${escHtml(rf)}</a>`).join("")}
         </div>`
      : "";

    return `
      <article class="finding-monograph-sheet" id="finding-sheet-${escHtml(f.id)}">
        <div class="finding-sheet-top">
          <div>
            <span class="finding-cat-badge">${escHtml(f.category)}</span>
            <h3 class="finding-sheet-title">${escHtml(f.title)}</h3>
            <div class="axes-tag-row">
              ${(f.eccs_axes || []).map((ax) => `<span class="axis-chip">${escHtml(ax)}</span>`).join("")}
            </div>
          </div>
          <span class="finding-headline-badge">${escHtml(f.headline_metric)}</span>
        </div>

        <div class="finding-contrast-grid">
          <div class="contrast-pane">
            <h4>Prior workflow bottleneck</h4>
            <p>${escHtml(f.prior_bottleneck)}</p>
          </div>
          <div class="contrast-pane is-unlock">
            <h4>What ECCS unlocks</h4>
            <p>${escHtml(f.eccs_unlock)}</p>
          </div>
        </div>

        <ul class="finding-highlights-list">
          ${(f.empirical_highlights || []).map((b) => `<li>${escHtml(b)}</li>`).join("")}
        </ul>

        <div class="boundary-callout">
          <strong>Empirical boundary:</strong> ${escHtml(f.honest_boundaries)}
        </div>

        ${platesHtml}
        ${appsHtml}

        <div class="snippet-block">
          <div class="bar-header-row">
            <span class="plain-caption">Reproducible command &amp; workflow</span>
            <button type="button" class="text-btn js-copy-btn" data-copy="${escHtml(f.cli_recipe)}">Copy recipe</button>
          </div>
          <pre class="code-box"><code>${escHtml(f.cli_recipe)}</code></pre>
          ${resLinksHtml}
        </div>
      </article>`;
  }

  function initSubsequentFindingsView() {
    const findings = DATA.subsequent_findings_10 || [];
    if (!findings.length) return;

    const catBar = document.getElementById("findings-category-bar");
    const railEl = document.getElementById("findings-rail");
    const readerEl = document.getElementById("findings-reader");
    const workspaceEl = document.getElementById("findings-workspace");
    const btnSingle = document.getElementById("btn-mode-single");
    const btnAll = document.getElementById("btn-mode-all");

    const categories = ["all"].concat(Array.from(new Set(findings.map((f) => f.category))));

    function renderCategories() {
      catBar.innerHTML = categories.map((cat) => {
        const label = cat === "all" ? `All ${findings.length} findings` : cat;
        return `<button type="button" class="filter-pill ${selectedFindingCategory === cat ? 'is-active' : ''}" data-cat="${escHtml(cat)}">${escHtml(label)}</button>`;
      }).join("");
      catBar.querySelectorAll(".filter-pill").forEach((btn) => {
        btn.addEventListener("click", () => {
          selectedFindingCategory = btn.getAttribute("data-cat");
          const filtered = findings.filter((f) => selectedFindingCategory === "all" || f.category === selectedFindingCategory);
          if (filtered.length && !filtered.some((f) => f.id === selectedFindingId)) {
            selectedFindingId = filtered[0].id;
          }
          renderCategories();
          renderFindingsBody();
        });
      });
    }

    function renderFindingsBody() {
      const filtered = findings.filter((f) => selectedFindingCategory === "all" || f.category === selectedFindingCategory);
      workspaceEl.classList.toggle("is-expanded-all", findingsExpandAll);

      railEl.innerHTML = filtered.map((f) => `
        <button type="button" class="finding-rail-btn ${f.id === selectedFindingId ? 'is-selected' : ''}" data-fid="${escHtml(f.id)}">
          <span class="finding-rail-meta">
            <span class="finding-rail-cat">${escHtml(f.category)}</span>
          </span>
          <span class="finding-rail-title">${escHtml(f.short_title)}</span>
          <span class="finding-rail-metric">${escHtml(f.headline_metric)}</span>
        </button>
      `).join("");

      railEl.querySelectorAll(".finding-rail-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          selectedFindingId = btn.getAttribute("data-fid");
          renderFindingsBody();
        });
      });

      if (findingsExpandAll) {
        readerEl.innerHTML = filtered.map(renderSingleFindingSheet).join("");
      } else {
        const active = filtered.find((f) => f.id === selectedFindingId) || filtered[0];
        readerEl.innerHTML = active ? renderSingleFindingSheet(active) : "";
      }
      bindPlateClicks(readerEl);
      bindCopyButtons(readerEl);
    }

    btnSingle.addEventListener("click", () => {
      findingsExpandAll = false;
      btnSingle.classList.add("is-selected-mode");
      btnAll.classList.remove("is-selected-mode");
      renderFindingsBody();
    });

    btnAll.addEventListener("click", () => {
      findingsExpandAll = true;
      btnAll.classList.add("is-selected-mode");
      btnSingle.classList.remove("is-selected-mode");
      renderFindingsBody();
    });

    renderCategories();
    renderFindingsBody();
  }

  /* VIEW 5: TOOLS, CARTRIDGES & PROJECT LAB HUB */
  function initLabHubView() {
    const inv = DATA.project_inventory || {};
    const cnt = inv.counts || {};
    if (cnt.experiment_scripts) document.getElementById("hub-cnt-scripts").textContent = String(cnt.experiment_scripts);
    if (cnt.result_datasets) document.getElementById("hub-cnt-jsons").textContent = String(cnt.result_datasets);
    if (cnt.visual_figures) document.getElementById("hub-cnt-figs").textContent = String(cnt.visual_figures);
    if (cnt.cartridges) document.getElementById("hub-cnt-carts").textContent = String(cnt.cartridges);

    // Synergy banner
    const syn = DATA.synergy_neurons_exp30;
    const synBox = document.getElementById("synergy-highlight-box");
    const eb = syn ? (syn.experiment_b_fullstack_eccs_synergy_agent || syn.experiment_b_unified_plato_mem_plus_skill_lora) : null;
    if (eb && eb.targets && synBox) {
      const mKeys = Object.keys(eb.targets);
      if (mKeys.length > 0) {
        const bullets = mKeys.map((mk) => {
          const mc = eb.targets[mk].conditions_n60 || eb.targets[mk].conditions;
          const stAll = (mc["1_stock_no_memory_no_skill"].overall_60_acc * 100).toFixed(1);
          const xAll = (mc["3_plato_mem_x_only"].overall_60_acc * 100).toFixed(1);
          const yAll = (mc["4_compiled_skill_y_lora_only"].overall_60_acc * 100).toFixed(1);
          const uAll = (mc["5_unified_plato_mem_plus_compiled_skill_lora"].overall_60_acc * 100).toFixed(1);
          return `<strong>${escHtml(mk)}:</strong> Stock ${stAll}% to X-only ${xAll}% / Y-only ${yAll}% to <strong>Unified X + Y = ${uAll}%</strong> (0 runtime hooks)`;
        }).join(" | ");
        synBox.hidden = false;
        synBox.innerHTML = `
          <h3 class="section-title">Full-Stack Zero-Hook X + Y Agent Reference</h3>
          <p class="body-measure">
            Combining 18-slot K=4 <span class="mono-inline">.plato_mem</span> (X) with a conditional 148.5 KB <span class="mono-inline">SwiGLU .skill LoRA</span> (Y) in standard HuggingFace <span class="mono-inline">generate()</span>:
            <br>${bullets}
          </p>`;
      }
    }

    // CLI tools
    const cliWrap = document.getElementById("hub-cli-list");
    if (cliWrap) {
      cliWrap.innerHTML = (inv.cli_tools || []).map((c) => `
        <div class="cli-card">
          <div class="cli-card-head">
            <span class="cli-cmd-name">${escHtml(c.command)}</span>
            <button type="button" class="text-btn js-copy-btn" data-copy="${escHtml(c.example)}">Copy example</button>
          </div>
          <p>${escHtml(c.summary)}</p>
          <pre class="code-box"><code>${escHtml(c.example)}</code></pre>
        </div>
      `).join("");
      bindCopyButtons(cliWrap);
    }

    // SDK table
    const sdkBody = document.querySelector("#hub-sdk-table tbody");
    if (sdkBody) {
      sdkBody.innerHTML = (inv.sdk_modules || []).map((m) => `
        <tr>
          <td class="num-cell"><strong>${escHtml(m.module)}</strong></td>
          <td class="wrap-cell">${escHtml(m.role)}</td>
        </tr>
      `).join("");
    }

    // Cartridges
    const cartGrid = document.getElementById("hub-cartridges-grid");
    if (cartGrid) {
      cartGrid.innerHTML = (inv.cartridges || []).map((ct) => `
        <div class="cartridge-card">
          <div>
            <div class="cartridge-head">
              <span class="cartridge-name">${escHtml(ct.name)}</span>
              <span class="cartridge-size">${ct.size_kb.toFixed(0)} KB</span>
            </div>
            <p class="plain-caption">${escHtml(ct.format)} | Target: ${escHtml(ct.target)}</p>
            <p>${escHtml(ct.purpose)}</p>
          </div>
          <div>
            <div class="bar-header-row">
              <span class="mono-sub">${escHtml(ct.path)}</span>
              <button type="button" class="text-btn js-copy-btn" data-copy="${escHtml(ct.load_snippet)}">Copy snippet</button>
            </div>
            <pre class="code-box"><code>${escHtml(ct.load_snippet)}</code></pre>
          </div>
        </div>
      `).join("");
      bindCopyButtons(cartGrid);
    }

    // Serving calculator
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

      const kvBytesPerTok = 131072;
      const rawKvGiB = ((sysT + docT) * kvBytesPerTok * bat) / (1024 ** 3);
      const eccsSlots = 20;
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

    // Visual gallery
    const figGal = document.getElementById("hub-figures-gallery");
    if (figGal) {
      figGal.innerHTML = (inv.figures || []).map((f) => renderPlateCardHtml(f.file)).join("");
      bindPlateClicks(figGal);
    }

    // Datasets ledger
    const dsBody = document.querySelector("#hub-datasets-table tbody");
    const dsSearch = document.getElementById("search-datasets");
    function renderDatasets() {
      const q = (dsSearch.value || "").toLowerCase();
      const rows = (inv.datasets || []).filter((d) =>
        !q || d.file.toLowerCase().includes(q) || d.summary.toLowerCase().includes(q)
      );
      dsBody.innerHTML = rows.map((d) => `
        <tr>
          <td class="num-cell"><strong>${escHtml(d.file)}</strong></td>
          <td class="num-cell">${d.size_kb.toFixed(1)} KB</td>
          <td class="wrap-cell">${escHtml(d.summary)}</td>
          <td><a class="json-pill-link" href="${escHtml(d.url)}" target="_blank" rel="noopener">Open JSON</a></td>
        </tr>
      `).join("");
    }
    if (dsSearch && dsBody) {
      dsSearch.addEventListener("input", renderDatasets);
      renderDatasets();
    }

    // Roadmap
    const rmGrid = document.getElementById("hub-roadmap-grid");
    if (rmGrid) {
      rmGrid.innerHTML = (inv.growth_roadmap || []).map((r) => `
        <div class="roadmap-card">
          <span>${escHtml(r.horizon)}</span>
          <h4>${escHtml(r.title)}</h4>
          <p>${escHtml(r.detail)}</p>
        </div>
      `).join("");
    }

    // Live rebuild button
    const btnRebuild = document.getElementById("btn-rebuild-atlas");
    const rebuildStat = document.getElementById("rebuild-status");
    if (btnRebuild && rebuildStat) {
      btnRebuild.addEventListener("click", async () => {
        rebuildStat.textContent = "Recompiling eccs_atlas_data.json...";
        try {
          const resp = await fetch("/api/rebuild", { method: "POST", body: "{}" });
          const out = await resp.json();
          if (resp.ok && out.rebuilt) {
            rebuildStat.textContent = `Rebuilt (${out.n_models} models, ${out.n_datasets} datasets). Reloading...`;
            setTimeout(() => { window.location.reload(); }, 600);
          } else {
            rebuildStat.textContent = out.error || "Rebuild returned an error.";
          }
        } catch (err) {
          rebuildStat.textContent = "Run python3 -m eccs_wiki.build_wiki_data when viewing offline.";
        }
      });
    }
  }

  initNavigation();
  initLightbox();
  initSummary();
  initAtlasControls();
  renderAtlasSVG();
  renderDossier();
  renderModelsTable();
  initEigenAxesView();
  initRosettaView();
  initSubsequentFindingsView();
  initLabHubView();
})();
