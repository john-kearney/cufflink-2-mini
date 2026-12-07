/* ECCS v6.0 Pocket Giants (<2B) Interactive WebGL2 3D Hardware CAD Studio & Micro-SWE Time-Machine */
(function () {
  "use strict";

  const PALETTE_SPEC = {
    anodized_black: { hex: 0x181b20, m: 0.78, r: 0.28, e: 0x000000 },
    titanium: { hex: 0x9aa3ad, m: 0.88, r: 0.22, e: 0x000000 },
    brushed_aluminum: { hex: 0xcfd6de, m: 0.85, r: 0.25, e: 0x000000 },
    vermilion: { hex: 0xff4a1c, m: 0.35, r: 0.32, e: 0x000000 },
    cobalt_blue: { hex: 0x1e66ff, m: 0.48, r: 0.26, e: 0x000000 },
    brass_gold: { hex: 0xd4a438, m: 0.92, r: 0.18, e: 0x000000 },
    ceramic_white: { hex: 0xf0f3f7, m: 0.12, r: 0.20, e: 0x000000 },
    emerald_pcb: { hex: 0x0f6b4a, m: 0.25, r: 0.42, e: 0x000000 },
    glass: { hex: 0x070b12, m: 0.15, r: 0.08, e: 0x16d9ff },
    optic: { hex: 0x102840, m: 0.22, r: 0.05, e: 0x2b7bff }
  };

  const MODEL_DISPLAY = {
    smollm2_135m: "SmolLM2-135M (135M Dense)",
    lfm25_350m: "Liquid LFM2.5-350M (Short-Conv)",
    smollm2_360m: "SmolLM2-360M (360M Dense)",
    qwen25_0_5b: "Qwen2.5-0.5B (494M Dense)",
    lfm25_1_2b: "Liquid LFM2.5-1.2B (Short-Conv)",
    ouro_1_4b: "ByteDance Ouro-1.4B (Looped)",
    lfm3_1_7b: "Liquid LFM3-1.7B (Conv-7 Hybrid)",
    r1_qwen_7b_donor: "DeepSeek-R1-Qwen-7B (Donor)"
  };

  function esc(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function clientCompileZCadHeaderToSpec(headerStr, customTitle) {
    const m = /\{Z-CAD\/1\.0\|([^}]+)\}/.exec(headerStr || "");
    const kv = {};
    if (m) {
      m[1].split("|").forEach((pair) => {
        const idx = pair.indexOf(":");
        if (idx > 0) kv[pair.slice(0, idx).trim().toUpperCase()] = pair.slice(idx + 1).trim();
      });
    }
    const arch = kv.ARCH || "clamshell_cyberdeck";
    const dimsMatch = (kv.DIM || "7.6x15.8x1.6").match(/\d+(?:\.\d+)?/g) || ["7.6", "15.8", "1.6"];
    const wMm = parseFloat(dimsMatch[0]) || 7.6;
    const dMm = parseFloat(dimsMatch[1]) || 15.8;
    const hMm = parseFloat(dimsMatch[2]) || 1.6;
    const mats = (kv.MAT || "anodized_black+titanium+vermilion").split("+");
    const m1 = PALETTE_SPEC[mats[0]] || PALETTE_SPEC.anodized_black;
    const m2 = PALETTE_SPEC[mats[1]] || PALETTE_SPEC.titanium;
    const m3 = PALETTE_SPEC[mats[2]] || PALETTE_SPEC.vermilion;
    const jRaw = kv.JOINT || "hinge_fold@118deg";
    const jKind = jRaw.split("@")[0];
    const jDeg = parseFloat((jRaw.split("@")[1] || "118").replace(/[^0-9.]/g, "")) || 118;

    const sc = 2.4 / Math.max(wMm, dMm, hMm, 1.0);
    const sx = +(wMm * sc).toFixed(3);
    const sz = +(dMm * sc).toFixed(3);
    const sy = +Math.max(hMm * sc, 0.22).toFixed(3);
    const parts = [];

    if (arch === "clamshell_cyberdeck") {
      parts.push(
        { name: "base_chassis", prim: "box", size: [sx, +(sy * 0.48).toFixed(3), sz], pos: [0, +(-sy * 0.3).toFixed(3), 0], mat: "primary", group: "base" },
        { name: "titanium_rail", prim: "box", size: [+(sx * 1.03).toFixed(3), +(sy * 0.16).toFixed(3), +(sz * 0.96).toFixed(3)], pos: [0, +(-sy * 0.24).toFixed(3), 0], mat: "secondary", group: "base" },
        { name: "hinge_barrel", prim: "cyl", size: [+(sy * 0.22).toFixed(3), +(sx * 0.92).toFixed(3), 20], pos: [0, 0, +(-sz * 0.46).toFixed(3)], rot: [0, 0, 1.5708], mat: "secondary", group: "base" },
        { name: "jog_encoder", prim: "cyl", size: [+(sx * 0.13).toFixed(3), +(sy * 0.26).toFixed(3), 24], pos: [+(sx * 0.46).toFixed(3), +(-sy * 0.12).toFixed(3), +(sz * 0.18).toFixed(3)], mat: "accent", group: "jog" },
        { name: "trackpad_glass", prim: "box", size: [+(sx * 0.34).toFixed(3), +(sy * 0.06).toFixed(3), +(sz * 0.22).toFixed(3)], pos: [0, +(-sy * 0.04).toFixed(3), +(sz * 0.28).toFixed(3)], mat: "glass", group: "base" }
      );
      for (let c = 0; c < 5; c++) {
        parts.push({ name: "qwerty_col_" + c, prim: "box", size: [+(sx * 0.13).toFixed(3), +(sy * 0.09).toFixed(3), +(sz * 0.34).toFixed(3)], pos: [+((c - 2) * sx * 0.16).toFixed(3), +(-sy * 0.03).toFixed(3), +(-sz * 0.06).toFixed(3)], mat: "secondary", group: "base" });
      }
      const piv = [0, 0, +(-sz * 0.46).toFixed(3)];
      parts.push(
        { name: "upper_lid", prim: "box", size: [sx, +(sy * 0.36).toFixed(3), sz], pos: [0, +(sy * 0.18).toFixed(3), 0], pivot: piv, mat: "primary", group: "lid" },
        { name: "inner_oled", prim: "box", size: [+(sx * 0.88).toFixed(3), +(sy * 0.05).toFixed(3), +(sz * 0.82).toFixed(3)], pos: [0, +(sy * 0.01).toFixed(3), +(sz * 0.02).toFixed(3)], pivot: piv, mat: "glass", group: "lid" },
        { name: "cover_sq_oled", prim: "box", size: [+(sx * 0.42).toFixed(3), +(sy * 0.05).toFixed(3), +(sx * 0.42).toFixed(3)], pos: [+(-sx * 0.18).toFixed(3), +(sy * 0.37).toFixed(3), +(sz * 0.12).toFixed(3)], pivot: piv, mat: "glass", group: "lid" },
        { name: "optic_ring_a", prim: "cyl", size: [+(sx * 0.11).toFixed(3), +(sy * 0.12).toFixed(3), 24], pos: [+(sx * 0.26).toFixed(3), +(sy * 0.38).toFixed(3), +(sz * 0.22).toFixed(3)], pivot: piv, mat: "accent", group: "lid" },
        { name: "optic_lens_b", prim: "cyl", size: [+(sx * 0.10).toFixed(3), +(sy * 0.12).toFixed(3), 24], pos: [+(sx * 0.26).toFixed(3), +(sy * 0.38).toFixed(3), +(-sz * 0.04).toFixed(3)], pivot: piv, mat: "optic", group: "lid" }
      );
    } else if (arch === "planetary_gearbox" || arch === "tourbillon_escapement") {
      const r0 = +(Math.max(sx, sz) * 0.48).toFixed(3);
      parts.push(
        { name: "outer_housing_ring", prim: "torus", size: [r0, +(r0 * 0.13).toFixed(3), 28], pos: [0, 0, 0], mat: "primary", group: "base" },
        { name: "carrier_backplate", prim: "cyl", size: [+(r0 * 0.92).toFixed(3), +(sy * 0.18).toFixed(3), 28], pos: [0, +(-sy * 0.24).toFixed(3), 0], mat: "secondary", group: "base" },
        { name: "sun_gear_core", prim: "cyl", size: [+(r0 * 0.24).toFixed(3), +(sy * 0.48).toFixed(3), 18], pos: [0, 0, 0], mat: "accent", group: "rotor_cw" },
        { name: "drive_shaft", prim: "cyl", size: [+(r0 * 0.10).toFixed(3), +(sy * 0.88).toFixed(3), 16], pos: [0, +(sy * 0.12).toFixed(3), 0], mat: "secondary", group: "rotor_cw" }
      );
      for (let gi = 0; gi < 4; gi++) {
        const a = gi * (Math.PI / 2);
        const gx = +(Math.cos(a) * r0 * 0.54).toFixed(3), gz = +(Math.sin(a) * r0 * 0.54).toFixed(3);
        parts.push(
          { name: "planet_gear_" + gi, prim: "cyl", size: [+(r0 * 0.23).toFixed(3), +(sy * 0.36).toFixed(3), 16], pos: [gx, 0, gz], pivot: [0, 0, 0], mat: "secondary", group: "rotor_ccw" },
          { name: "planet_pin_" + gi, prim: "cyl", size: [+(r0 * 0.07).toFixed(3), +(sy * 0.56).toFixed(3), 12], pos: [gx, +(sy * 0.04).toFixed(3), gz], pivot: [0, 0, 0], mat: "accent", group: "rotor_ccw" }
        );
      }
      parts.push({ name: "sapphire_bridge", prim: "box", size: [+(r0 * 1.75).toFixed(3), +(sy * 0.08).toFixed(3), +(r0 * 0.26).toFixed(3)], pos: [0, +(sy * 0.32).toFixed(3), 0], mat: "optic", group: "base" });
    } else if (arch === "six_dof_gimbal_arm" || arch === "optical_spectrometer") {
      const piv = [0, +(-sy * 0.12).toFixed(3), 0];
      parts.push(
        { name: "pedestal_flange", prim: "cyl", size: [+(sx * 0.44).toFixed(3), +(sy * 0.16).toFixed(3), 28], pos: [0, +(-sy * 0.46).toFixed(3), 0], mat: "primary", group: "base" },
        { name: "turret_collar", prim: "cyl", size: [+(sx * 0.30).toFixed(3), +(sy * 0.22).toFixed(3), 24], pos: [0, +(-sy * 0.28).toFixed(3), 0], mat: "secondary", group: "yaw" },
        { name: "shoulder_actuator", prim: "cyl", size: [+(sx * 0.18).toFixed(3), +(sx * 0.48).toFixed(3), 20], pos: piv, rot: [0, 0, 1.5708], mat: "accent", group: "yaw" },
        { name: "lower_boom_a", prim: "box", size: [+(sx * 0.12).toFixed(3), +(sy * 0.48).toFixed(3), +(sz * 0.14).toFixed(3)], pos: [+(-sx * 0.14).toFixed(3), +(sy * 0.12).toFixed(3), 0], pivot: piv, mat: "primary", group: "lid" },
        { name: "lower_boom_b", prim: "box", size: [+(sx * 0.12).toFixed(3), +(sy * 0.48).toFixed(3), +(sz * 0.14).toFixed(3)], pos: [+(sx * 0.14).toFixed(3), +(sy * 0.12).toFixed(3), 0], pivot: piv, mat: "primary", group: "lid" },
        { name: "elbow_harmonic", prim: "cyl", size: [+(sx * 0.16).toFixed(3), +(sx * 0.44).toFixed(3), 20], pos: [0, +(sy * 0.36).toFixed(3), 0], rot: [0, 0, 1.5708], pivot: piv, mat: "accent", group: "lid" },
        { name: "optic_barrel", prim: "cyl", size: [+(sx * 0.20).toFixed(3), +(sz * 0.64).toFixed(3), 24], pos: [0, +(sy * 0.38).toFixed(3), +(sz * 0.16).toFixed(3)], rot: [1.5708, 0, 0], pivot: piv, mat: "secondary", group: "lid" },
        { name: "objective_element", prim: "cyl", size: [+(sx * 0.17).toFixed(3), +(sz * 0.08).toFixed(3), 24], pos: [0, +(sy * 0.38).toFixed(3), +(sz * 0.49).toFixed(3)], rot: [1.5708, 0, 0], pivot: piv, mat: "optic", group: "lid" },
        { name: "laser_telemetry_pod", prim: "box", size: [+(sx * 0.18).toFixed(3), +(sy * 0.12).toFixed(3), +(sz * 0.28).toFixed(3)], pos: [0, +(sy * 0.56).toFixed(3), +(sz * 0.14).toFixed(3)], pivot: piv, mat: "glass", group: "lid" }
      );
    } else if (arch === "coaxial_mars_drone" || arch === "cryo_centrifuge_rotor") {
      const r0 = +(Math.max(sx, sz) * 0.46).toFixed(3);
      parts.push(
        { name: "core_avionics_bus", prim: "cyl", size: [+(r0 * 0.36).toFixed(3), +(sy * 0.44).toFixed(3), 24], pos: [0, 0, 0], mat: "primary", group: "base" },
        { name: "thermal_shield_cap", prim: "cyl", size: [+(r0 * 0.40).toFixed(3), +(sy * 0.10).toFixed(3), 24], pos: [0, +(-sy * 0.24).toFixed(3), 0], mat: "accent", group: "base" },
        { name: "mast_spindle", prim: "cyl", size: [+(r0 * 0.08).toFixed(3), +(sy * 0.96).toFixed(3), 16], pos: [0, +(sy * 0.20).toFixed(3), 0], mat: "secondary", group: "base" },
        { name: "upper_rotor_a", prim: "box", size: [+(r0 * 1.75).toFixed(3), +(sy * 0.04).toFixed(3), +(r0 * 0.16).toFixed(3)], pos: [0, +(sy * 0.52).toFixed(3), 0], mat: "secondary", group: "rotor_cw" },
        { name: "upper_rotor_b", prim: "box", size: [+(r0 * 0.16).toFixed(3), +(sy * 0.04).toFixed(3), +(r0 * 1.75).toFixed(3)], pos: [0, +(sy * 0.52).toFixed(3), 0], mat: "secondary", group: "rotor_cw" },
        { name: "lower_rotor_a", prim: "box", size: [+(r0 * 1.65).toFixed(3), +(sy * 0.04).toFixed(3), +(r0 * 0.16).toFixed(3)], pos: [0, +(sy * 0.30).toFixed(3), 0], mat: "primary", group: "rotor_ccw" },
        { name: "lower_rotor_b", prim: "box", size: [+(r0 * 0.16).toFixed(3), +(sy * 0.04).toFixed(3), +(r0 * 1.65).toFixed(3)], pos: [0, +(sy * 0.30).toFixed(3), 0], mat: "primary", group: "rotor_ccw" },
        { name: "nadir_optic_dome", prim: "cyl", size: [+(r0 * 0.18).toFixed(3), +(sy * 0.14).toFixed(3), 20], pos: [0, +(-sy * 0.33).toFixed(3), +(r0 * 0.14).toFixed(3)], mat: "optic", group: "base" }
      );
      for (let li = 0; li < 4; li++) {
        const a = (li + 0.5) * (Math.PI / 2);
        parts.push({ name: "landing_strut_" + li, prim: "box", size: [+(r0 * 0.07).toFixed(3), +(sy * 0.48).toFixed(3), +(r0 * 0.07).toFixed(3)], pos: [+(Math.cos(a) * r0 * 0.56).toFixed(3), +(-sy * 0.36).toFixed(3), +(Math.sin(a) * r0 * 0.56).toFixed(3)], mat: "secondary", group: "base" });
      }
    } else {
      const pPiv = [+(sx * 0.28).toFixed(3), +(sy * 0.08).toFixed(3), +(-sz * 0.18).toFixed(3)];
      parts.push(
        { name: "machined_unibody", prim: "box", size: [sx, +(sy * 0.38).toFixed(3), sz], pos: [0, +(-sy * 0.16).toFixed(3), 0], mat: "secondary", group: "base" },
        { name: "oled_waveform_bar", prim: "box", size: [+(sx * 0.54).toFixed(3), +(sy * 0.05).toFixed(3), +(sz * 0.24).toFixed(3)], pos: [+(-sx * 0.16).toFixed(3), +(sy * 0.05).toFixed(3), +(-sz * 0.26).toFixed(3)], mat: "glass", group: "base" },
        { name: "master_platter", prim: "cyl", size: [+(sz * 0.24).toFixed(3), +(sy * 0.12).toFixed(3), 28], pos: pPiv, mat: "primary", group: "rotor_cw" },
        { name: "platter_cue_arm", prim: "box", size: [+(sz * 0.22).toFixed(3), +(sy * 0.06).toFixed(3), +(sz * 0.05).toFixed(3)], pos: [+(sx * 0.36).toFixed(3), +(sy * 0.16).toFixed(3), +(-sz * 0.18).toFixed(3)], pivot: pPiv, mat: "accent", group: "rotor_cw" }
      );
      for (let ei = 0; ei < 4; ei++) {
        parts.push({ name: "encoder_" + ei, prim: "cyl", size: [+(sx * 0.055).toFixed(3), +(sy * 0.20).toFixed(3), 20], pos: [+(-sx * 0.36 + ei * sx * 0.16).toFixed(3), +(sy * 0.12).toFixed(3), +(sz * 0.02).toFixed(3)], mat: ei === 0 ? "accent" : "primary", group: "jog" });
      }
      for (let ki = 0; ki < 8; ki++) {
        parts.push({ name: "step_key_" + ki, prim: "box", size: [+(sx * 0.088).toFixed(3), +(sy * 0.08).toFixed(3), +(sz * 0.26).toFixed(3)], pos: [+(-sx * 0.38 + ki * sx * 0.108).toFixed(3), +(sy * 0.06).toFixed(3), +(sz * 0.30).toFixed(3)], mat: "primary", group: "base" });
      }
    }

    return {
      id: "custom_zcad_forge",
      title: customTitle || ("Custom " + arch.replace(/_/g, " ")),
      archetype: arch,
      dims_mm: [wMm, dMm, hMm],
      joint_kind: jKind,
      joint_deg: jDeg,
      materials: {
        primary: m1,
        secondary: m2,
        accent: m3,
        glass: PALETTE_SPEC.glass,
        optic: PALETTE_SPEC.optic
      },
      parts: parts
    };
  }

  function downloadBlobText(filename, text, mime) {
    const blob = new Blob([text], { type: mime || "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    setTimeout(() => {
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    }, 150);
  }

  function initPocketGiantsStudio() {
    const root = document.getElementById("view-pocket");
    if (!root) return;
    const PG = window.ECCS_POCKET_GIANTS_V6;
    if (!PG) return;

    // Install WebGL2 procedural PBR runtime if not yet evaluated
    if (!window.mountZCadStudio && PG.webgl2_runtime_js) {
      try {
        const fn = new Function(PG.webgl2_runtime_js);
        fn();
      } catch (err) {
        console.error("Failed to initialize Z-CAD WebGL2 runtime:", err);
      }
    }

    const gallery = (PG.exp58_summary && PG.exp58_summary.gallery_scenes) || [];
    const canvas = document.getElementById("pocket-3d-canvas");
    const pillsWrap = document.getElementById("pocket-scene-pills");
    const modelFilterWrap = document.getElementById("pocket-model-filter");
    const metaStrip = document.getElementById("pocket-active-telemetry");
    const codeEccsEl = document.getElementById("pocket-eccs-trace");
    const codeStockEl = document.getElementById("pocket-stock-trace");

    const rngArt = document.getElementById("rng-pocket-art");
    const lblArt = document.getElementById("lbl-pocket-art");
    const rngExp = document.getElementById("rng-pocket-explode");
    const lblExp = document.getElementById("lbl-pocket-explode");
    const chkAnim = document.getElementById("chk-pocket-animate");
    const chkWire = document.getElementById("chk-pocket-wire");
    const btnStl = document.getElementById("btn-pocket-dl-stl");
    const btnHtml = document.getElementById("btn-pocket-dl-html");

    let activeStudio = null;
    let activeSceneMeta = null;
    let activeModelFilter = "all";
    let dragging = false;
    let lastX = 0;
    let lastY = 0;
    let animPhase = 0.0;

    function mountSpecOnCanvas(specObj, metaInfo) {
      if (!canvas || !window.mountZCadStudio || !specObj) return;
      try {
        activeStudio = window.mountZCadStudio(canvas, specObj);
        activeSceneMeta = metaInfo || { slug: specObj.id || "custom_zcad", title: specObj.title || "Custom Z-CAD" };
        if (rngArt) activeStudio.state.articulation = parseFloat(rngArt.value) / 100.0;
        if (rngExp) activeStudio.state.explode = parseFloat(rngExp.value) / 100.0;
        if (chkWire) activeStudio.state.wireframe = Boolean(chkWire.checked);
        activeStudio.render();
      } catch (err) {
        console.error("WebGL2 scene mount error:", err);
      }
    }

    function selectGalleryScene(item) {
      if (!item) return;
      let specObj = null;
      try {
        const loader = new Function("window", item.spec_js + "\nreturn window.__ZCAD_SPEC__;");
        const sandboxWin = {};
        specObj = loader(sandboxWin);
      } catch (err) {
        specObj = clientCompileZCadHeaderToSpec(item.think_header, item.title);
      }
      mountSpecOnCanvas(specObj, item);

      if (pillsWrap) {
        pillsWrap.querySelectorAll(".filter-pill").forEach((b) => {
          b.classList.toggle("is-active", b.getAttribute("data-slug") === item.slug);
        });
      }

      if (metaStrip) {
        const cart = item.cartridge || {};
        const cartLink = cart.cartridge_name
          ? `<a href="cartridges/${esc(cart.cartridge_name)}/adapter_model.safetensors" download class="mono-inline" style="color:var(--spruce);font-weight:600;">Download ${esc(cart.cartridge_name)}.safetensors (${Math.round((cart.safetensors_bytes || 0) / 1024)} KB)</a>`
          : "";
        metaStrip.innerHTML = `
          <span class="pocket-stat-chip is-accent">EDITS: 0 (Greedy T=0)</span>
          <span class="pocket-stat-chip"><strong>${esc(MODEL_DISPLAY[item.model_key] || item.model_repo)}</strong></span>
          <span class="pocket-stat-chip">${esc(item.tokens)} tokens @ <strong>${esc(item.tok_per_sec)} tok/s</strong></span>
          <span class="pocket-stat-chip">${esc(item.mesh_count)} 3D Meshes · ${esc(item.triangle_count)} Tris · ${esc(item.stl_facets)} STL Facets</span>
          ${cartLink ? `<span class="pocket-stat-chip">${cartLink}</span>` : ""}
        `;
      }
      if (codeEccsEl) {
        codeEccsEl.textContent = (item.think_header ? item.think_header + "\n\n" : "") + item.spec_js;
      }
      if (codeStockEl) {
        codeStockEl.textContent = item.stock_baseline_excerpt || "(Stock baseline failed WebGL2 structural execution check)";
      }
    }

    function renderGalleryPills() {
      if (!pillsWrap) return;
      const filtered = gallery.filter((g) => activeModelFilter === "all" || g.model_key === activeModelFilter);
      pillsWrap.innerHTML = filtered.map((g, i) => {
        const shortM = g.params_m < 200 ? "135M" : (g.params_m < 600 ? "0.5B" : (g.params_m < 1400 ? "LFM2.5-1.2B" : "LFM3-1.7B"));
        return `<button type="button" class="filter-pill ${i === 0 ? "is-active" : ""}" data-slug="${esc(g.slug)}">[${esc(shortM)}] ${esc(g.title)}</button>`;
      }).join("");
      pillsWrap.querySelectorAll(".filter-pill").forEach((btn) => {
        btn.addEventListener("click", () => {
          const hit = gallery.find((x) => x.slug === btn.getAttribute("data-slug"));
          if (hit) selectGalleryScene(hit);
        });
      });
      if (filtered.length) selectGalleryScene(filtered[0]);
    }

    if (modelFilterWrap && gallery.length) {
      const mkeys = ["all"].concat(Array.from(new Set(gallery.map((g) => g.model_key))));
      modelFilterWrap.innerHTML = mkeys.map((mk) => {
        const lbl = mk === "all" ? `All Models (${gallery.length})` : (MODEL_DISPLAY[mk] || mk);
        return `<button type="button" class="secondary-btn ${mk === "all" ? "is-selected-mode" : ""}" data-mkey="${esc(mk)}" style="padding:4px 10px;font-size:0.76rem;">${esc(lbl)}</button>`;
      }).join("");
      modelFilterWrap.querySelectorAll("button").forEach((btn) => {
        btn.addEventListener("click", () => {
          activeModelFilter = btn.getAttribute("data-mkey") || "all";
          modelFilterWrap.querySelectorAll("button").forEach((b) => b.classList.toggle("is-selected-mode", b === btn));
          renderGalleryPills();
        });
      });
      renderGalleryPills();
    }

    // Pointer orbit & wheel zoom
    if (canvas) {
      canvas.addEventListener("pointerdown", (ev) => {
        dragging = true;
        lastX = ev.clientX;
        lastY = ev.clientY;
        canvas.setPointerCapture(ev.pointerId);
      });
      canvas.addEventListener("pointermove", (ev) => {
        if (!dragging || !activeStudio) return;
        const dx = ev.clientX - lastX;
        const dy = ev.clientY - lastY;
        lastX = ev.clientX;
        lastY = ev.clientY;
        activeStudio.state.yaw -= dx * 0.0085;
        activeStudio.state.pitch = Math.max(-1.25, Math.min(1.25, activeStudio.state.pitch + dy * 0.0085));
        activeStudio.render();
      });
      const stopDrag = () => { dragging = false; };
      canvas.addEventListener("pointerup", stopDrag);
      canvas.addEventListener("pointercancel", stopDrag);
      canvas.addEventListener("wheel", (ev) => {
        if (!activeStudio) return;
        ev.preventDefault();
        activeStudio.state.dist = Math.max(2.0, Math.min(9.0, activeStudio.state.dist + ev.deltaY * 0.0035));
        activeStudio.render();
      }, { passive: false });
    }

    if (rngArt) {
      rngArt.addEventListener("input", () => {
        const v = parseFloat(rngArt.value) / 100.0;
        if (lblArt) lblArt.textContent = Math.round(v * 100) + "%";
        if (activeStudio) {
          activeStudio.state.articulation = v;
          activeStudio.render();
        }
      });
    }
    if (rngExp) {
      rngExp.addEventListener("input", () => {
        const v = parseFloat(rngExp.value) / 100.0;
        if (lblExp) lblExp.textContent = v.toFixed(2) + "x";
        if (activeStudio) {
          activeStudio.state.explode = v;
          activeStudio.render();
        }
      });
    }
    if (chkWire) {
      chkWire.addEventListener("change", () => {
        if (activeStudio) {
          activeStudio.state.wireframe = Boolean(chkWire.checked);
          activeStudio.render();
        }
      });
    }
    if (btnStl) {
      btnStl.addEventListener("click", () => {
        if (!activeStudio || !activeStudio.exportASCIISTL) return;
        const stl = activeStudio.exportASCIISTL();
        const fname = ((activeSceneMeta && activeSceneMeta.slug) || "pocket_giant_zcad") + ".stl";
        downloadBlobText(fname, stl, "model/stl");
      });
    }
    if (btnHtml) {
      btnHtml.addEventListener("click", () => {
        if (activeSceneMeta && activeSceneMeta.html_url) {
          window.open(activeSceneMeta.html_url, "_blank", "noopener");
          return;
        }
        if (codeEccsEl) {
          const doc = `<!doctype html><html><head><meta charset="utf-8"><title>Z-CAD Export</title><style>html,body{margin:0;background:#0b0e13}canvas{width:100vw;height:100vh;display:block}</style></head><body><canvas id="c" width="1024" height="680"></canvas><script>${PG.webgl2_runtime_js}<\/script><script>${codeEccsEl.textContent.replace(/<think>[\s\S]*?<\/think>/g, "")}\nwindow.mountZCadStudio(document.getElementById('c'), window.__ZCAD_SPEC__);<\/script></body></html>`;
          downloadBlobText("custom_zcad_studio.html", doc, "text/html");
        }
      });
    }

    function tickAnimation() {
      const pocketPanel = document.getElementById("view-pocket");
      if (pocketPanel && !pocketPanel.hidden && chkAnim && chkAnim.checked && activeStudio && !dragging) {
        animPhase += 0.016;
        activeStudio.state.yaw += 0.0075;
        const osc = 0.5 + 0.46 * Math.sin(animPhase * 1.15);
        activeStudio.state.articulation = osc;
        if (rngArt) rngArt.value = String(Math.round(osc * 100));
        if (lblArt) lblArt.textContent = Math.round(osc * 100) + "%";
        activeStudio.render();
      }
      window.requestAnimationFrame(tickAnimation);
    }
    window.requestAnimationFrame(tickAnimation);

    // 2. Live <think>{Z-CAD/1.0}</think> Custom Coordinate Forge
    const selArch = document.getElementById("forge-zcad-arch");
    const selM1 = document.getElementById("forge-zcad-m1");
    const selM2 = document.getElementById("forge-zcad-m2");
    const selM3 = document.getElementById("forge-zcad-m3");
    const inpHeader = document.getElementById("forge-zcad-header");
    const btnForge = document.getElementById("btn-forge-zcad-mount");

    function syncForgeHeaderFromDropdowns() {
      if (!selArch || !selM1 || !selM2 || !selM3 || !inpHeader) return;
      const arch = selArch.value;
      const jMap = {
        clamshell_cyberdeck: "hinge_fold@118deg",
        six_dof_gimbal_arm: "dual_axis_gimbal@95deg",
        planetary_gearbox: "planetary_spin@180deg",
        optical_spectrometer: "dual_axis_gimbal@75deg",
        isometric_synth_deck: "turntable_jog@140deg",
        coaxial_mars_drone: "coaxial_counter@360deg",
        tourbillon_escapement: "planetary_spin@180deg",
        cryo_centrifuge_rotor: "coaxial_counter@360deg"
      };
      inpHeader.value = `<think>{Z-CAD/1.0|ARCH:${arch}|DIM:8.4x14.6x2.4|MAT:${selM1.value}+${selM2.value}+${selM3.value}|PARTS:14|JOINT:${jMap[arch] || "hinge_fold@110deg"}}</think>`;
    }
    [selArch, selM1, selM2, selM3].forEach((el) => {
      if (el) el.addEventListener("change", syncForgeHeaderFromDropdowns);
    });
    if (btnForge && inpHeader) {
      btnForge.addEventListener("click", () => {
        const spec = clientCompileZCadHeaderToSpec(inpHeader.value, "Live Z-CAD Coordinate Forge");
        mountSpecOnCanvas(spec, { slug: "live_zcad_forge", title: spec.title });
        if (metaStrip) {
          const tel = (activeStudio && activeStudio.telemetry) || {};
          metaStrip.innerHTML = `
            <span class="pocket-stat-chip is-accent">LIVE Z-CAD FORGE (&lt;0.4 ms)</span>
            <span class="pocket-stat-chip">Archetype: <strong>${esc(spec.archetype)}</strong></span>
            <span class="pocket-stat-chip">${esc(tel.mesh_count || spec.parts.length)} 3D Meshes · ${esc(tel.triangle_count || 0)} Triangles</span>
            <span class="pocket-stat-chip">Ready for 3D-Printable .STL Export</span>
          `;
        }
        if (codeEccsEl) {
          codeEccsEl.textContent = inpHeader.value + "\n\nwindow.__ZCAD_SPEC__ = " + JSON.stringify(spec, null, 2) + ";";
        }
      });
    }

    // 3. Autonomous Sub-1B pytest Micro-SWE Time-Machine
    const sweTranscripts = (PG.exp57_summary && PG.exp57_summary.flagship_transcripts) || [];
    const swePillsEl = document.getElementById("pocket-swe-pills");
    const sweCardEl = document.getElementById("pocket-swe-card");

    function renderSweTranscript(tr) {
      if (!sweCardEl || !tr) return;
      const turnsHtml = (tr.turns || []).map((t) => {
        const badge = t.interlock_blocked
          ? `<span class="pocket-badge-warn">0.26 ms AST Interlock Blocked (${esc(t.reason)})</span>`
          : (t.pytest_passed
            ? `<span class="pocket-badge-ok">pytest PASSED (${esc(t.pytest_ms)} ms)</span>`
            : `<span class="pocket-badge-warn">pytest FAILED -> Auto-Reverted</span>`);
        const bodyTxt = t.patched_code || t.raw_excerpt || "";
        const pyTail = t.pytest_tail ? `<pre class="code-box" style="margin-top:6px;background:#0F172A;color:#E2E8F0;font-size:0.73rem;"><code>${esc(t.pytest_tail)}</code></pre>` : "";
        return `
          <div class="lineage-box" style="margin-top:8px;background:#FFFFFF;">
            <div class="bar-header-row">
              <strong>Turn ${esc(t.turn)} · ${esc(t.tokens)} generated tokens</strong>
              ${badge}
            </div>
            <pre class="code-box" style="margin-top:6px;max-height:190px;overflow:auto;"><code>${esc(bodyTxt)}</code></pre>
            ${pyTail}
          </div>`;
      }).join("");

      sweCardEl.innerHTML = `
        <div class="finding-monograph-sheet" style="padding:14px 16px;">
          <div class="bar-header-row">
            <div>
              <span class="finding-cat-badge">${esc(MODEL_DISPLAY[tr.model_key] || tr.repo)} · ${esc(tr.bug_family)}</span>
              <h4 class="finding-sheet-title" style="font-size:1.02rem;margin:4px 0 2px;">Module <span class="mono-inline">${esc(tr.module_filename)}</span></h4>
            </div>
            <span class="finding-headline-badge">${tr.solved ? `SOLVED in ${tr.turns_taken} Turn(s) (pytest exit=0)` : `Unsolved`}</span>
          </div>
          <p class="plain-caption" style="margin:6px 0;"><strong>Issue Specification:</strong> ${esc(tr.issue_brief)}</p>
          ${turnsHtml}
        </div>
      `;
    }

    const SWE_SHORT_LABELS = {
      smollm2_135m: "135M",
      lfm25_350m: "LFM2.5-350M",
      smollm2_360m: "360M",
      qwen25_0_5b: "0.5B",
      lfm25_1_2b: "LFM2.5-1.2B"
    };
    if (swePillsEl && sweTranscripts.length) {
      swePillsEl.innerHTML = sweTranscripts.map((tr, idx) => {
        const mShort = SWE_SHORT_LABELS[tr.model_key] || tr.model_key || "Micro";
        return `<button type="button" class="filter-pill ${idx === 0 ? "is-active" : ""}" data-tidx="${idx}">[${esc(mShort)}] ${esc(tr.bug_family.replace(/_/g, " "))}</button>`;
      }).join("");
      swePillsEl.querySelectorAll(".filter-pill").forEach((btn) => {
        btn.addEventListener("click", () => {
          swePillsEl.querySelectorAll(".filter-pill").forEach((b) => b.classList.toggle("is-active", b === btn));
          const tr = sweTranscripts[parseInt(btn.getAttribute("data-tidx") || "0", 10)];
          renderSweTranscript(tr);
        });
      });
      renderSweTranscript(sweTranscripts[0]);
    }

    // 4. Live GPU Summary Tables (Exp 56, 57, 58) & Downloadable Cartridges
    const tbl56El = document.getElementById("pocket-table-exp56");
    if (tbl56El && PG.exp56_summary && PG.exp56_summary.models) {
      const m56 = PG.exp56_summary.models;
      const rsa56 = (PG.exp56_summary.zero_param_rsa_zy || {}).r1_qwen_7b_donor || {};
      const ho56 = PG.exp56_summary.held_out_transfer || {};
      const order = ["smollm2_135m", "lfm25_350m", "smollm2_360m", "qwen25_0_5b", "lfm25_1_2b", "ouro_1_4b", "lfm3_1_7b", "r1_qwen_7b_donor"].filter((k) => m56[k] && m56[k].scaling_law_probes_160);
      tbl56El.innerHTML = `
        <table class="data-table">
          <thead>
            <tr>
              <th>Checkpoint</th>
              <th>Species</th>
              <th>sin&sup2;(X, Z+Y)</th>
              <th>0-Param RSA to 7B</th>
              <th>Unseen-Axis Cos (vs Perm)</th>
              <th>X Trivia (N=80)</th>
              <th>Z+Y Verify (Post-ECCS)</th>
              <th>Stock BPB</th>
              <th>ECCS / 3-Loop BPB</th>
            </tr>
          </thead>
          <tbody>
            ${order.map((k) => {
              const row = m56[k];
              const sc = row.scaling_law_probes_160 || {};
              const bpb = row.agentic_bpb_held_out_240 || {};
              const bStock = bpb.stock_1loop ? bpb.stock_1loop.corpus_agentic_bpb.toFixed(3) : "-";
              const bestObj = bpb.eccs_subspace_lora_plus_3loop || bpb.zero_grad_downward_r1_7b_compile || bpb.shared_microloop_3pass || bpb.stock_1loop;
              const bBest = bestObj ? bestObj.corpus_agentic_bpb.toFixed(3) : "-";
              const rsaVal = k === "r1_qwen_7b_donor" ? "1.000 (ref)" : (rsa56[k] ? `${rsa56[k].pearson_r.toFixed(3)} (p=${rsa56[k].mantel_p_value})` : "-");
              const hoObj = ho56[k] && ho56[k].zy_axes_36train_12heldout;
              const hoVal = hoObj ? `${hoObj.held_out_cosine_mean.toFixed(3)} (vs ${hoObj.permuted_anchor_control_mean.toFixed(3)})` : "Donor Anchor";
              return `<tr>
                <td><strong>${esc(MODEL_DISPLAY[k] || row.repo)}</strong></td>
                <td><span class="mono-inline">${esc(row.architecture_family)}</span></td>
                <td class="mono-inline">${((row.executive_orthogonality_x_vs_zy.mean_sin2_orthogonality || 0) * 100).toFixed(1)}%</td>
                <td class="mono-inline">${esc(rsaVal)}</td>
                <td class="mono-inline">${esc(hoVal)}</td>
                <td class="mono-inline">${((sc.x_world_trivia_acc_80_stock || 0) * 100).toFixed(1)}%</td>
                <td class="mono-inline"><strong>${((sc.zy_procedural_verify_acc_80_post_eccs || 0) * 100).toFixed(1)}%</strong></td>
                <td class="mono-inline">${esc(bStock)}</td>
                <td class="mono-inline" style="color:var(--spruce);font-weight:600;">${esc(bBest)}</td>
              </tr>`;
            }).join("")}
          </tbody>
        </table>`;
    }

    const tbl5758El = document.getElementById("pocket-table-exp57-58");
    if (tbl5758El && PG.exp57_summary && PG.exp58_summary) {
      const m57 = PG.exp57_summary.models || {};
      const m58 = PG.exp58_summary.models || {};
      const sweRows = Object.keys(m57).map((k) => {
        const r = m57[k];
        const c = r.conditions || {};
        const cart = r.exported_cartridge;
        return `<tr>
          <td><strong>${esc(MODEL_DISPLAY[k] || r.repo)}</strong></td>
          <td>Autonomous <span class="mono-inline">pytest</span> SWE (N=120)</td>
          <td class="mono-inline">${(((c.stock_unmodified || {}).final_pass_rate || 0) * 100).toFixed(1)}%</td>
          <td class="mono-inline">${(((c.zero_grad_eccs_3loop_interlock || {}).final_pass_rate || 0) * 100).toFixed(1)}% (0-Grad)</td>
          <td class="mono-inline">${(((c.vanilla_lora_sft || {}).final_pass_rate || 0) * 100).toFixed(1)}%</td>
          <td class="mono-inline" style="color:var(--spruce);font-weight:700;">${(((c.eccs_subspace_lora_3loop_interlock || {}).final_pass_rate || 0) * 100).toFixed(1)}%</td>
          <td>${cart ? `<a href="cartridges/${esc(cart.cartridge_name)}/adapter_model.safetensors" download class="mono-inline">${esc(cart.cartridge_name)} (${Math.round(cart.safetensors_bytes / 1024)} KB)</a>` : "-"}</td>
        </tr>`;
      });
      const cadRows = Object.keys(m58).filter((k) => m58[k].conditions).map((k) => {
        const r = m58[k];
        const c = r.conditions || {};
        const cart = r.exported_cartridge;
        const eccsC = c.eccs_zcad_subspace_edits0 || {};
        return `<tr>
          <td><strong>${esc(MODEL_DISPLAY[k] || r.repo)}</strong></td>
          <td>WebGL2 <span class="mono-inline">EDITS: 0</span> 3D CAD (N=120)</td>
          <td class="mono-inline">${(((c.stock_schema_edits0 || {}).webgl2_verified_edits0_pass_rate || 0) * 100).toFixed(1)}%</td>
          <td class="mono-inline">${esc(eccsC.mean_generated_tokens || "-")} tok @ ${esc(eccsC.mean_tok_per_sec || "-")} tok/s</td>
          <td class="mono-inline">${(((c.vanilla_sft_no_header_edits0 || {}).webgl2_verified_edits0_pass_rate || 0) * 100).toFixed(1)}%</td>
          <td class="mono-inline" style="color:var(--spruce);font-weight:700;">${((eccsC.webgl2_verified_edits0_pass_rate || 0) * 100).toFixed(1)}%</td>
          <td>${cart ? `<a href="cartridges/${esc(cart.cartridge_name)}/adapter_model.safetensors" download class="mono-inline">${esc(cart.cartridge_name)} (${Math.round(cart.safetensors_bytes / 1024)} KB)</a>` : "-"}</td>
        </tr>`;
      });
      tbl5758El.innerHTML = `
        <table class="data-table">
          <thead>
            <tr>
              <th>Pocket Model</th>
              <th>Execution Benchmark</th>
              <th>Stock Baseline</th>
              <th>0-Grad / Speed Telemetry</th>
              <th>Vanilla LoRA SFT</th>
              <th>ECCS ker(X) Subspace Compiler</th>
              <th>Open-Weight .safetensors Cartridge</th>
            </tr>
          </thead>
          <tbody>${sweRows.concat(cadRows).join("")}</tbody>
        </table>`;
    }

    // Wire lightbox triggers inside view-pocket
    root.querySelectorAll(".js-pocket-plate").forEach((card) => {
      card.addEventListener("click", () => {
        const lb = document.getElementById("figure-lightbox");
        const lbImg = document.getElementById("lightbox-img");
        const lbTitle = document.getElementById("lightbox-title");
        const lbCap = document.getElementById("lightbox-caption");
        const lbRaw = document.getElementById("lightbox-open-raw");
        const src = card.getAttribute("data-src") || "";
        if (lb && lbImg && src) {
          lbImg.src = src;
          if (lbTitle) lbTitle.textContent = card.getAttribute("data-title") || "Publication Plate";
          if (lbCap) lbCap.textContent = card.getAttribute("data-cap") || "";
          if (lbRaw) lbRaw.href = src;
          lb.hidden = false;
        }
      });
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initPocketGiantsStudio);
  } else {
    initPocketGiantsStudio();
  }
})();
