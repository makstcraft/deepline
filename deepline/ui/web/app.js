/* Deepline frontend. Talks to Python through window.pywebview.api.
   When opened in a plain browser (design check), a small mock API is used: index.html?mock&p=<panel>. */
"use strict";

/* Forward uncaught JS errors to the Python log (pywebview has no console in normal runs). */
const reportJsError = (msg) => { try { window.pywebview && window.pywebview.api && window.pywebview.api.js_error(String(msg)); } catch (_) { /* ignore */ } };
window.addEventListener("error", (e) => reportJsError(`${e.message} @ ${e.filename}:${e.lineno}:${e.colno}`));
window.addEventListener("unhandledrejection", (e) => reportJsError(`unhandled rejection: ${e.reason && (e.reason.stack || e.reason.message) || e.reason}`));

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const FISH_SVG = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 12c3-5 10-6 14 0-4 6-11 5-14 0z M17 12l4-3v6z"/></svg>';
const GRIP_SVG = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M9 5h.01M15 5h.01M9 12h.01M15 12h.01M9 19h.01M15 19h.01"/></svg>';
const RARITY = { Mythical: "#ff5fa2", Exotic: "#ff5fa2", Secret: "#ff5fa2", Legendary: "#ffb347", Rare: "#7ee3d6", Uncommon: "#9fb3ba", Common: "#9fb3ba", unknown: "#4f6f7a" };
const RANK = ["Secret", "Exotic", "Mythical", "Divine", "Relic", "Limited", "Legendary", "Gemstone", "Fragment", "Rare", "Unusual", "Uncommon", "Common", "Trash", "unknown"];
const rgba = (hex, a) => { const n = parseInt(hex.slice(1), 16); return `rgba(${n >> 16},${(n >> 8) & 255},${n & 255},${a})`; };

let api = null, S = null, C = null, panel = "stats", catchView = "list", listening = null;

/* ---------------- helpers ---------------- */
const fmtClock = (s) => { s = Math.floor(s || 0); const h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60), x = s % 60;
  return h ? `${h}:${String(m).padStart(2, "0")}` : `${m}:${String(x).padStart(2, "0")}`; };
const fmtMoney = (v) => v >= 1e6 ? (v / 1e6).toFixed(1) + "M" : v >= 1e3 ? (v / 1e3).toFixed(1) + "k" : String(Math.round(v));
const fmtHM = (s) => `${Math.floor(s / 3600)}h ${Math.floor(s % 3600 / 60)}m`;
const ago = (t) => { const d = Date.now() / 1000 - t; return d < 60 ? `${Math.floor(d)}s` : d < 3600 ? `${Math.floor(d / 60)}m` : `${Math.floor(d / 3600)}h`; };
const agoLong = (t) => { const d = Date.now() / 1000 - t; return d < 3600 ? `${Math.floor(d / 60)}m ago` : `${Math.floor(d / 3600)}h ${String(Math.floor(d % 3600 / 60)).padStart(2, "0")}m`; };
const daysAgo = (t) => { const d = (Date.now() / 1000 - t) / 86400; return d < 1 ? "today" : d < 2 ? "yesterday" : `${Math.floor(d)} days ago`; };
const get = (path) => path.split(".").reduce((o, k) => (o == null ? o : o[k]), C);
const regTol = (r) => { const reg = (C.calibration.regions || {})[r]; const c = reg && Object.values(reg.colors || {})[0]; return c ? c.tol : null; };
const reduced = () => document.body.classList.contains("rm") || matchMedia("(prefers-reduced-motion: reduce)").matches;

const sw = (on, label, attrs) => `<button class="tg" role="switch" aria-label="${esc(label)}" aria-checked="${!!on}" ${attrs}><i></i></button>`;
const toggle = (path, label, sub) => `<div class="row"><div class="txt"><div>${esc(label)}</div>${sub ? `<div class="sub">${esc(sub)}</div>` : ""}</div>
  ${sw(get(path), label, `data-toggle="${path}"`)}</div>`;
const seg = (path, opts, cls = "") => `<div class="seg ${cls}" role="group">${opts.map(([v, l]) =>
  `<button aria-pressed="${get(path) === v}" data-seg="${path}" data-val='${JSON.stringify(v)}'>${esc(l)}</button>`).join("")}</div>`;
const sec = (label, inner, flat) => `<div class="sec${flat ? " flat" : ""}">${label ? `<div class="label">${esc(label)}</div>` : ""}${inner}</div>`;
const slider = (id, label, min, max, step, value, shown, attrs) => `<div class="sec"><div class="spread"><label for="${id}">${esc(label)}</label><span class="mono" style="font-size:12px;color:var(--teal-l)" id="${id}-v">${shown}</span></div>
  <input type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${value}" ${attrs}></div>`;
/* Number that counts up from its previous value (see animateCounts). */
const cnt = (key, value, fmt = "int") => `<span data-count="${key}" data-to="${value}" data-fmt="${fmt}">${fmtCount(value, fmt)}</span>`;
const fmtCount = (v, f) => f === "money" ? fmtMoney(v) : f === "pct" ? Math.round(v) + "%" : String(Math.round(v));

async function set(path, value) { await api.set(path, value); C = await api.config(); }
let VERSION = "0.1";
function docText(r) { return (r.results || []).map((c) => `${c.ok ? "OK" : "FIX"}  ${c.check}: ${c.detail}${c.fix ? "\n     " + c.fix : ""}`).join("\n"); }
function toast(msg) { let t = $(".toast"); if (!t) { t = document.createElement("div"); t.className = "toast"; $("#panel").append(t); }
  t.textContent = msg; clearTimeout(t._h); t._h = setTimeout(() => t.remove(), 3500); }

/* ---------------- animation helpers (transform/opacity only) ---------------- */
const lastCount = {};
function animateCounts(root) {
  $$("[data-count]", root).forEach((el) => {
    const key = el.dataset.count, to = +el.dataset.to, f = el.dataset.fmt, from = lastCount[key];
    lastCount[key] = to;
    if (from == null || from === to || reduced() || !isFinite(to)) { el.textContent = fmtCount(to, f); return; }
    const t0 = performance.now(), dur = 520;
    const step = (t) => { const k = Math.min(1, (t - t0) / dur), e = 1 - Math.pow(1 - k, 3);
      el.textContent = fmtCount(from + (to - from) * e, f); if (k < 1 && el.isConnected) requestAnimationFrame(step); };
    requestAnimationFrame(step);
  });
}
/* Bars are drawn at their previous value first, then eased to the new one. */
const lastBar = {};
function animateBars(root) {
  $$("[data-bar]", root).forEach((el) => {
    const key = el.dataset.bar, to = +el.dataset.v;
    el.style.setProperty("--v", lastBar[key] ?? 0);
    lastBar[key] = to;
  });
  requestAnimationFrame(() => requestAnimationFrame(() => $$("[data-bar]", root).forEach((el) => el.style.setProperty("--v", el.dataset.v))));
}
const bar = (key, v, color, cls = "") => `<div class="bar ${cls}"><i data-bar="${key}" data-v="${Math.max(0, Math.min(1, v))}" ${color ? `style="background:${color}"` : ""}></i></div>`;
const seenCatch = new Set(); let catchesPrimed = false;
const catchKey = (r) => `${r.t}|${r.name}|${r.weight}`;

/* ---------------- panels ---------------- */
const MARK = `<svg class="fathom-mark" viewBox="0 0 24 24" aria-hidden="true"><path class="fm-line" d="M12 2.5v9.5"/><path class="fm-bob" d="M12 12l-2.6 3.6L12 21l2.6-5.4z"/><path class="fm-water" d="M2.5 16.5c2.2-1.8 4.4-1.8 6.4-.2M15.1 16.3c2-1.6 4.2-1.6 6.4.2"/></svg>`;
const fathomNums = (f) => {
  const pct = f && f.conf != null ? `${Math.round(f.conf * 100)}%` : "–";
  const ms = f && f.ms != null ? `${f.ms.toFixed(1)} ms` : "–";
  return [pct, ms];
};
const fathomSub = (f) => !f || !f.on ? "off (classical)" : f.status === "locked" ? "reading the reel" : f.status === "searching" ? "looking for the reel" : "waiting";

const PANELS = {
  stats: {
    title: "Stats", summary: () => "This session",
    html: () => {
      const st = S.stats, diff = st.prev_fph != null ? st.fph - st.prev_fph : null;
      const max = Math.max(1, ...st.buckets);
      return `<div class="hero"><span class="big">${cnt("fph", st.fph)}</span>
          <span class="txt">fish per hour<br>${diff == null ? "no previous session" : `<span style="color:var(--text)">${diff >= 0 ? "+" : ""}${diff}</span> vs last session`}</span>
          <span class="money"><b>${S.money && S.money.per_hour != null ? cnt("mph", S.money.per_hour, "money") : "–"}</b>money / hour</span></div>
        <div class="card col"><div class="spread label"><span>Catches per 10 min</span><span>Last 2h</span></div>
          <div class="chart" role="img" aria-label="Catches per 10 minutes, last 2 hours">${st.buckets.map((n, i) => `<i data-bar="b${i}" data-v="${Math.max(0.02, n / max)}" title="${n}"></i>`).join("")}</div></div>
        <div class="grid2">
          <div class="tile"><div class="n">${st.success == null ? "–" : cnt("succ", st.success, "pct")}</div><div class="l">reel success</div></div>
          <div class="tile"><div class="n">${cnt("caught", st.caught)}</div><div class="l">caught</div></div>
          <div class="tile"><div class="n" style="color:var(--coral)">${cnt("lost", st.lost)}</div><div class="l">lost</div></div>
          <div class="tile"><div class="n" style="color:var(--myth)">${cnt("myth", st.mythical)}</div><div class="l">mythical</div></div></div>
        <div class="meta"><span>Started ${st.started ? new Date(st.started * 1000).toTimeString().slice(0, 5) : "–"}</span><span>${S.running ? "Running" : "Ran"} ${fmtHM(S.run_s)}</span></div>
        <button class="btn full" id="reset">Reset session</button>`;
    },
    bind: () => { $("#reset").onclick = async () => { await api.reset_session(); await refresh(true); toast("New session started"); }; },
  },

  catches: {
    title: "Catches",
    summary: () => { const recent = (PANELS.catches.rows || []).filter((r) => Date.now() / 1000 - r.t < 600).length; return `${recent} in the last 10 min · ${S.stats.fph} per hour`; },
    load: async () => { PANELS.catches.rows = (await api.catches(100)).rows || []; },
    html: () => {
      const rows = PANELS.catches.rows || [];
      const head = `<div class="row" style="min-height:0;gap:6px"><div class="seg small">${["list", "chart"].map((v) => `<button aria-pressed="${catchView === v}" data-cview="${v}">${v[0].toUpperCase() + v.slice(1)}</button>`).join("")}</div>
        <span class="grow"></span><button class="btn" id="filter" style="height:34px;padding:0 12px;font-size:12px" aria-pressed="${!!PANELS.catches.rareOnly}">${PANELS.catches.rareOnly ? "Rare only" : "Filter"}</button></div>`;
      const list = rows.filter((r) => !PANELS.catches.rareOnly || ["Mythical", "Legendary", "Exotic", "Secret"].includes(r.rarity));
      if (!list.length) return head + `<div class="empty">No catches yet this session.</div>` + baitCard();
      const groups = {};
      list.forEach((r) => (groups[r.rarity || "unknown"] ||= []).push(r));
      const order = Object.keys(groups).sort((a, b) => RANK.indexOf(a) - RANK.indexOf(b));
      if (catchView === "chart") {
        const max = Math.max(...order.map((k) => groups[k].length));
        return head + `<div class="sec" style="gap:12px">${order.map((k) => `<div class="sec"><div class="spread"><span class="group" style="height:auto"><span class="dot" style="background:${RARITY[k] || "#9fb3ba"}"></span>${esc(k)}</span><span class="mono">${groups[k].length}</span></div>
          ${bar("rar-" + k, groups[k].length / max, RARITY[k] || "#9fb3ba")}</div>`).join("")}</div>` + baitCard();
      }
      return head + `<div class="log"><div class="thead"><span>Fish</span><span>Weight</span><span>Mutation</span><span>Ago</span></div>` +
        order.map((k) => { const col = RARITY[k] || "#9fb3ba";
          return `<div class="group"><span class="dot" style="background:${col}"></span>${esc(k)}<span class="c">${groups[k].length}</span></div>` +
            groups[k].map((r) => { const isNew = catchesPrimed && !seenCatch.has(catchKey(r)); seenCatch.add(catchKey(r));
              return `<div class="trow${isNew ? " new" : ""}"><div class="fish"><span class="ftile" style="background:${rgba(col, k === "Common" || k === "unknown" ? 0.1 : 0.14)};color:${col}">${FISH_SVG}</span>
              <div style="min-width:0"><div class="nm">${esc(r.name)}</div><div class="sp">${esc(r.spot || r.rod || "")}</div></div></div>
              <span class="kg">${r.weight != null ? r.weight.toFixed(1) + " kg" : "–"}</span>
              <span>${r.mutation ? `<span class="chip">${esc(r.mutation)}</span>` : '<span class="nochip">—</span>'}</span>
              <span class="ago">${ago(r.t)}</span></div>`; }).join(""); }).join("") + `</div>` + baitCard();
    },
    after: () => { (PANELS.catches.rows || []).forEach((r) => seenCatch.add(catchKey(r))); catchesPrimed = true; },
    bind: () => {
      $$("[data-cview]").forEach((b) => (b.onclick = () => { catchView = b.dataset.cview; render(); }));
      $("#filter").onclick = () => { PANELS.catches.rareOnly = !PANELS.catches.rareOnly; render(); };
    },
  },

  reel: {
    title: "Reel tuning", summary: () => "How the bar chases the fish",
    html: () => {
      const profs = Object.keys(get("reel.profiles") || { default: {} });
      const prof = get(`reel.profiles.${get("reel.active_profile")}`) || {};
      const at = S.autotune;
      const tuned = at.active ? `Auto-tuning… ${at.done} / ${at.target} reels` :
        prof.tuned_from ? `Tuned from ${prof.tuned_from} catches · ${daysAgo(prof.tuned_at)}` : "Not tuned yet";
      const sl = (path, label, min, max, step, fmt) => slider(`s-${path.replace(/\./g, "-")}`, label, min, max, step, get(path), fmt(get(path)), `data-slider="${path}" data-fmt="${fmt.name}"`);
      const fn = fathomNums(S.fathom);
      return `<div class="card col"><div class="fhead">${MARK}<span class="ftitle">Fathom</span><span class="fsub">· <span id="f-sub">${fathomSub(S.fathom)}</span></span>
            <span class="fnum" aria-label="confidence and time per frame"><span class="w-pct" id="f-conf">${fn[0]}</span><span class="sep">·</span><span class="w-ms" id="f-ms">${fn[1]}</span></span></div>
          <div class="track" id="track"><span class="you" id="pv-you"></span><span class="fl" id="pv-fish"></span><span class="pr" id="pv-pred"></span></div>
          ${bar("reelprog", 0, "var(--teal-l)", "thin")}
          <div class="legend"><span><span style="color:var(--text)">│</span> fish</span><span><span style="color:var(--orange)">┆</span> predicted</span><span><span style="color:var(--teal-l)">■</span> your bar</span><span style="margin-left:auto" class="mono" id="pv-conf"></span></div></div>
        <div class="sec"><label class="label" for="prof">Rod profile</label>
          <div class="row" style="min-height:0;gap:8px"><select id="prof" style="flex:1">${profs.map((p) => `<option ${p === get("reel.active_profile") ? "selected" : ""}>${esc(p)}</option>`).join("")}<option value="__new">+ New profile…</option></select>
            <button class="btn main" id="tune">${at.active ? "Stop tuning" : "Auto-tune"}</button></div>
          <div class="sub">${tuned}</div></div>
        ${sl("reel.aim_ahead_s", "Aim ahead", 0, 0.6, 0.01, function sec(v) { return (+v).toFixed(2) + " s"; })}
        ${sl("reel.bar_control", "Bar control", 0, 1, 0.01, function pct(v) { return Math.round(v * 100) + "%"; })}
        ${sl("reel.smoothing", "Smoothing", 0, 0.9, 0.01, function lvl(v) { return v < 0.3 ? "low" : v < 0.6 ? "medium" : "high"; })}
        ${sec("", toggle("cast.perfect_cast", "Perfect cast", C.calibration.regions.cast ? "release at the top of the cast bar" : `hold ${(+get("cast.hold_s")).toFixed(2)} s`), true)}
        ${sec("Reel bar for this rod", `<div class="row"><div class="txt"><div>${prof.calib ? "Calibrated" : "Not calibrated"}</div><div class="sub" style="color:${prof.calib && prof.ref_quality === "good" ? "var(--teal-l)" : "var(--leg)"}">${prof.calib ? (prof.ref_quality === "good" ? "Reference looks good" : "Redo it and move the bar more") : "Required before fishing"}</div></div>
          <button class="btn" id="calrod">${prof.calib ? "Recalibrate" : "Calibrate rod"}</button></div>`, true)}
        ${sec("Rod stats (from the game)", `<div class="row"><label class="txt" for="st-control">Control</label><input type="number" step="0.01" id="st-control" data-stat="control" value="${(prof.stats || {}).control ?? 0}"></div>
          <div class="row"><label class="txt" for="st-res">Resilience</label><input type="number" step="1" id="st-res" data-stat="resilience" value="${(prof.stats || {}).resilience ?? 0}"></div>`, true)}
        ${sec("Controller", seg("reel.controller", [["nudge", "Hold-only centre"], ["predictive", "Predictive"], ["rl", "RL (experimental)"]]))}
        ${sec("Fallback", seg("reel.mode", [["predictive", "Predictive"], ["follow", "Simple follow"]]))}`;
    },
    bind: () => {
      $$("[data-slider]").forEach((el) => {
        const fmt = { sec: (v) => (+v).toFixed(2) + " s", pct: (v) => Math.round(v * 100) + "%", lvl: (v) => v < 0.3 ? "low" : v < 0.6 ? "medium" : "high" }[el.dataset.fmt];
        el.oninput = () => { $(`#${el.id}-v`).textContent = fmt(el.value); };
        el.onchange = () => set(el.dataset.slider, +el.value);
      });
      $("#prof").onchange = async (e) => {
        let name = e.target.value;
        if (name === "__new") { name = (prompt("Name this rod profile") || "").trim(); if (!name) return render();
          await set(`reel.profiles.${name}`, { aim_ahead_s: get("reel.aim_ahead_s"), bar_control: get("reel.bar_control"), smoothing: get("reel.smoothing"), tuned_from: 0, tuned_at: null }); }
        const p = get(`reel.profiles.${name}`) || {};
        await set("reel.active_profile", name);
        for (const k of ["aim_ahead_s", "bar_control", "smoothing"]) if (p[k] != null) await set(`reel.${k}`, p[k]);
        render();
      };
      $("#calrod").onclick = () => { api.calibrate_rod(get("reel.active_profile")); toast("Start reeling a fish in Roblox: screenshot in 3 s"); };
      $$("[data-stat]").forEach((el) => (el.onchange = () => set(`reel.profiles.${get("reel.active_profile")}.stats.${el.dataset.stat}`, +el.value || 0)));
      $("#tune").onclick = async () => { await api.autotune(!S.autotune.active); await refresh(true); toast(S.autotune.active ? "Auto-tune runs over the next reels" : "Auto-tune stopped"); };
    },
    /* Live preview at 4 Hz: positions via transform only. */
    live: () => {
      const p = S.preview || {};
      const fn = fathomNums(S.fathom), fc = $("#f-conf");
      if (fc) { if (fc.textContent !== fn[0]) fc.textContent = fn[0];
        const fm = $("#f-ms"); if (fm.textContent !== fn[1]) fm.textContent = fn[1];
        const fs = $("#f-sub"), sub = fathomSub(S.fathom); if (fs.textContent !== sub) fs.textContent = sub; }
      const tr = $("#track"); if (!tr) return;
      const W = tr.clientWidth, c = (v) => Math.max(0, Math.min(1, v));
      const show = (el, on) => (el.style.opacity = on ? "1" : "0");
      const you = $("#pv-you"), fish = $("#pv-fish"), pred = $("#pv-pred");
      show(you, p.bar_l != null); show(fish, p.fish != null); show(pred, p.target != null);
      if (p.bar_l != null) { you.style.transform = `translateX(${c(p.bar_l) * W}px)`; you.style.width = `${Math.max(0.02, c(p.bar_r) - c(p.bar_l)) * W}px`; }
      if (p.fish != null) fish.style.transform = `translateX(${c(p.fish) * W - 1}px)`;
      if (p.target != null) pred.style.transform = `translateX(${c(p.target) * W}px)`;
      const prog = $('[data-bar="reelprog"]'); if (prog) prog.style.setProperty("--v", c(p.progress || 0));
      $("#pv-conf").textContent = p.conf_bar != null ? `bar ${(p.conf_bar * 100) | 0}% · fish ${(p.conf_fish * 100) | 0}%` : "";
    },
  },

  bait: {
    title: "Bait", summary: () => "Auto-swaps when you run out",
    html: () => {
      const items = get("bait.items") || [];
      return `${baitCard(true)}
        ${sec("", toggle("experimental.bait", "Experimental: track bait", "Off by default. Counts one bait per cast.") +
          toggle("bait.auto_swap", "Auto-swap when empty", "Goes down the list below") +
          toggle("bait.stop_when_empty", "Stop when all bait is gone") +
          `<div class="row"><label class="txt" for="openkey">Key that opens the bait picker</label><input type="text" id="openkey" maxlength="10" style="width:80px" value="${esc(get("bait.open_key"))}"></div>`, true)}
        <div class="sec" style="gap:4px"><div class="label" style="margin-bottom:4px">Swap order</div>
          <div class="slots" id="baitlist">${items.length ? items.map((b, i) => `<div class="slot ${b.count > 0 ? "" : "empty-slot"}" draggable="true" data-i="${i}">
            ${GRIP_SVG}<span class="mono" style="font-size:12px;color:var(--muted)">${i + 1}</span><span class="nm">${esc(b.name)}</span>
            <input type="number" min="0" aria-label="${esc(b.name)} count" value="${b.count}" data-bcount="${i}"><span class="mono" style="font-size:12px">${b.count > 0 ? "left" : "empty"}</span>
            <button class="x" data-bdel="${i}" aria-label="Remove ${esc(b.name)}">×</button></div>`).join("") : '<div class="empty" style="padding:8px 0">No bait added yet.</div>'}</div></div>
        <button class="btn full" id="addbait">+ Add bait</button>
        ${get("experimental.bait") ? "" : '<p class="foot" style="margin:0">Bait swapping clicks points set in calibration (bait_1, bait_2…). Unverified in game.</p>'}`;
    },
    bind: () => {
      $("#openkey").onchange = (e) => set("bait.open_key", e.target.value.trim().toLowerCase());
      $("#addbait").onclick = async () => { const n = (prompt("Bait name") || "").trim(); if (!n) return; const c = parseInt(prompt("How many do you have?") || "0", 10) || 0; await api.add_bait(n, c); C = await api.config(); render(); };
      const items = () => get("bait.items") || [];
      $$("[data-bcount]").forEach((el) => (el.onchange = async () => { const it = items(), i = +el.dataset.bcount; it[i].count = Math.max(0, +el.value || 0); it[i].capacity = Math.max(it[i].capacity || 0, it[i].count); await set("bait.items", it); render(); }));
      $$("[data-bdel]").forEach((el) => (el.onclick = async () => { const it = items(); it.splice(+el.dataset.bdel, 1); await set("bait.items", it); render(); }));
      let from = null;
      $$(".slot").forEach((el) => {
        el.ondragstart = () => (from = +el.dataset.i);
        el.ondragover = (e) => { e.preventDefault(); el.classList.add("over"); };
        el.ondragleave = () => el.classList.remove("over");
        el.ondrop = async (e) => { e.preventDefault(); const to = +el.dataset.i; if (from == null || from === to) return; const it = items(); it.splice(to, 0, it.splice(from, 1)[0]); await set("bait.items", it); render(); };
      });
    },
  },

  totems: {
    title: "Totems", summary: () => "Used on a timer, then back to fishing",
    html: () => {
      const ts = S.totems || [];
      return `${sec("", toggle("experimental.totems", "Experimental: use totems", "Off by default. Only between casts."), true)}
        ${ts.length ? ts.map((t) => totemCard(t)).join("") : '<div class="empty" style="padding:4px 0">No totems yet.</div>'}
        ${sec("Hotbar slot for totems", `<div class="seg" role="group">${[1, 2, 3, 4, 5, 6, 7, 8, 9].map((n) => `<button aria-pressed="${get("totems.hotbar_slot") === n}" data-slot="${n}">${n}</button>`).join("")}</div>`)}
        ${sec("", `<div class="row"><label class="txt" for="rodslot">Rod hotbar slot</label><input type="number" id="rodslot" min="1" max="9" value="${get("totems.rod_slot")}"></div>`, true)}
        ${sec("After using one", seg("totems.after_use", [["reequip", "Re-equip rod"], ["wait", "Wait 2 s"]]))}
        <button class="btn full" id="addtotem">+ Add totem</button>`;
    },
    bind: () => {
      $$("[data-slot]").forEach((b) => (b.onclick = async () => { await set("totems.hotbar_slot", +b.dataset.slot); render(); }));
      $("#rodslot").onchange = (e) => set("totems.rod_slot", Math.min(9, Math.max(1, +e.target.value || 1)));
      $("#addtotem").onclick = async () => { const n = (prompt("Totem name") || "").trim(); if (!n) return; const m = parseFloat(prompt("Use every how many minutes?", "15") || "15") || 15; await api.add_totem(n, m); C = await api.config(); await refresh(true); };
      $$("[data-totem]").forEach((b) => (b.onclick = async () => { b.setAttribute("aria-checked", b.getAttribute("aria-checked") !== "true");
        const it = get("totems.items"); const t = it[+b.dataset.totem]; t.enabled = !t.enabled; await set("totems.items", it); setTimeout(() => refresh(true), 300); }));
    },
    live: () => (S.totems || []).forEach((t) => {
      const el = $(`#tt-${t.index}`); if (!el) return;
      const r = totemRing(t); el.querySelector(".ring").outerHTML = r.html; el.querySelector(".rule").textContent = r.rule;
    }),
  },

  watchdog: {
    title: "Watchdog", summary: () => "Spots when the macro gets stuck",
    html: () => `<div class="card line" id="wd-status"><span class="glow idle" id="wd-glow"></span><div style="flex:1"><div class="st-title" id="wd-title"></div><div class="sub" style="font-size:12px" id="wd-age"></div></div></div>
      <div class="sec flat" id="wd-checks"></div>
      ${sec(`If stuck for ${get("watchdog.stuck_s")} s`, seg("watchdog.action", [["retry", "Retry"], ["stop", "Stop"], ["stop_ping", "Stop + ping"]]))}
      <div class="sec flat"><div class="label" style="margin-bottom:6px">Recent recoveries</div><div id="wd-rec"></div></div>`,
    bind: () => { api.seen_alerts(); },
    live: () => {
      const w = S.watchdog, c = w.checks || {};
      const map = { clear: ["", "All clear"], warn: ["warn", "Watching"], recovered: ["warn", "Recovered"], idle: ["idle", "Not running"], "Roblox not focused": ["bad", "Paused: Roblox not focused"] };
      const [cls, txt] = map[w.status] || ["idle", w.status];
      const g = $("#wd-glow"); if (g.className !== `glow ${cls}`) g.className = `glow ${cls}`;
      $("#wd-title").textContent = txt; $("#wd-age").textContent = `Checked ${w.age} s ago`;
      const yn = (v) => v == null ? ["warn", "?", "unknown"] : v ? ["", "✓", "yes"] : ["bad", "!", "no"];
      const rows = [["Roblox window focused", yn(c.focused)], ["Rod equipped", yn(c.rod)], ["Fishing UI visible", yn(c.ui)]];
      const stuckWarn = c.stuck_s > (c.stuck_limit || 45) * 0.25;
      $("#wd-checks").innerHTML = rows.map(([l, [k, m, v]]) => `<div class="check"><span class="mk ${k}">${m}</span><span class="t">${l}</span><span class="v">${v}</span></div>`).join("") +
        `<div class="check"><span class="mk ${stuckWarn ? "warn" : ""}">${stuckWarn ? "!" : "✓"}</span><span class="t">Stuck timer</span><span class="v">${Math.round(c.stuck_s || 0)} / ${c.stuck_limit || 45} s</span></div>`;
      $("#wd-rec").innerHTML = (S.recoveries || []).length ? S.recoveries.slice(0, 6).map((r) => `<div class="rec"><span class="when">${agoLong(r.t)}</span><span>${esc(r.what)}</span></div>`).join("") : '<div class="rec"><span class="muted">Nothing yet.</span></div>';
    },
  },

  discord: {
    title: "Discord pings", summary: () => "Get pinged on your phone",
    html: () => `<div class="sec"><label class="label" for="hook">Discord webhook</label>
        <div class="row" style="min-height:0;gap:8px"><input type="password" id="hook" autocomplete="off" spellcheck="false" placeholder="${C.discord.webhook_set ? "•••••••••••••••••••• (saved)" : "Paste your webhook URL"}">
        <button class="btn" id="test">Test</button></div></div>
      ${sec("Ping me when", toggle("discord.rare_catch", "Rare catch", "Legendary and up") + toggle("discord.any_mutation", "Any mutation") +
        toggle("discord.stuck", "Macro stuck or stopped") + toggle("discord.hourly", "Hourly summary"), true)}
      <div class="card dpre"><span class="av"></span><div style="min-width:0"><div><b style="font-weight:600">Deepline</b> <span class="sub">preview</span></div>
        <div class="emb">Mythical caught: [FISH NAME]<br><span class="muted">88.4 kg · [MUTATION] · 2h 14m in</span></div></div></div>`,
    bind: () => {
      $("#hook").onchange = async (e) => { const r = await api.set_webhook(e.target.value); e.target.value = ""; C = await api.config(); toast(r.ok ? "Webhook saved" : r.error); render(); };
      $("#test").onclick = async () => { toast("Sending…"); const r = await api.test_webhook(); toast(r.ok ? "Test ping sent" : `Failed: ${r.msg}`); };
    },
  },

  settings: {
    title: "Settings", summary: () => "Calibration, hotkeys and window",
    html: () => {
      const cal = S.calibration, f = cal.found, missing = Object.keys(f).filter((k) => !f[k]);
      const hk = (key, label, kill) => `<div class="row" style="min-height:38px"><span class="txt">${label}</span><button class="key ${kill ? "kill" : ""} ${listening === key ? "listening" : ""}" data-hk="${key}" aria-label="Change ${label} hotkey">${listening === key ? "press…" : esc((get("hotkeys." + key) || "").toUpperCase())}</button></div>`;
      const g = (id, label, min, max, step, v, shown, attrs) => slider(`g-${id}`, label, min, max, step, v, shown, `data-g="${id}" ${attrs}`);
      const first = !f.reel && !(C.ui && C.ui.autocal_prompted) && !S.calibrating;
      return `${first ? `<div class="card col" id="firstrun"><div><b>New here?</b> Auto-calibrate: catch one fish by hand and Deepline finds the reel bar, shake buttons and catch popup itself. Nothing is clicked while it watches.</div>
          <div class="row" style="min-height:0;gap:8px"><button class="btn main sm" id="fr-auto">Auto-calibrate</button><button class="btn sm" id="fr-man">Manual</button><span class="grow"></span><button class="btn sm" id="fr-no">Not now</button></div></div>` : ""}
        <div class="card line"><div style="flex:1;min-width:0"><div>${cal.screen ? `Calibrated for ${cal.screen[0]}×${cal.screen[1]}` : "Not calibrated"}</div>
          <div class="sub" id="cal-msg" style="color:${missing.length ? "var(--leg)" : "var(--teal-l)"}">${S.calibrating ? esc(S.calib_msg) : missing.length ? "Missing: " + missing.join(", ") : "All UI found"}</div></div>
          ${S.calibrating ? `<button class="btn" id="calstop">Cancel</button>` : `<button class="btn main" id="autocal">Auto-calibrate</button>`}</div>
        <div class="row" style="min-height:0;margin-top:-6px"><span class="sub txt">Or by hand, step by step</span><button class="btn sm" id="recal" ${S.calibrating ? "disabled" : ""}>Manual wizard</button></div>
        <div class="row" style="min-height:0;flex-wrap:wrap;gap:6px;margin-top:-6px">${["cast", "shake", "reel", "catch", "cash"].map((r) => `<button class="btn sm" data-recal="${r}">${r === "reel" ? "reel (rod)" : r}${f[r] ? " ✓" : ""}</button>`).join("")}</div>
        ${sec("Shake mode", seg("shake.mode", [["nav", "Nav key"], ["click", "Click"], ["click_gone", "Click till gone"]]))}
        ${g("shake-speed", "Shake speed", 0, 1, 0.05, +(1 - (get("shake.interval_s") - 0.01) / 0.19).toFixed(2), `${Math.round(1000 * get("shake.interval_s"))} ms`, 'data-path="shake.interval_s" data-map="speed"')}
        ${sec("Hotkeys", hk("toggle", "Start / stop") + hk("recalibrate", "Recalibrate") + hk("kill", "Emergency kill", true) + hk("record", "Record frames (debug)"), true)}
        ${sec("Window", toggle("window.always_on_top", "Always on top") + toggle("window.collapse_when_running", "Collapse to rail when running") +
          toggle("window.reduce_motion", "Reduce animations", "Also follows the Windows setting") + toggle("watchdog.check_window", "Pause when Roblox isn't focused"), true)}
        ${sec("Reel detector", `<div class="card about">${MARK}<div style="min-width:0"><div class="name">Deepline, powered by Fathom</div>
            <div class="meta">${S.fathom && S.fathom.installed ? `Fathom ${esc(S.fathom.version)} · ${S.fathom.kb} KB${S.fathom.int8 ? " INT8" : ""}` : "Fathom model not installed: classical only"}</div></div></div>
          ${seg("detect.source", [["auto", "Fathom (auto)"], ["classical", "Classical"]])}`)}
        ${sec("Detection", ["shake", "catch", "cast"].map((r) => regTol(r) == null ? "" : g(`tol-${r}`, `${r[0].toUpperCase() + r.slice(1)} colour tolerance`, 4, 90, 1, regTol(r), `±${regTol(r)}`, `data-tol="${r}"`)).join("") +
          g("bar-k", "Reel bar sensitivity", 0, 1, 0.05, +((8 - get("detect.bar_k")) / 6).toFixed(2), `${Math.round((8 - get("detect.bar_k")) / 6 * 100)}%`, 'data-path="detect.bar_k" data-map="k"') +
          g("fish-k", "Fish marker sensitivity", 0, 1, 0.05, +((8 - get("detect.fish_k")) / 6).toFixed(2), `${Math.round((8 - get("detect.fish_k")) / 6 * 100)}%`, 'data-path="detect.fish_k" data-map="k"'))}
        ${sec("Auto setup on start", toggle("setup.enabled", "Run auto setup", "Each step below can be switched off") +
          (get("setup.enabled") ? `${toggle("setup.focus", "Focus the Roblox window")}
          <div class="row"><div class="txt"><div>Move window to saved layout</div><div class="sub">${get("setup.layout") ? `${get("setup.layout").w}×${get("setup.layout").h} at ${get("setup.layout").x},${get("setup.layout").y}` : "No layout saved yet"}</div></div>
            <button class="btn sm" id="savelayout">Save current</button>${sw(get("setup.apply_layout"), "Move window to saved layout", 'data-toggle="setup.apply_layout"')}</div>
          ${toggle("setup.zoom", "Zoom the camera fully in")}${toggle("setup.look_down", "Look down at the water")}
          ${toggle("setup.equip", "Equip the rod", `Presses hotbar ${get("totems.rod_slot")}. Leave off if the rod is already out.`)}` : ""), true)}
        ${sec("Debug", (S.debug.forced ? `<div class="row"><div class="txt"><div>Debug mode</div><div class="sub">On for this run (--debug)</div></div></div>` : toggle("debug.enabled", "Debug mode", "Event log, failure snapshots, local control API")) +
          (S.debug.on ? `<div class="row" style="gap:8px"><button class="btn" id="rec" style="flex:1">${S.debug.recording ? "Recording…" : `Record ${get("debug.record_s")} s (${esc((get("hotkeys.record") || "").toUpperCase())})`}</button><button class="btn" id="snap" style="flex:1">Snapshot now</button></div>` : ""), true)}
        ${sec("Deepline Doctor", `<div class="row" style="gap:8px"><button class="btn" id="docrun" style="flex:1">Run checks</button><button class="btn" id="docsave" style="flex:1">Save diagnostics</button></div><div id="docres" class="sub" style="white-space:pre-wrap"></div>`, true)}
        <div class="row" style="min-height:0"><span class="sub txt">Capture: ${esc(S.capture)}</span><button class="btn sm" id="quit">Quit</button></div>
        <div class="foot">Deepline v${esc(VERSION)} · powered by Fathom · reads the screen only, never touches the game</div>`;
    },
    bind: () => {
      $("#recal").onclick = () => { api.recalibrate(null); toast("Calibration starting: switch to Roblox"); };
      const auto = () => { api.auto_calibrate(); C.ui = { ...(C.ui || {}), autocal_prompted: true }; toast("Catch one fish by hand: Deepline is watching"); setTimeout(() => render(), 300); };
      if ($("#autocal")) $("#autocal").onclick = auto;
      if ($("#calstop")) $("#calstop").onclick = () => api.cancel_calibration();
      if ($("#fr-auto")) $("#fr-auto").onclick = auto;
      if ($("#fr-man")) $("#fr-man").onclick = () => { api.dismiss_autocal(); C.ui = { ...(C.ui || {}), autocal_prompted: true }; api.recalibrate(null); };
      if ($("#fr-no")) $("#fr-no").onclick = () => { api.dismiss_autocal(); C.ui = { ...(C.ui || {}), autocal_prompted: true }; render(); };
      $$("[data-recal]").forEach((b) => (b.onclick = () => {
        const r = b.dataset.recal;
        if (r === "reel") api.calibrate_rod(null); else if (r === "cash") api.calibrate_box("cash"); else api.recalibrate(r);
        toast(`Calibrating ${r}: switch to Roblox`); }));
      if ($("#savelayout")) $("#savelayout").onclick = async () => { const r = await api.save_layout(); C = await api.config(); toast(r.ok ? "Layout saved" : r.error); render(); };
      $$("[data-hk]").forEach((b) => (b.onclick = () => { listening = b.dataset.hk; render(); }));
      $("#quit").onclick = () => api.quit();
      if ($("#rec")) $("#rec").onclick = async () => { const r = await api.record(); toast(r.ok ? `Recording to ${r.dir}` : r.error); };
      $("#docrun").onclick = async () => { $("#docres").textContent = "Checking…"; const r = await api.doctor(); $("#docres").textContent = docText(r); };
      $("#docsave").onclick = async () => { const r = await api.save_diagnostics(); toast(r.ok ? `Saved ${r.file}` : r.error); };
      if ($("#snap")) $("#snap").onclick = async () => { const r = await api.snapshot(); toast(r.ok ? `Saved ${r.n} snapshots` : r.error); };
    },
    live: () => { if (S.calibrating) { const s = $("#cal-msg"); if (s) s.textContent = S.calib_msg; } },
  },
};

function baitCard(big) {
  const items = (C && get("bait.items")) || [];
  const b = items.find((x) => x.count > 0);
  if (!b) return big ? `<div class="card col"><div class="label">In use</div><div class="muted">No bait tracked</div></div>` : "";
  const pct = b.capacity ? b.count / b.capacity : 1;
  const casts = S.stats.caught && S.run_s ? (S.stats.caught + S.stats.lost) / (S.run_s / 60) : 0;
  const mins = casts ? Math.round(b.count / casts) : null;
  if (big) return `<div class="card col"><div class="label">In use</div>
      <div class="spread"><span style="font:600 20px var(--head)">${esc(b.name)}</span><span class="mono">${b.count} / ${b.capacity || b.count}</span></div>
      ${bar("bait-big", pct)}<div class="sub">${mins != null ? `Runs out in about ${mins} min` : "Start fishing to estimate"}</div></div>`;
  return `<div class="card col pinned" style="padding:12px 14px;position:relative;z-index:1"><div class="spread" style="font-size:12px"><span style="font-weight:500">Bait · ${esc(b.name)}</span><span class="mono">${Math.round(pct * 100)}%</span></div>
    ${bar("bait-small", pct, "", "thin")}<div class="sub">${b.count} of ${b.capacity || b.count} left · auto-swaps at 0</div></div>`;
}

function totemRing(t) {
  const on = t.enabled && get("experimental.totems"), frac = on && t.every_s ? Math.max(0, Math.min(1, 1 - t.next_in_s / t.every_s)) : 0;
  const mm = Math.floor(t.next_in_s / 60), ss = String(Math.floor(t.next_in_s % 60)).padStart(2, "0");
  const pct = Math.round(100 * frac);
  const rule = t.night_only ? "At night only" : `Every ${t.every_min >= 60 && t.every_min % 60 === 0 ? (t.every_min === 60 ? "hour" : t.every_min / 60 + " h") : t.every_min + " min"}${on ? ` · next in ${mm}:${ss}` : ""}`;
  return { rule, html: `<div class="ring" role="img" aria-label="${on ? `Next in ${mm} minutes` : "Off"}" style="background:conic-gradient(${on ? "#7ee3d6" : "#2b6170"} 0 ${pct}%, #1c3a48 ${pct}% 100%)"><span>${on ? (mm ? mm + "m" : ss + "s") : "off"}</span></div>` };
}
function totemCard(t) {
  const r = totemRing(t);
  return `<div class="card line totem" id="tt-${t.index}">${r.html}<div style="flex:1;min-width:0"><div class="nm">${esc(t.name)}</div><div class="rule">${r.rule}</div></div>
    ${sw(t.enabled, t.name + ": use this totem", `data-totem="${t.index}"`)}</div>`;
}

/* ---------------- shell ---------------- */
async function render(enter) {
  const P = PANELS[panel];
  if (P.load) await P.load();
  $("#panelInner").dataset.p = panel;
  $("#crumb").textContent = P.title;
  $("#title").textContent = P.title;
  $("#summary").textContent = P.summary();
  const body = $("#body"), top = body.scrollTop;
  body.innerHTML = P.html();
  if (!enter) body.scrollTop = top;
  if (enter && !reduced()) { const inner = $("#panelInner"); inner.classList.remove("enter"); void inner.offsetWidth; inner.classList.add("enter"); }
  $$("[data-toggle]").forEach((b) => (b.onclick = async () => {
    const on = b.getAttribute("aria-checked") !== "true";
    b.setAttribute("aria-checked", on);            // animate now, persist after
    await set(b.dataset.toggle, on);
    if (b.dataset.toggle === "window.reduce_motion") applyMotion();
    setTimeout(render, reduced() ? 0 : 320);
  }));
  $$("[data-seg]").forEach((b) => (b.onclick = async () => { await set(b.dataset.seg, JSON.parse(b.dataset.val)); render(); }));
  $$("[data-g]").forEach((el) => {
    const out = $(`#${el.id}-v`);
    el.oninput = () => { const v = +el.value; out.textContent = el.dataset.map === "speed" ? `${Math.round(1000 * (0.01 + 0.19 * (1 - v)))} ms` : el.dataset.map === "k" ? `${Math.round(v * 100)}%` : el.dataset.tol ? `±${v}` : out.textContent; };
    el.onchange = async () => { const v = +el.value;
      if (el.dataset.tol) { await api.set_tol(el.dataset.tol, v); C = await api.config(); return; }
      if (el.dataset.map === "speed") return set(el.dataset.path, +(0.01 + 0.19 * (1 - v)).toFixed(3));
      if (el.dataset.map === "k") return set(el.dataset.path, +(8 - 6 * v).toFixed(2));
      return set(el.dataset.path, v); };
  });
  animateCounts(body); animateBars(body);
  P.bind && P.bind();
  P.live && P.live();
  P.after && P.after();
  placeHighlight();
}

const collapsed = () => $("#shell").classList.contains("collapsed");
function placeHighlight() {
  const hl = $("#hl"), btn = $(`.ic[data-panel="${panel}"]`);
  $$(".ic").forEach((b) => b.setAttribute("aria-current", b === btn && !collapsed() ? "page" : "false"));
  if (!btn || collapsed()) { hl.classList.remove("on"); return; }
  hl.style.transform = `translateY(${btn.offsetTop}px)`;
  hl.classList.add("on");
}
async function setCollapsed(c) {
  $("#shell").classList.toggle("collapsed", c);
  quietCheck();
  api.panel(!c);
  if (c) placeHighlight(); else await render(true);
}
window.deepline = { collapse: () => { $("#shell").classList.add("collapsed"); quietCheck(); placeHighlight(); } };

function applyMotion() { document.body.classList.toggle("rm", !!(C && C.window && C.window.reduce_motion)); }
/* Decorative loops pause while the macro fishes with the panel closed. */
function quietCheck() { document.body.classList.toggle("quiet", !!(S && S.running && collapsed())); }

const prev = { catches: null, alerts: null, pct: null, running: null, fathom: null };
function setBadge(el, n, hide, cap) {
  el.hidden = !n || hide;
  const txt = String(Math.min(cap, n));
  if (el.textContent !== txt) { el.textContent = txt; if (!el.hidden && !reduced()) { el.classList.remove("pop"); void el.offsetWidth; el.classList.add("pop"); } }
}
function renderRail() {
  $("#runtime").textContent = fmtClock(S.run_s);
  const bob = $("#bobber");
  bob.dataset.on = String(!!S.running);
  bob.setAttribute("aria-label", S.running ? "Stop fishing" : "Start fishing");
  $(".rail").classList.toggle("idle", !S.running);
  setBadge($("#bCatch"), S.badges.catches, panel === "catches" && !collapsed(), 99);
  setBadge($("#bAlert"), S.badges.alerts, panel === "watchdog" && !collapsed(), 9);
  const reel = S.running && S.state === "reel" && S.progress != null;
  const pct = Math.round(100 * (reel ? S.progress : (S.quality || 0)));
  if (pct !== prev.pct) {
    prev.pct = pct;
    $("#tankPct").textContent = pct;
    $("#water").style.transform = `translateY(${100 - Math.max(6, pct)}%)`;
  }
  $("#tank").setAttribute("aria-label", reel ? `Catch progress ${pct}%` : `Last reel: fish inside your bar ${pct}% of the time`);
  if (prev.running !== S.running) { prev.running = S.running; quietCheck(); }
  const fs = (S.fathom && S.fathom.on) ? S.fathom.status : "idle";
  if (prev.fathom !== fs) { prev.fathom = fs; $("#fdot").dataset.s = fs;
    $("#fathom").setAttribute("aria-label", { locked: "Fathom: locked on the reel", searching: "Fathom: looking for the reel", idle: "Fathom: idle" }[fs]); }
}

async function refresh(full) {
  S = await api.state();
  if (!S || S.ok === false) return;
  renderRail();
  if (full) { C = await api.config(); applyMotion(); await render(); }
  else if (!collapsed()) { const P = PANELS[panel]; P.live && P.live(); }
}

function bindRail() {
  const bob = $("#bobber");
  bob.onclick = async () => {
    if (!reduced()) { const r = document.createElement("span"); r.className = "ripple"; $(".rail").append(r); setTimeout(() => r.remove(), 600); }
    const r = await api.toggle(); if (r && r.running === false && r.msg && !r.msg.startsWith("stopped")) toast(r.msg); await refresh(true);
  };
  $$(".ic").forEach((b) => (b.onclick = async () => {
    if (panel === b.dataset.panel && !collapsed()) return setCollapsed(true);
    panel = b.dataset.panel; api.set("ui.panel", panel);
    if (collapsed()) await setCollapsed(false); else await render(true);
  }));
  /* Tooltips: name + hotkey, to the left of the rail. */
  const tip = $("#tip"), shell = $("#shell");
  $$("[data-panel], #bobber").forEach((el) => {
    el.addEventListener("mouseenter", () => {
      const name = el.dataset.tip || el.getAttribute("aria-label"), key = el.dataset.tipKey && C && get("hotkeys." + el.dataset.tipKey);
      tip.innerHTML = esc(name) + (key ? `<span class="k">${esc(key.toUpperCase())}</span>${el.dataset.tipWhat ? ` <span class="muted">${esc(el.dataset.tipWhat)}</span>` : ""}` : "");
      const r = el.getBoundingClientRect(), sr = shell.getBoundingClientRect();
      tip.style.top = `${r.top - sr.top + r.height / 2 - 15}px`;
      tip.classList.add("on");
    });
    el.addEventListener("mouseleave", () => tip.classList.remove("on"));
  });
  document.addEventListener("keydown", async (e) => {
    if (!listening) return;
    e.preventDefault();
    const k = e.key.length === 1 ? e.key.toLowerCase() : e.key.toLowerCase().replace("escape", "esc");
    if (k !== "esc") await set(`hotkeys.${listening}`, k);
    listening = null; render();
  });
}

async function boot() {
  if (api) return;
  api = MOCK ? mockApi() : window.pywebview.api;
  if (MOCK) document.body.style.background = "#06121a";  // the real window is see-through
  C = await api.config();
  applyMotion();
  try { const v = await api.version(); VERSION = v.version || VERSION;
    if (v.first_run && !MOCK) setTimeout(async () => { const r = await api.doctor(); const bad = (r.results || []).filter((c) => !c.ok && c.check !== "Roblox");
      toast(bad.length ? `Doctor: ${bad.length} thing(s) to fix, see Settings > Deepline Doctor` : "Doctor: all checks OK"); }, 1500); } catch (e) {}
  panel = (C.ui && C.ui.panel) || "stats";
  // first run: nothing calibrated yet -> open Settings with the auto-calibrate prompt
  const st0 = await api.state();
  if (st0 && st0.calibration && !st0.calibration.found.reel && !(C.ui && C.ui.autocal_prompted)) panel = "settings";
  if (MOCK && new URLSearchParams(location.search).has("closed")) $("#shell").classList.add("collapsed");
  bindRail();
  await refresh(true);
  if (!collapsed()) { const inner = $("#panelInner"); if (!reduced()) inner.classList.add("enter"); }
  if (MOCK && new URLSearchParams(location.search).has("about")) { const a = $(".about"); if (a) a.scrollIntoView({ block: "center" }); }  // design check
  setInterval(() => refresh(false), 250);
  setInterval(() => { if (!collapsed() && ["catches", "stats"].includes(panel)) refresh(true); }, 5000);
}
const MOCK = new URLSearchParams(location.search).has("mock");
if (MOCK || (window.pywebview && window.pywebview.api && window.pywebview.api.state)) boot();
else window.addEventListener("pywebviewready", boot);

/* ---------------- mock (browser-only design preview) ---------------- */
function mockApi() {
  const now = Date.now() / 1000, q = new URLSearchParams(location.search);
  const cfg = { ui: { panel: q.get("p") || "stats" }, hotkeys: { toggle: "f6", recalibrate: "f7", kill: "f8", record: "f9" },
    window: { always_on_top: true, collapse_when_running: true, reduce_motion: false }, shake: { mode: "nav", interval_s: 0.05 }, detect: { bar_k: 4, fish_k: 5, source: "auto" }, setup: { enabled: true, focus: true, apply_layout: false, layout: { x: 0, y: 0, w: 1920, h: 1080 }, zoom: true, look_down: true, equip: false }, cast: { perfect_cast: true, hold_s: 0.94 },
    reel: { mode: "predictive", aim_ahead_s: 0.18, bar_control: 0.64, smoothing: 0.25, active_profile: "[YOUR ROD]", profiles: { "[YOUR ROD]": { tuned_from: 20, tuned_at: now - 172800, calib: {}, ref_quality: "good", stats: { control: 0.2, resilience: 15 } } } },
    watchdog: { stuck_s: 45, action: "stop_ping", check_window: true }, debug: { enabled: true, record_s: 30 }, discord: { webhook: "", webhook_set: true, rare_catch: true, any_mutation: true, stuck: true, hourly: false },
    experimental: { totems: true, bait: true },
    totems: { hotbar_slot: 4, rod_slot: 1, after_use: "reequip", items: [{ name: "[TOTEM]", every_min: 15, enabled: true }, { name: "[TOTEM]", every_min: 60, night_only: true, enabled: false }, { name: "[TOTEM]", every_min: 60, enabled: true }] },
    bait: { auto_swap: true, stop_when_empty: true, open_key: "", items: [{ name: "[BAIT]", count: 24, capacity: 40 }, { name: "[BAIT]", count: 12, capacity: 12 }, { name: "[BAIT]", count: 0, capacity: 10 }] },
    calibration: { regions: { cast: { colors: { fill: { tol: 30 } } }, shake: { colors: { button: { tol: 35 } } }, catch: { colors: { popup: { tol: 25 } } } } } };
  const rows = [["Mythical", 88.4, "[MUTATION]", 120], ["Legendary", 41.2, "[MUTATION]", 240], ["Legendary", 36.0, null, 420], ["Common", 3.8, null, 12], ["Common", 5.4, null, 60], ["Common", 2.1, null, 180], ["Common", 6.7, null, 300]]
    .map(([rarity, weight, mutation, a]) => ({ name: "[FISH NAME]", spot: "[SPOT]", rarity, weight, mutation, t: now - a }));
  let t0 = 0, running = !q.has("stopped");
  return {
    config: async () => JSON.parse(JSON.stringify(cfg)),
    set: async (p, v) => { const ks = p.split("."); let o = cfg; ks.slice(0, -1).forEach((k) => (o = o[k] ||= {})); o[ks.at(-1)] = v; return { ok: true }; },
    state: async () => { t0 += 0.05; const f = 0.5 + 0.3 * Math.sin(t0);
      return { ok: true, running, state: "reel", run_s: 8040, fps: 144, quality: 0.72, preview: { fish: f, bar_l: f - 0.12, bar_r: f + 0.16, target: f + 0.06, progress: 0.42, conf_bar: 0.91, conf_fish: 0.84 }, progress: 0.72,
        watchdog: { status: "clear", age: 0.2, checks: { focused: true, rod: true, ui: true, stuck_s: 12, stuck_limit: 45 } },
        recoveries: [{ t: now - 2460, what: "Closed a popup" }, { t: now - 4320, what: "Re-equipped rod" }, { t: now - 6600, what: "Minigame timed out, recast" }],
        badges: { catches: 3, alerts: 2 }, money: { per_hour: 18400, now: 250000 }, stats: { fph: 142, prev_fph: 124, caught: 318, lost: 12, success: 96, mythical: 1, started: now - 8040, buckets: [3, 5, 8, 6, 10, 7, 9, 11, 8, 12, 10, 9] },
        calibration: { screen: [1920, 1080], found: { cast: true, shake: true, reel: true, catch: true } }, calib_msg: "", calibrating: false,
        autotune: { active: false, done: 0, target: 20 }, capture: "dxcam",
        fathom: { status: q.get("f") || (running ? "locked" : "idle"), conf: 0.9 + 0.05 * Math.sin(t0 * 3), ms: 2.4 + 0.2 * Math.sin(t0), on: true, source: "auto", installed: true, version: "1.0", file: "reelnet.int8.onnx", kb: 116.5, int8: true }, paused: false, debug: { on: true, forced: false, recording: false },
        totems: cfg.totems.items.map((t, i) => ({ ...t, index: i, every_s: t.every_min * 60, next_in_s: [492, 0, 2525][i] })) }; },
    catches: async () => ({ ok: true, rows }), seen_alerts: async () => ({}), toggle: async () => { running = !running; return { running }; }, panel: async () => ({}),
    reset_session: async () => ({}), autotune: async () => ({}), recalibrate: async () => ({}), auto_calibrate: async () => ({}), cancel_calibration: async () => ({}), dismiss_autocal: async () => ({}), set_webhook: async () => ({ ok: true }), test_webhook: async () => ({ ok: true }), version: async () => ({ version: "0.1.0-mock", first_run: false }), doctor: async () => ({ results: [] }), save_diagnostics: async () => ({ ok: true, file: "mock.txt" }),
    add_totem: async () => ({}), calibrate_rod: async () => ({}), set_tol: async () => ({ ok: true }), save_layout: async () => ({ ok: true }), calibrate_box: async () => ({}), add_bait: async () => ({}), quit: async () => ({}), record: async () => ({ ok: true, dir: "x" }), snapshot: async () => ({ ok: true, n: 4 }),
  };
}
