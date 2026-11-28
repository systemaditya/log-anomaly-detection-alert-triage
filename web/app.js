/* Results dashboard. Every number comes from data.json, built from results/tables/. */
(function () {
  "use strict";

  const NS = "http://www.w3.org/2000/svg";
  // Colour follows the entity everywhere: blue = DeepLog / Drain, orange = LogRobust / digit mask,
  // green = transformer / LLM, gold = ground truth, grey = baselines and "no clear difference".
  const MODEL_COLOR = { DeepLog: "--c1", LogRobust: "--c2", Transformer: "--c3" };
  const PARSER_COLOR = { Drain: "--c1", Mask: "--c2", LLM: "--c3", GroundTruth: "--c4", "LLM (Qwen3-4B)": "--c3" };
  const RANK_COLOR = {
    detector: "--c1", "llm+detector": "--c2", llm: "--c3",
    severity_rule: "--c6", time_order: "--c6", "random (mean of 100)": "--c6",
  };
  const RANK_NAME = {
    llm: "LLM", detector: "Detector", "llm+detector": "LLM + detector",
    severity_rule: "Severity rule", time_order: "Time order", "random (mean of 100)": "Random (mean of 100)",
  };
  const PARSER_NAME = { Drain: "Drain", Mask: "Digit mask", LLM: "LLM", GroundTruth: "Ground truth", "LLM (Qwen3-4B)": "LLM (Qwen3-4B)" };
  const METRIC_NAME = { f1: "F1", auprc: "AUPRC", false_alarms_per_1k: "False alarms / 1,000", recall: "Recall", precision: "Precision" };

  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const $ = (q) => document.querySelector(q);
  const fmt = (x, d = 3) => (x === null || x === undefined ? "–" : Number(x).toFixed(d));
  const pct = (x, d = 1) => (x === null || x === undefined ? "–" : (100 * x).toFixed(d) + "%");
  const signed = (x, d = 3) => (x > 0 ? "+" : "") + fmt(x, d);
  const base = (m) => m.replace("+clip", "");
  const nice = (m) => m.replace("+clip", " + clip");

  function s(tag, attrs, parent, text) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (text !== undefined) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }
  const svg = (w, h, label) => s("svg", { viewBox: `0 0 ${w} ${h}`, class: "chart", role: "img", "aria-label": label });
  const fit = (el, def) => Math.max(300, Math.min(def, (el.clientWidth || def) - 2));
  const lin = (d0, d1, r0, r1) => (v) => r0 + ((v - d0) / (d1 - d0)) * (r1 - r0);
  const logs = (d0, d1, r0, r1) => (v) => r0 + ((Math.log10(Math.max(v, d0)) - Math.log10(d0)) / (Math.log10(d1) - Math.log10(d0))) * (r1 - r0);
  const tick = (g, attrs, text) => s("text", Object.assign({ class: "tick" }, attrs), g, text);

  // Horizontal bar from x0 to x1: square at the baseline, 4px rounded data end.
  function hbar(g, x0, x1, y, h, fill) {
    const w = Math.max(0, x1 - x0), r = Math.min(4, w, h / 2);
    return s("path", { class: "mark", fill, d: `M${x0},${y}H${x0 + w - r}Q${x0 + w},${y} ${x0 + w},${y + r}V${y + h - r}Q${x0 + w},${y + h} ${x0 + w - r},${y + h}H${x0}Z` }, g);
  }
  // Vertical column from baseline yb up to yt.
  function vbar(g, x, w, yt, yb, fill) {
    const h = Math.max(0, yb - yt), r = Math.min(4, h, w / 2);
    return s("path", { class: "mark", fill, d: `M${x},${yb}V${yt + r}Q${x},${yt} ${x + r},${yt}H${x + w - r}Q${x + w},${yt} ${x + w},${yt + r}V${yb}Z` }, g);
  }
  // Wrap marks in a focusable group with a hit area larger than the mark; the tooltip follows hover and focus.
  function pt(g, tipText, hit) {
    const p = s("g", { class: "pt", tabindex: 0, "data-tip": tipText, "aria-label": tipText, role: "img" }, g);
    if (hit) s(hit.tag, Object.assign({ class: "hit" }, hit.attrs), p);
    return p;
  }

  // ---------- tooltip (hover and keyboard focus)
  const tip = $("#tip");
  function place(x, y) {
    tip.hidden = false;
    const left = Math.min(x + 14, window.innerWidth - tip.offsetWidth - 8);
    const top = y + 14 + tip.offsetHeight > window.innerHeight ? y - tip.offsetHeight - 10 : y + 14;
    tip.style.left = Math.max(8, left) + "px";
    tip.style.top = top + "px";
  }
  document.addEventListener("mousemove", (ev) => {
    const t = ev.target.closest && ev.target.closest("[data-tip]");
    if (!t) { tip.hidden = true; return; }
    tip.textContent = t.getAttribute("data-tip");
    place(ev.clientX, ev.clientY);
  });
  document.addEventListener("focusin", (ev) => {
    const t = ev.target.closest && ev.target.closest("[data-tip]");
    if (!t) { tip.hidden = true; return; }
    tip.textContent = t.getAttribute("data-tip");
    const b = t.getBoundingClientRect();
    place(b.left + b.width / 2, b.bottom);
  });
  document.addEventListener("focusout", () => { tip.hidden = true; });
  document.addEventListener("keydown", (ev) => { if (ev.key === "Escape") tip.hidden = true; });

  function table(rows, cols) {
    const t = document.createElement("table");
    const hr = t.createTHead().insertRow();
    cols.forEach((c) => { const th = document.createElement("th"); th.textContent = c.h; if (c.num) th.className = "num"; hr.appendChild(th); });
    const tb = t.createTBody();
    rows.forEach((r) => {
      const tr = tb.insertRow();
      if (r._best) tr.className = "best";
      cols.forEach((c) => { const td = tr.insertCell(); td.textContent = c.f(r); if (c.num) td.className = "num"; });
    });
    return t;
  }
  function legend(host, items, kind) {
    const lg = document.createElement("div"); lg.className = "legend";
    items.forEach(([name, color]) => {
      const sp = document.createElement("span"); const i = document.createElement("i");
      if (kind) i.className = kind;
      i.style.background = `var(${color})`; sp.appendChild(i); sp.appendChild(document.createTextNode(name)); lg.appendChild(sp);
    });
    host.appendChild(lg);
  }

  function segGroup(attr, onPick) {
    const btns = document.querySelectorAll(`[data-${attr}]`);
    btns.forEach((b) => {
      b.setAttribute("aria-pressed", b.classList.contains("on"));
      b.addEventListener("click", () => {
        btns.forEach((o) => { o.classList.toggle("on", o === b); o.setAttribute("aria-pressed", o === b); });
        onPick(b.getAttribute(`data-${attr}`));
      });
    });
  }

  fetch("data.json").then((r) => r.json()).then(init);

  function init(D) {
    const draws = [];
    const redraw = () => draws.forEach((f) => f());

    // ---------- KPIs
    const rq1 = D.rq1_detection_dedup;
    const tr = (ds) => rq1.find((r) => r.dataset === ds && r.model === "Transformer" && r.analysis === "primary");
    const grp = D.rq2_grouping_accuracy_full_hdfs;
    const llmG = grp.find((r) => r.parser.startsWith("LLM")), drG = grp.find((r) => r.parser === "Drain");
    const tri = D.rq3_triage_results.filter((r) => r.analysis === "primary");
    const det = tri.find((r) => r.ranking === "detector");
    const kpis = [
      { t: "RQ1 · HDFS", v: fmt(tr("HDFS").f1), l: `Transformer F1 on unseen HDFS sessions [${fmt(tr("HDFS").f1_ci_low)}, ${fmt(tr("HDFS").f1_ci_high)}]` },
      { t: "RQ1 · BGL", v: fmt(tr("BGL").f1), l: `Transformer F1 on unseen BGL windows [${fmt(tr("BGL").f1_ci_low)}, ${fmt(tr("BGL").f1_ci_high)}]` },
      { t: "RQ2 · Parsing", v: fmt(llmG.grouping_accuracy), l: `LLM grouping accuracy on 11.2M HDFS lines, vs ${fmt(drG.grouping_accuracy)} for Drain` },
      { t: "RQ3 · Triage", v: `${det.attacks_found}/${det.test_attacks}`, l: `Attacks caught by the detector ranking while reviewing ${pct(det.share_reviewed)} of items (goal: 95%)` },
    ];
    const kh = $("#kpis");
    kpis.forEach((k) => {
      const d = document.createElement("div"); d.className = "kpi";
      [["t", k.t], ["v", k.v], ["l", k.l]].forEach(([c, txt]) => { const e = document.createElement("div"); e.className = c; e.textContent = txt; d.appendChild(e); });
      kh.appendChild(d);
    });

    // ---------- RQ1 detection
    let rq1Metric = "f1", rq1Sens = false;
    function drawRQ1() {
      const host = $("#rq1-charts"); host.innerHTML = "";
      const log = rq1Metric === "false_alarms_per_1k";
      ["HDFS", "BGL"].forEach((ds) => {
        const rows = rq1.filter((r) => r.dataset === ds && (rq1Sens || r.analysis === "primary"));
        const W = fit(host, 1100) > 700 ? 520 : fit(host, 520) - 40, rowH = 44, top = 34, H = top + rows.length * rowH + 36, L = W < 420 ? 104 : 150, R = W - 50;
        const x = log ? logs(1, 1000, L, R) : lin(0, 1, L, R);
        const g = svg(W, H, `${ds}: ${METRIC_NAME[rq1Metric]} by model with 95% intervals`);
        s("text", { x: 0, y: 16, class: "ttl" }, g, `${ds}, deduplicated test set`);
        (log ? [1, 10, 100, 1000] : [0, 0.25, 0.5, 0.75, 1]).forEach((t) => {
          s("line", { x1: x(t), x2: x(t), y1: top - 6, y2: H - 28, class: "gridl" }, g);
          tick(g, { x: x(t), y: H - 10, "text-anchor": "middle" }, log ? t.toLocaleString() : t);
        });
        rows.forEach((r, i) => {
          const y = top + i * rowH + rowH / 2;
          const col = css(MODEL_COLOR[base(r.model)]);
          const prim = r.analysis === "primary";
          s("text", { x: 0, y: y + 4, class: "lbl" }, g, nice(r.model));
          if (!prim) s("text", { x: 0, y: y + 18, "font-size": 11 }, g, "sensitivity");
          const lo = r[rq1Metric + "_ci_low"], hi = r[rq1Metric + "_ci_high"], v = r[rq1Metric];
          const show = (n) => (log ? Number(n).toLocaleString() : fmt(n));
          const p = pt(g, `${nice(r.model)} (${r.parser}), ${r.supervision}: ${METRIC_NAME[rq1Metric]} ${show(v)}, 95% interval ${show(lo)} to ${show(hi)}`,
            { tag: "rect", attrs: { x: Math.min(x(lo), x(v) - 12), y: y - 14, width: Math.max(x(hi), x(v) + 12) - Math.min(x(lo), x(v) - 12), height: 28 } });
          s("line", { class: "mark", x1: x(lo), x2: x(hi), y1: y, y2: y, stroke: col, "stroke-width": 2, "stroke-linecap": "round" }, p);
          s("circle", { class: "mark", cx: x(v), cy: y, r: 6, fill: prim ? col : css("--card"), stroke: prim ? css("--card") : col, "stroke-width": 2 }, p);
          const right = x(hi) + 8 <= W - 40;
          s("text", { x: right ? x(hi) + 8 : x(lo) - 10, y: y + 4, class: "val", "text-anchor": right ? "start" : "end" }, g, show(v));
        });
        const fig = document.createElement("figure"); fig.className = "card"; fig.appendChild(g); host.appendChild(fig);
      });
    }

    // RQ1 paired differences (forest plot), driven by the same metric buttons
    const paired = D.rq1_paired_differences.filter((r) => r.test_set === "dedup" && r.a.startsWith("Transformer") && base(r.b) !== "Transformer" && r.analysis === "primary");
    function drawPaired() {
      const host = $("#rq1-paired"); host.innerHTML = "";
      const lgHost = $("#rq1-paired-legend"); lgHost.innerHTML = "";
      const rows = paired.filter((r) => r.metric === rq1Metric);
      if (!rows.length) { const p = document.createElement("p"); p.className = "note"; p.textContent = "No paired comparison was pre-registered for this metric."; host.appendChild(p); return; }
      rows.sort((a, b) => (a.dataset + a.b).localeCompare(b.dataset + b.b));
      const W = fit(host, 1100), narrow = W < 560, rowH = narrow ? 52 : 38, top = 8, H = top + rows.length * rowH + 30, L = narrow ? 8 : 250, R = W - (narrow ? 64 : 170);
      const lo = Math.min(0, ...rows.map((r) => r.ci_low)), hi = Math.max(0, ...rows.map((r) => r.ci_high));
      const pad = (hi - lo) * 0.06, x = lin(lo - pad, hi + pad, L, R);
      const g = svg(W, H, `Paired ${METRIC_NAME[rq1Metric]} differences, transformer minus baseline`);
      const ticks = [];
      const span = hi - lo, step = span > 100 ? 50 : span > 0.3 ? 0.1 : span > 0.1 ? 0.05 : span > 5 ? 5 : span > 1 ? 1 : 0.01;
      const st = narrow ? step * 2 : step;
      for (let t = Math.ceil((lo - pad) / st) * st; t <= hi + pad + 1e-9; t += st) ticks.push(+t.toFixed(4));
      ticks.forEach((t) => {
        s("line", { x1: x(t), x2: x(t), y1: top, y2: H - 26, class: Math.abs(t) < 1e-9 ? "zero" : "gridl" }, g);
        tick(g, { x: x(t), y: H - 8, "text-anchor": "middle" }, Math.abs(t) < 1e-9 ? "0" : String(t));
      });
      rows.forEach((r, i) => {
        const y = top + i * rowH + rowH / 2 + (narrow ? 8 : 0);
        const clear = r.verdict !== "no clear difference";
        const winner = clear ? base(r.verdict) : null;
        const col = css(winner ? MODEL_COLOR[winner] : "--c6");
        s("text", { x: 0, y: narrow ? y - 14 : y + 4, class: "lbl" }, g, `${r.dataset}: ${nice(r.a)} vs ${nice(r.b)}`);
        const p = pt(g, `${r.dataset}, ${nice(r.a)} minus ${nice(r.b)}: ${METRIC_NAME[r.metric]} ${signed(r.difference)}, 95% interval ${fmt(r.ci_low)} to ${fmt(r.ci_high)}. Verdict: ${nice(r.verdict)}`,
          { tag: "rect", attrs: { x: Math.min(x(r.ci_low), x(r.difference) - 12), y: y - 13, width: Math.max(x(r.ci_high), x(r.difference) + 12) - Math.min(x(r.ci_low), x(r.difference) - 12), height: 26 } });
        s("line", { class: "mark", x1: x(r.ci_low), x2: x(r.ci_high), y1: y, y2: y, stroke: col, "stroke-width": 2, "stroke-linecap": "round" }, p);
        s("circle", { class: "mark", cx: x(r.difference), cy: y, r: 6, fill: col, stroke: css("--card"), "stroke-width": 2 }, p);
        if (W >= 560) s("text", { x: R + 16, y: y + 4, class: "val" }, g, clear ? `${nice(r.verdict)} better` : "no clear difference");
        else s("text", { x: R + 8, y: y + 4, class: "val" }, g, signed(r.difference, Math.abs(r.difference) >= 10 ? 0 : 3));
      });
      host.appendChild(g);
      legend(lgHost, [["Transformer better", "--c3"], ["Baseline better", "--c2"], ["No clear difference", "--c6"]]);
    }
    segGroup("rq1", (m) => { rq1Metric = m; drawRQ1(); drawPaired(); });
    $("#rq1-sens").addEventListener("change", (e) => { rq1Sens = e.target.checked; drawRQ1(); });
    draws.push(drawRQ1, drawPaired);
    const best = {}; rq1.filter((r) => r.analysis === "primary").forEach((r) => { if (!best[r.dataset] || r.f1 > best[r.dataset].f1) best[r.dataset] = r; });
    $("#rq1-table").appendChild(table(rq1.map((r) => Object.assign({ _best: best[r.dataset] === r }, r)), [
      { h: "Dataset", f: (r) => r.dataset }, { h: "Model", f: (r) => r.model }, { h: "Parser", f: (r) => r.parser },
      { h: "Analysis", f: (r) => r.analysis }, { h: "Precision", num: 1, f: (r) => fmt(r.precision) }, { h: "Recall", num: 1, f: (r) => fmt(r.recall) },
      { h: "F1 [95% CI]", num: 1, f: (r) => `${fmt(r.f1)} [${fmt(r.f1_ci_low)}, ${fmt(r.f1_ci_high)}]` },
      { h: "AUPRC", num: 1, f: (r) => fmt(r.auprc) }, { h: "False alarms / 1k", num: 1, f: (r) => fmt(r.false_alarms_per_1k, 1) },
    ]));
    $("#rq1-paired-table").appendChild(table(D.rq1_paired_differences, [
      { h: "Dataset", f: (r) => r.dataset }, { h: "Test set", f: (r) => r.test_set }, { h: "A", f: (r) => r.a }, { h: "B", f: (r) => r.b },
      { h: "Metric", f: (r) => METRIC_NAME[r.metric] || r.metric }, { h: "A minus B [95% CI]", num: 1, f: (r) => `${signed(r.difference)} [${fmt(r.ci_low)}, ${fmt(r.ci_high)}]` },
      { h: "Verdict", f: (r) => r.verdict },
    ]));

    // ---------- RQ2 grouping
    function drawGroup() {
      const host = $("#rq2-group"); host.innerHTML = "";
      const W = fit(host, 520), rowH = 40, top = 6, H = top + grp.length * rowH + 30, L = W < 420 ? 110 : 130, R = W - 50;
      const x = lin(0.8, 1, L, R);
      const g = svg(W, H, "Grouping accuracy on full HDFS by parser");
      [0.8, 0.85, 0.9, 0.95, 1].forEach((t) => { s("line", { x1: x(t), x2: x(t), y1: top, y2: H - 24, class: "gridl" }, g); tick(g, { x: x(t), y: H - 6, "text-anchor": "middle" }, t.toFixed(2)); });
      grp.forEach((r, i) => {
        const y = top + i * rowH, bh = 22, by = y + (rowH - bh) / 2;
        s("text", { x: 0, y: y + rowH / 2 + 4, class: "lbl" }, g, PARSER_NAME[r.parser] || r.parser);
        const p = pt(g, `${PARSER_NAME[r.parser] || r.parser}: grouping accuracy ${fmt(r.grouping_accuracy, 4)}; ${r.parser_events} event types found (${r.true_events} true)`,
          { tag: "rect", attrs: { x: L, y: y + 2, width: R - L, height: rowH - 4 } });
        hbar(p, L, x(r.grouping_accuracy), by, bh, css(PARSER_COLOR[r.parser] || "--c6"));
        s("text", { x: x(r.grouping_accuracy) + 8, y: y + rowH / 2 + 4, class: "val" }, g, fmt(r.grouping_accuracy));
      });
      host.appendChild(g);
    }
    draws.push(drawGroup);
    $("#rq2-group-table").appendChild(table(grp, [
      { h: "Parser", f: (r) => PARSER_NAME[r.parser] || r.parser }, { h: "Grouping accuracy", num: 1, f: (r) => fmt(r.grouping_accuracy, 4) },
      { h: "Event types found", num: 1, f: (r) => r.parser_events }, { h: "True event types", num: 1, f: (r) => r.true_events },
    ]));

    // ---------- RQ2 downstream
    let rq2Key = "HDFS|LogRobust+clip";
    function drawDown() {
      const host = $("#rq2-down"); host.innerHTML = "";
      const [ds, model] = rq2Key.split("|");
      const rows = D.rq2_downstream_detection.filter((r) => r.dataset === ds && r.model === model);
      const W = fit(host, 520), H = 250, top = 14, bottom = 34, L = 40, R = W - 10;
      const y = lin(0, 1, H - bottom, top);
      const g = svg(W, H, `Downstream F1 by parser, ${ds} ${nice(model)}`);
      [0, 0.25, 0.5, 0.75, 1].forEach((t) => { s("line", { x1: L, x2: R, y1: y(t), y2: y(t), class: t === 0 ? "axis" : "gridl" }, g); tick(g, { x: L - 8, y: y(t) + 4, "text-anchor": "end" }, t); });
      const bw = (R - L) / rows.length;
      rows.forEach((r, i) => {
        const cx = L + bw * i + bw / 2, w = 24;
        const p = pt(g, `${PARSER_NAME[r.parser]}: F1 ${fmt(r.f1_mean)} ± ${fmt(r.f1_sd)} (seed sd); AUPRC ${fmt(r.auprc_mean)}; ${fmt(r.false_alarms_per_1k_mean, 1)} false alarms per 1,000`,
          { tag: "rect", attrs: { x: cx - bw / 2 + 4, y: top, width: bw - 8, height: H - bottom - top } });
        vbar(p, cx - w / 2, w, y(r.f1_mean), y(0), css(PARSER_COLOR[r.parser]));
        const lo = Math.max(0, r.f1_mean - r.f1_sd), hi = Math.min(1, r.f1_mean + r.f1_sd);
        s("line", { x1: cx, x2: cx, y1: y(lo), y2: y(hi), stroke: css("--ink"), "stroke-width": 1.5 }, p);
        s("line", { x1: cx - 5, x2: cx + 5, y1: y(hi), y2: y(hi), stroke: css("--ink"), "stroke-width": 1.5 }, p);
        s("text", { x: cx, y: y(hi) - 6, "text-anchor": "middle", class: "val" }, g, fmt(r.f1_mean));
        s("text", { x: cx, y: H - 12, "text-anchor": "middle", class: "lbl" }, g, PARSER_NAME[r.parser]);
      });
      host.appendChild(g);
    }
    segGroup("rq2", (k) => { rq2Key = k; drawDown(); });
    draws.push(drawDown);
    $("#rq2-down-table").appendChild(table(D.rq2_downstream_detection, [
      { h: "Dataset", f: (r) => r.dataset }, { h: "Detector", f: (r) => nice(r.model) }, { h: "Parser", f: (r) => PARSER_NAME[r.parser] || r.parser },
      { h: "F1 (mean ± sd)", num: 1, f: (r) => `${fmt(r.f1_mean)} ± ${fmt(r.f1_sd)}` }, { h: "AUPRC", num: 1, f: (r) => fmt(r.auprc_mean) },
      { h: "False alarms / 1k", num: 1, f: (r) => fmt(r.false_alarms_per_1k_mean, 1) },
    ]));
    $("#rq2-table").appendChild(table(D.rq2_parsing_accuracy_sample, [
      { h: "Dataset", f: (r) => r.dataset }, { h: "Parser", f: (r) => r.parser },
      { h: "Grouping acc.", num: 1, f: (r) => fmt(r.grouping_accuracy) }, { h: "Parsing acc.", num: 1, f: (r) => fmt(r.parsing_accuracy) },
      { h: "Templates (true)", num: 1, f: (r) => `${r.parser_templates ?? "–"} (${r.true_templates})` },
      { h: "Seconds / 1k lines", num: 1, f: (r) => fmt(r.seconds_per_1k_lines, 3) },
    ]));

    // ---------- RQ3 scatter
    const LABEL_POS = {
      llm: [-12, -12, "end"], severity_rule: [-12, 18, "end"], detector: [14, 16, "start"], "llm+detector": [14, -8, "start"],
      time_order: [-12, 4, "end"], "random (mean of 100)": [-12, 4, "end"],
    };
    function drawScatter() {
      const host = $("#rq3-scatter"); host.innerHTML = "";
      const W = fit(host, 640), H = 380, L = 54, R = W - 16, top = 14, bottom = 46;
      const x = lin(0, 1, L, R), y = lin(0.4, 1.02, H - bottom, top);
      const g = svg(W, H, "Test recall against share of items reviewed, per ranking");
      s("rect", { x: x(0), y: y(1.02), width: x(0.97) - x(0), height: y(0.95) - y(1.02), fill: css("--goal") }, g);
      s("text", { x: x(0.02), y: y(0.955) - 6, fill: css("--ink"), "font-weight": 600 }, g, W < 520 ? "goal" : "goal: ≥ 95% recall, less work");
      [0, 0.25, 0.5, 0.75, 1].forEach((t) => { s("line", { x1: x(t), x2: x(t), y1: top, y2: H - bottom, class: "gridl" }, g); tick(g, { x: x(t), y: H - bottom + 18, "text-anchor": "middle" }, pct(t, 0)); });
      [0.4, 0.6, 0.8, 0.95].forEach((t) => { s("line", { x1: L, x2: R, y1: y(t), y2: y(t), class: t === 0.95 ? "goal-line" : "gridl" }, g); tick(g, { x: L - 8, y: y(t) + 4, "text-anchor": "end" }, pct(t, 0)); });
      s("text", { x: (L + R) / 2, y: H - 6, "text-anchor": "middle" }, g, "Share of test items reviewed (workload)");
      s("text", { x: 14, y: (top + H - bottom) / 2, transform: `rotate(-90 14 ${(top + H - bottom) / 2})`, "text-anchor": "middle" }, g, "Test recall");
      // baselines first so the three main rankings draw on top
      tri.slice().sort((a, b) => (RANK_COLOR[a.ranking] === "--c6" ? -1 : 0) - (RANK_COLOR[b.ranking] === "--c6" ? -1 : 0)).forEach((r) => {
        const cx = x(r.share_reviewed), cy = y(r.test_recall), col = css(RANK_COLOR[r.ranking]);
        const p = pt(g, `${RANK_NAME[r.ranking]}: ${Math.round(r.attacks_found)} of ${r.test_attacks} attacks (${pct(r.test_recall)}) while reviewing ${pct(r.share_reviewed)} of items. Meets the goal: ${r.meets_95pct_recall ? "yes" : "no"}`,
          { tag: "circle", attrs: { cx, cy, r: 14 } });
        s("circle", { class: "mark", cx, cy, r: 7, fill: col, stroke: css("--card"), "stroke-width": 2 }, p);
        const [dx, dy, a] = LABEL_POS[r.ranking] || [10, 4, "start"];
        s("text", { x: cx + dx, y: cy + dy, "text-anchor": a, class: "lbl" }, g, RANK_NAME[r.ranking]);
      });
      host.appendChild(g);
      legend(host, [["Detector", "--c1"], ["LLM + detector", "--c2"], ["LLM", "--c3"], ["Baselines", "--c6"]]);
    }
    draws.push(drawScatter);
    $("#rq3-table").appendChild(table(tri, [
      { h: "Ranking", f: (r) => RANK_NAME[r.ranking] }, { h: "Attacks found", num: 1, f: (r) => `${Math.round(r.attacks_found)} / ${r.test_attacks}` },
      { h: "Recall", num: 1, f: (r) => pct(r.test_recall) }, { h: "Share reviewed", num: 1, f: (r) => pct(r.share_reviewed) },
      { h: "Precision @10", num: 1, f: (r) => fmt(r.precision_top10, 2) }, { h: "Precision @50", num: 1, f: (r) => fmt(r.precision_top50, 2) },
      { h: "Meets 95% goal", f: (r) => r.meets_95pct_recall },
    ]));

    // ---------- RQ3 hindsight workload (descriptive, from the test curve)
    const curve = D.rq3_workload_at_recall_test_curve.slice().sort((a, b) => a["share_at_recall_0.95"] - b["share_at_recall_0.95"]);
    function drawHindsight() {
      const host = $("#rq3-hindsight"); host.innerHTML = "";
      const W = fit(host, 1100), rowH = 34, top = 4, H = top + curve.length * rowH + 28, L = W < 520 ? 140 : 170, R = W - 60;
      const x = lin(0, 1, L, R);
      const g = svg(W, H, "Share of test items needed to reach 95% recall, per ranking");
      [0, 0.25, 0.5, 0.75, 1].forEach((t) => { s("line", { x1: x(t), x2: x(t), y1: top, y2: H - 22, class: t === 0 ? "axis" : "gridl" }, g); tick(g, { x: x(t), y: H - 6, "text-anchor": "middle" }, pct(t, 0)); });
      curve.forEach((r, i) => {
        const y = top + i * rowH, v = r["share_at_recall_0.95"];
        s("text", { x: 0, y: y + rowH / 2 + 4, class: "lbl" }, g, RANK_NAME[r.ranking]);
        const p = pt(g, `${RANK_NAME[r.ranking]}: ${pct(v)} of items for 95% recall; ${pct(r["share_at_recall_0.90"])} for 90%; ${pct(r["share_at_recall_1.00"])} for every attack`,
          { tag: "rect", attrs: { x: L, y: y + 2, width: R - L, height: rowH - 4 } });
        hbar(p, L, x(v), y + (rowH - 20) / 2, 20, css(RANK_COLOR[r.ranking]));
        s("text", { x: x(v) + 8, y: y + rowH / 2 + 4, class: "val" }, g, pct(v));
      });
      host.appendChild(g);
    }
    draws.push(drawHindsight);
    $("#rq3-curve-table").appendChild(table(D.rq3_workload_at_recall_test_curve, [
      { h: "Ranking", f: (r) => RANK_NAME[r.ranking] }, { h: "Share for 90% recall", num: 1, f: (r) => pct(r["share_at_recall_0.90"]) },
      { h: "Share for 95% recall", num: 1, f: (r) => pct(r["share_at_recall_0.95"]) }, { h: "Share for 100% recall", num: 1, f: (r) => pct(r["share_at_recall_1.00"]) },
    ]));

    // ---------- ratings
    function drawRatings() {
      const host = $("#rq3-ratings"); host.innerHTML = "";
      const rows = D.rq3_explanation_ratings;
      const W = fit(host, 360), rowH = 50, H = rows.length * rowH + 26, L = 92, R = W - 40;
      const x = lin(1, 5, L, R);
      const g = svg(W, H, "Mean explanation ratings per criterion, two passes");
      [1, 2, 3, 4, 5].forEach((t) => { s("line", { x1: x(t), x2: x(t), y1: 0, y2: H - 22, class: t === 1 ? "axis" : "gridl" }, g); tick(g, { x: x(t), y: H - 6, "text-anchor": "middle" }, t); });
      rows.forEach((r, i) => {
        const y0 = i * rowH + 6;
        s("text", { x: 0, y: y0 + 22, class: "lbl" }, g, r.criterion[0].toUpperCase() + r.criterion.slice(1));
        [["mean_rater_a", "--c1", "Pass A"], ["mean_rater_b", "--c2", "Pass B"]].forEach(([k, c, n], j) => {
          const p = pt(g, `${r.criterion}, ${n}: mean ${fmt(r[k], 2)}. Agreement between passes: Cohen's kappa ${fmt(r.kappa, 2)} (quadratic ${fmt(r.kappa_quadratic, 2)})`,
            { tag: "rect", attrs: { x: L, y: y0 + j * 17 - 1, width: R - L, height: 16 } });
          hbar(p, L, x(r[k]), y0 + j * 17, 14, css(c));
          s("text", { x: x(r[k]) + 6, y: y0 + j * 17 + 11, class: "val" }, g, fmt(r[k], 2));
        });
      });
      host.appendChild(g);
      legend(host, [["Pass A", "--c1"], ["Pass B", "--c2"]], "bar");
    }
    draws.push(drawRatings);

    // ---------- robustness
    let robMode = "detectors";
    function drawRob() {
      const host = $("#rob-charts"); host.innerHTML = "";
      const all = D.robustness_f1_drop;
      ["HDFS", "BGL"].forEach((ds) => {
        let series;
        if (robMode === "detectors") {
          series = [["Drain", "DeepLog"], ["Drain", "LogRobust"], ["none", "Transformer"]].map(([p, m]) => ({
            name: `${m} (${p === "none" ? "no parser" : p})`, color: MODEL_COLOR[m], rows: all.filter((r) => r.dataset === ds && r.parser === p && r.detector === m),
          }));
        } else {
          series = ["Drain", "Mask", "LLM"].map((p) => ({
            name: PARSER_NAME[p], color: PARSER_COLOR[p], rows: all.filter((r) => r.dataset === ds && r.parser === p && r.detector === robMode),
          }));
        }
        series.forEach((se) => se.rows.sort((a, b) => a.rate - b.rate));
        const lows = series.flatMap((se) => se.rows.map((r) => r.ci_low));
        const yMin = Math.min(-0.05, Math.floor(Math.min(...lows) * 20) / 20);
        const W = fit(host, 1100) > 700 ? 520 : fit(host, 520) - 40, H = 300, L = 52, R = W - 62, top = 30, bottom = 40;
        const xs = { 0.05: L + 20, 0.1: (L + R) / 2 - 40, 0.2: R - 10 };
        const y = lin(yMin, 0.01, H - bottom, top);
        const g = svg(W, H, `${ds}: F1 drop by share of altered lines`);
        s("text", { x: 0, y: 16, class: "ttl" }, g, `${ds}, deduplicated test set`);
        const step = yMin < -0.2 ? 0.1 : 0.05;
        for (let t = 0; t >= yMin - 1e-9; t -= step) {
          s("line", { x1: L, x2: R, y1: y(t), y2: y(t), class: Math.abs(t) < 1e-9 ? "zero" : "gridl" }, g);
          tick(g, { x: L - 8, y: y(t) + 4, "text-anchor": "end" }, t.toFixed(2));
        }
        [0.05, 0.1, 0.2].forEach((r) => tick(g, { x: xs[r], y: H - 16, "text-anchor": "middle" }, `${Math.round(r * 100)}%${W < 420 ? "" : " altered"}`));
        const ends = [];
        series.forEach((se) => {
          const col = css(se.color);
          const band = se.rows.map((r) => `${xs[r.rate]},${y(r.ci_high)}`).concat(se.rows.slice().reverse().map((r) => `${xs[r.rate]},${y(r.ci_low)}`));
          s("polygon", { points: band.join(" "), fill: col, opacity: 0.12 }, g);
          s("polyline", { points: se.rows.map((r) => `${xs[r.rate]},${y(r.f1_drop)}`).join(" "), fill: "none", stroke: col, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }, g);
        });
        series.forEach((se) => {
          const col = css(se.color);
          se.rows.forEach((r) => {
            const p = pt(g, `${se.name} with ${Math.round(r.rate * 100)}% altered: F1 drop ${signed(r.f1_drop)}, 95% interval ${fmt(r.ci_low)} to ${fmt(r.ci_high)}; clean F1 ${fmt(r.clean_f1_seed_mean)}`,
              { tag: "circle", attrs: { cx: xs[r.rate], cy: y(r.f1_drop), r: 12 } });
            s("circle", { class: "mark", cx: xs[r.rate], cy: y(r.f1_drop), r: 5, fill: col, stroke: css("--card"), "stroke-width": 2 }, p);
          });
          const last = se.rows[se.rows.length - 1];
          if (last) ends.push({ y: y(last.f1_drop), v: last.f1_drop });
        });
        ends.sort((a, b) => a.y - b.y);
        for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 14) ends[i].y = ends[i - 1].y + 14;
        ends.forEach((e) => s("text", { x: R + 8, y: e.y + 4, class: "val" }, g, signed(e.v)));
        const fig = document.createElement("figure"); fig.className = "card"; fig.appendChild(g);
        legend(fig, series.map((se) => [se.name, se.color]), "line");
        host.appendChild(fig);
      });
    }
    segGroup("rob", (m) => { robMode = m; drawRob(); });
    draws.push(drawRob);
    $("#rob-table").appendChild(table(D.robustness_f1_drop, [
      { h: "Dataset", f: (r) => r.dataset }, { h: "Detector", f: (r) => r.detector }, { h: "Parser", f: (r) => (r.parser === "none" ? "no parser" : PARSER_NAME[r.parser] || r.parser) },
      { h: "Altered", num: 1, f: (r) => pct(r.rate, 0) }, { h: "Clean F1", num: 1, f: (r) => fmt(r.clean_f1_seed_mean) },
      { h: "F1 drop [95% CI]", num: 1, f: (r) => `${signed(r.f1_drop)} [${fmt(r.ci_low)}, ${fmt(r.ci_high)}]` },
    ]));

    // ---------- data and status
    const sl = $("#status-list");
    D.status_of_planned_measures.forEach((r) => {
      const li = document.createElement("li");
      const left = document.createElement("div");
      const rq = document.createElement("div"); rq.className = "rq"; rq.textContent = r.rq; left.appendChild(rq);
      const b = document.createElement("span"); const st = String(r.status);
      b.className = "badge " + (st.startsWith("done") ? "done" : st.startsWith("dropped") ? "dropped" : "replaced");
      b.textContent = st[0].toUpperCase() + st.slice(1); left.appendChild(b);
      const right = document.createElement("div");
      const m = document.createElement("span"); m.className = "m"; m.textContent = r.measure[0].toUpperCase() + r.measure.slice(1); right.appendChild(m);
      const n = document.createElement("span"); n.className = "n"; n.textContent = r.note; right.appendChild(n);
      li.appendChild(left); li.appendChild(right); sl.appendChild(li);
    });
    $("#atlas-table").appendChild(table(D.rq3_dataset, [
      { h: "Split", f: (r) => r.split }, { h: "Items", num: 1, f: (r) => Number(r.items).toLocaleString() },
      { h: "Attacks", num: 1, f: (r) => `${r.attacks_hand_checked} (${r.attacks_original})` }, { h: "Runs", f: (r) => r.attack_runs },
      { h: "Period (UTC)", f: (r) => r.period_utc },
    ]));

    // ---------- nav: highlight the section in view
    const links = [...document.querySelectorAll("nav a")];
    const byId = Object.fromEntries(links.map((a) => [a.getAttribute("href").slice(1), a]));
    if ("IntersectionObserver" in window) {
      const io = new IntersectionObserver((entries) => {
        entries.forEach((e) => {
          if (!e.isIntersecting) return;
          links.forEach((a) => a.classList.remove("active"));
          const a = byId[e.target.id];
          if (a) { a.classList.add("active"); const nav = a.parentElement; if (nav.scrollWidth > nav.clientWidth) nav.scrollTo({ left: a.offsetLeft - 16, behavior: "smooth" }); }
        });
      }, { rootMargin: "-45% 0px -50% 0px" });
      document.querySelectorAll("section[id]").forEach((sec) => io.observe(sec));
    }

    let rt; window.addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(redraw, 150); });

    // theme toggle (remembered per browser)
    const root = document.documentElement;
    try { const saved = localStorage.getItem("theme"); if (saved) root.setAttribute("data-theme", saved); } catch (e) { /* storage unavailable */ }
    redraw();
    $("#theme").addEventListener("click", () => {
      const dark = root.getAttribute("data-theme") ? root.getAttribute("data-theme") === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
      const next = dark ? "light" : "dark";
      root.setAttribute("data-theme", next);
      try { localStorage.setItem("theme", next); } catch (e) { /* ignore */ }
      redraw();
    });
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", redraw);
  }
})();
