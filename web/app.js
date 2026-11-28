/* Results dashboard. Every number comes from data.json, built from results/tables/. */
(function () {
  "use strict";

  const NS = "http://www.w3.org/2000/svg";
  const MODEL_COLOR = { DeepLog: "--c1", LogRobust: "--c2", Transformer: "--c3" };
  const PARSER_COLOR = { Drain: "--c1", Mask: "--c2", LLM: "--c3", GroundTruth: "--c4", "LLM (Qwen3-4B)": "--c3" };
  const RANK_COLOR = {
    llm: "--c1", detector: "--c2", "llm+detector": "--c3",
    severity_rule: "--c4", time_order: "--c5", "random (mean of 100)": "--c6",
  };
  const RANK_NAME = {
    llm: "LLM", detector: "Detector", "llm+detector": "LLM + detector",
    severity_rule: "Severity rule", time_order: "Time order", "random (mean of 100)": "Random (mean of 100)",
  };
  const PARSER_NAME = { Drain: "Drain", Mask: "Digit mask", LLM: "LLM", GroundTruth: "Ground truth", "LLM (Qwen3-4B)": "LLM (Qwen3-4B)" };

  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const $ = (s) => document.querySelector(s);
  const fmt = (x, d = 3) => (x === null || x === undefined ? "–" : Number(x).toFixed(d));
  const pct = (x, d = 1) => (x === null || x === undefined ? "–" : (100 * x).toFixed(d) + "%");
  const base = (m) => m.replace("+clip", "");

  function s(tag, attrs, parent, text) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (text !== undefined) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }
  function svg(w, h, label) {
    const e = s("svg", { viewBox: `0 0 ${w} ${h}`, class: "chart", role: "img", "aria-label": label });
    return e;
  }
  const fit = (el, def) => Math.max(320, Math.min(def, (el.clientWidth || def) - 2));
  const lin = (d0, d1, r0, r1) => (v) => r0 + ((v - d0) / (d1 - d0)) * (r1 - r0);
  const logs = (d0, d1, r0, r1) => (v) => r0 + ((Math.log10(Math.max(v, d0)) - Math.log10(d0)) / (Math.log10(d1) - Math.log10(d0))) * (r1 - r0);

  // tooltip
  const tip = $("#tip");
  document.addEventListener("mousemove", (ev) => {
    const t = ev.target.closest && ev.target.closest("[data-tip]");
    if (!t) { tip.hidden = true; return; }
    tip.textContent = t.getAttribute("data-tip");
    tip.hidden = false;
    const x = Math.min(ev.clientX + 14, window.innerWidth - tip.offsetWidth - 8);
    tip.style.left = x + "px";
    tip.style.top = ev.clientY + 14 + "px";
  });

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

  function segGroup(attr, onPick) {
    document.querySelectorAll(`[data-${attr}]`).forEach((b) => {
      b.addEventListener("click", () => {
        document.querySelectorAll(`[data-${attr}]`).forEach((o) => o.classList.toggle("on", o === b));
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
    const dl20 = D.robustness_f1_drop.find((r) => r.dataset === "HDFS" && r.detector === "DeepLog" && r.parser === "Drain" && r.rate === 0.2);
    const kpis = [
      { t: "RQ1 · HDFS", v: fmt(tr("HDFS").f1), l: `Transformer F1 on unseen HDFS sessions [${fmt(tr("HDFS").f1_ci_low)}, ${fmt(tr("HDFS").f1_ci_high)}]` },
      { t: "RQ1 · BGL", v: fmt(tr("BGL").f1), l: `Transformer F1 on unseen BGL windows [${fmt(tr("BGL").f1_ci_low)}, ${fmt(tr("BGL").f1_ci_high)}]` },
      { t: "RQ2 · Parsing", v: fmt(llmG.grouping_accuracy), l: `LLM grouping accuracy on 11.2M HDFS lines, vs ${fmt(drG.grouping_accuracy)} for Drain` },
      { t: "RQ3 · Triage", v: `${det.attacks_found}/${det.test_attacks}`, l: `Attacks caught by the detector ranking while reviewing ${pct(det.share_reviewed)} of items (goal: 95%)` },
    ];
    $("#kpis").innerHTML = kpis.map((k) => `<div class="kpi"><div class="t">${k.t}</div><div class="v">${k.v}</div><div class="l">${k.l}</div></div>`).join("");

    // ---------- RQ1
    let rq1Metric = "f1", rq1Sens = false;
    function drawRQ1() {
      const host = $("#rq1-charts"); host.innerHTML = "";
      const log = rq1Metric === "false_alarms_per_1k";
      ["HDFS", "BGL"].forEach((ds) => {
        const rows = rq1.filter((r) => r.dataset === ds && (rq1Sens || r.analysis === "primary"));
        const W = fit(host, 1100) > 700 ? 520 : fit(host, 520) - 40, rowH = 44, top = 34, H = top + rows.length * rowH + 36, L = W < 420 ? 104 : 150, R = W - 50;
        const x = log ? logs(1, 1000, L, R) : lin(0, 1, L, R);
        const g = svg(W, H, `${ds} ${rq1Metric} by model`);
        s("text", { x: 0, y: 16, class: "ttl" }, g, `${ds}, deduplicated test set`);
        const ticks = log ? [1, 10, 100, 1000] : [0, 0.25, 0.5, 0.75, 1];
        ticks.forEach((t) => {
          s("line", { x1: x(t), x2: x(t), y1: top - 6, y2: H - 28, class: "gridl" }, g);
          s("text", { x: x(t), y: H - 10, "text-anchor": "middle" }, g, log ? t.toLocaleString() : t);
        });
        rows.forEach((r, i) => {
          const y = top + i * rowH + rowH / 2;
          const col = css(MODEL_COLOR[base(r.model)]);
          const prim = r.analysis === "primary";
          s("text", { x: 0, y: y + 4, class: "lbl" }, g, r.model.replace("+clip", " + clip"));
          if (!prim) s("text", { x: 0, y: y + 18, "font-size": 11 }, g, "sensitivity");
          const lo = r[rq1Metric + "_ci_low"], hi = r[rq1Metric + "_ci_high"], v = r[rq1Metric];
          s("line", { x1: x(lo), x2: x(hi), y1: y, y2: y, stroke: col, "stroke-width": 3, "stroke-linecap": "round" }, g);
          const c = s("circle", { cx: x(v), cy: y, r: 7, fill: prim ? col : css("--card"), stroke: col, "stroke-width": 2.5 }, g);
          c.setAttribute("data-tip", `${r.model} (${r.parser}) · ${rq1Metric.replace(/_/g, " ")} ${log ? v : fmt(v)} [${log ? lo : fmt(lo)}, ${log ? hi : fmt(hi)}] · ${r.supervision}`);
          const right = x(hi) + 8 <= W - 40;
          s("text", { x: right ? x(hi) + 8 : x(lo) - 10, y: y + 4, class: "val", "text-anchor": right ? "start" : "end" }, g, log ? v : fmt(v));
        });
        const fig = document.createElement("figure"); fig.className = "card"; fig.appendChild(g); host.appendChild(fig);
      });
    }
    segGroup("rq1", (m) => { rq1Metric = m; drawRQ1(); });
    $("#rq1-sens").addEventListener("change", (e) => { rq1Sens = e.target.checked; drawRQ1(); });
    draws.push(drawRQ1);
    const best = {}; rq1.filter((r) => r.analysis === "primary").forEach((r) => { if (!best[r.dataset] || r.f1 > best[r.dataset].f1) best[r.dataset] = r; });
    $("#rq1-table").appendChild(table(rq1.map((r) => Object.assign({ _best: best[r.dataset] === r }, r)), [
      { h: "Dataset", f: (r) => r.dataset }, { h: "Model", f: (r) => r.model }, { h: "Parser", f: (r) => r.parser },
      { h: "Analysis", f: (r) => r.analysis }, { h: "Precision", num: 1, f: (r) => fmt(r.precision) }, { h: "Recall", num: 1, f: (r) => fmt(r.recall) },
      { h: "F1 [95% CI]", num: 1, f: (r) => `${fmt(r.f1)} [${fmt(r.f1_ci_low)}, ${fmt(r.f1_ci_high)}]` },
      { h: "AUPRC", num: 1, f: (r) => fmt(r.auprc) }, { h: "False alarms / 1k", num: 1, f: (r) => fmt(r.false_alarms_per_1k, 1) },
    ]));

    // ---------- RQ2 grouping
    function drawGroup() {
      const host = $("#rq2-group"); host.innerHTML = "";
      const W = fit(host, 520), rowH = 46, top = 6, H = top + grp.length * rowH + 30, L = W < 420 ? 110 : 130, R = W - 50;
      const x = lin(0.8, 1, L, R);
      const g = svg(W, H, "Grouping accuracy on full HDFS by parser");
      [0.8, 0.85, 0.9, 0.95, 1].forEach((t) => { s("line", { x1: x(t), x2: x(t), y1: top, y2: H - 24, class: "gridl" }, g); s("text", { x: x(t), y: H - 6, "text-anchor": "middle" }, g, t.toFixed(2)); });
      grp.forEach((r, i) => {
        const y = top + i * rowH;
        s("text", { x: 0, y: y + rowH / 2 + 4, class: "lbl" }, g, PARSER_NAME[r.parser] || r.parser);
        const b = s("rect", { x: L, y: y + 8, width: x(r.grouping_accuracy) - L, height: rowH - 16, rx: 4, fill: css(PARSER_COLOR[r.parser] || "--c6") }, g);
        b.setAttribute("data-tip", `${r.parser}: ${fmt(r.grouping_accuracy, 4)} grouping accuracy · ${r.parser_events} events found (${r.true_events} true)`);
        s("text", { x: x(r.grouping_accuracy) + 8, y: y + rowH / 2 + 4, class: "val" }, g, fmt(r.grouping_accuracy));
      });
      host.appendChild(g);
    }
    draws.push(drawGroup);

    // ---------- RQ2 downstream
    let rq2Key = "HDFS|LogRobust+clip";
    function drawDown() {
      const host = $("#rq2-down"); host.innerHTML = "";
      const [ds, model] = rq2Key.split("|");
      const rows = D.rq2_downstream_detection.filter((r) => r.dataset === ds && r.model === model);
      const W = fit(host, 520), H = 250, top = 10, bottom = 34, L = 40, R = W - 10;
      const y = lin(0, 1, H - bottom, top);
      const g = svg(W, H, `Downstream F1 by parser, ${ds} ${model}`);
      [0, 0.25, 0.5, 0.75, 1].forEach((t) => { s("line", { x1: L, x2: R, y1: y(t), y2: y(t), class: "gridl" }, g); s("text", { x: L - 8, y: y(t) + 4, "text-anchor": "end" }, g, t); });
      const bw = (R - L) / rows.length;
      rows.forEach((r, i) => {
        const cx = L + bw * i + bw / 2, w = Math.min(70, bw * 0.55);
        const b = s("rect", { x: cx - w / 2, y: y(r.f1_mean), width: w, height: y(0) - y(r.f1_mean), rx: 4, fill: css(PARSER_COLOR[r.parser]) }, g);
        b.setAttribute("data-tip", `${PARSER_NAME[r.parser]}: F1 ${fmt(r.f1_mean)} ± ${fmt(r.f1_sd)} · AUPRC ${fmt(r.auprc_mean)} · ${fmt(r.false_alarms_per_1k_mean, 1)} false alarms / 1k`);
        const lo = Math.max(0, r.f1_mean - r.f1_sd), hi = Math.min(1, r.f1_mean + r.f1_sd);
        s("line", { x1: cx, x2: cx, y1: y(lo), y2: y(hi), stroke: css("--ink"), "stroke-width": 1.5 }, g);
        s("text", { x: cx, y: y(hi) - 6, "text-anchor": "middle", class: "val" }, g, fmt(r.f1_mean));
        s("text", { x: cx, y: H - 12, "text-anchor": "middle", class: "lbl" }, g, PARSER_NAME[r.parser]);
      });
      host.appendChild(g);
    }
    segGroup("rq2", (k) => { rq2Key = k; drawDown(); });
    draws.push(drawDown);
    $("#rq2-table").appendChild(table(D.rq2_parsing_accuracy_sample, [
      { h: "Dataset", f: (r) => r.dataset }, { h: "Parser", f: (r) => r.parser },
      { h: "Grouping acc.", num: 1, f: (r) => fmt(r.grouping_accuracy) }, { h: "Parsing acc.", num: 1, f: (r) => fmt(r.parsing_accuracy) },
      { h: "Templates (true)", num: 1, f: (r) => `${r.parser_templates ?? "–"} (${r.true_templates})` },
      { h: "Seconds / 1k lines", num: 1, f: (r) => fmt(r.seconds_per_1k_lines, 3) },
    ]));

    // ---------- RQ3 scatter
    const LABEL_POS = {
      llm: [-10, -12, "end"], severity_rule: [-10, 16, "end"], detector: [12, 16, "start"], "llm+detector": [12, -8, "start"],
      time_order: [-10, 4, "end"], "random (mean of 100)": [-10, 4, "end"],
    };
    function drawScatter() {
      const host = $("#rq3-scatter"); host.innerHTML = "";
      const W = fit(host, 640), H = 380, L = 54, R = W - 16, top = 14, bottom = 46;
      const x = lin(0, 1, L, R), y = lin(0.4, 1.02, H - bottom, top);
      const g = svg(W, H, "Test recall against share reviewed per ranking");
      s("rect", { x: x(0), y: y(1.02), width: x(0.97) - x(0), height: y(0.95) - y(1.02), fill: css("--goal") }, g);
      s("text", { x: x(0.02), y: y(0.955) - 6, fill: css("--c3"), "font-weight": 600 }, g, W < 520 ? "goal" : "goal: ≥ 95% recall, less work");
      [0, 0.25, 0.5, 0.75, 1].forEach((t) => { s("line", { x1: x(t), x2: x(t), y1: top, y2: H - bottom, class: "gridl" }, g); s("text", { x: x(t), y: H - bottom + 18, "text-anchor": "middle" }, g, pct(t, 0)); });
      [0.4, 0.6, 0.8, 0.95].forEach((t) => { s("line", { x1: L, x2: R, y1: y(t), y2: y(t), class: t === 0.95 ? "zero" : "gridl" }, g); s("text", { x: L - 8, y: y(t) + 4, "text-anchor": "end" }, g, pct(t, 0)); });
      s("text", { x: (L + R) / 2, y: H - 6, "text-anchor": "middle" }, g, "Share of test items reviewed (workload)");
      s("text", { x: 14, y: (top + H - bottom) / 2, transform: `rotate(-90 14 ${(top + H - bottom) / 2})`, "text-anchor": "middle" }, g, "Test recall");
      tri.forEach((r) => {
        const cx = x(r.share_reviewed), cy = y(r.test_recall), col = css(RANK_COLOR[r.ranking]);
        const c = s("circle", { cx, cy, r: 8, fill: col, stroke: css("--card"), "stroke-width": 2 }, g);
        c.setAttribute("data-tip", `${RANK_NAME[r.ranking]}: ${Math.round(r.attacks_found)}/${r.test_attacks} attacks (${pct(r.test_recall)}) reviewing ${pct(r.share_reviewed)} of items · meets goal: ${r.meets_95pct_recall}`);
        const [dx, dy, a] = LABEL_POS[r.ranking] || [10, 4, "start"];
        s("text", { x: cx + dx, y: cy + dy, "text-anchor": a, class: "lbl" }, g, RANK_NAME[r.ranking]);
      });
      host.appendChild(g);
    }
    draws.push(drawScatter);
    $("#rq3-table").appendChild(table(tri, [
      { h: "Ranking", f: (r) => RANK_NAME[r.ranking] }, { h: "Attacks found", num: 1, f: (r) => `${Math.round(r.attacks_found)} / ${r.test_attacks}` },
      { h: "Recall", num: 1, f: (r) => pct(r.test_recall) }, { h: "Share reviewed", num: 1, f: (r) => pct(r.share_reviewed) },
      { h: "Precision @10", num: 1, f: (r) => fmt(r.precision_top10, 2) }, { h: "Precision @50", num: 1, f: (r) => fmt(r.precision_top50, 2) },
      { h: "Meets 95% goal", f: (r) => r.meets_95pct_recall },
    ]));

    // ---------- ratings
    function drawRatings() {
      const host = $("#rq3-ratings"); host.innerHTML = "";
      const rows = D.rq3_explanation_ratings;
      const W = fit(host, 360), rowH = 50, H = rows.length * rowH + 26, L = 92, R = W - 40;
      const x = lin(1, 5, L, R);
      const g = svg(W, H, "Mean explanation ratings per criterion");
      [1, 2, 3, 4, 5].forEach((t) => { s("line", { x1: x(t), x2: x(t), y1: 0, y2: H - 22, class: "gridl" }, g); s("text", { x: x(t), y: H - 6, "text-anchor": "middle" }, g, t); });
      rows.forEach((r, i) => {
        const y0 = i * rowH + 6;
        s("text", { x: 0, y: y0 + 22, class: "lbl" }, g, r.criterion[0].toUpperCase() + r.criterion.slice(1));
        [["mean_rater_a", "--c1", "Pass A"], ["mean_rater_b", "--c2", "Pass B"]].forEach(([k, c, n], j) => {
          const b = s("rect", { x: L, y: y0 + j * 17, width: x(r[k]) - L, height: 14, rx: 3, fill: css(c) }, g);
          b.setAttribute("data-tip", `${r.criterion}, ${n}: mean ${fmt(r[k], 2)} · Cohen's kappa ${fmt(r.kappa, 2)} (quadratic ${fmt(r.kappa_quadratic, 2)})`);
          s("text", { x: x(r[k]) + 6, y: y0 + j * 17 + 11, class: "val" }, g, fmt(r[k], 2));
        });
      });
      host.appendChild(g);
      const lg = document.createElement("div"); lg.className = "legend";
      lg.innerHTML = `<span><i style="background:var(--c1)"></i>Pass A</span><span><i style="background:var(--c2)"></i>Pass B</span>`;
      host.appendChild(lg);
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
        const g = svg(W, H, `${ds} F1 drop by altered share`);
        s("text", { x: 0, y: 16, class: "ttl" }, g, `${ds}, deduplicated test set`);
        const step = yMin < -0.2 ? 0.1 : 0.05;
        for (let t = 0; t >= yMin - 1e-9; t -= step) {
          s("line", { x1: L, x2: R, y1: y(t), y2: y(t), class: Math.abs(t) < 1e-9 ? "zero" : "gridl" }, g);
          s("text", { x: L - 8, y: y(t) + 4, "text-anchor": "end" }, g, t.toFixed(2));
        }
        [0.05, 0.1, 0.2].forEach((r) => s("text", { x: xs[r], y: H - 16, "text-anchor": "middle" }, g, `${Math.round(r * 100)}%${W < 420 ? "" : " altered"}`));
        const ends = [];
        series.forEach((se) => {
          const col = css(se.color);
          const band = se.rows.map((r) => `${xs[r.rate]},${y(r.ci_high)}`).concat(se.rows.slice().reverse().map((r) => `${xs[r.rate]},${y(r.ci_low)}`));
          s("polygon", { points: band.join(" "), fill: col, opacity: 0.16 }, g);
          s("polyline", { points: se.rows.map((r) => `${xs[r.rate]},${y(r.f1_drop)}`).join(" "), fill: "none", stroke: col, "stroke-width": 2.5 }, g);
          se.rows.forEach((r) => {
            const c = s("circle", { cx: xs[r.rate], cy: y(r.f1_drop), r: 5, fill: col, stroke: css("--card"), "stroke-width": 1.5 }, g);
            c.setAttribute("data-tip", `${se.name} at ${Math.round(r.rate * 100)}%: F1 drop ${fmt(r.f1_drop)} [${fmt(r.ci_low)}, ${fmt(r.ci_high)}] · clean F1 ${fmt(r.clean_f1_seed_mean)}`);
          });
          const last = se.rows[se.rows.length - 1];
          if (last) ends.push({ y: y(last.f1_drop), v: last.f1_drop });
        });
        ends.sort((a, b) => a.y - b.y);
        for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 14) ends[i].y = ends[i - 1].y + 14;
        ends.forEach((e) => s("text", { x: R + 8, y: e.y + 4, class: "val" }, g, (e.v > 0 ? "+" : "") + fmt(e.v)));
        const fig = document.createElement("figure"); fig.className = "card"; fig.appendChild(g);
        const lg = document.createElement("div"); lg.className = "legend";
        lg.innerHTML = series.map((se) => `<span><i style="background:var(${se.color})"></i>${se.name}</span>`).join("");
        fig.appendChild(lg); host.appendChild(fig);
      });
    }
    segGroup("rob", (m) => { robMode = m; drawRob(); });
    draws.push(drawRob);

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
