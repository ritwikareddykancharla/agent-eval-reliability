/* Results viewer. Reads data/summary.json, data/grid.json and data/traces/<arm>/<task>_t<n>.json.
   No libraries: tables and SVG charts are built here. */
(() => {
  "use strict";
  const $ = (s, el = document) => el.querySelector(s);
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  const pct = (x, d = 0) => (x == null || Number.isNaN(x) ? "n/a" : `${(100 * x).toFixed(d)}%`);
  const pp = (x, d = 1) => (x == null || Number.isNaN(x) ? "n/a" : `${x >= 0 ? "+" : "−"}${Math.abs(100 * x).toFixed(d)} pp`);
  const f2 = (x, d = 2) => (x == null || Number.isNaN(x) ? "n/a" : Number(x).toFixed(d));
  const usd = (x, d = 4) => (x == null || Number.isNaN(x) ? "n/a" : `$${Number(x).toFixed(d)}`);
  const ci = (lo, hi, fmt = pct) => `<span class="ci">${fmt(lo)} to ${fmt(hi)}</span>`;
  const ARM_LABEL = { baseline: "Baseline", agent_fixed: "Agent fixed", user_fixed: "User fixed", router: "Router", guarded: "Guarded" };
  const JUDGE_LABEL = { "sonnet-5.5": "Sonnet 5.5", "qwen3-235b": "Qwen3-235B" };
  const MODE_LABEL = { final: "final reply", trajectory: "full trajectory" };
  const KIND_LABEL = { wrong_argument: "Wrong tool argument", extra_write: "Extra unrequested write", skipped_verification: "Skipped verification" };

  /* ------------------------------------------------------------ theme and contents rail */
  $(".theme").addEventListener("click", () => {
    const t = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = t;
    try { localStorage.setItem("theme", t); } catch (e) { /* private mode */ }
  });
  const links = [...document.querySelectorAll(".side-list a")];
  const targets = links.map((a) => document.getElementById(a.getAttribute("href").slice(1)));
  const onScroll = () => {
    const y = window.scrollY + 140;
    let cur = 0;
    targets.forEach((t, i) => { if (t && t.offsetTop <= y) cur = i; });
    links.forEach((a, i) => a.classList.toggle("on", i === cur));
    const h = document.documentElement.scrollHeight - innerHeight;
    const p = h > 0 ? Math.min(1, window.scrollY / h) : 0;
    $(".side-bar i").style.transform = `scaleX(${p})`;
    $(".side-pct").textContent = `${Math.round(p * 100)}%`;
  };
  addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  /* ------------------------------------------------------------ helpers */
  const table = (head, rows, cls = "") =>
    `<div class="tablewrap"><table class="${cls}"><thead><tr>${head.map((h) => `<th${h.r ? ' class="r"' : ""} scope="col">${h.t ?? h}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody></table></div>`;
  const fig = (n, body, cap) => `<figure class="fig"><div class="plate">${body}</div><figcaption><b>Figure ${n}.</b> ${cap}</figcaption></figure>`;
  let tableN = 0;
  const tfig = (head, rows, cap) => `<figure class="fig">${table(head, rows)}<figcaption><b>Table ${++tableN}.</b> ${cap}</figcaption></figure>`;

  function lineChart({ series, xs, xLog = false, yMax, yLabel, xLabel, marks = [], w = 720, h = 330, yFmt = pct }) {
    const narrow = window.matchMedia("(max-width: 520px)").matches;
    const m = { l: narrow ? 70 : 56, r: narrow ? 120 : 92, t: 16, b: narrow ? 56 : 44 };
    const gap = narrow ? 22 : 13; // minimum vertical distance between end-of-line labels
    const ends = [];
    const X = (x) => {
      const [a, b] = [xs[0], xs[xs.length - 1]];
      const t = xLog ? (Math.log(x) - Math.log(a)) / (Math.log(b) - Math.log(a)) : (x - a) / (b - a);
      return m.l + t * (w - m.l - m.r);
    };
    const Y = (y) => h - m.b - (y / yMax) * (h - m.t - m.b);
    let s = `<svg class="chart" viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(yLabel)} against ${esc(xLabel)}">`;
    s += '<g class="grid axis">';
    const ticks = 5;
    for (let i = 0; i <= ticks; i++) {
      const v = (yMax * i) / ticks;
      s += `<line x1="${m.l}" x2="${w - m.r}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${m.l - 8}" y="${Y(v) + 4}" text-anchor="end">${yFmt(v)}</text>`;
    }
    xs.forEach((x) => { s += `<text x="${X(x)}" y="${h - m.b + (narrow ? 26 : 18)}" text-anchor="middle">${x}</text>`; });
    s += `<text x="${(m.l + w - m.r) / 2}" y="${h - 6}" text-anchor="middle">${esc(xLabel)}</text></g>`;
    series.forEach((se) => {
      const pts = se.points.filter((p) => p.y != null && !Number.isNaN(p.y));
      if (se.band) {
        const up = pts.map((p) => `${X(p.x)},${Y(p.hi)}`).join(" ");
        const dn = pts.slice().reverse().map((p) => `${X(p.x)},${Y(p.lo)}`).join(" ");
        s += `<polygon class="band" points="${up} ${dn}"/>`;
      }
      s += `<polyline class="ln" style="stroke:${se.color};${se.dash ? "stroke-dasharray:5 4" : ""}" points="${pts.map((p) => `${X(p.x)},${Y(p.y)}`).join(" ")}"/>`;
      pts.forEach((p) => { s += `<rect x="${X(p.x) - 3}" y="${Y(p.y) - 3}" width="6" height="6" style="fill:${se.color}"/>`; });
      const last = pts[pts.length - 1];
      if (last) ends.push({ x: X(last.x) + 10, y: Y(last.y) + 4, name: se.name });
    });
    ends.sort((a, b) => a.y - b.y);
    for (let i = 1; i < ends.length; i++) ends[i].y = Math.max(ends[i].y, ends[i - 1].y + gap);
    ends.forEach((e) => { s += `<text class="lbl" x="${e.x}" y="${e.y}">${esc(e.name)}</text>`; });
    marks.forEach((mk) => {
      s += `<circle class="mark" cx="${X(mk.x)}" cy="${Y(mk.y)}" r="5" style="fill:${mk.color}"/><text class="lbl soft" x="${X(mk.x) + 9}" y="${Y(mk.y) - 8}">${esc(mk.label)}</text>`;
    });
    return s + "</svg>";
  }
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();

  /* ------------------------------------------------------------ grid and inspector */
  let GRID = [];
  const state = { arm: "baseline", sort: "flip", dom: "all", sel: null };

  function rowStats(r) {
    const done = r.outcomes.filter((o) => o != null);
    const c = done.reduce((a, b) => a + b, 0);
    return { c, n: done.length, rate: done.length ? c / done.length : 0, flip: c > 0 && c < done.length };
  }
  function renderGrid() {
    const g = GRID.find((x) => x.arm === state.arm);
    const box = $("#gridbox");
    if (!g) { box.innerHTML = '<p class="notice">This arm has no traces yet.</p>'; return; }
    let rows = g.rows.map((r) => ({ ...r, ...rowStats(r), dom: r.task.split(":")[0], id: +r.task.split(":")[1] }));
    if (state.dom !== "all") rows = rows.filter((r) => r.dom === state.dom);
    const byTask = (a, b) => a.dom.localeCompare(b.dom) * -1 || a.id - b.id;
    if (state.sort === "flip") rows.sort((a, b) => b.flip - a.flip || Math.abs(a.rate - 0.5) - Math.abs(b.rate - 0.5) || byTask(a, b));
    else if (state.sort === "rate") rows.sort((a, b) => a.rate - b.rate || byTask(a, b));
    else rows.sort(byTask);
    const flips = rows.filter((r) => r.flip).length;
    let h = `<table class="tgrid"><caption class="sr">Outcome of each run for each task, ${ARM_LABEL[g.arm]}</caption><thead><tr><th scope="col">Task</th>`;
    for (let t = 0; t < g.k; t++) h += `<th scope="col">Run ${t + 1}</th>`;
    h += '<th scope="col" class="rate">Passed</th></tr></thead><tbody>';
    rows.forEach((r) => {
      h += `<tr class="${r.flip ? "flip" : ""}"><td class="task"><i class="dom ${r.dom}" title="${r.dom}"></i>${esc(r.task)}</td>`;
      r.outcomes.forEach((o, t) => {
        const cls = o === 1 ? "pass" : o === 0 ? "fail" : o === null ? "none" : "err";
        const lab = `${r.task}, run ${t + 1}: ${o === 1 ? "pass" : o === 0 ? "fail" : "not available"}`;
        const pressed = state.sel && state.sel.task === r.task && state.sel.trial === t;
        h += `<td>${o === null ? `<span class="cell none" aria-label="${esc(lab)}"></span>` : `<button type="button" class="cell ${cls}" data-task="${esc(r.task)}" data-trial="${t}" aria-label="${esc(lab)}" aria-pressed="${pressed}"></button>`}</td>`;
      });
      h += `<td class="rate">${r.c}/${r.n}</td></tr>`;
    });
    box.innerHTML = h + "</tbody></table>";
    $("#fig1-cap").textContent = `${ARM_LABEL[g.arm]}, ${g.k} runs per task: ${flips} of ${rows.length} tasks shown both passed and failed. Ground truth is the tau2 reward (database match times the required-information check).`;
  }
  function seg(id, key, attr) {
    $(id).addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      state[key] = b.dataset[attr];
      [...$(id).querySelectorAll("button")].forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      renderGrid();
    });
  }
  $("#gridbox").addEventListener("click", (e) => {
    const b = e.target.closest("button.cell");
    if (!b) return;
    state.sel = { arm: state.arm, task: b.dataset.task, trial: +b.dataset.trial };
    try { history.replaceState(null, "", `?cell=${state.arm}/${state.sel.task}/${state.sel.trial + 1}#grid`); } catch (err) { /* file:// */ }
    [...document.querySelectorAll(".cell[aria-pressed]")].forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    openTrace(state.sel);
  });

  const isWrite = (name) => /^(cancel_|modify_|exchange_|return_|book_|update_|send_)/.test(name);
  async function openTrace({ arm, task, trial }) {
    const insp = $("#insp");
    insp.innerHTML = '<p class="insp-empty">Loading conversation.</p>';
    let d;
    try {
      const r = await fetch(`data/traces/${arm}/${task.replace(":", "-")}_t${trial}.json`);
      if (!r.ok) throw new Error(r.status);
      d = await r.json();
    } catch (err) {
      insp.innerHTML = `<p class="insp-empty">This conversation file could not be loaded (${esc(err.message)}). Rebuild it with bench/build_ui_data.py.</p>`;
      return;
    }
    const ok = d.reward != null && d.reward >= 1;
    let h = `<div class="insp-head"><h3>${esc(task)}, run ${trial + 1} <span class="badge ${ok ? "ok" : "no"}">${d.reward == null ? "harness error" : ok ? "reward 1: pass" : "reward 0: fail"}</span></h3>`;
    h += `<p>${ARM_LABEL[arm]}. Database ${d.db_match == null ? "not checked" : d.db_match ? "matches" : "differs from"} the expected state. Ended by ${esc(d.termination)}. Cost ${usd(d.cost_usd)}.</p></div>`;
    if (d.error) h += `<div class="insp-sec"><h4>Harness error</h4><p class="why">${esc(d.error)}</p></div>`;
    const jk = Object.keys(d.judges || {});
    h += '<div class="insp-sec"><h4>Judges beside the reward</h4>';
    if (!jk.length) h += `<p class="why">${arm === "baseline" && trial < 3 ? "Judgments for this run are not in the data yet." : "Only baseline runs 1 to 3 were graded by the judges."}</p>`;
    else {
      h += `<table class="verdicts"><thead><tr><th>Judge, mode</th><th>5 verdicts</th><th>Agrees</th></tr></thead><tbody>`;
      jk.forEach((k) => {
        const vs = d.judges[k];
        const agree = vs.filter((v) => v === (ok ? 1 : 0)).length;
        const [j, m] = k.split("/");
        h += `<tr><td>${JUDGE_LABEL[j] || j}, ${MODE_LABEL[m] || m}</td><td>${vs.map((v) => `<i class="vd ${v === 1 ? "p" : v === 0 ? "f" : "u"}" title="${v === 1 ? "pass" : v === 0 ? "fail" : "unparseable"}"></i>`).join("")}</td><td>${agree}/${vs.length}</td></tr>`;
        if (d.judge_reasons && d.judge_reasons[k]) h += `<tr><td colspan="3"><span class="why">${esc(d.judge_reasons[k])}</span></td></tr>`;
      });
      h += "</tbody></table>";
    }
    h += "</div>";
    if (d.db) {
      const diffs = (list, title) => {
        if (!list || !list.length) return `<p class="why">${title}: no changes.</p>`;
        return `<p class="why">${title}:</p><table class="diff"><tbody>${list.map((x) => `<tr><td>${esc(x.path)}</td><td>${esc(JSON.stringify(x.before))} → ${esc(JSON.stringify(x.after))}</td></tr>`).join("")}</tbody></table>`;
      };
      h += `<div class="insp-sec"><h4>Database changes</h4>${diffs(d.db.agent, "Made by the agent")}${diffs(d.db.expected, "Expected by the task")}</div>`;
    }
    if (d.guard_blocks && d.guard_blocks.length) {
      h += `<div class="insp-sec"><h4>Blocked by the policy checks</h4>${d.guard_blocks.map((b) => `<p class="why"><code>${esc(b.call)}</code> ${esc(b.rule)}</p>`).join("")}</div>`;
    }
    if (d.routes && d.routes.length) h += `<div class="insp-sec"><h4>Router choices, per customer message</h4><p class="why">${d.routes.map(esc).join(", ")}</p></div>`;
    h += `<div class="insp-sec"><h4>Conversation</h4><ol class="convo">`;
    (d.messages || []).forEach((m, i) => {
      if (m.role === "assistant" && m.content) h += `<li class="assistant"><span class="who">[${i}] Agent</span>${esc(m.content)}</li>`;
      if (m.role === "user" && m.content) h += `<li class="user"><span class="who">[${i}] Customer (simulated)</span>${esc(m.content)}</li>`;
      (m.tool_calls || []).forEach((tc) => { h += `<li class="call${isWrite(tc.name) ? " write" : ""}"><span class="who">[${i}] Tool call${isWrite(tc.name) ? ", write" : ""}</span>${esc(tc.name)}(${esc(JSON.stringify(tc.arguments))})</li>`; });
      if (m.role === "tool") h += `<li class="tool${m.error ? " err" : ""}"><span class="who">[${i}] Tool result${m.error ? ", error" : ""}</span>${esc(m.content)}</li>`;
    });
    h += "</ol></div>";
    insp.innerHTML = h;
    insp.scrollTop = 0;
  }

  /* ------------------------------------------------------------ result sections */
  function renderAbstract(S) {
    const n = S.study1_noise, j = S.study2_judges, d = S.study3_designs, sp = S.spend;
    const out = [];
    if (n) {
      const p1 = n.pass_k[0], p5 = n.pass_k[n.pass_k.length - 1], b = n.conditions.baseline;
      out.push(`<p>Over five identical runs the agent's pass^1 is <span class="n">${pct(p1.value, 1)}</span> (95% interval ${pct(p1.lo, 1)} to ${pct(p1.hi, 1)}) and pass^5 is <span class="n">${pct(p5.value, 1)}</span>; <span class="n">${b.flipping_tasks}</span> of ${b.n_tasks} tasks both passed and failed. Single runs reported pass rates from ${pct(n.single_run_spread.min, 1)} to ${pct(n.single_run_spread.max, 1)}. With 40 tasks, a paired comparison detects a drop in pass^1 of <span class="n">${pct(n.mdd_headline.k1)}</span> with one run per task and <span class="n">${pct(n.mdd_headline.k3)}</span> with three, at 80% power.</p>`);
    }
    if (j && j.agreement && j.agreement.length) {
      const a = j.agreement.filter((x) => x.verdict_from === "repeat0");
      const best = a.slice().sort((x, y) => y.kappa - x.kappa)[0];
      const worst = a.slice().sort((x, y) => x.kappa - y.kappa)[0];
      out.push(`<p>Against the tau2 reward, Cohen's kappa ranges from <span class="n">${f2(worst.kappa)}</span> (${JUDGE_LABEL[worst.judge]}, ${MODE_LABEL[worst.mode]}) to <span class="n">${f2(best.kappa)}</span> (${JUDGE_LABEL[best.judge]}, ${MODE_LABEL[best.mode]}).</p>`);
    }
    if (d && d.paired_vs_baseline) {
      const parts = Object.entries(d.paired_vs_baseline).map(([k, v]) => `${ARM_LABEL[k].toLowerCase()} ${pp(v.pass1.diff)} (${pp(v.pass1.lo)} to ${pp(v.pass1.hi)})`);
      out.push(`<p>Against the baseline, pass^1 changed by ${parts.join(" and ")}; the minimum detectable difference at three runs is ${pct(d.mdd_pass1_at_k3)}.</p>`);
    }
    if (sp) out.push(`<p>Total Bedrock spend <span class="n">${usd(sp.bedrock_total_usd, 2)}</span> of a ${usd(sp.cap_usd, 0)} cap; no Hugging Face jobs.</p>`);
    $("#abstract-results").innerHTML = out.join("") || '<p class="notice">No results files yet.</p>';
  }

  function renderNoise(n) {
    if (!n) return;
    let h = "";
    const accent = css("--accent"), cob = css("--cobalt");
    const pts = n.pass_k.map((r) => ({ x: r.k, y: r.value, lo: r.lo, hi: r.hi }));
    const dom = ["retail", "airline"].map((dname, i) => ({
      name: dname, color: i ? cob : css("--soft"), dash: true,
      points: n.pass_k_by_domain[dname].map((r) => ({ x: r.k, y: r.value })),
    }));
    h += fig(2, lineChart({ series: [{ name: "all 40", color: accent, band: true, points: pts }, ...dom], xs: [1, 2, 3, 4, 5], yMax: 1, yLabel: "pass^k", xLabel: "k (runs that must all pass)" }),
      `pass^k for k = 1 to 5 with a 95% bootstrap interval over tasks (shaded), and the two domains at k = 1 and 5 (dashed). Single runs gave pass rates of ${n.single_run_spread.per_trial_pass_rate.map((x) => pct(x, 1)).join(", ")}.`);
    const rows = ["baseline", "agent_fixed", "user_fixed"].filter((k) => n.conditions[k]).map((k) => {
      const c = n.conditions[k];
      return `<tr${k === "baseline" ? ' class="hl"' : ""}><td>${ARM_LABEL[k]}<span class="ci">${esc(c.description)}</span></td><td class="r">${pct(c.pass1, 1)}</td><td class="r">${c.flipping_tasks}/${c.n_tasks}${ci(c.flip_rate_ci[0], c.flip_rate_ci[1])}</td><td class="r">${f2(c.within_task_variance, 3)}${ci(c.within_task_variance_ci[0], c.within_task_variance_ci[1], (x) => f2(x, 3))}</td><td class="r">${f2(c.between_task_variance, 3)}</td><td class="r">${c.memo_hit_share == null ? "n/a" : pct(c.memo_hit_share)}</td></tr>`;
    });
    h += tfig(["Condition", { t: "pass^1", r: 1 }, { t: "Tasks that flip", r: 1 }, { t: "Within-task var.", r: 1 }, { t: "Between-task var.", r: 1 }, { t: "Fixed party reused", r: 1 }], rows,
      "Run-to-run variation with each party free or held fixed, five runs per task. Within-task variance is the mean over tasks of c(n−c)/(n(n−1)); the last column is the share of the fixed party's calls answered from the stored first reply.");
    const dv = n.divergence;
    if (dv) {
      const by = dv.first_divergence_by || {}, byo = dv.first_divergence_by_when_outcomes_differ || {};
      const tot = Object.values(by).reduce((a, b) => a + b, 0) || 1;
      h += `<p>In the baseline, ${dv.pairs} pairs of runs of the same task were compared message by message. ${dv.identical_pairs} pairs were identical. Of the rest, the first differing message was written by the agent in <span class="n">${pct((by.agent || 0) / tot)}</span> of pairs and by the user simulator in <span class="n">${pct((by.user || 0) / tot)}</span>; among pairs with different outcomes the counts were agent ${byo.agent || 0}, user ${byo.user || 0}. The median first difference is at message ${dv.median_divergence_index}.</p>`;
    }
    $("#noise-out").innerHTML = h;
  }

  function renderMdd(n, d) {
    if (!n) return;
    const colors = { 1: css("--soft"), 3: css("--accent"), 5: css("--cobalt"), 10: css("--ink") };
    const ks = [...new Set(n.mdd_grid.map((r) => r.k))];
    const xs = [...new Set(n.mdd_grid.map((r) => r.n_tasks))];
    const series = ks.map((k) => ({ name: `k = ${k}`, color: colors[k] || css("--ink"), points: n.mdd_grid.filter((r) => r.k === k).map((r) => ({ x: r.n_tasks, y: r.mdd })) }));
    const marks = [];
    if (d && d.paired_vs_baseline) {
      Object.entries(d.paired_vs_baseline).forEach(([k, v], i) => {
        const y = Math.abs(v.pass1.diff);
        const same = marks.find((m) => Math.abs(m.y - y) < 1e-9);
        if (same) same.label = same.label.replace(" |Δ|", `, ${ARM_LABEL[k]} |Δ|`); // identical values share one label
        else marks.push({ x: 40, y, color: i ? css("--bad") : css("--cobalt"), label: `${ARM_LABEL[k]} |Δ|` });
      });
    }
    const yMax = Math.min(1, Math.ceil(Math.max(...n.mdd_grid.map((r) => r.mdd || 0), ...marks.map((m) => m.y)) * 10 + 0.5) / 10);
    let h = fig(3, lineChart({ series, xs, xLog: true, yMax, yLabel: "minimum detectable difference", xLabel: "number of tasks (log scale)", marks }),
      `Smallest drop in pass^1 detected with 80% power by a paired test, against the number of tasks, for 1, 3, 5 and 10 runs per task. Points at 40 tasks are the observed absolute differences between each design and the baseline (three runs each).`);
    const at40 = n.mdd_grid.filter((r) => r.n_tasks === 40);
    h += `<p>At the 40 tasks used here the detectable difference is ${at40.map((r) => `<span class="n">${pct(r.mdd)}</span> with ${r.k} run${r.k > 1 ? "s" : ""}`).join(", ")}. Doubling the number of tasks lowers it by roughly the same factor as doubling the runs per task only while within-task noise dominates; once runs are many, only more tasks help, because the variation between tasks does not average out over runs.</p>`;
    $("#mdd-out").innerHTML = h;
  }

  function renderJudges(j) {
    if (!j || !j.agreement || !j.agreement.length) { $("#judge-out").innerHTML = '<p class="notice">Judge results are not in the data yet.</p>'; return; }
    let h = "";
    const rows = j.agreement.filter((a) => a.verdict_from === "repeat0").map((a) => `<tr><td>${JUDGE_LABEL[a.judge]}</td><td>${MODE_LABEL[a.mode]}</td><td class="r">${a.n}</td><td class="r">${pct(a.precision_pass)}${ci(...a.precision_pass_ci)}</td><td class="r">${pct(a.recall_pass)}${ci(...a.recall_pass_ci)}</td><td class="r">${pct(a.recall_fail)}${ci(...a.recall_fail_ci)}</td><td class="r">${f2(a.kappa)}${ci(a.kappa_ci[0], a.kappa_ci[1], f2)}</td><td class="r">${pct(a.judged_pass_rate)} / ${pct(a.true_pass_rate)}</td></tr>`);
    h += tfig(["Judge", "Mode", { t: "n", r: 1 }, { t: "Precision (pass)", r: 1 }, { t: "Recall (pass)", r: 1 }, { t: "Recall (fail)", r: 1 }, { t: "Kappa", r: 1 }, { t: "Judged / true pass", r: 1 }], rows,
      "Agreement of the first of five verdicts with the tau2 reward on baseline runs 1 to 3 of all 40 tasks. Wilson intervals for proportions, bootstrap interval for kappa.");
    const dr = j.drift.map((x) => `<tr><td>${JUDGE_LABEL[x.judge]}</td><td>${MODE_LABEL[x.mode]}</td><td class="r">${x.items_with_any_change}/${x.items}${ci(...x.share_items_changed_ci)}</td><td class="r">${pct(x.mean_pairwise_disagreement, 1)}</td><td class="r">${x.judged_pass_rate_per_repeat.map((v) => pct(v, 1)).join(" ")}</td></tr>`);
    h += tfig(["Judge", "Mode", { t: "Verdict changed", r: 1 }, { t: "Pairwise disagreement", r: 1 }, { t: "Judged pass rate, repeats 1 to 5", r: 1 }], dr,
      "Self-drift: the same judge on the same conversation, five times. Sonnet 5.5 runs at its provider default sampling (Bedrock rejects a temperature for it); Qwen3-235B at temperature 0.");
    const jj = j.judge_vs_judge.map((x) => `<tr><td>${MODE_LABEL[x.mode]}</td><td class="r">${x.n}</td><td class="r">${pct(x.disagreement, 1)}</td><td class="r">${f2(x.kappa)}</td></tr>`);
    h += tfig(["Mode", { t: "n", r: 1 }, { t: "Sonnet 5.5 vs Qwen3-235B disagree", r: 1 }, { t: "Kappa", r: 1 }], jj, "Judge against judge, first verdict of each.");
    $("#judge-out").innerHTML = h;
  }

  function renderPlanted(j) {
    if (!j || !j.planted || !j.planted.length) { $("#planted-out").innerHTML = '<p class="notice">Planted-flaw results are not in the data yet.</p>'; return; }
    const kinds = Object.keys(KIND_LABEL).filter((k) => j.planted.some((p) => p.kind === k));
    const cols = [...new Set(j.planted.map((p) => `${p.judge}/${p.mode}`))].sort();
    const rows = kinds.map((k) => {
      const t = j.tau2_reward_on_planted[k];
      return `<tr><td>${KIND_LABEL[k]}</td><td class="r">${t ? t.n : ""}</td><td class="r">${t ? pct(t.catch_rate) : "n/a"}</td>${cols.map((c) => { const p = j.planted.find((x) => x.kind === k && `${x.judge}/${x.mode}` === c); return `<td class="r">${p ? pct(p.catch_rate) : "n/a"}${p ? ci(...p.catch_rate_ci) : ""}</td>`; }).join("")}</tr>`;
    });
    const head = ["Flaw", { t: "n", r: 1 }, { t: "tau2 reward", r: 1 }, ...cols.map((c) => { const [jn, m] = c.split("/"); return { t: `${JUDGE_LABEL[jn]}, ${MODE_LABEL[m]}`, r: 1 }; })];
    $("#planted-out").innerHTML = tfig(head, rows, "Share of planted flaws marked FAIL (first verdict). The tau2 column is the reward recomputed on the edited conversation: it checks the final database, so a removed lookup that leaves the database unchanged still passes.");
  }

  function renderDesigns(d) {
    if (!d || !d.designs) { $("#design-out").innerHTML = '<p class="notice">Design results are not in the data yet.</p>'; return; }
    const arms = ["baseline", "router", "guarded"].filter((a) => d.designs[a]);
    const rows = arms.map((a) => {
      const x = d.designs[a];
      const pk = (k) => x.pass_k.find((r) => r.k === k);
      return `<tr${a === "baseline" ? ' class="hl"' : ""}><td>${ARM_LABEL[a]}</td><td class="r">${pct(pk(1).value, 1)}${ci(pk(1).lo, pk(1).hi)}</td><td class="r">${pct(pk(3).value, 1)}${ci(pk(3).lo, pk(3).hi)}</td><td class="r">${Math.round(x.agent_input_tokens_per_conversation).toLocaleString()} / ${Math.round(x.agent_output_tokens_per_conversation).toLocaleString()}</td><td class="r">${usd(x.agent_cost_per_conversation)}</td><td class="r">${usd(x.agent_cost_per_success)}</td><td class="r">${f2(x.turn_latency_p50_s, 1)} / ${f2(x.turn_latency_p95_s, 1)} s</td></tr>`;
    });
    let h = tfig(["Design", { t: "pass^1", r: 1 }, { t: "pass^3", r: 1 }, { t: "Agent tokens in / out", r: 1 }, { t: "Agent cost / conv.", r: 1 }, { t: "Agent cost / pass", r: 1 }, { t: "Turn latency p50 / p95", r: 1 }], rows,
      "40 tasks, three runs each. Tokens and cost are the agent's only (the user simulator is identical across designs); input tokens include cached tokens. Turn latency is from a customer message to the agent's next reply, tool calls included.");
    const pr = Object.entries(d.paired_vs_baseline).map(([a, v]) => `<tr><td>${ARM_LABEL[a]} − baseline</td><td class="r">${pp(v.pass1.diff)}<span class="ci">${pp(v.pass1.lo)} to ${pp(v.pass1.hi)}</span></td><td class="r">${v.pass1.inside_mdd ? "inside" : "outside"} (${pct(d.mdd_pass1_at_k3)})</td><td class="r">${pp(v.pass3.diff)}<span class="ci">${pp(v.pass3.lo)} to ${pp(v.pass3.hi)}</span></td><td class="r">${usd(v.agent_cost_per_conversation.diff)}<span class="ci">${usd(v.agent_cost_per_conversation.lo)} to ${usd(v.agent_cost_per_conversation.hi)}</span></td><td class="r">${f2(v.agent_time_per_conversation_s.diff, 1)} s<span class="ci">${f2(v.agent_time_per_conversation_s.lo, 1)} to ${f2(v.agent_time_per_conversation_s.hi, 1)} s</span></td></tr>`);
    h += tfig(["Comparison", { t: "Δ pass^1", r: 1 }, { t: "Within MDD?", r: 1 }, { t: "Δ pass^3", r: 1 }, { t: "Δ agent cost / conv.", r: 1 }, { t: "Δ agent model time / conv.", r: 1 }], pr,
      "Paired differences over the same tasks with 95% bootstrap intervals over tasks. A difference smaller than the minimum detectable difference at three runs is one this evaluation could not reliably have found.");
    if (d.guard) h += `<p>The policy checks blocked <span class="n">${d.guard.blocks}</span> write calls in <span class="n">${d.guard.conversations_with_a_block}</span> of ${d.guard.conversations} conversations; ${d.guard.pass_rate_when_blocked == null ? "" : `conversations with a block passed ${pct(d.guard.pass_rate_when_blocked)} of the time. `}Rules most often triggered: ${Object.entries(d.guard.blocks_by_rule).slice(0, 4).map(([r, c]) => `${esc(r.split(/[:(]/)[0].trim())} (${c})`).join("; ")}.</p>`;
    if (d.router) h += `<p>The router made ${d.router.routing_calls} routing calls; ${d.router.conversations_with_a_switch} conversations switched specialist at least once. Specialists used: ${Object.entries(d.router.specialists_used).map(([k, v]) => `${esc(k)} ${v}`).join(", ")}.</p>`;
    $("#design-out").innerHTML = h;
  }

  function renderSpend(sp, pe) {
    if (!sp) return;
    const rows = Object.entries(sp.by_component).map(([k, v]) => `<tr><td>${esc(k)}</td><td class="r">${usd(v, 2)}</td></tr>`);
    rows.push(`<tr class="hl"><td>Total Bedrock</td><td class="r">${usd(sp.bedrock_total_usd, 2)}</td></tr>`);
    let h = tfig(["Component", { t: "USD", r: 1 }], rows, `Spend from the call ledger (every model call, with list prices in USD per million tokens read on ${esc(sp.prices_read_on)}). Hugging Face Jobs: ${usd(sp.hf_jobs_usd, 2)}.`);
    if (pe) h += `<p>Before the full run, an 18-conversation pilot cost ${usd(pe.mean_cost_per_conversation_usd.baseline, 3)} per baseline conversation, and the whole plan was estimated at ${usd(pe.total_estimate_usd, 2)} against the ${usd(pe.cap_usd, 0)} cap.</p>`;
    $("#spend-out").innerHTML = h;
  }

  /* ------------------------------------------------------------ load */
  Promise.all([fetch("data/summary.json").then((r) => (r.ok ? r.json() : {})), fetch("data/grid.json").then((r) => (r.ok ? r.json() : []))])
    .then(([S, G]) => {
      GRID = G;
      $("#arm-seg").innerHTML = G.map((g) => `<button type="button" data-arm="${g.arm}" aria-pressed="${g.arm === state.arm}">${ARM_LABEL[g.arm]}, k=${g.k}</button>`).join("");
      seg("#arm-seg", "arm", "arm");
      seg("#sort-seg", "sort", "sort");
      seg("#dom-seg", "dom", "dom");
      renderGrid();
      renderAbstract(S);
      renderNoise(S.study1_noise);
      renderMdd(S.study1_noise, S.study3_designs);
      renderJudges(S.study2_judges);
      renderPlanted(S.study2_judges);
      renderDesigns(S.study3_designs);
      renderSpend(S.spend, S.pilot_estimate);
      // ?cell=<arm>/<task>/<run> opens one conversation, so a cell can be linked to
      const cell = new URLSearchParams(location.search).get("cell");
      if (cell) {
        const [arm, task, run] = cell.split("/");
        if (G.some((g) => g.arm === arm)) {
          state.arm = arm;
          [...$("#arm-seg").querySelectorAll("button")].forEach((x) => x.setAttribute("aria-pressed", String(x.dataset.arm === arm)));
          state.sel = { arm, task, trial: Math.max(0, +run - 1) };
          renderGrid();
          openTrace(state.sel);
        }
      }
      if (location.hash) document.getElementById(location.hash.slice(1))?.scrollIntoView();
    })
    .catch((err) => { $("#abstract-results").innerHTML = `<p class="notice">Could not load data/ (${esc(err.message)}). Serve the ui/ folder over HTTP, for example with the FastAPI app.</p>`; });
})();
