"""Build a self-contained HTML dashboard from the CSV files that run.py writes to results/.

    python run.py                 full pipeline, then writes dashboard.html
    python run.py --dashboard     rebuild dashboard.html from the existing results/ only (no re-run)

The page has no external dependencies: data is embedded as JSON and drawn with plain SVG + JavaScript.
"""
from __future__ import annotations

import glob
import json
import math
import os

import pandas as pd

SPLIT_LABELS = {
    "train": "Train 2000–2012",
    "validation": "Validation 2013–2017",
    "test_2023_2024": "Test 2023–2024",
    "test": "Test 2024–2025",
}


def _clean(obj):
    """Make an object JSON-safe: NaN/inf -> None, numpy/pandas scalars -> Python."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):
        try:
            obj = obj.item()
        except (ValueError, AttributeError):
            pass
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _records(df: pd.DataFrame) -> list[dict]:
    return _clean(df.astype(object).to_dict(orient="records"))


def _read(results_dir: str, name: str) -> pd.DataFrame | None:
    path = os.path.join(results_dir, name)
    return pd.read_csv(path) if os.path.exists(path) else None


def _curves(df: pd.DataFrame | None) -> dict | None:
    if df is None:
        return None
    return _clean({"dates": df["date"].astype(str).tolist(),
                   "series": {c: df[c].round(2).tolist() for c in df.columns if c != "date"}})


def collect(results_dir: str) -> dict:
    """Read every results CSV into one JSON-ready dict."""
    bt = _read(results_dir, "backtest_results.csv")
    if bt is None:
        raise FileNotFoundError(f"{results_dir}/backtest_results.csv not found: run `python run.py` first")

    data: dict = {"split_labels": SPLIT_LABELS, "backtest": _records(bt)}
    data["curves"] = {k: v for k, v in {
        "test": _curves(_read(results_dir, "equity_curves_test.csv")),
        "test_2023_2024": _curves(_read(results_dir, "equity_curves_test_2023-2024.csv")),
    }.items() if v is not None}

    mt = _read(results_dir, "metrics_by_split.csv")
    data["metrics"] = _records(mt) if mt is not None else []

    dec = _read(results_dir, "rl_decisions_test.csv")
    if dec is not None:
        data["decisions"] = _clean({
            "dates": dec["date"].astype(str).tolist(),
            "close": dec["close"].round(2).tolist(),
            "held": dec["contracts_held"].tolist(),
            "action": dec["action_today"].tolist(),
            "state": dec["state"].tolist(),
            "m": dec["value_mean_m (σ)"].round(3).tolist(),
            "y": dec["realised_5d_move_y (σ)"].round(3).tolist(),
        })

    mdec = _read(results_dir, "memory_model_decisions_test.csv")
    if mdec is not None:
        data["gate"] = _clean(mdec["gate_result"].value_counts().to_dict())
        data["mem_signal"] = _clean(mdec["signal"].value_counts().to_dict())

    pol_files = sorted(glob.glob(os.path.join(results_dir, "rl_policy_*.csv")))
    if pol_files:
        pol = pd.read_csv(pol_files[-1])
        data["policy"] = _records(pol)
        data["policy_date"] = os.path.basename(pol_files[-1])[len("rl_policy_"):-len(".csv")]

    for key, name in (("sensitivity", "sensitivity.csv"), ("tuning", "tuning_grid_train.csv"),
                      ("runtime", "runtime.csv")):
        df = _read(results_dir, name)
        if df is not None:
            data[key] = _records(df)

    cfg = _read(results_dir, "config_used.csv")
    if cfg is not None:
        cfg.columns = ["setting", "value"]
        data["config"] = _records(cfg)
    return data


def build_dashboard(results_dir: str, out_path: str) -> str:
    """Write the dashboard HTML to out_path and return the path."""
    payload = json.dumps(collect(results_dir), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    payload = payload.replace("</", "<\\/")          # never close the <script> tag early
    html = _TEMPLATE.replace("__DATA__", payload)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    return out_path


_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Nasdaq-100 RL agent dashboard</title>
<style>
.viz-root{color-scheme:light;--surface-1:#ffffff;--surface-2:#f6f6f4;--text-primary:#191919;--text-secondary:#666666;
--grid:#e6e6e6;--axis:#c8c8c8;--neutral:#8a8a8a;
--series-1:#257de0;--series-2:#f47230;--series-3:#00b894;--series-4:#f2a600;--series-5:#ee7fac;--series-6:#008a17;
--good:#0a7a26;--bad:#b42320;--band-long:rgba(37,125,224,.14);--band-short:rgba(244,114,48,.22);
font:14px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;background:var(--surface-1);color:var(--text-primary);
max-width:1180px;margin:0 auto;padding:20px 24px 48px}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
--surface-1:#191919;--surface-2:#232323;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#333;--axis:#555;--neutral:#8c8c8c;
--series-1:#338ced;--series-2:#e76624;--series-3:#00a888;--series-4:#d28e05;--series-5:#e24d8b;--series-6:#0aac23;
--good:#4cc76a;--bad:#f07070;--band-long:rgba(51,140,237,.20);--band-short:rgba(231,102,36,.26)}
:root:where(:not([data-theme="light"])) body{background:#191919}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-1:#191919;--surface-2:#232323;--text-primary:#efefef;
--text-secondary:#9c9c9c;--grid:#333;--axis:#555;--neutral:#8c8c8c;--series-1:#338ced;--series-2:#e76624;--series-3:#00a888;
--series-4:#d28e05;--series-5:#e24d8b;--series-6:#0aac23;--good:#4cc76a;--bad:#f07070;
--band-long:rgba(51,140,237,.20);--band-short:rgba(231,102,36,.26)}
:root[data-theme="dark"] body{background:#191919}
body{margin:0}
h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:34px 0 4px}
p.sub,.note{color:var(--text-secondary)}p.sub{margin:0 0 18px}.note{font-size:12.5px;margin:4px 0 10px}
.card{background:var(--surface-2);border-radius:10px;padding:14px 16px;margin:10px 0}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:12px;margin:8px 0 6px}
.kpi{background:var(--surface-2);border-radius:10px;padding:12px 14px}
.kpi .lab{font-size:12px;color:var(--text-secondary)}.kpi .val{font-size:26px;font-weight:650;font-variant-numeric:tabular-nums;margin:2px 0}
.kpi .sub{font-size:12px;color:var(--text-secondary)}.up{color:var(--good)}.down{color:var(--bad)}
.ctl{display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center;margin:0 0 8px;font-size:12.5px}
.grp{display:flex;gap:2px;background:var(--surface-1);border-radius:8px;padding:2px}
.grp button{font:inherit;font-size:12px;border:0;background:none;color:var(--text-secondary);padding:4px 10px;border-radius:6px;cursor:pointer}
.grp button:hover{color:var(--text-primary)}
.grp button.on{background:var(--surface-2);color:var(--text-primary);font-weight:600;box-shadow:0 0 0 1px var(--grid)}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin:4px 0 6px}
.chips button{font:inherit;font-size:12px;border:1px solid var(--grid);background:var(--surface-1);color:var(--text-primary);
border-radius:99px;padding:3px 10px;cursor:pointer}.chips button.off{opacity:.4;text-decoration:line-through}
i.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:-1px}
i.sw.dash{height:0;border-top:2px dashed var(--neutral);border-radius:0;vertical-align:3px}
.wrap{position:relative}svg{display:block;width:100%;height:auto;touch-action:none}
svg text{fill:var(--text-secondary);font-size:11px;font-variant-numeric:tabular-nums}
svg .gl{stroke:var(--grid);stroke-width:1}svg .ax{stroke:var(--axis);stroke-width:1}
.tip{position:absolute;pointer-events:none;background:var(--surface-1);border:1px solid var(--grid);border-radius:8px;
padding:7px 9px;font-size:12px;box-shadow:0 4px 14px rgba(0,0,0,.18);display:none;z-index:4;min-width:190px;max-width:320px}
.tip b{display:block;margin-bottom:3px}.tip div{display:flex;justify-content:space-between;gap:12px;font-variant-numeric:tabular-nums}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px}@media (max-width:860px){.grid2{grid-template-columns:1fr}}
.grid2 .card{margin:0}
table{border-collapse:collapse;font-size:12.5px;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:5px 9px;border-bottom:1px solid var(--grid);text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left;white-space:normal}th{color:var(--text-secondary);font-weight:600}
table.sortable th{cursor:pointer}table.sortable th:hover{color:var(--text-primary)}
table.sortable th.asc::after{content:" ▲";font-size:9px}table.sortable th.desc::after{content:" ▼";font-size:9px}
tr.hl td{font-weight:650}.scroll{overflow-x:auto}
details{background:var(--surface-2);border-radius:10px;padding:10px 14px;margin:10px 0}
details summary{cursor:pointer;font-weight:600}details[open] summary{margin-bottom:8px}
.legend{display:flex;flex-wrap:wrap;gap:14px;font-size:12px;color:var(--text-secondary);margin:6px 0 0}
.legend i{display:inline-block;width:12px;height:12px;border-radius:2px;margin-right:5px;vertical-align:-2px;border:1px solid var(--grid)}
footer{margin-top:36px;font-size:12px;color:var(--text-secondary)}
</style></head>
<body><div class="viz-root">
<h1>Nasdaq-100 RL agent: momentum + memory model</h1>
<p class="sub">Each day the agent picks long, cash or short on the Nasdaq-100 for the next 5 trading days, trading one Micro E-mini
(MNQ) contract from a $10,000 account. Built from <code>results/</code> by <code>src/dashboard.py</code>.</p>

<div class="kpis" id="kpis"></div>

<h2>$10,000 account over the test period</h2>
<p class="note">Equity of every strategy after futures costs. Hover for values; click a name to hide or show it.</p>
<div class="card" id="eq"></div>

<h2>What the agent held, on the real price</h2>
<p class="note">Nasdaq-100 close in the 2024–2025 test. Shading shows the contracts the RL agent actually held that day.</p>
<div class="card" id="px"></div>

<h2>Backtest results by period</h2>
<div class="card" id="bt"></div>

<h2>Forecast quality</h2>
<p class="note">Hit rate = share of trades where the 5-day move went the predicted way. Coverage = share of days the model traded.</p>
<div class="card" id="fq"></div>

<div class="grid2" style="margin-top:16px">
<div class="card"><h3 style="margin:0 0 4px;font-size:14px">Memory model gate, test days</h3>
<p class="note" style="margin-top:0">Why the memory model did or did not issue a signal.</p><div id="gate"></div></div>
<div class="card"><h3 style="margin:0 0 4px;font-size:14px">RL agent actions, test days</h3>
<p class="note" style="margin-top:0">What the agent chose to do each day.</p><div id="acts"></div></div>
</div>

<h2>Learned policy</h2>
<p class="note" id="polnote"></p>
<div class="card scroll" id="pol"></div>

<div id="extra"></div>
<footer id="foot"></footer>
</div>
<script type="application/json" id="data">__DATA__</script>
<script>
(function(){
const D = JSON.parse(document.getElementById('data').textContent);
const $ = (s, el=document) => el.querySelector(s);
const NS = 'http://www.w3.org/2000/svg';
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const fmtUSD = v => v == null ? '–' : '$' + Math.round(v).toLocaleString('en-US');
const fmtPct = (v, d=1) => v == null ? '–' : (v*100).toFixed(d) + '%';
const fmtNum = (v, d=2) => v == null ? '–' : Number(v).toFixed(d);
const SL = D.split_labels;

// Fixed colour per entity (never by rank). Buy & hold is the neutral reference line.
const COLOR = {
  'RL agent (momentum + memory model)': 'var(--series-1)',
  'trend rule (200-day avg)': 'var(--series-2)',
  'memory model alone (long/short)': 'var(--series-3)',
  'memory model alone': 'var(--series-3)',
  'memory model alone (long only)': 'var(--series-6)',
  'grid trading': 'var(--series-4)',
  'mean-reversion rule': 'var(--series-5)',
  'buy and hold': 'var(--neutral)',
};
const colorOf = n => COLOR[n] || 'var(--neutral)';
const isRef = n => n === 'buy and hold';
const swatch = n => isRef(n) ? '<i class="sw dash"></i>' : `<i class="sw" style="background:${colorOf(n)}"></i>`;

function el(tag, attrs={}, parent){ const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; }

function niceTicks(lo, hi, n=5){
  if (lo === hi){ lo -= 1; hi += 1; }
  const raw = (hi - lo) / n, mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1,2,2.5,5,10].map(m => m*mag).find(s => s >= raw);
  const a = Math.floor(lo/step)*step, b = Math.ceil(hi/step)*step, out = [];
  for (let v = a; v <= b + step*1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}
function monthTicks(dates, every=3){
  const out = []; let prev = '';
  dates.forEach((d, i) => { const ym = d.slice(0,7); if (ym !== prev){ prev = ym;
    const m = +d.slice(5,7); if ((m-1) % every === 0) out.push(i); } });
  return out;
}
const MON = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];
const monLabel = d => MON[+d.slice(5,7)-1] + ' ' + d.slice(0,4);
const dayLabel = d => +d.slice(8,10) + ' ' + MON[+d.slice(5,7)-1] + ' ' + d.slice(0,4);

function segmented(host, options, value, onChange){
  const g = document.createElement('div'); g.className = 'grp';
  options.forEach(([v, label]) => { const b = document.createElement('button'); b.textContent = label;
    b.className = v === value ? 'on' : ''; b.onclick = () => { [...g.children].forEach(x => x.className = '');
      b.className = 'on'; onChange(v); }; g.appendChild(b); });
  host.appendChild(g); return g;
}

// ---------- Line chart with crosshair tooltip ----------
function lineChart(host, {dates, series, yFmt, yTick, height=330, hidden, zero}){
  host.innerHTML = '';
  const W = 1000, H = height, m = {l:70, r:16, t:12, b:28};
  const wrap = document.createElement('div'); wrap.className = 'wrap'; host.appendChild(wrap);
  const svg = el('svg', {viewBox:`0 0 ${W} ${H}`, role:'img'}, wrap);
  const tip = document.createElement('div'); tip.className = 'tip'; wrap.appendChild(tip);
  const vis = series.filter(s => !hidden.has(s.name));
  let lo = Infinity, hi = -Infinity;
  vis.forEach(s => s.values.forEach(v => { if (v != null){ lo = Math.min(lo, v); hi = Math.max(hi, v); } }));
  if (zero){ lo = Math.min(lo, 0); hi = Math.max(hi, 0); }
  if (!isFinite(lo)){ lo = 0; hi = 1; }
  const ticks = niceTicks(lo, hi); lo = ticks[0]; hi = ticks[ticks.length-1];
  const n = dates.length, x = i => m.l + (W-m.l-m.r) * i / Math.max(n-1, 1), y = v => m.t + (H-m.t-m.b) * (hi - v) / (hi - lo);
  ticks.forEach(t => { el('line', {class:'gl', x1:m.l, x2:W-m.r, y1:y(t), y2:y(t)}, svg);
    el('text', {x:m.l-8, y:y(t)+4, 'text-anchor':'end'}, svg).textContent = (yTick||yFmt)(t); });
  monthTicks(dates).forEach(i => { el('line', {class:'ax', x1:x(i), x2:x(i), y1:H-m.b, y2:H-m.b+4}, svg);
    el('text', {x:x(i), y:H-m.b+17, 'text-anchor':'middle'}, svg).textContent = monLabel(dates[i]); });
  el('line', {class:'ax', x1:m.l, x2:W-m.r, y1:H-m.b, y2:H-m.b}, svg);
  // Draw reference first, highlighted series (slot 1) last so it sits on top.
  const order = [...vis].sort((a, b) => (isRef(b.name) - isRef(a.name)) || (a.name.startsWith('RL') - b.name.startsWith('RL')));
  order.forEach(s => { let d = '';
    s.values.forEach((v, i) => { if (v == null) return; d += (d ? 'L' : 'M') + x(i).toFixed(1) + ' ' + y(v).toFixed(1); });
    el('path', {d, fill:'none', stroke:colorOf(s.name), 'stroke-width': s.name.startsWith('RL') ? 2.5 : 2,
      'stroke-dasharray': isRef(s.name) ? '6 4' : 'none', 'stroke-linejoin':'round'}, svg); });
  const cross = el('line', {class:'ax', y1:m.t, y2:H-m.b, visibility:'hidden'}, svg);
  const dots = vis.map(s => el('circle', {r:4.5, fill:colorOf(s.name), stroke:'var(--surface-2)', 'stroke-width':2, visibility:'hidden'}, svg));
  const hit = el('rect', {x:m.l, y:m.t, width:W-m.l-m.r, height:H-m.t-m.b, fill:'transparent'}, svg);
  function move(ev){
    const r = svg.getBoundingClientRect(), px = (ev.clientX - r.left) * W / r.width;
    const i = Math.max(0, Math.min(n-1, Math.round((px - m.l) / (W-m.l-m.r) * (n-1))));
    cross.setAttribute('x1', x(i)); cross.setAttribute('x2', x(i)); cross.setAttribute('visibility', 'visible');
    vis.forEach((s, k) => { const v = s.values[i]; dots[k].setAttribute('visibility', v == null ? 'hidden' : 'visible');
      if (v != null){ dots[k].setAttribute('cx', x(i)); dots[k].setAttribute('cy', y(v)); } });
    const rows = vis.map(s => [s.name, s.values[i]]).filter(r => r[1] != null).sort((a, b) => b[1] - a[1]);
    tip.innerHTML = `<b>${dayLabel(dates[i])}</b>` + rows.map(([nm, v]) =>
      `<div><span>${swatch(nm)}${esc(nm)}</span><span>${yFmt(v)}</span></div>`).join('');
    tip.style.display = 'block';
    const tx = (x(i) / W) * r.width, tw = tip.offsetWidth;
    tip.style.left = (tx + 14 + tw > r.width ? tx - tw - 14 : tx + 14) + 'px'; tip.style.top = '8px';
  }
  hit.addEventListener('pointermove', move);
  hit.addEventListener('pointerleave', () => { tip.style.display = 'none'; cross.setAttribute('visibility', 'hidden');
    dots.forEach(d => d.setAttribute('visibility', 'hidden')); });
}

// ---------- Horizontal bar chart ----------
function hbars(host, rows, {fmt, max, ref, labelW=250, W=1000}){
  host.innerHTML = '';
  const bh = 20, gap = 10, m = {t:6, b:ref ? 22 : 6}, H = m.t + m.b + rows.length * (bh + gap);
  const svg = el('svg', {viewBox:`0 0 ${W} ${H}`, role:'img'}, host);
  const x0 = labelW, x1 = W - 90, mx = max || Math.max(...rows.map(r => r.value || 0)) || 1, x = v => x0 + (x1 - x0) * v / mx;
  rows.forEach((r, k) => { const yy = m.t + k * (bh + gap);
    el('text', {x:x0 - 10, y:yy + bh/2 + 4, 'text-anchor':'end', style:'fill:var(--text-primary);font-size:12.5px'}, svg).textContent = r.label;
    const w = Math.max(0, x(r.value || 0) - x0);
    const bar = el('rect', {x:x0, y:yy, width:w, height:bh, rx:3, fill:r.color || 'var(--series-1)'}, svg);
    el('title', {}, bar).textContent = `${r.label}: ${fmt(r.value)}${r.extra ? ' · ' + r.extra : ''}`;
    el('text', {x:x0 + w + 8, y:yy + bh/2 + 4}, svg).textContent = fmt(r.value); });
  if (ref){ const rx = x(ref.value);
    el('line', {x1:rx, x2:rx, y1:m.t - 4, y2:H - m.b + 4, stroke:'var(--text-secondary)', 'stroke-width':1.5, 'stroke-dasharray':'4 3'}, svg);
    el('text', {x:rx, y:H - 6, 'text-anchor':'middle'}, svg).textContent = ref.label; }
}

// ---------- Tables ----------
function table(host, cols, rows, {sortable=true, hl}={}){
  const t = document.createElement('table'); if (sortable) t.className = 'sortable';
  const head = document.createElement('tr'); t.appendChild(head);
  cols.forEach((c, j) => { const th = document.createElement('th'); th.textContent = c.label; head.appendChild(th);
    if (sortable) th.onclick = () => { const dir = th.classList.contains('desc') ? 1 : -1;
      [...head.children].forEach(h => h.className = ''); th.className = dir > 0 ? 'asc' : 'desc';
      rows.sort((a, b) => { const va = a[c.key], vb = b[c.key];
        if (typeof va === 'number' && typeof vb === 'number') return dir * (va - vb);
        return dir * String(va).localeCompare(String(vb)); }); body(); }; });
  function body(){ while (t.children.length > 1) t.removeChild(t.lastChild);
    rows.forEach(r => { const tr = document.createElement('tr'); if (hl && hl(r)) tr.className = 'hl';
      tr.innerHTML = cols.map(c => `<td>${c.html ? c.html(r) : esc(c.fmt ? c.fmt(r[c.key], r) : (r[c.key] ?? '–'))}</td>`).join('');
      t.appendChild(tr); }); }
  body(); host.appendChild(t); return t;
}

// ---------- KPIs ----------
(function(){
  const bt = D.backtest.filter(r => r.split === 'test');
  const rl = bt.find(r => r.strategy.startsWith('RL')), bh = bt.find(r => r.strategy === 'buy and hold');
  if (!rl) return;
  const diff = bh ? rl.final_equity - bh.final_equity : null;
  const k = [
    ['RL agent, $10,000 becomes', fmtUSD(rl.final_equity), `${fmtPct(rl.total_return, 0)} return · ${SL.test}`],
    ['vs buy & hold', bh ? `<span class="${diff >= 0 ? 'up' : 'down'}">${diff >= 0 ? '+' : '−'}${fmtUSD(Math.abs(diff))}</span>` : '–',
      bh ? `buy & hold ends at ${fmtUSD(bh.final_equity)}` : ''],
    ['Sharpe ratio', fmtNum(rl.sharpe), bh ? `buy & hold ${fmtNum(bh.sharpe)}` : ''],
    ['Worst drawdown', fmtPct(rl.max_drawdown), bh ? `buy & hold ${fmtPct(bh.max_drawdown)}` : ''],
    ['Trades', rl.trades, `in market ${fmtPct(rl.time_in_market, 0)} of days`],
  ];
  $('#kpis').innerHTML = k.map(([l, v, s]) => `<div class="kpi"><div class="lab">${l}</div><div class="val">${v}</div><div class="sub">${s}</div></div>`).join('');
})();

// ---------- Equity + drawdown ----------
(function(){
  const host = $('#eq'), keys = Object.keys(D.curves);
  if (!keys.length){ host.textContent = 'No equity curves in results/.'; return; }
  let split = keys.includes('test') ? 'test' : keys[0], mode = 'equity';
  const hidden = new Set();
  const ctl = document.createElement('div'); ctl.className = 'ctl'; host.appendChild(ctl);
  segmented(ctl, keys.map(k => [k, SL[k] || k]), split, v => { split = v; draw(); });
  segmented(ctl, [['equity', 'Account value'], ['dd', 'Drawdown']], mode, v => { mode = v; draw(); });
  const chips = document.createElement('div'); chips.className = 'chips'; host.appendChild(chips);
  const plot = document.createElement('div'); host.appendChild(plot);
  function draw(){
    const c = D.curves[split], names = Object.keys(c.series);
    chips.innerHTML = '';
    names.forEach(nm => { const b = document.createElement('button'); b.innerHTML = swatch(nm) + esc(nm);
      if (hidden.has(nm)) b.className = 'off';
      b.onclick = () => { hidden.has(nm) ? hidden.delete(nm) : hidden.add(nm); draw(); }; chips.appendChild(b); });
    let series = names.map(nm => ({name:nm, values:c.series[nm]}));
    if (mode === 'dd') series = series.map(s => { let peak = -Infinity;
      return {name:s.name, values:s.values.map(v => { if (v == null) return null; peak = Math.max(peak, v); return v / peak - 1; })}; });
    lineChart(plot, {dates:c.dates, series, hidden, zero: mode === 'dd',
      yFmt: mode === 'dd' ? v => fmtPct(v) : fmtUSD, yTick: mode === 'dd' ? v => fmtPct(v, 0) : fmtUSD});
  }
  draw();
})();

// ---------- Price with held position ----------
(function(){
  const host = $('#px'), d = D.decisions;
  if (!d){ host.textContent = 'No rl_decisions_test.csv in results/.'; return; }
  const W = 1000, H = 320, m = {l:70, r:16, t:12, b:28}, n = d.dates.length;
  const wrap = document.createElement('div'); wrap.className = 'wrap'; host.appendChild(wrap);
  const svg = el('svg', {viewBox:`0 0 ${W} ${H}`, role:'img', 'aria-label':'Nasdaq-100 close with RL agent position'}, wrap);
  const tip = document.createElement('div'); tip.className = 'tip'; wrap.appendChild(tip);
  const ticks = niceTicks(Math.min(...d.close), Math.max(...d.close)), lo = ticks[0], hi = ticks[ticks.length-1];
  const step = (W-m.l-m.r) / Math.max(n-1, 1), x = i => m.l + step * i, y = v => m.t + (H-m.t-m.b) * (hi - v) / (hi - lo);
  // Bands: one rect per run of equal position.
  let s = 0;
  for (let i = 1; i <= n; i++){
    if (i === n || Math.sign(d.held[i]) !== Math.sign(d.held[s])){
      const sg = Math.sign(d.held[s]);
      if (sg !== 0) el('rect', {x:Math.max(m.l, x(s) - step/2), y:m.t, width:Math.min(W-m.r, x(i-1) + step/2) - Math.max(m.l, x(s) - step/2),
        height:H-m.t-m.b, fill: sg > 0 ? 'var(--band-long)' : 'var(--band-short)'}, svg);
      s = i; } }
  ticks.forEach(t => { el('line', {class:'gl', x1:m.l, x2:W-m.r, y1:y(t), y2:y(t)}, svg);
    el('text', {x:m.l-8, y:y(t)+4, 'text-anchor':'end'}, svg).textContent = Math.round(t).toLocaleString('en-US'); });
  monthTicks(d.dates).forEach(i => { el('line', {class:'ax', x1:x(i), x2:x(i), y1:H-m.b, y2:H-m.b+4}, svg);
    el('text', {x:x(i), y:H-m.b+17, 'text-anchor':'middle'}, svg).textContent = monLabel(d.dates[i]); });
  el('line', {class:'ax', x1:m.l, x2:W-m.r, y1:H-m.b, y2:H-m.b}, svg);
  el('path', {d: d.close.map((v, i) => (i ? 'L' : 'M') + x(i).toFixed(1) + ' ' + y(v).toFixed(1)).join(''),
    fill:'none', stroke:'var(--text-primary)', 'stroke-width':2, 'stroke-linejoin':'round'}, svg);
  const cross = el('line', {class:'ax', y1:m.t, y2:H-m.b, visibility:'hidden'}, svg);
  const dot = el('circle', {r:4.5, fill:'var(--text-primary)', stroke:'var(--surface-2)', 'stroke-width':2, visibility:'hidden'}, svg);
  const hit = el('rect', {x:m.l, y:m.t, width:W-m.l-m.r, height:H-m.t-m.b, fill:'transparent'}, svg);
  const pos = h => h > 0 ? `long ${h}` : h < 0 ? `short ${-h}` : 'flat';
  hit.addEventListener('pointermove', ev => {
    const r = svg.getBoundingClientRect(), px = (ev.clientX - r.left) * W / r.width;
    const i = Math.max(0, Math.min(n-1, Math.round((px - m.l) / step)));
    cross.setAttribute('x1', x(i)); cross.setAttribute('x2', x(i)); cross.setAttribute('visibility', 'visible');
    dot.setAttribute('cx', x(i)); dot.setAttribute('cy', y(d.close[i])); dot.setAttribute('visibility', 'visible');
    tip.innerHTML = `<b>${dayLabel(d.dates[i])}</b><div><span>Close</span><span>${d.close[i].toLocaleString('en-US')}</span></div>`
      + `<div><span>Decision today</span><span>${esc(d.action[i])}</span></div><div><span>Contracts held</span><span>${pos(d.held[i])}</span></div>`
      + `<div><span>Expected 5-day move</span><span>${fmtNum(d.m[i], 3)} σ</span></div>`
      + `<div><span>Actual 5-day move</span><span>${fmtNum(d.y[i], 3)} σ</span></div>`
      + `<div style="display:block;color:var(--text-secondary);margin-top:4px;white-space:normal">${esc(d.state[i])}</div>`;
    tip.style.display = 'block';
    const tx = (x(i) / W) * r.width, tw = tip.offsetWidth;
    tip.style.left = (tx + 14 + tw > r.width ? tx - tw - 14 : tx + 14) + 'px'; tip.style.top = '8px'; });
  hit.addEventListener('pointerleave', () => { tip.style.display = 'none'; cross.setAttribute('visibility', 'hidden'); dot.setAttribute('visibility', 'hidden'); });
  const lg = document.createElement('div'); lg.className = 'legend';
  lg.innerHTML = '<span><i style="background:var(--band-long)"></i>Long</span><span><i style="background:var(--band-short)"></i>Short</span>'
    + '<span><i style="background:var(--surface-2)"></i>Flat (cash)</span>';
  host.appendChild(lg);
})();

// ---------- Backtest table ----------
(function(){
  const host = $('#bt'), splits = [...new Set(D.backtest.map(r => r.split))];
  let split = splits.includes('test') ? 'test' : splits[0];
  const ctl = document.createElement('div'); ctl.className = 'ctl'; host.appendChild(ctl);
  const box = document.createElement('div'); box.className = 'scroll'; host.appendChild(box);
  segmented(ctl, splits.map(s => [s, SL[s] || s]), split, v => { split = v; draw(); });
  const cols = [
    {key:'strategy', label:'Strategy', html:r => swatch(r.strategy) + esc(r.strategy)},
    {key:'final_equity', label:'Final $', fmt:fmtUSD}, {key:'total_return', label:'Return', fmt:v => fmtPct(v, 0)},
    {key:'cagr', label:'CAGR', fmt:v => fmtPct(v)}, {key:'sharpe', label:'Sharpe', fmt:v => fmtNum(v)},
    {key:'max_drawdown', label:'Max drawdown', fmt:v => fmtPct(v)}, {key:'trades', label:'Trades'},
    {key:'win_rate', label:'Win rate', fmt:v => fmtPct(v, 0)}, {key:'costs', label:'Costs', fmt:fmtUSD},
    {key:'time_in_market', label:'In market', fmt:v => fmtPct(v, 0)},
  ];
  function draw(){ box.innerHTML = '';
    table(box, cols, D.backtest.filter(r => r.split === split).sort((a, b) => b.final_equity - a.final_equity),
      {hl: r => r.strategy.startsWith('RL')}); }
  draw();
})();

// ---------- Forecast quality ----------
(function(){
  const host = $('#fq'); if (!D.metrics.length){ host.textContent = 'No metrics_by_split.csv in results/.'; return; }
  const splits = [...new Set(D.metrics.map(r => r.split))];
  let split = splits.includes('test') ? 'test' : splits[splits.length-1], what = 'hit_rate';
  const ctl = document.createElement('div'); ctl.className = 'ctl'; host.appendChild(ctl);
  segmented(ctl, splits.map(s => [s, SL[s] || s]), split, v => { split = v; draw(); });
  segmented(ctl, [['hit_rate', 'Hit rate'], ['coverage', 'Coverage'], ['mean_signed_outcome', 'Avg outcome (σ)']], what, v => { what = v; draw(); });
  const plot = document.createElement('div'); host.appendChild(plot);
  const note = document.createElement('p'); note.className = 'note'; note.style.margin = '8px 0 0'; host.appendChild(note);
  function draw(){
    const rows = D.metrics.filter(r => r.split === split).sort((a, b) => (b[what] ?? -9) - (a[what] ?? -9));
    const fmt = what === 'mean_signed_outcome' ? v => fmtNum(v, 3) + ' σ' : v => fmtPct(v);
    const vals = rows.map(r => r[what] || 0);
    hbars(plot, rows.map(r => ({label:r.model, value:Math.max(0, r[what] || 0), color:colorOf(r.model),
      extra:`${r.n_trades} trades of ${r.n_days} days`})),
      {fmt, max: what === 'mean_signed_outcome' ? Math.max(...vals, 0.01) : 1, ref: what === 'hit_rate' ? {value:.5, label:'50% = coin flip'} : null});
    const neg = rows.filter(r => (r[what] || 0) < 0).map(r => r.model);
    note.textContent = (what === 'hit_rate' ? 'Buy and hold\u2019s hit rate equals the share of up weeks in the period: the bar a directional model has to clear. ' : '')
      + (neg.length ? `Negative values drawn at zero: ${neg.join(', ')}.` : '');
  }
  draw();
})();

// ---------- Gate and action breakdowns ----------
(function(){
  if (D.gate){ const order = ['accepted', 'novel_pattern', 'low_confidence', 'poor_track_record'];
    const keys = Object.keys(D.gate).sort((a, b) => (order.indexOf(a) + 99) % 99 - (order.indexOf(b) + 99) % 99 || D.gate[b] - D.gate[a]);
    const tot = keys.reduce((s, k) => s + D.gate[k], 0);
    hbars($('#gate'), keys.map(k => ({label:k.replace(/_/g, ' '), value:D.gate[k],
      color: k === 'accepted' ? 'var(--series-3)' : 'var(--neutral)'})), {fmt:v => `${v} (${fmtPct(v/tot, 0)})`, labelW:130, W:520});
  } else $('#gate').textContent = 'No memory_model_decisions_test.csv in results/.';
  if (D.decisions){ const c = {}; D.decisions.action.forEach(a => c[a] = (c[a] || 0) + 1);
    const tot = D.decisions.action.length, col = {long:'var(--series-1)', short:'var(--series-2)', cash:'var(--neutral)'};
    hbars($('#acts'), ['long', 'short', 'cash'].filter(k => c[k] != null).map(k => ({label:k, value:c[k], color:col[k]})),
      {fmt:v => `${v} (${fmtPct(v/tot, 0)})`, labelW:130, W:520});
  }
})();

// ---------- Policy ----------
(function(){
  if (!D.policy){ $('#pol').textContent = 'No rl_policy_*.csv in results/.'; return; }
  const p = D.policy, cnt = a => p.filter(r => r.action === a).length;
  $('#polnote').textContent = `Every state the agent had visited by ${D.policy_date}: ${p.length} states, ${cnt('long')} long, ${cnt('short')} short, `
    + `${cnt('cash')} cash. It trades only when the confidence range clears the cost. Click a column to sort.`;
  const keys = Object.keys(p[0]);
  table($('#pol'), keys.map(k => ({key:k, label:k,
    fmt: (v) => typeof v === 'number' && !Number.isInteger(v) ? (v >= 0 ? '+' : '') + v.toFixed(3) : v})), p);
})();

// ---------- Extra tables ----------
(function(){
  const host = $('#extra');
  function section(title, rows, fmts={}, open=false){
    if (!rows || !rows.length) return;
    const d = document.createElement('details'); if (open) d.open = true;
    d.innerHTML = `<summary>${esc(title)}</summary>`; const box = document.createElement('div'); box.className = 'scroll'; d.appendChild(box);
    table(box, Object.keys(rows[0]).map(k => ({key:k, label:k, fmt: fmts[k] || (v => typeof v === 'number' && !Number.isInteger(v) ? fmtNum(v, 3) : v)})), rows);
    host.appendChild(d);
  }
  const h = document.createElement('h2'); h.textContent = 'More detail'; host.appendChild(h);
  const usd = v => fmtUSD(v);
  section('Sensitivity: one setting changed at a time', D.sensitivity,
    {'validation final $':usd, 'test_2023_2024 final $':usd, 'test final $':usd});
  section('Gate tuning grid (train 2000–2012 only)', D.tuning);
  section('Forecast metrics, every split', D.metrics);
  section('Settings used', D.config, {value: v => v});
  section('Runtime (seconds)', D.runtime);
  $('#foot').textContent = 'Generated from results/ by src/dashboard.py. Past results do not predict future returns.';
})();
})();
</script></body></html>
"""


if __name__ == "__main__":
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    print(build_dashboard(os.path.join(here, "results"), os.path.join(here, "dashboard.html")))
