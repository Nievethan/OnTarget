'use strict';
// OnTarget shot analysis UI.
// All model inputs are kept in StatsBomb coordinates (120 x 80, goal at x = 120, centre y = 40).
// The UI shows location relative to the goal in reference metres (105 x 68 m pitch).

const $ = id => document.getElementById(id);
const pct = p => (100 * p).toFixed(1) + '%';
const M_X = 0.875, M_Y = 0.85;            // StatsBomb units -> metres
const SB_M = 0.86;                        // average metres per StatsBomb unit, for player distances
const SB_KEYS = ['closest_defender_dist', 'gk_distance_to_goal'];

// ---------- Controls ----------
const groups = [
  {title: 'Location', fields: [
    {k: 'x', label: 'Distance out', unit: 'm', min: 0, max: 52.5, step: 0.1},
    {k: 'y', label: 'Left / right', unit: 'm', min: -34, max: 34, step: 0.1},
  ]},
  {title: 'Defence', fields: [
    {k: 'defenders_in_cone', label: 'Defenders in cone', desc: 'Opponents between the ball and the goal', min: 0, max: 10, step: 1, full: true},
    {k: 'closest_defender_dist', label: 'Nearest defender', unit: 'm', desc: 'Shooter to the closest opponent', min: 0, max: 129, step: 0.1, full: true},
    {k: 'gk_distance_to_goal', label: 'Keeper from goal', unit: 'm', desc: 'Keeper to the centre of the goal', min: 0, max: 129, step: 0.1, full: true},
  ], flags: [['gk_in_cone', 'Keeper in cone'], ['under_pressure', 'Under pressure']]},
  {title: 'Shot', selects: [['body_part', 'Body part'], ['technique', 'Technique'], ['play_pattern', 'Play pattern'], ['shot_type', 'Shot type']],
   flags: [['first_time', 'First-time'], ['one_on_one', 'One-on-one'], ['open_goal', 'Open goal'], ['aerial_won', 'Aerial won']]},
];
const numKeys = groups.flatMap(g => (g.fields || []).map(f => f.k));
const flagKeys = groups.flatMap(g => (g.flags || []).map(f => f[0]));

const defaults = {x: 102.1, y: 23.9, defenders_in_cone: 3, closest_defender_dist: 1.5, gk_distance_to_goal: 2.5,
  body_part: 'Right Foot', technique: 'Normal', play_pattern: 'Regular Play', shot_type: 'Open Play',
  under_pressure: 1, first_time: 0, one_on_one: 0, open_goal: 0, aerial_won: 0, gk_in_cone: 1};

let config, version = 0, timer, controller;
let exact = {};   // exact StatsBomb x/y when set programmatically, so rounding never changes a prediction

async function api(path, data, signal) {
  const r = await fetch(path, data ? {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data), signal} : {signal});
  const j = await r.json();
  if (!r.ok) throw Error(j.error || 'Request failed');
  return j;
}

function buildControls() {
  const html = groups.map(g => {
    const fields = (g.fields || []).map(f =>
      `<label class="${f.full ? 'full' : ''}">${f.label}${f.unit ? ` <span class="unit">(${f.unit})</span>` : ''}` +
      (f.desc ? `<span class="desc">${f.desc}</span>` : '') +
      `<input id="${f.k}" type="number" min="${f.min}" max="${f.max}" step="${f.step}" inputmode="decimal"></label>`).join('');
    const selects = (g.selects || []).map(([k, n]) =>
      `<label>${n}<select id="${k}">${config.categories[k].map(v => `<option>${v}</option>`).join('')}</select></label>`).join('');
    const flags = (g.flags || []).map(([k, n]) => `<label class="check"><input type="checkbox" id="${k}">${n}</label>`).join('');
    return `<div class="group"><h3>${g.title}</h3><div class="fields">${fields}${selects}</div>${flags ? `<div class="checks">${flags}</div>` : ''}</div>`;
  }).join('');
  $('controls').innerHTML = html;
  $('controls').addEventListener('input', schedule);
}

function setInputs(d) {
  exact = {x: d.x, y: d.y, closest_defender_dist: d.closest_defender_dist, gk_distance_to_goal: d.gk_distance_to_goal};
  for (const k of numKeys) {
    $(k).value = k === 'x' ? +((120 - d.x) * M_X).toFixed(2) : k === 'y' ? +((d.y - 40) * M_Y).toFixed(2) : SB_KEYS.includes(k) ? +(d[k] * SB_M).toFixed(2) : d[k];
  }
  for (const k of Object.keys(config.categories)) $(k).value = d[k];
  for (const k of flagKeys) $(k).checked = !!d[k];
  schedule();
}

function inputs() {
  const d = {};
  for (const k of numKeys) {
    if ($(k).value === '') throw Error('Fill in every number field.');
    let v = Number($(k).value);
    if (!Number.isFinite(v)) throw Error('Check the number fields.');
    if (k === 'x') v = exact.x !== undefined ? exact.x : 120 - v / M_X;
    if (k === 'y') v = exact.y !== undefined ? exact.y : 40 + v / M_Y;
    if (SB_KEYS.includes(k)) v = exact[k] !== undefined ? exact[k] : v / SB_M;
    d[k] = v;
  }
  for (const k of Object.keys(config.categories)) d[k] = $(k).value;
  for (const k of flagKeys) d[k] = +$(k).checked;
  return d;
}

// ---------- Pitch geometry (goal at the top, metre-proportional) ----------
const S = 12, PAD = 20;
const W = 80 * M_Y * S, H = 60 * M_X * S;            // 816 x 630
const sx = y => PAD + y * M_Y * S;                    // StatsBomb y -> screen x
const sy = x => PAD + (120 - x) * M_X * S;            // StatsBomb x -> screen y
const GOAL_L = sx(36), GOAL_R = sx(44), GOAL_Y = sy(120);

function turf() {
  const stripes = `<rect x="${PAD}" y="${PAD}" width="${W}" height="${H}" fill="#2b6249"/>`;
  return `<defs>
      <clipPath id="pitchClip"><rect x="${PAD}" y="${PAD}" width="${W}" height="${H}"/></clipPath>
    </defs>
    <rect width="${W + 2 * PAD}" height="${H + 2 * PAD + 16}" fill="#25563f"/>${stripes}`;
}

function lines() {
  const box = (x0, y0, y1) => `<rect x="${sx(y0)}" y="${sy(120)}" width="${sx(y1) - sx(y0)}" height="${sy(x0) - sy(120)}"/>`;
  const rx = 10 * M_Y * S, ry = 10 * M_X * S;
  // Penalty arc: part of the circle around the spot (108, 40) that lies outside the box (x < 102)
  const dy = Math.sqrt(1 - (6 / 10) ** 2) * rx;
  return `<g stroke="rgba(255,255,255,.88)" stroke-width="2" fill="none">
      <rect x="${PAD}" y="${PAD}" width="${W}" height="${H}"/>
      ${box(102, 18, 62)}${box(114, 30, 50)}
      <path d="M${sx(40) - dy} ${sy(102)} A${rx} ${ry} 0 0 0 ${sx(40) + dy} ${sy(102)}"/>
      <path d="M${sx(40) - rx} ${sy(60)} A${rx} ${ry} 0 0 1 ${sx(40) + rx} ${sy(60)}"/>
      <rect x="${GOAL_L}" y="${GOAL_Y - 10}" width="${GOAL_R - GOAL_L}" height="10" stroke-width="2.5"/>
    </g>
    <circle cx="${sx(40)}" cy="${sy(108)}" r="3" fill="#fff"/>
    <circle cx="${sx(40)}" cy="${sy(60)}" r="3" fill="#fff"/>`;
}

function marker(d) {
  const x = sx(d.y), y = sy(d.x);
  return `<path d="M${x} ${y} L${GOAL_L} ${GOAL_Y} L${GOAL_R} ${GOAL_Y} Z" fill="#fff" opacity=".22"/>
    <path d="M${x} ${y} L${sx(40)} ${GOAL_Y}" stroke="#fff" stroke-width="1.6" stroke-dasharray="6 6" opacity=".9"/>
    <circle cx="${x}" cy="${y}" r="12" fill="none" stroke="#fff" stroke-width="2" opacity=".55"/>
    <circle cx="${x}" cy="${y}" r="7" fill="#fff" stroke="#15232b" stroke-width="2.5"/>`;
}

// ---------- Colour scale ----------
// Most shots sit well below 50% xG, so the scale is square-root stretched to show detail at the low end.
const XG_MAX = 0.6;
const stops = [[0, [24, 62, 104, .0]], [.3, [38, 140, 150, .55]], [.6, [242, 196, 76, .80]], [1, [214, 64, 58, .92]]];
const tOf = p => Math.sqrt(Math.min(Math.max(p, 0), XG_MAX) / XG_MAX);
function heatColor(p) {
  const t = tOf(p);
  let i = 0; while (i < stops.length - 2 && t > stops[i + 1][0]) i++;
  const [t0, a] = stops[i], [t1, b] = stops[i + 1], u = (t - t0) / (t1 - t0);
  const c = a.map((v, j) => v + (b[j] - v) * u);
  return `rgba(${Math.round(c[0])},${Math.round(c[1])},${Math.round(c[2])},${c[3].toFixed(2)})`;
}
function buildScale() {
  const g = Array.from({length: 21}, (_, i) => { const p = XG_MAX * (i / 20) ** 2; return heatColor(p).replace(/,[\d.]+\)$/, ',1)'); });
  $('rampBar').style.background = `linear-gradient(90deg,${g.join(',')})`;
  $('rampTicks').innerHTML = [0, .05, .15, .3, .6].map(p =>
    `<span style="left:${(tOf(p) * 100).toFixed(1)}%">${p === .6 ? '60%+' : Math.round(p * 100) + '%'}</span>`).join('');
}

// ---------- Interaction ----------
function pick(e) {
  if (!config) return;
  const svg = e.currentTarget; let p = svg.createSVGPoint();
  p.x = e.clientX; p.y = e.clientY; p = p.matrixTransform(svg.getScreenCTM().inverse());
  const y = Math.max(0, Math.min(80, (p.x - PAD) / (M_Y * S)));
  const x = Math.max(60, Math.min(120, 120 - (p.y - PAD) / (M_X * S)));
  $('x').value = ((120 - x) * M_X).toFixed(2);
  $('y').value = ((y - 40) * M_Y).toFixed(2);
  delete exact.x; delete exact.y;
  schedule();
}
$('heat').addEventListener('click', pick);

let lastHeat = '';
function drawPitch(d, heatCells) {
  if (heatCells !== undefined) lastHeat = heatCells;
  $('heat').innerHTML = turf() + `<g clip-path="url(#pitchClip)">${lastHeat}</g>` + lines() + marker(d);
}

function setStatus(text, state) {
  $('statusText').textContent = text;
  $('status').className = 'live' + (state ? ' ' + state : '');
}

function schedule(e) {
  if (e && e.target.id in exact) delete exact[e.target.id];
  clearTimeout(timer); version++;
  if (controller) controller.abort();
  setStatus('Updating', 'busy');
  try { drawPitch(inputs()); } catch (err) { setStatus(err.message, 'err'); return; }
  timer = setTimeout(run, 160);
}

async function run() {
  const v = version; controller = new AbortController();
  try {
    const d = inputs(), r = await api('/api/analyze', d, controller.signal);
    if (v !== version) return;
    render(r, d);
    setStatus('Live inference · CPU');
  } catch (e) {
    if (e.name === 'AbortError' || v !== version) return;
    setStatus('Prediction unavailable: ' + e.message, 'err');
  }
}

function render(r, d) {
  const c = r.current;
  $('mlp').textContent = c.mlp.toFixed(3);
  $('mlpp').textContent = pct(c.mlp) + ' chance of scoring';
  $('mlpMeter').style.width = (Math.min(c.mlp, 1) * 100).toFixed(1) + '%';
  $('lr').textContent = c.lr.toFixed(3) + ' xG';
  const delta = c.mlp - c.lr;
  $('delta').textContent = (delta >= 0 ? '+' : '−') + Math.abs(delta).toFixed(3);

  const dx = (120 - d.x) * M_X, dy = (d.y - 40) * M_Y;
  $('angle').textContent = (Math.atan2(7.32 * Math.max(dx, 1e-7), dx * dx + dy * dy - 3.66 ** 2) * 180 / Math.PI).toFixed(1) + '°';

  // Defender sensitivity
  const cur = Math.round(d.defenders_in_cone), top = Math.max(...r.defenders.map(o => o.mlp), 1e-6);
  $('defBars').innerHTML = r.defenders.map(o =>
    `<div class="row${o.count === cur ? ' on' : ''}"><span class="n">${o.count}</span><span class="track"><b style="width:${(o.mlp / top * 100).toFixed(1)}%"></b></span><span class="v">${o.mlp.toFixed(3)}</span></div>`).join('');

  $('warnings').textContent = c.warnings.join('\n');
  $('warnings').parentElement.hidden = !c.warnings.length;

  // Heatmap: the server returns one prediction per 5 x 5 StatsBomb-unit cell.
  // Paint them into a tiny raster, then let the browser interpolate it into a smooth surface.
  const cols = 16, rows = 12, small = document.createElement('canvas');
  small.width = cols; small.height = rows;
  const sctx = small.getContext('2d');
  for (const h of r.heatmap) {
    const ci = Math.round((h.y - 2.5) / 5), ri = Math.round((117.5 - h.x) / 5);
    sctx.fillStyle = heatColor(h.mlp); sctx.fillRect(ci, ri, 1, 1);
  }
  const big = document.createElement('canvas');
  big.width = cols * 32; big.height = rows * 32;
  const bctx = big.getContext('2d');
  bctx.imageSmoothingEnabled = true; bctx.imageSmoothingQuality = 'high';
  bctx.drawImage(small, 0, 0, big.width, big.height);
  const tips = r.heatmap.map(h =>
    `<rect x="${sx(h.y - 2.5)}" y="${sy(h.x + 2.5)}" width="${5 * M_Y * S}" height="${5 * M_X * S}" fill="transparent"><title>${((120 - h.x) * M_X).toFixed(1)} m out, ${((h.y - 40) * M_Y).toFixed(1)} m left/right: ${pct(h.mlp)}</title></rect>`).join('');
  const cells = `<image href="${big.toDataURL()}" x="${PAD}" y="${PAD}" width="${W}" height="${H}" preserveAspectRatio="none"/>${tips}`;
  drawPitch(d, cells);
}

// ---------- Start ----------
(async () => {
  buildScale();
  try {
    config = await api('/api/config');
    buildControls();
    setInputs(defaults);
  } catch (e) {
    setStatus('Cannot reach the model server. Start it with app.py.', 'err');
  }
})();
