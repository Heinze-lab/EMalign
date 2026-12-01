'''Write an HTML overview of a Z alignment plan: the tree of alignment paths between datasets.

The page is self-contained (no network access needed) and is written next to the configs it
describes, as config/z_config/00_align_plan.html. It can be regenerated for an existing config
directory with:

    python -m emalign.align_z.plan_html -p /path/to/project_dir
'''
import argparse
import json
import logging
import os

from glob import glob

logger = logging.getLogger(__name__)

PLAN_HTML_NAME = '00_align_plan.html'

# Keys of the dataset configs that hold step parameters, shown apart from the dataset info
PARAM_KEYS = ('flow_config', 'clean_config', 'mesh_config', 'warp_config')


def _read_json(path):
    with open(path, 'r') as f:
        return json.load(f)


def collect_plan_data(config_dir):
    '''Gather the alignment plan and the dataset configs of a Z config directory.

    Args:
        config_dir: Path to the Z config directory

    Returns:
        dict: {'plan': align plan, 'datasets': {dataset_name: config}, 'config_dir': path}
    '''
    plan_path = os.path.join(config_dir, '00_align_plan.json')
    if not os.path.exists(plan_path):
        raise FileNotFoundError(f'Alignment plan not found: {plan_path}')
    plan = _read_json(plan_path)

    datasets = {}
    for path in sorted(glob(os.path.join(config_dir, 'z_*.json'))):
        try:
            config = _read_json(path)
        except json.JSONDecodeError as e:
            logger.warning(f'Skipping invalid config {path}: {e}')
            continue
        name = config.get('dataset_name', os.path.basename(path)[2:-5])
        datasets[name] = config

    return {'plan': plan, 'datasets': datasets, 'config_dir': os.path.abspath(config_dir)}


def write_plan_html(config_dir, output_path=None):
    '''Write the HTML overview of the alignment plan of a Z config directory.

    Args:
        config_dir: Path to the Z config directory
        output_path: Where to write the page. Default: config_dir/00_align_plan.html

    Returns:
        str: Path to the written page
    '''
    data = collect_plan_data(config_dir)
    if output_path is None:
        output_path = os.path.join(config_dir, PLAN_HTML_NAME)

    # '</' would close the script tag the data is embedded in
    payload = json.dumps(data, default=str).replace('</', '<\\/')
    title = f'Z alignment plan - {data["plan"].get("project_name", "")}'
    html = (_TEMPLATE
            .replace('__TITLE__', title.replace('<', '&lt;'))
            .replace('__DATA__', payload))

    with open(output_path, 'w') as f:
        f.write(html)
    return output_path


_TEMPLATE = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  :root {
    --bg: #f7f7f5; --panel: #ffffff; --text: #1d1d1b; --muted: #6b6b66; --line: #d9d9d4;
    --node: #ffffff; --node-border: #9a9a94; --root: #2f6f4f; --accent: #2a5db0;
    --alt: #a3a39c; --hl: #d9822b; --code: #f0f0ec;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #161615; --panel: #1f1f1d; --text: #e8e8e4; --muted: #9a9a94; --line: #34342f;
      --node: #262624; --node-border: #5c5c56; --root: #5fb38a; --accent: #7aa7f0;
      --alt: #5c5c56; --hl: #f0a35a; --code: #2a2a27;
    }
  }
  * { box-sizing: border-box; }
  body { margin: 0; font: 14px/1.45 system-ui, -apple-system, 'Segoe UI', sans-serif;
         background: var(--bg); color: var(--text); }
  header { padding: 20px 28px 12px; border-bottom: 1px solid var(--line); }
  h1 { font-size: 20px; margin: 0 0 4px; font-weight: 600; }
  .sub { color: var(--muted); font-size: 13px; }
  .facts { display: flex; flex-wrap: wrap; gap: 6px 28px; margin-top: 12px; font-size: 13px; }
  .facts div span { color: var(--muted); margin-right: 6px; }
  .note { margin-top: 10px; padding: 8px 12px; border-left: 3px solid var(--accent);
          background: var(--panel); font-size: 13px; max-width: 900px; }
  main { display: grid; grid-template-columns: minmax(0, 1fr) 380px; min-height: calc(100vh - 140px); }
  #graph-wrap { overflow: auto; padding: 16px; }
  aside { border-left: 1px solid var(--line); background: var(--panel); padding: 16px 18px;
          overflow: auto; max-height: calc(100vh - 140px); position: sticky; top: 0; }
  aside h2 { font-size: 15px; margin: 0 0 8px; word-break: break-all; }
  aside h3 { font-size: 12px; text-transform: uppercase; letter-spacing: .04em; color: var(--muted);
             margin: 16px 0 6px; font-weight: 600; }
  table.kv { border-collapse: collapse; width: 100%; font-size: 12.5px; }
  table.kv td { padding: 3px 0; vertical-align: top; border-bottom: 1px solid var(--line); }
  table.kv td:first-child { color: var(--muted); padding-right: 10px; white-space: nowrap; }
  table.kv td:last-child { word-break: break-all; font-family: ui-monospace, monospace; }
  details { margin: 4px 0; }
  summary { cursor: pointer; font-size: 13px; }
  pre { background: var(--code); padding: 8px; font-size: 11.5px; overflow: auto; margin: 4px 0; }
  .legend { display: flex; gap: 18px; font-size: 12px; color: var(--muted); margin: 0 0 8px 4px; }
  .legend svg { vertical-align: middle; margin-right: 4px; }
  svg text { fill: var(--text); }
  .node rect { fill: var(--node); stroke: var(--node-border); stroke-width: 1.2; }
  .node.root rect { stroke: var(--root); stroke-width: 2.2; }
  .node .meta { fill: var(--muted); font-size: 11px; }
  .node .name { font-size: 12.5px; font-weight: 600; }
  .node { cursor: pointer; }
  .node.sel rect { stroke: var(--accent); stroke-width: 2.6; }
  .node.hl rect { stroke: var(--hl); stroke-width: 2.2; }
  .edge { fill: none; stroke: var(--node-border); stroke-width: 1.6; }
  .edge.alt { stroke: var(--alt); stroke-dasharray: 5 4; stroke-width: 1.2; }
  .edge.hl { stroke: var(--hl); stroke-width: 2.6; stroke-dasharray: none; }
  .zaxis { fill: var(--muted); font-size: 11px; }
  .zline { stroke: var(--line); }
  #paths { padding: 0 28px 28px; }
  #paths h3 { font-size: 13px; color: var(--muted); font-weight: 600; margin: 18px 0 6px; }
  #paths ol { margin: 0; padding-left: 22px; font-family: ui-monospace, monospace; font-size: 12px; }
  #paths li { padding: 1px 0; cursor: pointer; }
  #paths li:hover { color: var(--hl); }
  .empty { color: var(--muted); font-size: 13px; }
</style>
</head>
<body>
<header>
  <h1 id="title"></h1>
  <div class="sub" id="subtitle"></div>
  <div class="facts" id="facts"></div>
  <div id="notes"></div>
</header>
<main>
  <div id="graph-wrap">
    <div class="legend" id="legend"></div>
    <svg id="graph" xmlns="http://www.w3.org/2000/svg"></svg>
  </div>
  <aside id="details"><p class="empty">Click a dataset to see its configuration.
    Hovering a dataset highlights the chain of stacks it is aligned through, back to the root.</p></aside>
</main>
<section id="paths"></section>
<script id="plan-data" type="application/json">__DATA__</script>
<script>
(function () {
  const data = JSON.parse(document.getElementById('plan-data').textContent);
  const plan = data.plan, cfgs = data.datasets;
  const paths = plan.paths || [];
  // With reference mode 'match', datasets only align to the reference. Older plans do not record it
  const toReference = plan.align_to_reference !== undefined ? plan.align_to_reference :
      Boolean(plan.reference_path) && (plan.reference_mode || 'match') === 'match';
  const chained = !toReference;
  const el = (tag, attrs, parent) => {
    const e = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const k in attrs || {}) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  };
  const esc = s => String(s).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
  const pick = (...v) => v.find(x => x !== null && x !== undefined);
  const fmt = v => v === null || v === undefined ? '—' : (typeof v === 'object' ? JSON.stringify(v) : String(v));

  // ---------- Datasets and their Z ranges ----------
  const names = [];
  paths.forEach(p => p.forEach(n => { if (!names.includes(n)) names.push(n); }));
  Object.keys(cfgs).forEach(n => { if (!names.includes(n)) names.push(n); });
  const localBounds = plan.dataset_local_bounds || {};
  const info = {};
  names.forEach(n => {
    const c = cfgs[n] || {};
    const b = localBounds[n] || [];
    const zmin = pick(c.local_z_min, b[0], 0), zmax = pick(c.local_z_max, b[1], null);
    const n_slices = zmax === null ? null : zmax - zmin;
    const z0 = pick(c.z_offset, null);
    info[n] = {zmin, zmax, n_slices, z0, z1: z0 !== null && n_slices !== null ? z0 + n_slices : null,
               inPlan: paths.some(p => p.includes(n))};
  });

  // ---------- Edges ----------
  // Transforms are computed by walking the paths in order: a dataset is aligned to the stack
  // before it in the first path it appears in. Later occurrences reuse that result, so their
  // links are validated transitions that are not used for alignment.
  const parent = {}, seen = new Set(), edges = [], edgeKeys = new Set();
  paths.forEach((p, pi) => p.forEach((n, i) => {
    if (!seen.has(n)) { seen.add(n); parent[n] = i > 0 ? p[i - 1] : null; }
    if (i > 0 && chained) {
      const key = p[i - 1] + '\u0000' + n;
      if (!edgeKeys.has(key)) { edgeKeys.add(key); edges.push({from: p[i - 1], to: n, paths: [pi]}); }
      else edges.find(e => e.from === p[i - 1] && e.to === n).paths.push(pi);
    }
  }));
  edges.forEach(e => { e.primary = parent[e.to] === e.from; });
  const children = {};
  names.forEach(n => { children[n] = []; });
  edges.forEach(e => { if (e.primary) children[e.from].push(e.to); });

  // ---------- Header ----------
  document.getElementById('title').textContent = 'Z alignment plan — ' + (plan.project_name || '');
  document.getElementById('subtitle').textContent = data.config_dir +
      (plan._created_at ? '  ·  generated ' + plan._created_at.replace('T', ' ').slice(0, 19) : '');
  const facts = [
    ['Root stack', plan.root_stack], ['Datasets', names.length], ['Paths', paths.length],
    ['Target resolution (yx)', plan.yx_target_resolution !== undefined ? plan.yx_target_resolution + ' nm' : null],
    ['Downsampled store', plan.save_downsampled ? '1/' + plan.save_downsampled : null],
    ['Reference', plan.reference_path ? plan.reference_path + ' (' + (plan.reference_mode || 'match') + ')' : 'none'],
    ['Destination', plan.destination_path], ['Config version', plan._config_version],
  ];
  document.getElementById('facts').innerHTML = facts.filter(f => f[1] !== null && f[1] !== undefined)
      .map(f => '<div><span>' + esc(f[0]) + '</span>' + esc(f[1]) + '</div>').join('');
  const notes = [];
  if (!chained) notes.push('Every dataset is aligned to the reference slice by slice: datasets are ' +
      'not aligned to each other, so no links are drawn. The paths below only give the processing order.');
  else if (plan.reference_path) notes.push('The root stack starts from the last valid slice of the reference; ' +
      'every other dataset is aligned to the stack before it.');
  if ((plan.reverse_order || []).some(Boolean)) notes.push('Some paths run in reverse Z order, ' +
      'which the alignment scripts do not support yet.');
  const orphans = names.filter(n => !info[n].inPlan);
  if (orphans.length) notes.push('Configs not used by any path: ' + orphans.map(esc).join(', '));
  document.getElementById('notes').innerHTML = notes.map(n => '<div class="note">' + n + '</div>').join('');

  // ---------- Layout: one row per Z start, ordered along Z ----------
  const NW = 230, NH = 62, HGAP = 26, VGAP = 54, LEFT = 70, TOP = 20;
  const zStarts = [...new Set(names.map(n => info[n].z0))].sort((a, b) => pick(a, 1e18) - pick(b, 1e18));
  const rows = zStarts.map(z => names.filter(n => info[n].z0 === z));
  // Order each row by the position of the parents in the row above, so links cross less
  const pos = {};
  const maxCols = Math.max(1, ...rows.map(r => r.length));
  const width = LEFT + maxCols * (NW + HGAP) + 20;
  rows.forEach((row, ri) => {
    row.sort((a, b) => {
      const pa = parent[a] in pos ? pos[parent[a]].cx : -1, pb = parent[b] in pos ? pos[parent[b]].cx : -1;
      return pa - pb;
    });
    const rowW = row.length * NW + (row.length - 1) * HGAP;
    const x0 = LEFT + (maxCols * (NW + HGAP) - HGAP - rowW) / 2;
    row.forEach((n, ci) => {
      const x = x0 + ci * (NW + HGAP), y = TOP + ri * (NH + VGAP);
      pos[n] = {x, y, cx: x + NW / 2};
    });
  });
  const height = TOP + rows.length * (NH + VGAP);
  const svg = document.getElementById('graph');
  svg.setAttribute('width', width); svg.setAttribute('height', height);
  svg.setAttribute('viewBox', '0 0 ' + width + ' ' + height);

  // Z axis: global Z start of each row
  rows.forEach((row, ri) => {
    const y = TOP + ri * (NH + VGAP) + NH / 2;
    el('line', {x1: LEFT - 8, x2: width - 10, y1: y, y2: y, class: 'zline'}, svg);
    const t = el('text', {x: 6, y: y + 4, class: 'zaxis'}, svg);
    t.textContent = zStarts[ri] === null ? 'z ?' : 'z ' + zStarts[ri];
  });

  // Links: alternates first so the links used for alignment are drawn on top
  const edgeEls = [];
  [...edges].sort((a, b) => a.primary - b.primary).forEach(e => {
    const a = pos[e.from], b = pos[e.to];
    if (!a || !b) return;
    let d;
    if (b.y > a.y) {
      const y1 = a.y + NH, y2 = b.y, m = (y1 + y2) / 2;
      d = `M${a.cx},${y1} C${a.cx},${m} ${b.cx},${m} ${b.cx},${y2}`;
    } else if (b.y < a.y) {
      const y1 = a.y, y2 = b.y + NH, m = (y1 + y2) / 2;
      d = `M${a.cx},${y1} C${a.cx},${m} ${b.cx},${m} ${b.cx},${y2}`;
    } else {  // Same Z start: arc below the row
      const y = a.y + NH;
      d = `M${a.cx},${y} C${a.cx},${y + VGAP * 0.8} ${b.cx},${y + VGAP * 0.8} ${b.cx},${y}`;
    }
    const p = el('path', {d, class: 'edge' + (e.primary ? '' : ' alt'),
                          'marker-end': 'url(#arrow' + (e.primary ? '' : '-alt') + ')'}, svg);
    const t = el('title', {}, p);
    t.textContent = e.from + ' → ' + e.to + (e.primary ? ' (used for alignment)' : ' (validated, not used)') +
        '\npath(s): ' + e.paths.map(i => '#' + (i + 1)).join(', ');
    edgeEls.push({e, p});
  });
  const defs = el('defs', {}, svg);
  [['arrow', 'var(--node-border)'], ['arrow-alt', 'var(--alt)'], ['arrow-hl', 'var(--hl)']].forEach(([id, c]) => {
    const m = el('marker', {id, viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 7, markerHeight: 7,
                            orient: 'auto-start-reverse'}, defs);
    el('path', {d: 'M0,0 L10,5 L0,10 z', style: 'fill:' + c}, m);
  });

  // Nodes
  const nodeEls = {};
  const clip = (s, n) => s.length > n ? s.slice(0, n - 1) + '…' : s;
  names.forEach(n => {
    const p = pos[n], i = info[n];
    const g = el('g', {class: 'node' + (n === plan.root_stack ? ' root' : ''),
                       transform: `translate(${p.x},${p.y})`}, svg);
    el('rect', {width: NW, height: NH, rx: 7}, g);
    const t1 = el('text', {x: 12, y: 21, class: 'name'}, g);
    t1.textContent = clip(n, 30);
    const t2 = el('text', {x: 12, y: 39, class: 'meta'}, g);
    t2.textContent = (i.z0 !== null ? 'z ' + i.z0 + '–' + i.z1 : 'z ?') +
        (i.n_slices !== null ? '  ·  ' + i.n_slices + ' slices' : '');
    const t3 = el('text', {x: 12, y: 54, class: 'meta'}, g);
    t3.textContent = n === plan.root_stack ? 'root' + (plan.reference_path && chained ? ' ← reference' : '') :
        (!chained ? 'aligned to reference' : (parent[n] ? '← ' + clip(parent[n], 26) : 'not in any path'));
    const tt = el('title', {}, g);
    tt.textContent = n;
    g.addEventListener('mouseenter', () => highlight(n));
    g.addEventListener('mouseleave', () => highlight(null));
    g.addEventListener('click', () => select(n));
    nodeEls[n] = g;
  });

  // Legend
  document.getElementById('legend').innerHTML = chained ?
    '<span><svg width="34" height="10"><line x1="0" y1="5" x2="34" y2="5" stroke="var(--node-border)" stroke-width="2"/></svg>aligned to</span>' +
    '<span><svg width="34" height="10"><line x1="0" y1="5" x2="34" y2="5" stroke="var(--alt)" stroke-width="1.5" stroke-dasharray="5 4"/></svg>validated transition, not used</span>' +
    '<span><svg width="16" height="12"><rect x="1" y="1" width="14" height="10" rx="2" fill="none" stroke="var(--root)" stroke-width="2"/></svg>root stack</span>' : '';

  // ---------- Interaction ----------
  function ancestry(n) {
    const chain = [];
    while (n && !chain.includes(n)) { chain.push(n); n = parent[n]; }
    return chain;
  }
  function highlight(n) {
    const chain = n ? ancestry(n) : [];
    names.forEach(m => nodeEls[m].classList.toggle('hl', chain.includes(m) && m !== n));
    edgeEls.forEach(({e, p}) => {
      const on = e.primary && chain.includes(e.to) && chain.includes(e.from);
      p.classList.toggle('hl', on);
      p.setAttribute('marker-end', 'url(#arrow' + (on ? '-hl' : (e.primary ? '' : '-alt')) + ')');
    });
  }
  function select(n) {
    names.forEach(m => nodeEls[m].classList.toggle('sel', m === n));
    const c = cfgs[n] || {}, i = info[n];
    const rows = [
      ['Global Z', i.z0 !== null ? i.z0 + ' – ' + i.z1 : null],
      ['Local Z', i.zmin + ' – ' + i.zmax], ['Slices', i.n_slices],
      ['Aligned to', !chained ? 'reference' : (n === plan.root_stack ?
          (plan.reference_path || 'nothing (root)') : parent[n])],
      ['Aligned before', children[n].join(', ') || null],
      ['Other links', edges.filter(e => !e.primary && (e.from === n || e.to === n))
          .map(e => e.from === n ? '→ ' + e.to : '← ' + e.from).join(', ') || null],
      ['In paths', paths.map((p, k) => p.includes(n) ? '#' + (k + 1) : null).filter(Boolean).join(', ') || null],
    ];
    const skip = new Set(['dataset_name', 'local_z_min', 'local_z_max', 'z_offset', 'alignment_path', ...PARAM_KEYS]);
    const other = Object.keys(c).filter(k => !skip.has(k)).map(k => [k, c[k]]);
    const kv = r => '<table class="kv">' + r.map(([k, v]) =>
        '<tr><td>' + esc(k) + '</td><td>' + esc(fmt(v)) + '</td></tr>').join('') + '</table>';
    let html = '<h2>' + esc(n) + '</h2>' + kv(rows);
    if (c.alignment_path) html += '<h3>Alignment path (config)</h3><div style="font-size:12.5px">' +
        c.alignment_path.map(esc).join(' → ') + '</div>';
    html += '<h3>Dataset config</h3>' + (other.length ? kv(other) : '<p class="empty">No config file found.</p>');
    const params = PARAM_KEYS.filter(k => c[k]);
    if (params.length) {
      html += '<h3>Step parameters</h3>' + params.map(k =>
          '<details><summary>' + esc(k) + '</summary><pre>' + esc(JSON.stringify(c[k], null, 2)) + '</pre></details>').join('');
    }
    document.getElementById('details').innerHTML = html;
  }
  const PARAM_KEYS = __PARAM_KEYS__;

  // ---------- Path list ----------
  const sec = document.getElementById('paths');
  sec.innerHTML = '<h3>' + (chained ? 'Alignment paths, in processing order' : 'Processing order') + '</h3>' +
      '<ol>' + paths.map((p, k) => '<li data-k="' + k + '">' + p.map(esc).join(' → ') +
      ((plan.reverse_order || [])[k] ? '  (reverse)' : '') + '</li>').join('') + '</ol>';
  sec.querySelectorAll('li').forEach(li => {
    const p = paths[+li.dataset.k];
    li.addEventListener('mouseenter', () => {
      names.forEach(m => nodeEls[m].classList.toggle('hl', p.includes(m)));
      edgeEls.forEach(({e, p: pe}) => {
        const on = p.some((n, i) => i > 0 && p[i - 1] === e.from && n === e.to);
        pe.classList.toggle('hl', on);
        pe.setAttribute('marker-end', 'url(#arrow' + (on ? '-hl' : (e.primary ? '' : '-alt')) + ')');
      });
    });
    li.addEventListener('mouseleave', () => highlight(null));
  });

  if (plan.root_stack in nodeEls) select(plan.root_stack);
})();
</script>
</body>
</html>
'''.replace('__PARAM_KEYS__', json.dumps(list(PARAM_KEYS)))


def add_parser_arguments(parser):
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('-p', '--project-dir',
                       metavar='PROJECT_DIR',
                       dest='project_dir',
                       type=str,
                       help='Project directory. The page is written to project_dir/config/z_config/.')
    group.add_argument('-cfg', '--config-dir',
                       metavar='CONFIG_DIR',
                       dest='config_dir',
                       type=str,
                       help='Z config directory containing 00_align_plan.json.')
    parser.add_argument('-o', '--output',
                        metavar='OUTPUT',
                        dest='output_path',
                        type=str,
                        default=None,
                        help=f'Output HTML file. Default: <config_dir>/{PLAN_HTML_NAME}')
    return parser


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    parser = argparse.ArgumentParser(description='Write an HTML overview of a Z alignment plan.')
    args = add_parser_arguments(parser).parse_args()
    config_dir = args.config_dir or os.path.join(args.project_dir, 'config', 'z_config')
    logger.info(f'Alignment plan overview written to: {write_plan_html(config_dir, args.output_path)}')
