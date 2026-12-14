'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const { parseDocument, DomUtils } = require('htmlparser2');
const { buildCourse } = require('../course-src/photonic-eda/build.cjs');
const root = path.resolve(__dirname, '../course-src/photonic-eda');
const chapter = 'chapters/chapter-01';
const page = (result, route) => result.pages.find(item => item.path === route)?.data;

function fixture(t) {
  const copy = fs.mkdtempSync(path.join(os.tmpdir(), 'photonic-eda-fixture-'));
  t.after(() => fs.rmSync(copy, { recursive: true }));
  fs.cpSync(root, copy, { recursive: true });
  return copy;
}

function editJson(root, file, edit) {
  const name = path.join(root, file);
  const data = JSON.parse(fs.readFileSync(name, 'utf8'));
  edit(data);
  fs.writeFileSync(name, JSON.stringify(data));
}

function publish(root, id, anchor, terms = []) {
  let entry;
  editJson(root, 'course.json', data => {
    entry = data.chapters.find(item => item.id === id);
    entry.status = 'published';
  });
  const folder = path.join(root, 'chapters', id);
  fs.mkdirSync(folder);
  const { status, ...meta } = entry;
  fs.writeFileSync(path.join(folder, 'chapter.json'), JSON.stringify({
    ...meta, schemaVersion: 1, contentVersion: 1, updatedAt: '2026-12-05', summary: '临时发布样例', keywords: [], terms
  }));
  fs.writeFileSync(path.join(folder, 'content.html'), `<p>示例。</p><h2 id="${anchor}">主要解释</h2>`);
}

test('the final chapter resolves its registered terms and leaves exactly the future references pending', () => {
  const result = buildCourse(root);
  const html = page(result, 'chapter-01/index.html');
  const nodes = DomUtils.findAll(DomUtils.isTag, parseDocument(html).children);
  const ids = new Set(nodes.map(node => node.attribs.id));
  const { terms } = require('../course-src/photonic-eda/chapters/chapter-01/chapter.json');
  assert.equal(terms.length, 112);
  assert.equal((page(result, 'glossary/index.html').match(/<dt>/g) || []).length, terms.length);
  for (const { id, anchor, name, definition } of terms) {
    const links = nodes.filter(node => node.attribs['data-ref'] === `term:${id}`);
    assert(links.length > 0 && links.every(node => node.name === 'a'
      && node.attribs.href === `../glossary/#term-${id}`), id);
    assert(links.every(node => node.attribs['data-term-name'] === name
      && node.attribs['data-term-definition'] === definition), `missing inline definition for ${id}`);
    assert(ids.has(anchor), anchor);
  }
  for (let i = 1; i <= 33; i++) {
    const anchor = `ref-${String(i).padStart(2, '0')}`;
    assert(ids.has(anchor), `reference ${i}`);
    assert(nodes.some(node => node.name === 'a' && node.attribs.href === `#${anchor}`), anchor);
  }
  assert(ids.has('summary'));
  assert(nodes.some(node => node.name === 'h2' && node.attribs.id === 'h-ai-engineering-coordinates'
    && DomUtils.textContent(node).includes('本章小结')));
  assert(nodes.some(node => node.name === 'a' && node.attribs.href === '#h-ai-engineering-coordinates'));
  assert(![...ids].some(id => /^(?:ref-[1-9]$|key-terms$)/.test(id)));
  for (const id of ['wafer-vs-node', 'ai-engineering-coordinates', 's1-7', 's1-10']) {
    assert(ids.has(id), id);
  }
  const map = page(result, 'chapter-01/figures/chapter-01-map.svg').toString();
  for (const heading of nodes.filter(node => node.name === 'h3' && /^\d+\.\d+ /.test(DomUtils.textContent(node)))) {
    const title = DomUtils.textContent(heading);
    assert(map.includes('>' + title + '</text>'), title);
  }
  for (const [id, title] of [
    ['materials-and-devices', '1.1 材料与器件'],
    ['wafer-die-package', '1.2 晶圆、裸片与封装'],
    ['module-board-system', '1.3 模组、板卡与整机']
  ]) {
    assert(map.includes('>' + title + '</text>'), title);
    assert(nodes.some(node => node.name === 'h3' && node.attribs.id === id && DomUtils.textContent(node) === title), id);
    const links = nodes.filter(node => node.name === 'a' && node.attribs.href === '#' + id);
    assert.equal(links.length, 2, id);
    assert(links.every(link => DomUtils.textContent(link) === title), id);
  }
  const figures = result.pages.filter(({ path }) => path.endsWith('.svg'));
  assert.equal(figures.length, 30);
  assert.equal(new Set(nodes.filter(node => node.name === 'img' && node.attribs.src).map(node => node.attribs.src)).size, 30);
  assert.equal((html.match(/<fieldset disabled>/g) || []).length, 9);
  const questionIds = new Set(nodes.filter(node => node.attribs.type === 'radio').map(node => node.attribs.name));
  assert.equal(questionIds.size, 9);
  assert([...questionIds].every(id => !/^q\d+$/.test(id)));
  const future = [
    'chapter-02', 'chapter-03', 'chapter-04', 'chapter-08', 'chapter-10', 'chapter-12', 'chapter-16', 'chapter-18'
  ];
  const pending = nodes.filter(node => node.attribs.class?.split(/\s+/).includes('ref-pending'));
  assert(pending.every(node => node.name === 'span' && node.attribs.href === undefined));
  assert.deepEqual([...new Set(pending.map(node => node.attribs['data-ref']))].sort(), [...future].sort());
  assert.deepEqual(result.notices.map(notice => notice.split(' ').at(-1)).sort(), [...future].sort());
  assert.equal(page(result, 'chapter-02/index.html'), undefined);
  assert(JSON.parse(page(result, 'search.json')).some(item => item.path === 'chapter-01/#h-references'
    && item.text.includes('Webb')));
});

test('chapter term labels and aliases can find the glossary definition and its return anchor in search', () => {
  const result = buildCourse(root);
  const index = JSON.parse(page(result, 'search.json'));
  const doc = parseDocument(page(result, 'chapter-01/index.html'));
  const links = DomUtils.findAll(node => node.attribs['data-ref']?.startsWith('term:'), doc.children);
  const { terms } = require('../course-src/photonic-eda/chapters/chapter-01/chapter.json');
  const normalize = value => value.normalize('NFKC').toLowerCase();
  for (const { id, name, anchor, aliases = [] } of terms) {
    const entry = index.find(item => item.label === name && item.path === 'chapter-01/#' + anchor);
    assert.ok(entry, id);
    const fields = [entry.label, entry.text, entry.tokens].map(normalize);
    const labels = links.filter(link => link.attribs['data-ref'] === 'term:' + id)
      .map(link => DomUtils.textContent(link).split('（')[0].trim());
    for (const query of new Set([...labels, ...aliases])) {
      const words = normalize(query).split(/\s+/);
      assert(words.every(word => fields.some(field => field.includes(word))), `${query} should find ${name}`);
    }
  }
});

test('the electro-optic modulator item introduces the interferometer, phase shifter and modulator together', () => {
  const doc = parseDocument(page(buildCourse(root), 'chapter-01/index.html'));
  const item = DomUtils.findOne(node => node.attribs.id === 'module-transmitter', doc.children);
  assert.equal(item.name, 'li');
  const links = DomUtils.findAll(node => node.name === 'a', item.children);
  assert.deepEqual(links.map(node => node.attribs['data-ref']),
    ['term:electro-optic-modulator', 'term:mzi', 'term:phase-shifter', 'term:mzm']);
});

test('chapter examples are labelled in reading order and contain their supporting figures', () => {
  const doc = parseDocument(page(buildCourse(root), 'chapter-01/index.html'));
  const cases = DomUtils.findAll(node => node.attribs.class === 'case-study', doc.children);
  for (const example of cases) {
    const label = example.children.find(DomUtils.isTag);
    assert.equal(label.attribs.class, 'case-label');
    assert.equal(DomUtils.textContent(label), example.attribs['aria-label'].replace(' · ', ''));
  }
  for (const id of ['modulator-models', 'waveguide-measurement', 'modulator-options']) {
    assert(cases.some(node => node.attribs.id === id), id);
  }
  for (const id of ['fig-electronic-photonic-circuits', 'fig-model-pdk-bridge']) {
    const figure = DomUtils.findOne(node => node.attribs.id === id, doc.children);
    assert.equal(figure.parent.name, 'section', id);
  }
  const captions = DomUtils.findAll(node => node.name === 'figcaption', doc.children);
  const numbers = captions.map(node => DomUtils.textContent(node).split(' ')[0]);
  assert.deepEqual(numbers, ['图0', '图1', '图2a', '图2b', ...Array.from({ length: 26 }, (_, i) => '图' + (i + 3))]);
  for (const id of ['fig-optical-module-tx', 'fig-modulator-simulation', 'fig-waveguide-loss-test']) {
    assert(cases.some(node => DomUtils.findOne(child => child.attribs.id === id, node.children)), id);
  }
});

test('the cross-team checklist is a standalone list of five questions', () => {
  const doc = parseDocument(page(buildCourse(root), 'chapter-01/index.html'));
  const heading = DomUtils.findOne(node => node.attribs.id === 'cross-team-checklist', doc.children);
  const intro = DomUtils.findOne(node => node.name === 'p', heading.parent.children.slice(heading.parent.children.indexOf(heading) + 1));
  const list = DomUtils.nextElementSibling(intro);
  assert.equal(list.name, 'ol');
  assert.equal(list.parent, heading.parent);
  assert.equal(list.children.filter(node => node.name === 'li').length, 5);
});

test('the three product routes follow the same axes as the comparison figure and checklist', () => {
  const result = buildCourse(root);
  const doc = parseDocument(page(result, 'chapter-01/index.html'));
  const section = DomUtils.findOne(node => node.attribs.id === 'three-product-archetypes', doc.children);
  const axes = ['物理结构', '分工与工艺', '仿真验证', '封装瓶颈'];
  const chart = page(result, 'chapter-01/figures/three-routes-comparison.svg').toString();
  for (const axis of axes) assert(chart.includes('>' + axis + '</text>'), axis);
  for (const id of ['case-gpu', 'case-ir-fpa', 'case-siph']) {
    const heading = section.children.find(node => node.attribs?.id === id);
    const intro = DomUtils.nextElementSibling(heading);
    assert.equal(intro.name, 'p', id);
    let figure = DomUtils.nextElementSibling(intro);
    while (figure.name === 'p' || figure.name === 'span') figure = DomUtils.nextElementSibling(figure);
    assert.equal(figure.name, 'figure', id);
    const list = DomUtils.nextElementSibling(figure);
    assert.equal(list.name, 'ul', id);
    const labels = DomUtils.findAll(node => node.name === 'strong', list.children);
    assert.deepEqual(labels.map(node => DomUtils.textContent(node).replace(/。$/, '')), axes);
  }
  const rows = DomUtils.findAll(node => node.name === 'tr', section.children);
  assert.deepEqual(rows.slice(1).map(row => DomUtils.textContent(row.children.find(DomUtils.isTag))), axes);
});

test('nested chapter sections each have a collapsed branch in both outlines', () => {
  const doc = parseDocument(page(buildCourse(root), 'chapter-01/index.html'));
  const branches = panel => DomUtils.findAll(node => node.attribs.class === 'toc-branch', panel.children);
  const desktop = DomUtils.findOne(node => node.attribs.id === 'chapter-directory', doc.children);
  const mobile = DomUtils.findOne(node => node.attribs.class === 'mobile-toc', doc.children);
  const open = node => Object.hasOwn(node.attribs, 'open');
  const headings = DomUtils.findAll(node => node.name === 'h4', doc.children);
  const sections = {
    'materials-and-devices': [
      ['material-properties', '1.1.1 材料的导电性与光学性质'],
      ['device-functions', '1.1.2 器件的分类与工作原理']
    ],
    'wafer-die-package': [
      ['device-integration', '1.2.1 从器件到芯片'],
      ['wafer-to-package', '1.2.2 从晶圆到封装']
    ],
    'material-systems': [
      ['semiconductor-families', '2.2.1 半导体材料的分类与用途'],
      ['band-gap-and-wavelength', '2.2.2 带隙与光电材料的选择']
    ],
    'technology-platforms': [
      ['platform-capabilities', '2.3.1 工艺平台与典型产品'],
      ['wafer-vs-node', '2.3.2 晶圆尺寸、制程节点与器件尺度']
    ],
    'eda-and-pdk': [
      ['device-and-circuit-simulation', '4.1.1 从器件仿真到光电联合仿真'],
      ['layout-verification', '4.1.2 从版图检查到流片交付']
    ],
    'wafer-fabrication-basics': [
      ['wafer-operations', '4.2.1 晶圆上的五类加工操作'],
      ['wafer-traceability', '4.2.2 从加工记录到测试结果']
    ]
  };
  for (const panel of [desktop, mobile]) {
    const collapsed = new Set();
    for (const [parent, children] of Object.entries(sections)) {
      const branch = branches(panel).find(node => node.children.some(child => child.name === 'summary'
        && child.children.some(link => link.attribs?.href === '#' + parent)));
      assert.ok(branch, parent);
      collapsed.add(branch);
      assert.equal(open(branch), false);
      const links = DomUtils.findAll(node => node.name === 'a', branch.children);
      for (const [id, title] of children) {
        assert(headings.some(node => node.attribs.id === id && DomUtils.textContent(node) === title), title);
        assert(links.some(node => node.attribs.href === '#' + id && DomUtils.textContent(node) === title), title);
      }
    }
    if (panel === desktop) assert(branches(desktop).filter(node => !collapsed.has(node)).every(open));
  }
  assert(branches(mobile).every(branch => !open(branch)));
});

test('categorized terms appear under their glossary heading with links to chapter anchors', () => {
  const { pages } = buildCourse(root);
  const index = pages.find(({ path }) => path === 'glossary/index.html').data;
  const nodes = DomUtils.findAll(DomUtils.isTag, parseDocument(index).children);
  const category = nodes.find(node => node.name === 'h2' && DomUtils.textContent(node) === '物理层级与芯片载体');
  assert.ok(category, 'missing glossary category');
  const entry = DomUtils.findOne(node => node.attribs.id === 'term-chiplet', category.parent.children);
  assert.ok(entry, 'missing chiplet under its category');
  const link = DomUtils.findOne(node => node.name === 'a', entry.children);
  assert.equal(link.attribs.href, '../chapter-01/#wafer-to-package');
  const processCategory = nodes.find(node => node.name === 'h2' && DomUtils.textContent(node) === '制造工艺与产线体系');
  assert.ok(processCategory, 'missing process glossary category');
  const processIds = DomUtils.findAll(node => node.name === 'div' && node.attribs.id?.startsWith('term-'), processCategory.parent.children)
    .map(node => node.attribs.id);
  assert.deepEqual(processIds.slice(0, 6), [
    'term-unit-process', 'term-process-recipe', 'term-process-flow', 'term-production-line', 'term-technology-platform', 'term-process-model'
  ]);
});

test('the glossary appears as Appendix A and has desktop and mobile category outlines', () => {
  const result = buildCourse(root);
  for (const [route, href] of [
    ['index.html', 'glossary/'], ['chapter-01/index.html', '../glossary/'], ['glossary/index.html', './']
  ]) {
    const doc = parseDocument(page(result, route));
    const sidebar = DomUtils.findOne(node => node.attribs.id === 'sidebar', doc.children);
    const catalog = DomUtils.findOne(node => node.name === 'nav', sidebar.children);
    const groups = catalog.children.filter(node => node.name === 'details');
    const summaries = groups.map(group => DomUtils.textContent(group.children.find(node => node.name === 'summary')));
    assert.deepEqual(summaries.map(title => title.split('　')[0]),
      ['第 1 章', '第 2 章', '第 3 章', '第 4 章', '第 5 章', '第 6 章', '附录']);
    const appendix = groups.at(-1);
    assert.equal(Object.hasOwn(appendix.attribs, 'open'), route === 'glossary/index.html');
    const entry = DomUtils.findOne(node => node.name === 'a', appendix.children);
    assert.match(DomUtils.textContent(entry), /^A\s+术语索引$/);
    assert.equal(entry.attribs.href, href);
    assert.equal(entry.attribs['aria-current'], route === 'glossary/index.html' ? 'page' : undefined);
  }
  const doc = parseDocument(page(result, 'glossary/index.html'));
  const headings = DomUtils.findAll(node => node.name === 'h2', doc.children);
  assert.equal(headings.length, 7);
  assert(headings.every(node => node.attribs.id), 'category headings need jump targets');
  for (const outline of [
    node => node.attribs.id === 'chapter-directory',
    node => node.attribs.class === 'mobile-toc'
  ]) {
    const panel = DomUtils.findOne(outline, doc.children);
    assert.ok(panel, 'missing glossary outline');
    const links = DomUtils.findAll(node => node.name === 'a', panel.children);
    assert.deepEqual(links.map(node => [node.attribs.href, DomUtils.textContent(node)]),
      headings.map(node => ['#' + node.attribs.id, DomUtils.textContent(node)]));
  }
});

test('the energy diagram includes both configured transition labels', () => {
  const result = buildCourse(root);
  const doc = parseDocument(page(result, 'chapter-01/index.html'));
  const label = DomUtils.findOne(node => Object.hasOwn(node.attribs, 'data-transition-label'), doc.children);
  assert.ok(label, 'missing energy diagram label');
  assert.equal(label.attribs['data-transition-label'], '能跨过带隙');
  assert.equal(label.attribs['data-no-transition-label'], '能量不足以跨过带隙');
});

test('the photon experiment exposes a teaching wavelength for each material', () => {
  const result = buildCourse(root);
  const doc = parseDocument(page(result, 'chapter-01/index.html'));
  const material = DomUtils.findOne(node => Object.hasOwn(node.attribs, 'data-material'), doc.children);
  const options = DomUtils.findAll(node => node.name === 'option', material.children);
  assert.deepEqual(options.map(node => [node.attribs.value, node.attribs['data-example-um']]),
    [['Si', '0.55'], ['GaAs', '0.55'], ['Ge', '1.55'], ['InGaAs', '1.55'], ['HgCdTe', '10']]);
});

test('a later publication turns a pending chapter and term into relative links', t => {
  const copy = fixture(t);
  fs.appendFileSync(path.join(copy, chapter, 'content.html'), '<p><a data-ref="term:future-pdk-demo">示例术语</a></p>');
  publish(copy, 'chapter-12', 'pdk-components', [
    { id: 'future-pdk-demo', anchor: 'pdk-components', name: '未来术语示例', definition: '制造示例。' }
  ]);
  const result = buildCourse(copy);
  const html = page(result, 'chapter-01/index.html');
  assert.match(html, /data-ref="chapter-12" href="\.\.\/chapter-12\/"/);
  const doc = parseDocument(html);
  const term = DomUtils.findOne(node => node.attribs['data-ref'] === 'term:future-pdk-demo', doc.children);
  assert.equal(term.attribs.href, '../glossary/#term-future-pdk-demo');
  assert(result.notices.some(message => message.endsWith('chapter-02')));
  assert(!result.notices.some(message => message.endsWith('chapter-12') || message.endsWith('term:future-pdk-demo')));
});

test('a missing anchor on a published chapter blocks generation', t => {
  const copy = fixture(t);
  fs.appendFileSync(path.join(copy, chapter, 'content.html'), '<a data-ref="chapter-12#pdk-components">PDK</a>');
  publish(copy, 'chapter-12', 'different-anchor');
  assert.throws(() => buildCourse(copy), /Missing published target anchor chapter-12#pdk-components/);
});

test('duplicate term IDs block generation and ambiguous aliases retain both entries', t => {
  const copy = fixture(t);
  publish(copy, 'chapter-02', 'terms', [
    { id: 'wafer', anchor: 'terms', name: '同别名', aliases: ['Wafer'], definition: '示例。' }
  ]);
  assert.throws(() => buildCourse(copy), /Global term ID: duplicate wafer/);
  editJson(copy, 'chapters/chapter-02/chapter.json', meta => { meta.terms[0].id = 'other-wafer'; });
  const result = buildCourse(copy);
  assert(result.notices.some(message => message.includes('别名存在歧义 wafer')));
  assert.match(page(result, 'glossary/index.html'), /id="term-other-wafer"/);
});

test('an invalid quiz answer or an invalid lab range blocks generation', t => {
  const copy = fixture(t);
  editJson(copy, chapter + '/quiz.json', quiz => { quiz.questions[0].answer = 'missing'; });
  assert.throws(() => buildCourse(copy), /answer must identify one option/);
  fs.copyFileSync(path.join(root, chapter, 'quiz.json'), path.join(copy, chapter, 'quiz.json'));
  editJson(copy, chapter + '/labs.json', config => { config.labs[0].config.defaultUm = 14.5; });
  assert.throws(() => buildCourse(copy), /photon-energy-v1 expects a positive range/);
  assert.match(page(buildCourse(root), 'chapter-01/index.html'), /data-gap="0.12"[^>]*>HgCdTe[^<]+0.12 eV/);
  editJson(copy, chapter + '/labs.json', config => {
    config.labs[0].config.defaultUm = 10;
    config.labs[0].config.materials[0].egEv = 0;
  });
  assert.throws(() => buildCourse(copy), /positive egEv values/);
  editJson(copy, chapter + '/labs.json', config => {
    config.labs[0].config.materials[0].egEv = 1.12;
    config.labs[0].config.materials[0].exampleUm = 0.53;
  });
  assert.throws(() => buildCourse(copy), /example wavelengths on the slider grid/);
  editJson(copy, chapter + '/labs.json', config => { delete config.labs[0].config.materials; });
  assert.match(page(buildCourse(copy), 'chapter-01/index.html'), /data-gap="0.12">HgCdTe（示例组分）/);
});

test('a future experiment preserves its static fallback and generates local TeX when used', t => {
  const copy = fixture(t);
  editJson(copy, chapter + '/labs.json', config => { config.labs[0].component = 'future-v1'; });
  fs.appendFileSync(path.join(copy, chapter, 'content.html'), '<p><span class="math">\\(E=hc/\\lambda\\)</span></p>');
  const result = buildCourse(copy);
  const html = page(result, 'chapter-01/index.html');
  const fallback = DomUtils.findOne(node => node.attribs['data-lab'] === 'photon-energy', parseDocument(html).children);
  assert.equal(fallback.attribs.id, 'photon-energy-lab');
  assert.match(DomUtils.textContent(fallback), /静态对照/);
  assert.doesNotMatch(html, /class="lab-controls"/);
  assert.match(html, /class="katex"/);
  assert(page(result, 'assets/katex/fonts/KaTeX_Main-Regular.woff2'));
  assert(result.notices.some(message => message.includes('future-v1')));
});

test('publisher rejects missing assets, invalid IDs and remote runtime resources', t => {
  const copy = fixture(t);
  const file = path.join(copy, chapter, 'content.html');
  const original = fs.readFileSync(file, 'utf8');
  fs.writeFileSync(file, original + '<a href="#absent">Missing</a>');
  assert.throws(() => buildCourse(copy), /Missing local anchor #absent/);
  fs.writeFileSync(file, original + '<div id="references"></div>');
  assert.throws(() => buildCourse(copy), /duplicate references/);
  fs.writeFileSync(file, original + '<img src="https://example.org/a.png" alt="Example">');
  assert.throws(() => buildCourse(copy), /Invalid figure path/);
  fs.writeFileSync(file, original);
  const svg = path.join(copy, chapter, 'figures', 'model-pdk-bridge.svg');
  const safeSvg = fs.readFileSync(svg, 'utf8');
  fs.writeFileSync(svg, safeSvg.replace('</style>', '@import "https://example.org/remote.css";</style>'));
  assert.throws(() => buildCourse(copy), /Unsupported SVG style rule/);
  fs.writeFileSync(svg, safeSvg.replace('</style>', 'svg{background:linear-gradient(#fff,#000)}</style>'));
  assert.throws(() => buildCourse(copy), /Unsupported SVG style declaration/);
});
