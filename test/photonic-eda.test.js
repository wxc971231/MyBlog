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
  assert.equal(terms.length, 30);
  assert.equal((page(result, 'glossary/index.html').match(/<dt>/g) || []).length, 30);
  for (const { id, anchor } of terms) {
    const links = nodes.filter(node => node.attribs['data-ref'] === `term:${id}`);
    assert(links.length > 0 && links.every(node => node.name === 'a' && node.attribs.href === `#${anchor}`), id);
    assert(ids.has(anchor), anchor);
  }
  for (let i = 1; i <= 11; i++) {
    const anchor = `ref-${String(i).padStart(2, '0')}`;
    assert(ids.has(anchor), `reference ${i}`);
    assert(nodes.some(node => node.name === 'a' && node.attribs.href === `#${anchor}`), anchor);
  }
  assert(nodes.some(node => node.name === 'h2' && node.attribs.id === 'summary' && DomUtils.textContent(node) === '本章小结'));
  assert(nodes.some(node => node.name === 'a' && node.attribs.href === '#summary'));
  assert(![...ids].some(id => /^(?:s1-\d|ref-[1-9]$|key-terms$)/.test(id)));
  const figures = result.pages.filter(({ path }) => path.endsWith('.svg'));
  assert.equal(figures.length, 10);
  assert.equal(new Set(nodes.filter(node => node.name === 'img').map(node => node.attribs.src)).size, 10);
  assert.equal((html.match(/<fieldset disabled>/g) || []).length, 7);
  const questionIds = new Set(nodes.filter(node => node.attribs.type === 'radio').map(node => node.attribs.name));
  assert.equal(questionIds.size, 7);
  assert([...questionIds].every(id => !/^q\d+$/.test(id)));
  const future = [
    'term:apc', 'term:cmp', 'term:compact-model', 'term:fdtd', 'term:mems', 'term:mes', 'term:mzi', 'term:mzm',
    'term:pcell', 'term:pdk', 'term:silicon-photonics', 'term:soi', 'term:tcad',
    'chapter-02', 'chapter-08', 'chapter-10', 'chapter-12', 'chapter-16', 'chapter-18'
  ];
  const pending = nodes.filter(node => node.attribs.class?.split(/\s+/).includes('ref-pending'));
  assert(pending.every(node => node.name === 'span' && node.attribs.href === undefined));
  assert.deepEqual([...new Set(pending.map(node => node.attribs['data-ref']))].sort(), [...future].sort());
  assert.deepEqual(result.notices.map(notice => notice.split(' ').at(-1)).sort(), [...future].sort());
  assert.equal(page(result, 'chapter-02/index.html'), undefined);
  assert(JSON.parse(page(result, 'search.json')).some(item => item.path === 'chapter-01/#h-references'
    && item.text.includes('Webb')));
});

test('a later publication turns a pending chapter and term into relative links', t => {
  const copy = fixture(t);
  publish(copy, 'chapter-12', 'pdk-components', [
    { id: 'pdk', anchor: 'pdk-components', name: '工艺设计套件', definition: '制造示例。' }
  ]);
  const result = buildCourse(copy);
  const html = page(result, 'chapter-01/index.html');
  assert.match(html, /data-ref="chapter-12" href="\.\.\/chapter-12\/"/);
  assert.match(html, /data-ref="term:pdk" href="\.\.\/chapter-12\/#pdk-components"/);
  assert(result.notices.some(message => message.endsWith('chapter-02')));
  assert(!result.notices.some(message => message.endsWith('chapter-12') || message.endsWith('term:pdk')));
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
  assert.match(page(buildCourse(root), 'chapter-01/index.html'), /data-gap="0.12">HgCdTe[^<]+0.12 eV/);
  editJson(copy, chapter + '/labs.json', config => {
    config.labs[0].config.defaultUm = 10;
    config.labs[0].config.materials[0].egEv = 0;
  });
  assert.throws(() => buildCourse(copy), /positive egEv values/);
  editJson(copy, chapter + '/labs.json', config => { delete config.labs[0].config.materials; });
  assert.match(page(buildCourse(copy), 'chapter-01/index.html'), /data-gap="0.12">HgCdTe（示例组分）/);
});

test('a future experiment preserves its static fallback and generates local TeX when used', t => {
  const copy = fixture(t);
  editJson(copy, chapter + '/labs.json', config => { config.labs[0].component = 'future-v1'; });
  fs.appendFileSync(path.join(copy, chapter, 'content.html'), '<p><span class="math">\\(E=hc/\\lambda\\)</span></p>');
  const result = buildCourse(copy);
  const html = page(result, 'chapter-01/index.html');
  assert.match(html, /<div data-lab="photon-energy">/);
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
  fs.writeFileSync(svg, safeSvg.replace(/style="[^"]+"/, 'style="fill:url(https://example.org/remote.svg)"'));
  assert.throws(() => buildCourse(copy), /Unsupported SVG style declaration/);
});
