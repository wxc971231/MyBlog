'use strict';

const { existsSync, readFileSync, readdirSync } = require('node:fs');
const { join, dirname, posix } = require('node:path');
const { parseDocument, DomUtils } = require('htmlparser2');
const { escapeHtml, renderPage, renderQuiz } = require('./render.cjs');
const { photonEnergy } = require('./photon-energy.cjs');
const { photonicSelection } = require('./photonic-selection.cjs');

const chapterId = /^chapter-\d{2,}$/;
const identifier = /^[a-z][a-z0-9]*(?:-[a-z0-9]+)*$/;
const figurePath = /^figures\/[a-z0-9]+(?:-[a-z0-9]+)*\.(?:svg|png|jpe?g|webp|gif|avif)$/;
const components = new Map([
  ['photon-energy-v1', photonEnergy],
  ['photonic-selection-v1', photonicSelection]
]);
const forbiddenTags = new Set([
  'base', 'body', 'button', 'embed', 'foreignobject', 'form', 'frame', 'frameset', 'head',
  'h1', 'html', 'iframe', 'input', 'link', 'meta', 'nav', 'object', 'script', 'style', 'title'
]);
const htmlOptions = { lowerCaseTags: false, lowerCaseAttributeNames: false, recognizeSelfClosing: true };
const nonempty = value => typeof value === 'string' && value.trim().length > 0;
const strings = value => Array.isArray(value) && value.every(nonempty);
const matches = (value, pattern) => typeof value === 'string' && pattern.test(value);
const positiveInt = value => Number.isSafeInteger(value) && value > 0;

function check(condition, message) {
  if (!condition) throw new Error(message);
}

function loadJson(path) {
  try {
    return JSON.parse(readFileSync(path, 'utf8'));
  } catch (error) {
    throw new Error(`${path}: ${error.message}`, { cause: error });
  }
}

function unique(items, getKey, label) {
  const byKey = new Map();
  for (const item of items) {
    const key = getKey(item);
    check(!byKey.has(key), `${label}: duplicate ${key}`);
    byKey.set(key, item);
  }
  return byKey;
}

function loadCourse(root) {
  const course = loadJson(join(root, 'course.json'));
  check(course?.schemaVersion === 1 && course.id === 'photonic-eda'
    && [course.title, course.englishTitle, course.summary].every(nonempty), 'Invalid course metadata');
  check(Array.isArray(course.parts) && course.parts.length && Array.isArray(course.chapters),
    'Course requires parts and a chapter catalog');
  const parts = unique(course.parts, part => part?.number, 'Course part');
  for (const part of course.parts) {
    check(positiveInt(part?.number) && nonempty(part.title), 'Invalid course part');
  }
  unique(course.chapters, entry => entry?.id, 'Chapter ID');
  unique(course.chapters, entry => entry?.number, 'Chapter number');
  for (const entry of course.chapters) {
    check(matches(entry?.id, chapterId) && positiveInt(entry.number) && parts.has(entry.part)
      && nonempty(entry.title) && ['planned', 'draft', 'published'].includes(entry.status), 'Invalid course chapter');
  }
  return course;
}

function calendarDate(value) {
  if (!matches(value, /^\d{4}-\d{2}-\d{2}$/)) return false;
  const date = new Date(value);
  return Number.isFinite(date.valueOf()) && date.toISOString().slice(0, 10) === value;
}

function validateChapter(meta, entry) {
  check(meta?.schemaVersion === 1 && meta.id === entry.id && meta.title === entry.title
    && meta.number === entry.number && meta.part === entry.part && nonempty(meta.summary)
    && positiveInt(meta.contentVersion) && calendarDate(meta.updatedAt) && strings(meta.keywords)
    && Array.isArray(meta.terms), 'Invalid chapter.json metadata');
  for (const term of meta.terms) {
    check(matches(term?.id, identifier) && matches(term.anchor, identifier)
      && [term.name, term.definition].every(nonempty) && (term.english === undefined || nonempty(term.english))
      && (term.category === undefined || nonempty(term.category))
      && (term.aliases === undefined || strings(term.aliases)), `Invalid term ${term?.id}`);
  }
}

function validateQuiz(quiz) {
  check(quiz?.schemaVersion === 1 && positiveInt(quiz.version)
    && Array.isArray(quiz.questions) && quiz.questions.length > 0, 'Invalid quiz.json');
  unique(quiz.questions, question => question?.id, 'Quiz question ID');
  for (const q of quiz.questions) {
    check(matches(q?.id, identifier) && q.type === 'single' && [q.prompt, q.explanation].every(nonempty)
      && Array.isArray(q.options) && q.options.length >= 2, `Invalid question ${q?.id}`);
    const options = unique(q.options, option => option?.id, `Option ID in ${q.id}`);
    for (const option of q.options) {
      check(matches(option?.id, identifier) && nonempty(option.text), `Invalid option in ${q.id}`);
    }
    check(options.has(q.answer), `${q.id}: answer must identify one option`);
  }
}

function validateLabs(config) {
  check(config?.schemaVersion === 1 && Array.isArray(config.labs), 'Invalid labs.json');
  const labs = unique(config.labs, lab => lab?.id, 'Lab ID');
  for (const lab of labs.values()) {
    check(matches(lab?.id, identifier) && matches(lab.component, identifier)
      && [lab.title, lab.assumptions].every(nonempty) && lab.config && typeof lab.config === 'object'
      && !Array.isArray(lab.config), `Invalid lab ${lab?.id}`);
    components.get(lab.component)?.validate(lab);
  }
  return labs;
}

function validateElement(node, svg, standalone = false) {
  const tag = node.name.toLowerCase();
  check(!forbiddenTags.has(tag) || (svg && tag === 'title') || (standalone && tag === 'style'),
    'Disallowed element: ' + node.name);
  if (standalone && tag === 'style') {
    check(node.parent?.name === 'svg' && Object.keys(node.attribs).length === 0
      && node.children.every(child => child.type === 'text'), 'SVG style must be plain CSS in the root element');
    validateSvgStylesheet(DomUtils.textContent(node));
  }
  if (svg) check(!/^(?:animate.*|set|image|a)$/.test(tag), 'Disallowed SVG element: ' + tag);
  for (const [name, value] of Object.entries(node.attribs)) {
    const key = name.toLowerCase();
    if (standalone && key === 'style') {
      validateSvgDeclarations(value);
      continue;
    }
    check(!/^(on|style$|srcdoc$|srcset$|formaction$|ping$|autofocus$|background$)/.test(key),
      'Disallowed attribute: ' + name);
    if (/^(?:xlink:)?href$/.test(key)) {
      check(svg ? /^#[a-z0-9-]+$/i.test(value) : tag === 'a' && key === 'href', 'Unexpected link attribute');
    }
    if (svg && /url\s*\(/i.test(value)) {
      check(/^url\(#[a-z0-9-]+\)$/i.test(value), 'SVG URL must be an internal fragment');
    }
    if (key === 'src') check(tag === 'img' && !svg, 'Disallowed resource element');
  }
}

function elements(document) {
  return DomUtils.findAll(DomUtils.isTag, document.children);
}

function idMap(doc) {
  const nodes = elements(doc).filter(node => Object.hasOwn(node.attribs, 'id'));
  for (const node of nodes) check(matches(node.attribs.id, identifier), `Invalid ID ${node.attribs.id}`);
  return unique(nodes, node => node.attribs.id, 'HTML anchor');
}

function isWithin(node, predicate) {
  for (let at = node; at && at.type !== 'root'; at = at.parent) {
    if (predicate(at)) return true;
  }
  return false;
}

// Standalone figures can carry theme colors and local typography. Keep this
// grammar limited to static paint declarations and the light/dark media query.
function validateSvgDeclarations(source) {
  for (const declaration of source.split(';').map(part => part.trim()).filter(Boolean)) {
    const match = /^([a-z-]+)\s*:\s*(.+)$/.exec(declaration);
    const [, property, value] = match || [];
    let allowed = false;
    if (property?.startsWith('--')) allowed = /^#[a-f0-9]{3,8}$/i.test(value);
    else if (property === 'background') allowed = /^#[a-f0-9]{6}$/i.test(value);
    else if (property === 'fill' || property === 'stroke') {
      allowed = /^(?:none|currentColor|#[a-f0-9]{3,8}|var\(--[a-z-]+\))$/i.test(value);
    } else if (property === 'color-scheme') allowed = /^(?:light dark|light|dark)$/.test(value);
    else if (property === 'font-family') {
      allowed = /^(?:[a-z0-9-]+|"[a-z0-9 -]+")(?:\s*,\s*(?:[a-z0-9-]+|"[a-z0-9 -]+"))*$/i.test(value);
    } else if (['font-size', 'font-weight', 'stroke-width', 'stroke-dasharray'].includes(property)) {
      allowed = /^\d+(?:\.\d+)?(?:px)?(?:\s+\d+(?:\.\d+)?)*$/.test(value);
    }
    check(allowed, `Unsupported SVG style declaration: ${declaration}`);
  }
}

function validateSvgStylesheet(source, allowMedia = true) {
  const rule = /\s*(?::root|svg|text|\.[a-z][a-z0-9-]*)(?:\s*,\s*(?:svg|text|\.[a-z][a-z0-9-]*))*\s*\{([^{}]*)\}/y;
  const media = /\s*@media\s*\(\s*prefers-color-scheme\s*:\s*(?:light|dark)\s*\)\s*\{((?:[^{}]|\{[^{}]*\})*)\}/y;
  let offset = 0;
  while (source.slice(offset).trim()) {
    rule.lastIndex = media.lastIndex = offset;
    const match = rule.exec(source);
    if (match) {
      validateSvgDeclarations(match[1]);
      offset = rule.lastIndex;
    } else {
      const query = allowMedia && media.exec(source);
      check(query, 'Unsupported SVG style rule');
      validateSvgStylesheet(query[1], false);
      offset = media.lastIndex;
    }
  }
}

function validateSvg(source) {
  const doc = parseDocument(source, { xmlMode: true });
  const svg = doc.children.find(DomUtils.isTag);
  check(svg?.name === 'svg' && nonempty(svg.attribs.viewBox)
    && (nonempty(svg.attribs['aria-label']) || svg.children.some(node => ['title', 'desc'].includes(node.name))),
  'SVG requires viewBox and accessible description');
  check(!doc.children.some(node => node.type === 'directive' || (DomUtils.isTag(node) && node !== svg)),
    'SVG must contain a single SVG root without external declarations');
  idMap(doc);
  for (const node of elements(doc)) validateElement(node, true, true);
}

function findAsset(packagePath, assets, path) {
  check(matches(path, figurePath), `Invalid figure path ${path}`);
  if (assets.has(path)) return;
  const data = readFileSync(join(packagePath, path));
  if (path.endsWith('.svg')) validateSvg(data.toString('utf8'));
  assets.set(path, data);
}

function readChapter(root, entry) {
  const packagePath = join(root, 'chapters', entry.id);
  const meta = loadJson(join(packagePath, 'chapter.json'));
  validateChapter(meta, entry);
  const doc = parseDocument(readFileSync(join(packagePath, 'content.html'), 'utf8'), htmlOptions);
  check(!doc.children.some(node => node.type === 'directive'), 'Use a fragment without a document declaration');
  const anchors = idMap(doc);
  const assets = new Map();
  const headings = [];
  const headingLists = [headings];
  let previousLevel = 1;
  for (const node of elements(doc)) {
    const tag = node.name.toLowerCase();
    const svg = isWithin(node, element => element.name?.toLowerCase() === 'svg');
    validateElement(node, svg);
    if (svg) continue;
    const { id, src, href, alt } = node.attribs;
    if (/^h[2-6]$/.test(tag)) {
      const level = Number(tag[1]);
      const title = plainText(node);
      check(id && level <= previousLevel + 1, `Heading requires an ID and consecutive level: ${title}`);
      const children = [];
      headingLists[level - 2].push({ id, title, children });
      headingLists[level - 1] = children;
      previousLevel = level;
    }
    if (tag === 'img') {
      check(nonempty(alt), 'Figure img requires descriptive alt');
      findAsset(packagePath, assets, src);
    }
    if (tag === 'a' && href !== undefined) {
      if (href.startsWith('#')) {
        check(anchors.has(href.slice(1)), `Missing local anchor ${href}`);
      } else if (href.startsWith('https://')) {
        const inReference = isWithin(node.parent, at => /^ref-\d+$/.test(at.attribs?.id || '')
          || at.attribs?.['aria-labelledby'] === 'references' || at.attribs?.id === 'references');
        check(inReference && new URL(href).protocol === 'https:', `External link outside references: ${href}`);
      } else {
        findAsset(packagePath, assets, href);
      }
    }
  }
  check(headings.length > 0, 'Chapter must include a section heading');
  for (const term of meta.terms) check(anchors.has(term.anchor), `Missing anchor #${term.anchor} for term:${term.id}`);
  const quizPath = join(packagePath, 'quiz.json');
  const quiz = existsSync(quizPath) ? loadJson(quizPath) : null;
  if (quiz) validateQuiz(quiz);
  const labsPath = join(packagePath, 'labs.json');
  const labs = existsSync(labsPath) ? validateLabs(loadJson(labsPath)) : new Map();
  return { entry, meta, doc, anchors, headings, assets, quiz, labs, relativePath: entry.id + '/' };
}

function relativeLink(from, to, fragment = '') {
  if (from === to && fragment) return '#' + fragment;
  const relative = posix.relative(from || '.', to || '.') || '.';
  return `${relative}/${fragment ? '#' + fragment : ''}`;
}

function collectTerms(published, notices) {
  const terms = unique([...published.values()].flatMap(chapter => chapter.meta.terms.map(term => ({
    ...term, chapter
  }))), term => term.id, 'Global term ID');
  const aliases = new Map();
  for (const term of terms.values()) {
    for (const text of [term.name, term.english, ...(term.aliases || [])].filter(Boolean)) {
      const alias = text.normalize('NFKC').toLowerCase();
      if (!aliases.has(alias)) aliases.set(alias, new Set());
      aliases.get(alias).add(term.id);
    }
  }
  for (const [alias, ids] of aliases) {
    if (ids.size > 1) notices.push(`术语别名存在歧义 ${alias}（${[...ids].join('、')}）`);
  }
  return terms;
}

function resolveReferences(chapter, catalog, published, terms, notices) {
  for (const node of elements(chapter.doc)) {
    const ref = node.attribs['data-ref'];
    if (ref === undefined) continue;
    check(node.name === 'a' && node.attribs.href === undefined, `Use an a[data-ref] without href: ${ref}`);
    const term = /^term:([a-z][a-z0-9]*(?:-[a-z0-9]+)*)$/.exec(ref);
    const target = /^(chapter-\d{2,})(?:#([a-z][a-z0-9]*(?:-[a-z0-9]+)*))?$/.exec(ref);
    check(term || target, `Invalid data-ref ${ref}`);
    const entry = term && terms.get(term[1]);
    if (entry) {
      node.attribs.href = relativeLink(chapter.relativePath, 'glossary/', `term-${entry.id}`);
      node.attribs['data-term-name'] = entry.name;
      node.attribs['data-term-definition'] = entry.definition;
      continue;
    }
    if (target) check(catalog.has(target[1]), `Unknown chapter in data-ref ${ref}`);
    const destination = target && published.get(target[1]);
    if (!destination) {
      node.name = 'span';
      node.attribs.class = [node.attribs.class, 'ref-pending'].filter(Boolean).join(' ');
      node.attribs.title = '相关内容待更新';
      const notice = `${chapter.entry.id} 待解析 ${ref}`;
      if (!notices.includes(notice)) notices.push(notice);
      continue;
    }
    const anchor = target[2];
    check(!anchor || destination.anchors.has(anchor), `Missing published target anchor ${ref}`);
    node.attribs.href = relativeLink(chapter.relativePath, destination.relativePath, anchor);
  }
}

function plainText(node) {
  return DomUtils.textContent(node).replace(/\s+/g, ' ').trim();
}

function searchSections(chapter) {
  let current = {
    chapter: chapter.meta.title, label: chapter.meta.title, path: chapter.relativePath, parts: [chapter.meta.summary]
  };
  const sections = [current];
  function visit(node) {
    if (node.type === 'text') {
      if (nonempty(node.data)) current.parts.push(node.data.trim());
      return;
    }
    if (node.attribs && Object.hasOwn(node.attribs, 'data-quiz')) return;
    if (/^h[2-6]$/.test(node.name || '')) {
      current = {
        chapter: chapter.meta.title, label: plainText(node), path: `${chapter.relativePath}#${node.attribs.id}`, parts: []
      };
      sections.push(current);
      return;
    }
    for (const child of node.children || []) visit(child);
  }
  visit(chapter.doc);
  return sections.map(({ parts, ...section }) => ({
    ...section, text: parts.join(' '), tokens: section.path === chapter.relativePath ? chapter.meta.keywords.join(' ') : ''
  }));
}

function renderContent(chapter, notices) {
  let quizSeen = false;
  let hasMath = false;
  const seenLabs = new Set();
  function replaceChildren(node, html) {
    node.children = [];
    for (const child of [...parseDocument(html, htmlOptions).children]) DomUtils.appendChild(node, child);
  }
  for (const node of elements(chapter.doc).reverse()) {
    const quiz = node.attribs['data-quiz'];
    const lab = node.attribs['data-lab'];
    if (quiz !== undefined) {
      check(quiz === chapter.meta.id && !quizSeen && chapter.quiz && node.name === 'div',
        'Expected one matching data-quiz and quiz.json');
      quizSeen = true;
      replaceChildren(node, renderQuiz(chapter.quiz));
    } else if (lab !== undefined) {
      check(matches(lab, identifier) && !seenLabs.has(lab) && node.name === 'div', `Invalid lab placeholder ${lab}`);
      seenLabs.add(lab);
      const definition = chapter.labs.get(lab);
      const component = definition && components.get(definition.component);
      check(nonempty(plainText(node)), `Experiment ${lab} must have a static explanation`);
      if (component) replaceChildren(node, component.render(definition, DomUtils.getInnerHTML(node)));
      else notices.push(`${chapter.meta.id} 实验 ${lab} 暂用静态说明（${definition?.component || '未登记组件'}）`);
    } else if (node.name === 'img' && node.parent?.name === 'figure') {
      const { src, alt } = node.attribs;
      let zoomAttrs = '';
      if (src.endsWith('.svg')) {
        const raw = chapter.assets.get(src)?.toString('utf8') || '';
        const vb = /viewBox="\s*[-\d.]+\s+[-\d.]+\s+([\d.]+)\s+[\d.]+\s*"/.exec(raw);
        if (vb) {
          const width = Math.round(Number(vb[1]));
          const textCount = (raw.match(/<text\b/g) || []).length;
          zoomAttrs = ` data-zoom-width="${width}"${width >= 880 && textCount >= 22 ? ' data-zoom-default="original"' : ''}`;
        }
      }
      const [link] = parseDocument(`<a class="figure-link" href="${escapeHtml(src)}"${zoomAttrs} aria-label="查看原图：${escapeHtml(alt)}">${DomUtils.getOuterHTML(node)}</a>`,
        htmlOptions).children;
      DomUtils.replaceElement(node, link);
    } else if (node.attribs.class?.split(/\s+/).includes('math')) {
      const source = DomUtils.textContent(node).trim();
      const displayMode = source.startsWith('\\[') && source.endsWith('\\]');
      const inline = source.startsWith('\\(') && source.endsWith('\\)');
      check(displayMode || inline, 'Math expects \\(...\\) or \\[...\\]');
      hasMath = true;
      replaceChildren(node, require('katex').renderToString(source.slice(2, -2), {
        displayMode, throwOnError: true, trust: false
      }));
    }
  }
  check(!chapter.quiz || quizSeen, 'quiz.json requires a data-quiz placeholder');
  for (const lab of chapter.labs.keys()) check(seenLabs.has(lab), `Missing data-lab placeholder ${lab}`);
  const html = DomUtils.getOuterHTML(chapter.doc, { encodeEntities: 'utf8' });
  return { html, hasMath };
}

function buildCourse(root) {
  const course = loadCourse(root);
  const notices = [];
  const pages = [];
  const published = new Map();
  const catalog = new Map(course.chapters.map(entry => [entry.id, entry]));
  const add = (path, data) => pages.push({ path, data });
  let usesMath = false;
  const index = [];
  for (const entry of course.chapters.filter(item => item.status === 'published')) {
    try {
      published.set(entry.id, readChapter(root, entry));
    } catch (error) {
      throw new Error(`${entry.id}: ${error.message}`, { cause: error });
    }
  }
  const terms = collectTerms(published, notices);
  for (const chapter of published.values()) {
    try {
      resolveReferences(chapter, catalog, published, terms, notices);
      index.push(...searchSections(chapter));
      const { html, hasMath } = renderContent(chapter, notices);
      usesMath ||= hasMath;
      const page = renderPage({ course, published, chapter, from: chapter.relativePath, html, hasMath, relativeLink });
      idMap(parseDocument(page, htmlOptions));
      add(`${chapter.relativePath}index.html`, page);
      for (const [path, data] of chapter.assets) add(chapter.relativePath + path, data);
    } catch (error) {
      throw new Error(`${chapter.entry.id}: ${error.message}`, { cause: error });
    }
  }
  for (const term of terms.values()) {
    index.push({
      chapter: term.chapter.meta.title, label: term.name, text: term.definition,
      tokens: [term.english, ...(term.aliases || [])].filter(Boolean).join(' '),
      path: `${term.chapter.relativePath}#${term.anchor}`
    });
  }
  add('search.json', JSON.stringify(index));
  for (const from of ['', 'glossary/', 'search/']) {
    add(`${from}index.html`, renderPage({ course, published, from, terms, relativeLink }));
  }
  for (const asset of ['course.css', 'course.js', 'photon-energy.js', 'photonic-selection.js']) {
    add(`assets/${asset}`, readFileSync(join(root, 'assets', asset)));
  }
  if (usesMath) {
    const css = require.resolve('katex/dist/katex.min.css');
    const fonts = join(dirname(css), 'fonts');
    add('assets/katex/katex.min.css', readFileSync(css));
    for (const font of readdirSync(fonts)) add(`assets/katex/fonts/${font}`, readFileSync(join(fonts, font)));
  }
  return { pages, notices };
}

module.exports = { buildCourse };
