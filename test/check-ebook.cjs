'use strict';

const assert = require('node:assert/strict');
const { existsSync, readdirSync, readFileSync, statSync } = require('node:fs');
const { join, relative, resolve, sep } = require('node:path');
const { parseDocument, DomUtils } = require('htmlparser2');
const catalog = require('../course-src/photonic-eda/course.json');

const publicDir = resolve(process.argv[2] || 'public');
const root = '/' + (process.argv[3] || '/MyBlog/').split('/').filter(Boolean).join('/');
const mount = root === '/' ? '/' : root + '/';
const host = 'http://ebook.local';
const courseRoute = 'courses/photonic-eda/';
const courseDir = join(publicDir, courseRoute);
const privateDirectories = /(^|[/\\])(?:_handoff|_tmp|course-src)(?:[/\\]|$)/i;
const privateCourseFiles = /(?:^|[/\\])(?:CODEX_TASK\.md|DESIGN\.md|EPDA-EBOOK-CHAPTER_SPEC\.md|IMPLEMENTATION_REPORT\.md|TEST-NOTES\.md|NOTES\.md|chapter-01-(?:draft|final)\.html|preview\.png|chapter\.json|quiz\.json|labs\.json)$/i;
const documents = new Map();
let checked = 0;

function filesIn(directory) {
  return readdirSync(directory, { withFileTypes: true }).flatMap(entry => {
    const path = join(directory, entry.name);
    return entry.isDirectory() ? filesIn(path) : [path];
  });
}

function readElements(path) {
  if (!documents.has(path)) {
    const doc = parseDocument(readFileSync(path, 'utf8'));
    documents.set(path, DomUtils.findAll(DomUtils.isTag, doc.children));
  }
  return documents.get(path);
}

function verifyUrl(raw, from, targetMustBeLocal = false) {
  const url = new URL(raw, host + mount + from);
  if (url.origin !== host) {
    assert(!targetMustBeLocal && url.protocol === 'https:', `External runtime dependency in ${from}: ${raw}`);
    return;
  }
  assert(url.pathname.startsWith(mount), `Outside site mount in ${from}: ${raw}`);
  let path = resolve(publicDir, decodeURIComponent(url.pathname.slice(mount.length)));
  assert(path === publicDir || path.startsWith(publicDir + sep), `Outside public_dir: ${raw}`);
  assert(existsSync(path), `Missing file in ${from}: ${raw}`);
  if (statSync(path).isDirectory()) path = join(path, 'index.html');
  assert(existsSync(path), `Missing index in ${from}: ${raw}`);
  if (url.hash && path.endsWith('.html')) {
    const fragment = decodeURIComponent(url.hash.slice(1));
    assert(readElements(path).some(node => node.attribs.id === fragment), `Missing anchor in ${from}: ${raw}`);
  }
  checked++;
}

const courseFiles = filesIn(courseDir);
const siteFiles = filesIn(publicDir);
const homeElements = readElements(join(publicDir, 'index.html'));
const navEntry = homeElements.find(node => node.name === 'a' && node.attribs.href === mount + courseRoute);
assert(navEntry, 'Missing blog navigation entry');
verifyUrl(navEntry.attribs.href, 'index.html', true);
assert(!siteFiles.some(path => privateDirectories.test(relative(publicDir, path))), 'Internal directory leaked into public_dir');
assert(!courseFiles.some(path => privateCourseFiles.test(path)), 'Internal material leaked into the course');

for (const path of courseFiles.filter(file => file.endsWith('.html'))) {
  const from = relative(publicDir, path).split(sep).join('/');
  const browserPath = from.replace(/index\.html$/, '');
  const nodes = readElements(path);
  const ids = nodes.map(node => node.attribs.id).filter(Boolean);
  assert.equal(new Set(ids).size, ids.length, `Duplicate ID in ${from}`);
  assert.equal(nodes.filter(node => node.name === 'h1').length, 1, `Expected one h1 in ${from}`);
  assert(!nodes.some(node => node.name === 'iframe'), `Unexpected iframe in ${from}`);
  for (const node of nodes) {
    if (node.attribs.href) verifyUrl(node.attribs.href, browserPath, node.name !== 'a');
    if (node.attribs.src) verifyUrl(node.attribs.src, browserPath, true);
    for (const attribute of ['aria-labelledby', 'aria-describedby', 'for']) {
      const references = node.attribs[attribute];
      if (references) {
        for (const id of references.split(/\s+/)) assert(ids.includes(id), `Missing ${attribute}=${id} in ${from}`);
      }
    }
    if (node.attribs.class?.split(/\s+/).includes('ref-pending')) {
      assert(node.name === 'span' && !node.attribs.href, `Future reference is clickable in ${from}`);
    }
  }
}
const index = JSON.parse(readFileSync(join(courseDir, 'search.json'), 'utf8'));
for (const entry of index) verifyUrl(entry.path, courseRoute, true);
for (const entry of catalog.chapters) {
  assert.equal(existsSync(join(courseDir, entry.id)), entry.status === 'published', `Unexpected route for ${entry.id}`);
}
console.log(`${checked} internal links, resources and search targets verified at ${mount}; ${courseFiles.length} course files; ${siteFiles.length} total files.`);
