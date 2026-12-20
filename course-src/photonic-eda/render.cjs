'use strict';

const escapeHtml = value => String(value).replace(/[&<>"']/g, char => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
})[char]);
const safeJson = value => JSON.stringify(value).replace(/</g, '\\u003c');
const number = value => String(value).padStart(2, '0');
const chapterLabel = entry => `${number(entry.number)}　${escapeHtml(entry.title)}`;
const glossaryPath = 'glossary/';
const glossaryAppendix = '附录 A';

function catalog(course, published, href, from) {
  const parts = course.parts.map((part, index) => {
    const entries = course.chapters.filter(entry => entry.part === part.number);
    return `<details${entries.some(entry => entry.id + '/' === from) || index === 0 ? ' open' : ''}>
      <summary>第 ${part.number} 章　${escapeHtml(part.title)}</summary>
      <ol>${entries.map(entry => published.has(entry.id)
        ? `<li><a href="${href(entry.id + '/')}"${entry.id + '/' === from
          ? ' aria-current="page"' : ''}>${chapterLabel(entry)}</a></li>`
        : `<li class="planned">${chapterLabel(entry)}<small>${entry.status === 'draft' ? '编写中' : '待更新'}</small></li>`).join('\n')}</ol>
    </details>`;
  }).join('\n');
  const appendixOpen = from === glossaryPath;
  return `${parts}
    <details${appendixOpen ? ' open' : ''}>
      <summary>附录</summary>
      <ol><li><a href="${href(glossaryPath)}"${appendixOpen ? ' aria-current="page"' : ''}>A　术语索引</a></li></ol>
    </details>`;
}

function chapterNavigation(chapter, course, published, href) {
  const i = course.chapters.indexOf(chapter.entry);
  const items = [
    ['上一章', course.chapters[i - 1]],
    ['下一章', course.chapters[i + 1]]
  ].filter(([, entry]) => entry);
  if (!items.length) return '';
  return `<nav class="chapter-nav" aria-label="相邻章节">${items.map(([label, entry]) => published.has(entry.id)
    ? `<a href="${href(entry.id + '/')}">${label}　${chapterLabel(entry)}</a>`
    : `<span>${label}　${chapterLabel(entry)}（${entry.status === 'draft' ? '编写中' : '待更新'}）</span>`).join('\n')}</nav>`;
}

function glossaryGroups(terms) {
  const groups = new Map();
  for (const term of terms.values()) {
    if (!groups.has(term.category)) groups.set(term.category, []);
    groups.get(term.category).push(term);
  }
  const uncategorized = groups.get(undefined);
  if (uncategorized) {
    groups.delete(undefined);
    groups.set(undefined, uncategorized);
  }
  return Array.from(groups, ([category, entries], index) => ({
    id: `glossary-category-${index + 1}`,
    title: category ?? '未分类',
    entries
  }));
}

function glossary(groups, href) {
  if (!groups.length) return '<p>当前版本暂无已登记术语。</p>';
  const list = entries => `<dl class="glossary">${entries.map(term => {
    const synonyms = [term.english, ...(term.aliases || [])].filter(Boolean).map(escapeHtml);
    return `<div id="term-${term.id}"><dt><a href="${href(term.chapter.relativePath, term.anchor)}">${
      escapeHtml(term.name)}</a>${synonyms.length ? `<span class="muted">　${synonyms.join(' · ')}</span>` : ''}</dt>
    <dd>${escapeHtml(term.definition)}</dd></div>`;
  }).join('\n')}</dl>`;
  return groups.map(({ id, title, entries }) =>
    `<section aria-labelledby="${id}"><h2 id="${id}">${escapeHtml(title)}</h2>${list(entries)}</section>`).join('\n');
}

function renderQuiz(quiz) {
  return `<form id="quiz">
    ${quiz.questions.map((q, i) => `<fieldset disabled>
      <legend>${i + 1}. ${escapeHtml(q.prompt)}</legend>
      ${q.options.map(option => `<label class="option"><input type="radio" name="${q.id}" value="${option.id}">
        <span>${escapeHtml(option.id.toUpperCase())}. ${escapeHtml(option.text)}</span></label>`).join('\n')}
      <p class="explanation" id="${q.id}-explanation" hidden></p>
    </fieldset>`).join('\n')}
    <div class="quiz-actions" hidden>
      <button type="submit" class="primary">提交并查看解析</button>
      <button type="button" id="quiz-reset">重新测试</button>
    </div>
    <p id="quiz-result" role="status" aria-live="polite"></p>
  </form><noscript><p>启用 JavaScript 后可自动评分和查看解析。</p></noscript>`;
}

function chapterOutline(headings, openTopLevel = false) {
  return `<ol>${headings.map(({ id, title, children = [] }) => {
    const link = `<a href="#${id}">${escapeHtml(title)}</a>`;
    return children.length
      ? `<li><details class="toc-branch"${openTopLevel ? ' open' : ''}><summary>${link}</summary>${chapterOutline(children)}</details></li>`
      : `<li>${link}</li>`;
  }).join('\n')}</ol>`;
}

function directory(side, id, title, content) {
  return `<aside class="directory directory-${side}" aria-label="${title}">
    <details class="directory-panel" id="${id}" open>
      <summary aria-label="${title}"><span>${title}</span></summary>
      ${content}
    </details>
    <div class="directory-resize" data-directory-resize role="separator" aria-orientation="vertical"
         aria-label="调整${title}宽度" aria-controls="${id}" tabindex="0" hidden></div>
  </aside>`;
}

function renderPage({ course, published, chapter, from, terms, html, hasMath, relativeLink }) {
  const href = (to, fragment) => relativeLink(from, to, fragment);
  const base = href('');
  const isGlossary = from === glossaryPath;
  const title = chapter?.meta.title || ({ [glossaryPath]: '术语索引', 'search/': '书内搜索' })[from] || course.title;
  const heading = escapeHtml(title);
  const part = chapter && course.parts.find(item => item.number === chapter.entry.part);
  const groups = isGlossary ? glossaryGroups(terms) : [];
  const sections = chapter?.headings ?? groups;
  const renderToc = openTopLevel => `<nav class="chapter-toc" aria-label="本章目录">${chapterOutline(sections, openTopLevel)}</nav>`;
  const toc = sections.length ? renderToc(true) : '';
  const mobileToc = toc ? `<details class="mobile-toc"><summary>本章目录</summary>${renderToc(false)}</details>` : '';
  const bookDirectory = `<nav aria-label="全书目录">${catalog(course, published, href, from)}</nav>
      <p class="published-count">已发布 ${published.size} / ${course.chapters.length} 章</p>`;
  const chapterConfig = chapter && safeJson({
    id: chapter.meta.id, contentVersion: chapter.meta.contentVersion,
    quiz: chapter.quiz && { version: chapter.quiz.version, questions: chapter.quiz.questions.map(
      ({ id, answer, explanation }) => ({ id, answer, explanation })) }
  });
  const first = published.values().next().value;
  let main;
  if (chapter) {
    main = `<p class="breadcrumb">${escapeHtml(part.title)} <span> / 第${chapter.entry.number}章</span></p>
      <h1>${heading}</h1>
      ${mobileToc}
      <article>${html}</article>
      ${chapterNavigation(chapter, course, published, href)}`;
  } else if (isGlossary) {
    main = `<p class="breadcrumb">${glossaryAppendix}</p>
      <h1>${heading}</h1>
      ${mobileToc}
      <article>${glossary(groups, href)}</article>`;
  } else if (from === 'search/') {
    main = `<h1>${heading}</h1>
      <form id="book-search" data-index="${base}search.json" hidden>
        <label for="search-query">搜索章节、正文或术语</label>
        <div><input type="search" id="search-query" name="q" required>
          <button type="submit" class="primary">搜索</button></div>
      </form>
      <noscript><p>启用 JavaScript 后可搜索全书，也可浏览<a href="${href('glossary/')}">术语索引</a>。</p></noscript>
      <p id="search-status" role="status"></p>
      <ol id="search-results"></ol>`;
  } else {
    main = `<h1>${heading}</h1>
      <p class="english-title" lang="en">${escapeHtml(course.englishTitle)}</p>
      <p class="chapter-lead">${escapeHtml(course.summary)}</p>
      ${first ? `<p><a class="primary button" href="${href(first.relativePath)}">开始阅读</a></p>` : ''}
      <section class="home-catalog" aria-labelledby="book-contents"><h2 id="book-contents">全书目录</h2>
        ${catalog(course, published, href)}</section>`;
  }
  return `<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="description" content="${escapeHtml(chapter?.meta.summary || course.summary)}">
  <meta name="color-scheme" content="light dark">
  <title>${heading}${from ? ' | ' + escapeHtml(course.title) : ''}</title>
  <link rel="stylesheet" href="${base}assets/course.css">
  ${hasMath ? `<link rel="stylesheet" href="${base}assets/katex/katex.min.css">` : ''}
  <script src="${base}assets/course.js" defer></script>
  ${chapter && [...chapter.labs.values()].some(lab => lab.component === 'photon-energy-v1')
    ? `<script src="${base}assets/photon-energy.js" defer></script>` : ''}
  ${chapter && [...chapter.labs.values()].some(lab => lab.component === 'photonic-selection-v1')
    ? `<script src="${base}assets/photonic-selection.js" defer></script>` : ''}
</head>
<body data-course-base="${base}">
  <a class="skip-link" href="#main">跳到正文</a>
  <header class="site-header">
    <a href="${base}" class="brand">${escapeHtml(course.title)}</a>
    <nav aria-label="阅读工具">
      <a href="${href('search/')}"${from === 'search/' ? ' aria-current="page"' : ''}>搜索</a>
      <a href="${href(glossaryPath)}"${isGlossary ? ' aria-current="page"' : ''}>术语</a>
      <a href="${base}../../">博客</a>
      <button id="theme-control" type="button" hidden>主题：自动</button>
    </nav>
  </header>
  <div class="layout${toc ? ' reading' : ''}">
    ${directory('left', 'sidebar', '全书目录', bookDirectory)}
    <main id="main">${main}</main>
    ${toc ? directory('right', 'chapter-directory', '本章目录', toc) : ''}
  </div>
  ${chapter ? `<dialog id="figure-preview" class="figure-preview" aria-label="插图预览">
    <div class="figure-preview-bar">
      <p></p>
      <div class="figure-preview-actions">
        <button type="button" id="figure-preview-zoom" hidden>原始尺寸</button>
        <form method="dialog"><button type="submit" autofocus>返回正文</button></form>
      </div>
    </div>
    <div class="figure-preview-stage">
      <img alt="">
    </div>
  </dialog>` : ''}
  ${chapter ? `<div id="term-tooltip" class="term-tooltip" role="tooltip" hidden>
    <strong></strong>
    <p></p>
  </div>` : ''}
  ${chapterConfig ? `<script type="application/json" id="chapter-data">${chapterConfig}</script>` : ''}
</body>
</html>`;
}

module.exports = { escapeHtml, renderPage, renderQuiz };
