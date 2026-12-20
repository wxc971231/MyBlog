'use strict';

const assert = require('node:assert/strict');
const { createServer } = require('node:http');
const { createReadStream } = require('node:fs');
const { mkdir, stat } = require('node:fs/promises');
const { resolve, sep, extname, join } = require('node:path');
const { chromium } = require(process.env.PHOTONIC_PLAYWRIGHT || 'playwright');
const quiz = require('../course-src/photonic-eda/chapters/chapter-01/quiz.json');
const chapterMeta = require('../course-src/photonic-eda/chapters/chapter-01/chapter.json');
const ch2Quiz = require('../course-src/photonic-eda/chapters/chapter-02/quiz.json');
const ch2Meta = require('../course-src/photonic-eda/chapters/chapter-02/chapter.json');

const publicDir = resolve(process.argv[2] || 'public');
const mount = process.argv[3] || '/MyBlog/';
const screenshots = process.argv[4];
const channel = process.env.PHOTONIC_BROWSER || 'chrome';
const key = 'photonic-eda:v1';
const course = mount + 'courses/photonic-eda/';
const chapter = course + 'chapter-01/';
const mime = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8', '.json': 'application/json', '.svg': 'image/svg+xml',
  '.xml': 'application/xml', '.woff2': 'font/woff2'
};

function serverForFiles() {
  return createServer(async (request, response) => {
    try {
      const pathname = decodeURIComponent(new URL(request.url, 'http://localhost').pathname);
      if (!pathname.startsWith(mount)) throw new Error('Outside the test mount');
      let file = resolve(publicDir, pathname.slice(mount.length));
      if (file !== publicDir && !file.startsWith(publicDir + sep)) throw new Error('Outside public_dir');
      if ((await stat(file)).isDirectory()) file = join(file, 'index.html');
      const info = await stat(file);
      response.writeHead(200, { 'Content-Type': mime[extname(file)] || 'application/octet-stream', 'Content-Length': info.size });
      createReadStream(file).pipe(response);
    } catch {
      response.writeHead(404).end('Not found');
    }
  });
}

async function main() {
  const server = serverForFiles();
  await new Promise((done, fail) => {
    server.once('error', fail);
    server.listen(0, '127.0.0.1', done);
  });
  const origin = `http://127.0.0.1:${server.address().port}`;
  let browser;
  try {
    browser = await chromium.launch({ channel, headless: true });
    console.log(`${channel} ${browser.version()}, real HTTP ${mount}`);
    const go = async (page, path) => {
      const response = await page.goto(origin + path);
      if (response) assert.equal(response.status(), 200, path);
      assert.equal(page.url(), origin + path);
    };
    const hash = page => new URL(page.url()).hash;
    const problems = [];
    const courseNetwork = [];
    const context = await browser.newContext({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 2, colorScheme: 'light' });
    await context.route(() => true, route => {
      if (new URL(route.request().url()).origin === origin) return route.continue();
      return route.abort('internetdisconnected');
    });
    const blog = await context.newPage();
    await go(blog, mount);
    const bookLink = blog.locator(`#navbar a[href="${course}"]`);
    assert.equal(await bookLink.count(), 1);
    await bookLink.click();
    assert.equal(new URL(blog.url()).pathname, course);
    await blog.close();
    const page = await context.newPage();
    page.on('pageerror', error => problems.push(error.message));
    page.on('response', response => {
      if (response.status() >= 400) problems.push(response.url());
    });
    page.on('request', request => {
      if (!request.url().startsWith(origin + course)) courseNetwork.push(request.url());
    });
    await go(page, course);
    assert.equal(await page.locator('.home-catalog .planned').count(), 16);
    if (screenshots) await mkdir(screenshots, { recursive: true });
    const snapshot = async name => {
      if (screenshots) await page.screenshot({ path: join(screenshots, `${name}.png`) });
    };
    await snapshot('home');
    await page.getByRole('link', { name: '开始阅读' }).click();
    await page.waitForLoadState('load');
    assert.equal(new URL(page.url()).pathname, chapter);
    assert.equal(await page.locator('article > section').count(), 8);
    await page.setViewportSize({ width: 1920, height: 1080 });
    const edgeGaps = () => page.evaluate(() => ({
      left: document.querySelector('#sidebar').getBoundingClientRect().left,
      right: document.documentElement.clientWidth
        - document.querySelector('#chapter-directory').getBoundingClientRect().right
    }));
    assert.deepEqual(await edgeGaps(), { left: 0, right: 0 }, 'open sidebars meet the viewport edges');
    const captions = await page.locator('article figure figcaption').evaluateAll(nodes =>
      nodes.map(node => getComputedStyle(node).textAlign));
    assert(captions.length > 0);
    assert(captions.every(alignment => alignment === 'center'), 'figure captions are centered');
    for (const id of ['sidebar', 'chapter-directory']) await page.locator(`#${id} > summary`).click();
    assert.deepEqual(await edgeGaps(), { left: 0, right: 0 }, 'collapsed sidebars meet the viewport edges');
    for (const id of ['sidebar', 'chapter-directory']) await page.locator(`#${id} > summary`).click();
    await page.setViewportSize({ width: 1440, height: 900 });
    console.log('PASS desktop sidebar edges in both states and centered figure captions');
    for (const [id, delta] of [['sidebar', 64], ['chapter-directory', -64]]) {
      const panel = page.locator(`#${id}`);
      const handle = page.locator(`[aria-controls="${id}"][role="separator"]`);
      const toggle = panel.locator(':scope > summary');
      assert(await toggle.locator('span').isVisible(), `${id} shows the directory title alongside the toggle`);
      const header = await toggle.boundingBox();
      assert(header.height >= 24 && header.height <= 32, `${id} has a compact, clickable header`);
      const contentInset = await panel.evaluate(el =>
        el.querySelector('nav').getBoundingClientRect().top - el.getBoundingClientRect().top);
      assert(contentInset < 45, `${id} navigation starts directly below the header`);
      const before = await panel.evaluate(el => el.offsetWidth);
      const box = await handle.boundingBox();
      await page.mouse.move(box.x + box.width / 2, box.y + 96);
      await page.mouse.down();
      await page.mouse.move(box.x + box.width / 2 + delta, box.y + 96, { steps: 5 });
      await page.mouse.up();
      const after = await panel.evaluate(el => el.offsetWidth);
      assert.equal(after, before + Math.abs(delta));
      assert.equal(Number(await handle.getAttribute('aria-valuenow')), after);
      await toggle.click();
      assert.equal(await handle.isVisible(), false);
      assert(await panel.evaluate(el => !el.open && el.offsetWidth < 70));
      assert.equal(await panel.locator('nav').isVisible(), false);
      assert.equal(await toggle.locator('span').isVisible(), false);
      const collapsedToggle = await toggle.boundingBox();
      assert(collapsedToggle.width >= 24 && collapsedToggle.width <= 36 && collapsedToggle.height >= 24);
      await toggle.press('Enter');
      assert.equal(await panel.evaluate(el => el.offsetWidth), after);
      await handle.focus();
      await page.keyboard.press(delta > 0 ? 'ArrowRight' : 'ArrowLeft');
      assert.equal(await panel.evaluate(el => el.offsetWidth), after + 16);

      const resized = await handle.boundingBox();
      const panelBox = await panel.boundingBox();
      const edge = delta > 0 ? panelBox.x + 12 : panelBox.x + panelBox.width - 12;
      const y = resized.y + 96;
      await page.mouse.move(resized.x + resized.width / 2, y);
      await page.mouse.down();
      await page.mouse.move(edge, y, { steps: 12 });
      assert(await panel.evaluate(el => !el.open));
      await page.mouse.up();
      assert.equal(await handle.isVisible(), false);
      assert.equal(await panel.locator('nav').isVisible(), false);
      assert.equal(await toggle.locator('span').isVisible(), false);
      await toggle.click();
      assert.equal(await panel.evaluate(el => el.offsetWidth), after + 16);
      assert(await toggle.locator('span').isVisible());
    }
    await page.setViewportSize({ width: 1200, height: 900 });
    for (const id of ['sidebar', 'chapter-directory']) {
      await page.locator(`[aria-controls="${id}"][role="separator"]`).press('End');
    }
    assert(await page.locator('main').evaluate(el => el.offsetWidth >= 560));
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    await snapshot('adjusted-directories');
    for (const id of ['sidebar', 'chapter-directory']) await page.locator(`#${id} > summary`).click();
    await snapshot('collapsed-directories');
    for (const id of ['sidebar', 'chapter-directory']) await page.locator(`#${id} > summary`).click();
    console.log('PASS compact titled directory headers, keyboard reopen, edge auto-collapse, drag resizing and minimum reading width');
    for (const [width, height] of [[1440, 900], [1024, 768], [390, 844], [360, 800]]) {
      await page.setViewportSize({ width, height });
      assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), `${width}px overflow`);
      assert(await page.locator('.case-study').evaluateAll(groups =>
        groups.length > 0 && groups.every(el => el.scrollWidth <= el.clientWidth + 1)), 'case contents fit the page');
      assert(await page.locator('#modulator-options .table-wrap').evaluate(el =>
        el.scrollWidth <= el.clientWidth + 1), 'all design options and measurements fit the screen');
      assert.equal(await page.locator('.directory-right').isVisible(), width >= 1200);
      assert.equal(await page.locator('.mobile-toc').isVisible(), width < 1200);
      if (width >= 1200) {
        const outline = page.locator('.directory-right .chapter-toc');
        assert.match(await outline.locator('a[href="#h-semiconductor-objects"]').innerText(), /^1\. 从材料到系统/);
        assert.match(await page.locator('#h-semiconductor-objects').innerText(), /^1\. 从材料到系统/);
        const branch = outline.locator('summary:has(> a[href="#h-design-manufacturing-loop"])');
        const fabrication = outline.locator('a[href="#wafer-fabrication-basics"]');
        assert(await fabrication.isVisible());
        await branch.press('Space');
        assert.equal(await fabrication.isVisible(), false);
        await branch.focus();
        await page.keyboard.press('Enter');
        assert(await fabrication.isVisible());
        await fabrication.click();
        assert.equal(hash(page), '#wafer-fabrication-basics');
        await page.waitForFunction(() => document.querySelector('.directory-right a[href="#wafer-fabrication-basics"]')
          .getAttribute('aria-current') === 'location');
        await branch.focus();
        await page.keyboard.press('Space');
        assert.equal(await fabrication.isVisible(), false);
        await go(page, chapter);
        await go(page, chapter + '#wafer-fabrication-basics');
        await fabrication.waitFor();
      }
      if (width < 900) {
        await page.waitForFunction(() => !document.getElementById('sidebar').open);
        assert.equal(await page.locator('[data-directory-resize]').first().isVisible(), false);
        await page.locator('#sidebar > summary').focus();
        await page.keyboard.press('Enter');
        assert(await page.locator('#sidebar a[aria-current]').isVisible());
        await page.keyboard.press('Enter');
        assert(await page.locator('.table-wrap').first().evaluate(el => el.scrollWidth > el.clientWidth));
        await page.locator('.mobile-toc > summary').click();
        const outline = page.locator('.mobile-toc .chapter-toc');
        const pdkBranch = outline.locator('summary:has(> a[href="#h-design-manufacturing-loop"])');
        const pdkLink = outline.locator('a[href="#eda-and-pdk"]');
        const expanded = await pdkBranch.evaluate(el => el.parentElement.open);
        if (expanded) {
          await pdkBranch.focus();
          await page.keyboard.press('Enter');
        }
        assert.equal(await pdkLink.isVisible(), false);
        await pdkBranch.focus();
        await page.keyboard.press('Enter');
        await pdkLink.click();
        assert.equal(hash(page), '#eda-and-pdk');
        await page.locator('.mobile-toc > summary').click();
      }
      await page.evaluate(() => scrollTo(0, 0));
      await snapshot(`${width}-chapter`);
    }
    console.log('PASS blog entry, nested chapter TOC, deep link reveal, 1440/1024/390/360 layouts and table containment');

    await page.setViewportSize({ width: 1440, height: 900 });
    await go(page, chapter + '#h-design-manufacturing-loop');
    assert.equal(await page.locator('span.ref-pending[href]').count(), 0);
    assert.equal(await page.locator('a[data-ref="term:pdk"]').first().getAttribute('href'), '../glossary/#term-pdk');
    assert.equal(await page.locator('a[data-ref="chapter-02"]').first().getAttribute('href'), '../chapter-02/');
    assert.equal(await page.locator('a[data-ref="chapter-03"]').count(), 0);
    assert(await page.locator('span[data-ref="chapter-03"]').first().isVisible());
    const images = await page.locator('article figure img').all();
    assert.equal(images.length, 30);
    for (const image of images) {
      await image.scrollIntoViewIfNeeded();
      await image.evaluate(el => el.decode());
      assert(await image.evaluate(el => el.naturalWidth > 0));
    }
    const figureLink = page.locator('#fig-device-principles .figure-link');
    const preview = page.getByRole('dialog', { name: '插图预览' });
    await figureLink.scrollIntoViewIfNeeded();
    const readingState = () => page.evaluate(() => ({ url: location.href, scroll: scrollY, history: history.length }));
    const beforePreview = await readingState();
    await figureLink.click();
    await preview.waitFor({ timeout: 3000 });
    assert.equal(await preview.locator('img').getAttribute('src'), await figureLink.getAttribute('href'));
    assert.match(await preview.innerText(), /四种典型器件的工作原理/);
    await preview.getByRole('button', { name: '返回正文' }).click();
    await preview.waitFor({ state: 'hidden' });
    await page.waitForFunction(() => document.activeElement === document.querySelector('#fig-device-principles .figure-link'));
    assert.deepEqual(await readingState(), beforePreview);
    await figureLink.press('Enter');
    await preview.waitFor();
    await page.keyboard.press('Escape');
    await preview.waitFor({ state: 'hidden' });
    await figureLink.click();
    await preview.waitFor();
    await page.mouse.click(2, 2);
    await preview.waitFor({ state: 'hidden' });
    assert.deepEqual(await readingState(), beforePreview);
    console.log('PASS in-page figure preview, return button, Escape, backdrop, and preserved reading position');
    await page.emulateMedia({ colorScheme: 'dark' });
    assert.equal(await page.locator('html').evaluate(el => getComputedStyle(el).colorScheme), 'dark');
    await page.emulateMedia({ colorScheme: 'light' });
    for (const theme of ['light', 'dark']) {
      await page.locator('#theme-control').click();
      assert.equal(await page.locator('html').getAttribute('data-theme'), theme);
      const caseColor = await page.locator('#modulator-models').evaluate(el => getComputedStyle(el).backgroundColor);
      const noteColor = await page.locator('.note').first().evaluate(el => getComputedStyle(el).backgroundColor);
      assert.notEqual(caseColor, noteColor, 'case and note styles differ in ' + theme);
    }
    for (const image of images) {
      const filename = (await image.getAttribute('src')).split('/').at(-1);
      const png = await image.screenshot(screenshots ? { path: join(screenshots, 'dark-' + filename + '.png') } : {});
      const colors = await page.evaluate(async pngBase64 => {
        const bitmap = new Image();
        bitmap.src = `data:image/png;base64,${pngBase64}`;
        await bitmap.decode();
        const canvas = document.createElement('canvas');
        canvas.width = bitmap.width;
        canvas.height = bitmap.height;
        const ctx = canvas.getContext('2d');
        ctx.drawImage(bitmap, 0, 0);
        const { data } = ctx.getImageData(0, 0, bitmap.width, bitmap.height);
        const palette = new Map([[0x131a23, 0], [0x1a2431, 0], [0xe2eaf4, 0], [0xaebbc9, 0], [0x8bbcff, 0], [0x7cd7c8, 0], [0xedc27b, 0]]);
        for (let i = 0; i < data.length; i += 4) {
          const color = (data[i] << 16) | (data[i + 1] << 8) | data[i + 2];
          if (palette.has(color)) palette.set(color, palette.get(color) + 1);
        }
        return [...palette.values()];
      }, png.toString('base64'));
      const [svgBackground, pageBackground, ink, ...lines] = colors;
      assert(svgBackground + pageBackground > 100 && ink > 0 && lines.some(count => count > 0), `${filename} dark palette ${colors}`);
    }
    await go(page, chapter + '#material-systems');
    assert.equal(await page.locator('html').getAttribute('data-theme'), 'dark');
    await snapshot('dark-lab');
    assert.equal(await page.locator('.lab-fallback').isVisible(), false);
    await page.emulateMedia({ media: 'print' });
    assert.equal(await page.locator('.site-header').isVisible(), false);
    assert.equal(await page.locator('.lab-controls').isVisible(), false);
    assert.equal(await page.locator('.lab-fallback').isVisible(), true);
    assert.equal(await page.locator('article').isVisible(), true);
    await page.emulateMedia({ media: 'screen' });
    console.log('PASS chapter anchors, logical links, 30 decoded SVGs with dark background, text and strokes; auto/light/dark, saved theme, print CSS');

    assert.equal(await page.locator('[data-energy]').innerText(), '0.124 eV');
    assert.match(await page.locator('[data-result]').innerText(), /^不满足/);
    assert.equal(await page.locator('[data-transition-label]').textContent(), '能量不足以跨过带隙');
    assert.equal(await page.locator('[data-transition]').getAttribute('visibility'), 'hidden');
    await page.locator('[data-material]').selectOption('HgCdTe');
    assert.equal(await page.locator('[data-gap-value]').innerText(), '0.120 eV');
    assert.match(await page.locator('[data-result]').innerText(), /^满足/);
    assert.equal(await page.locator('[data-transition-label]').textContent(), '能跨过带隙');
    assert.equal(await page.locator('[data-transition]').getAttribute('visibility'), 'visible');
    await page.getByRole('button', { name: '光通信 1.55 μm' }).click();
    assert.equal(await page.locator('[data-energy]').innerText(), '0.800 eV');
    await page.locator('[data-material]').selectOption('InGaAs');
    assert.match(await page.locator('[data-result]').innerText(), /^满足/);
    assert.equal(await page.locator('[data-transition-label]').textContent(), '能跨过带隙');
    await page.locator('[data-material]').selectOption('Si');
    assert.equal(await page.locator('[data-wavelength]').innerText(), '0.55 μm');
    assert.equal(await page.getByRole('button', { name: '可见光 0.55 μm' }).getAttribute('aria-pressed'), 'true');
    assert.equal(await page.locator('[data-transition]').getAttribute('visibility'), 'visible');
    await page.getByRole('button', { name: '光通信 1.55 μm' }).click();
    assert.equal(await page.locator('[data-transition]').getAttribute('visibility'), 'hidden');
    await page.locator('[data-material]').selectOption('Ge');
    assert.equal(await page.locator('[data-wavelength]').innerText(), '1.55 μm');
    assert.equal(await page.locator('[data-transition]').getAttribute('visibility'), 'visible');
    await page.locator('[data-material]').selectOption('Si');
    await page.getByRole('button', { name: '长波红外 10 μm' }).click();
    assert.match(await page.locator('[data-result]').innerText(), /^不满足/);
    assert.equal(await page.locator('[data-material]').inputValue(), 'Si');
    await page.locator('[data-material]').selectOption('GaAs');
    assert.equal(await page.locator('[data-wavelength]').innerText(), '0.55 μm');
    await page.locator('[data-material]').selectOption('Ge');
    assert.equal(await page.locator('[data-wavelength]').innerText(), '1.55 μm');
    assert.equal(await page.locator('[data-gap-value]').innerText(), '0.670 eV');
    assert.match(await page.locator('[data-result]').innerText(), /^满足/);
    await page.locator('[data-material]').selectOption('InGaAs');
    assert.equal(await page.locator('[data-wavelength]').innerText(), '1.55 μm');
    await page.locator('[data-material]').selectOption('HgCdTe');
    assert.equal(await page.locator('[data-wavelength]').innerText(), '10.00 μm');
    await page.locator('[data-slider]').focus();
    for (let i = 0; i < 6; i++) await page.keyboard.press('ArrowRight');
    for (const [wavelength, energy, visibility] of [
      ['10.30 μm', '0.1204 eV', 'visible'],
      ['10.35 μm', '0.1198 eV', 'hidden']
    ]) {
      assert.equal(await page.locator('[data-wavelength]').innerText(), wavelength);
      assert.equal(await page.locator('[data-energy]').innerText(), energy);
      assert.equal(await page.locator('[data-wave-energy]').textContent(), energy);
      assert.equal(await page.locator('[data-transition]').getAttribute('visibility'), visibility);
      await page.keyboard.press('ArrowRight');
    }
    for (const [input, energy] of [['Home', '3.100 eV'], ['End', '0.089 eV']]) {
      await page.keyboard.press(input);
      assert.equal(await page.locator('[data-energy]').innerText(), energy);
    }
    assert.equal(await page.locator('.presets [aria-pressed="true"]').count(), 0);
    console.log('PASS photon energy at 0.4/1.55/10/14 μm, presets and three material thresholds');

    const submit = page.getByRole('button', { name: '提交并查看解析' });
    const result = page.locator('#quiz-result');
    const firstQuestion = quiz.questions[0];
    const explanation = page.locator(`#${firstQuestion.id}-explanation`);
    const draftChoice = page.locator(`#quiz input[name="${firstQuestion.id}"][value="${firstQuestion.answer}"]`);
    await draftChoice.check();
    await page.reload();
    assert(await draftChoice.isChecked());
    assert.equal(await result.innerText(), '');
    await submit.click();
    assert.match(await result.innerText(), /全部 9 道/);
    assert.equal(await explanation.isVisible(), false);
    for (const correct of [9, 0, 4]) {
      const expected = Math.round(100 * correct / quiz.questions.length);
      for (const [i, q] of quiz.questions.entries()) {
        const value = i < correct ? q.answer : q.options.find(option => option.id !== q.answer).id;
        await page.locator(`#quiz input[name="${q.id}"][value="${value}"]`).check();
      }
      await submit.click();
      assert.equal(await result.innerText(), `得分 ${expected} / 100`);
      assert(await explanation.isVisible());
      await page.reload();
      await page.waitForFunction(score => document.getElementById('quiz-result').textContent === `得分 ${score} / 100`, expected);
      await page.locator('#quiz-reset').click();
      assert.equal(await page.locator('#quiz input:checked').count(), 0);
    }
    assert.equal(await page.locator('#complete, #resume, #course-progress').count(), 0);
    const savedQuiz = await page.evaluate(key => localStorage.getItem(key), key);
    await go(page, chapter + '#case-ir-fpa');
    await page.waitForFunction(() => document.querySelector('.directory-right a[href="#case-ir-fpa"]').getAttribute('aria-current') === 'location');
    await go(page, course);
    assert.equal(await page.locator('#continue-chapter, #course-progress').count(), 0);
    assert.equal(await page.evaluate(key => localStorage.getItem(key), key), savedQuiz);
    console.log('PASS quiz incomplete/100/0/43, explanations, persistence and redo; reading does not write state');

    await go(page, course + 'search/');
    await page.locator('#search-query').fill('Webb');
    await page.locator('#book-search button').click();
    await page.locator('#search-results a[href="../chapter-01/#h-references"]').click();
    assert.equal(hash(page), '#h-references');
    await go(page, course + 'search/?q=PDK');
    await page.locator('#search-results a').first().waitFor();
    await go(page, course + 'search/?q=doesnotexist');
    await page.waitForFunction(() => document.getElementById('search-status').textContent.includes('未找到'));
    const appendix = page.locator('#sidebar nav > details').filter({
      has: page.locator('summary').filter({ hasText: /^附录$/ })
    });
    const indexLink = appendix.getByRole('link', { name: /^A\s+术语索引$/ });
    assert.equal(await indexLink.isVisible(), false);
    await appendix.locator('summary').press('Enter');
    const rowStyle = link => link.evaluate(node => {
      const style = getComputedStyle(node);
      return { border: style.borderInlineStartWidth, padding: style.paddingInlineStart, background: style.backgroundColor };
    });
    const unselected = await rowStyle(indexLink);
    await indexLink.click();
    await page.waitForURL(origin + course + 'glossary/');
    await page.waitForLoadState('load');
    assert.equal(await indexLink.getAttribute('aria-current'), 'page');
    const selected = await rowStyle(indexLink);
    assert.equal(selected.border, '0px', 'the current directory entry has no quote-like rule');
    assert.equal(selected.padding, unselected.padding, 'selecting the entry keeps its text aligned');
    assert.notEqual(selected.background, unselected.background, 'the current entry still has a visible highlight');
    const category = page.locator('#chapter-directory').getByRole('link', { name: '制造工艺与产线体系' });
    const categoryHash = await category.getAttribute('href');
    await category.click();
    assert.equal(hash(page), categoryHash);
    await page.waitForFunction(fragment => [...document.querySelectorAll('#chapter-directory a')]
      .some(link => link.hash === fragment && link.getAttribute('aria-current') === 'location'), categoryHash);
    await page.setViewportSize({ width: 390, height: 844 });
    assert.equal(await page.locator('#chapter-directory').isVisible(), false);
    await page.locator('.mobile-toc > summary').click();
    const mobileCategory = page.locator('.mobile-toc').getByRole('link', { name: '物理基础与材料' });
    const mobileHash = await mobileCategory.getAttribute('href');
    await mobileCategory.click();
    assert.equal(hash(page), mobileHash);
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.locator('#term-band-gap a').click();
    await page.waitForURL(origin + chapter + '#band-gap-and-wavelength');
    await page.waitForLoadState('load');
    assert.equal(hash(page), '#band-gap-and-wavelength');
    const bandGap = page.locator('article a[data-ref="term:band-gap"]').first();
    const definition = page.getByRole('tooltip');
    await bandGap.scrollIntoViewIfNeeded();
    await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
    await bandGap.hover();
    assert.equal(await definition.isVisible(), false);
    await definition.waitFor({ timeout: 3000 });
    assert.match(await definition.innerText(), /导带底与价带顶之间的能量差/);
    assert.match(await bandGap.getAttribute('aria-describedby'), /\bterm-tooltip\b/);
    assert(await definition.evaluate(node => {
      const rect = node.getBoundingClientRect();
      return rect.left >= 0 && rect.top >= 0 && rect.right <= innerWidth && rect.bottom <= innerHeight;
    }));
    await definition.hover();
    assert(await definition.isVisible());
    await page.mouse.move(0, 0);
    await definition.waitFor({ state: 'hidden' });
    await bandGap.press('Tab');
    await page.keyboard.press('Shift+Tab');
    await definition.waitFor();
    await page.keyboard.press('Escape');
    await definition.waitFor({ state: 'hidden' });
    await bandGap.click();
    await page.waitForURL(origin + course + 'glossary/#term-band-gap');
    console.log('PASS delayed term definition, pointer exit, keyboard dismissal, and original glossary link');
    assert.deepEqual(problems, []);
    assert.deepEqual(courseNetwork, []);
    console.log('PASS search, Appendix A entry, desktop and mobile glossary outlines, and glossary return link');
    await context.close();

    const noScript = await browser.newContext({ javaScriptEnabled: false, viewport: { width: 390, height: 844 } });
    const plain = await noScript.newPage();
    await go(plain, chapter);
    assert.equal(await plain.locator('article > section').count(), 8);
    assert.match(await plain.locator('.lab').innerText(), /10 μm 长波红外光子能量约 0.124 eV/);
    assert(await plain.locator('#quiz input[type="radio"]').first().isDisabled());
    await plain.locator('.mobile-toc > summary').click();
    await plain.locator('.mobile-toc summary:has(> a[href="#h-why-not-silicon-only"])').focus();
    await plain.keyboard.press('Enter');
    await plain.locator('.mobile-toc a[href="#material-systems"]').click();
    assert.equal(hash(plain), '#material-systems');
    await plain.locator('a[data-ref="term:band-gap"]').first().click();
    assert.equal(new URL(plain.url()).pathname, course + 'glossary/');
    assert.equal(hash(plain), '#term-band-gap');
    await plain.locator('#term-band-gap a').click();
    assert.equal(new URL(plain.url()).pathname, chapter);
    assert.equal(hash(plain), '#band-gap-and-wavelength');
    await plain.locator('#fig-device-principles .figure-link').click();
    assert.equal(new URL(plain.url()).pathname, chapter + 'figures/device-principles.svg');
    await go(plain, chapter + '#summary');
    assert.equal(await plain.locator('article #summary').count(), 1);
    assert.match(await plain.locator('#h-ai-engineering-coordinates').innerText(), /本章小结与 AI 项目对接/);
    await plain.locator('article a[href="#ref-06"]').first().click();
    assert.equal(hash(plain), '#ref-06');
    assert.match(await plain.locator('#ref-06').innerText(), /Ting et al/);
    await noScript.close();

    const old = await browser.newContext();
    const seeded = await old.newPage();
    await go(seeded, course);
    await seeded.evaluate(key => localStorage.setItem(key, JSON.stringify({
      schemaVersion: 1, theme: 'dark', lastChapter: 'chapter-01',
      chapters: { 'chapter-01': { completed: true, lastAnchor: 's1-3', scrollY: 200, contentVersion: 1,
        quiz: { version: 1, answers: { q01: 'b' }, submitted: false, score: null } },
      'chapter-02': { scrollY: 20, contentVersion: 1 } }
    })), key);
    await go(seeded, chapter);
    assert.equal(await seeded.locator('#quiz input:checked').count(), 0);
    assert.equal(await seeded.locator('html').getAttribute('data-theme'), 'dark');
    const migrated = await seeded.evaluate(key => JSON.parse(localStorage.getItem(key)), key);
    assert(!Object.hasOwn(migrated, 'lastChapter'));
    assert.deepEqual(Object.keys(migrated.chapters), ['chapter-01']);
    assert.deepEqual(Object.keys(migrated.chapters['chapter-01']).sort(), ['contentVersion', 'quiz']);
    assert.equal(migrated.chapters['chapter-01'].contentVersion, chapterMeta.contentVersion);
    assert.equal(migrated.chapters['chapter-01'].quiz.version, quiz.version);
    await seeded.locator(`input[name="${firstQuestion.id}"][value="${firstQuestion.answer}"]`).check();
    await seeded.evaluate(key => {
      const data = JSON.parse(localStorage.getItem(key));
      data.chapters['chapter-01'].contentVersion = 3;
      localStorage.setItem(key, JSON.stringify(data));
    }, key);
    await seeded.reload();
    assert.equal(await seeded.locator(`input[name="${firstQuestion.id}"][value="${firstQuestion.answer}"]`).isChecked(), true);
    assert.equal((await seeded.evaluate(key => JSON.parse(localStorage.getItem(key)), key))
      .chapters['chapter-01'].contentVersion, chapterMeta.contentVersion);
    await seeded.evaluate(key => {
      const data = JSON.parse(localStorage.getItem(key));
      data.chapters['chapter-01'].quiz.version = 99;
      localStorage.setItem(key, JSON.stringify(data));
    }, key);
    await seeded.reload();
    assert.equal(await seeded.locator('#quiz input:checked').count(), 0);
    await seeded.evaluate(key => localStorage.setItem(key, '{bad-json'), key);
    await seeded.reload();
    assert(await seeded.getByRole('button', { name: '提交并查看解析' }).isEnabled());
    await old.close();

    const noStorage = await browser.newContext();
    await noStorage.addInitScript(() => {
      Object.defineProperty(window, 'localStorage', { get() { throw Error('storage disabled'); } });
    });
    const degraded = await noStorage.newPage();
    await go(degraded, chapter);
    await degraded.locator('#chapter-directory > summary').click();
    assert(await degraded.locator('#chapter-directory').evaluate(el => !el.open));
    assert(await degraded.getByRole('button', { name: '提交并查看解析' }).isEnabled());
    await noStorage.close();
    console.log('PASS no-JS reading and links, removal of legacy progress, quiz version reset, damaged/blocked storage');

    // Chapter 02 regression: responsive viewports, tables, 18 figures, selection lab, mobile SVG zoom, KaTeX, terms, and quiz
    const ch2Path = course + 'chapter-02/';
    const ch2Ctx = await browser.newContext();
    const ch2Page = await ch2Ctx.newPage();
    ch2Page.on('pageerror', error => problems.push(error.message));
    ch2Page.on('response', response => {
      if (response.status() >= 400) problems.push(response.url());
    });
    for (const width of [1920, 1440, 1280, 390, 360]) {
      await ch2Page.setViewportSize({ width, height: 900 });
      await go(ch2Page, ch2Path);
      const overflow = await ch2Page.evaluate(() =>
        document.documentElement.scrollWidth > document.documentElement.clientWidth);
      assert.equal(overflow, false, `chapter-02 horizontal page overflow at ${width}px`);
      const tableCheck = await ch2Page.evaluate(() => {
        const wraps = [...document.querySelectorAll('article .table-wrap')]
          .filter(wrap => wrap.offsetParent !== null);
        return wraps.map(wrap => {
          const table = wrap.querySelector('table');
          const firstRowHeads = [...table.querySelectorAll('thead th')].map(th => th.getBoundingClientRect().height);
          const maxCellHeight = Math.max(...[...table.querySelectorAll('tbody td')].map(td => td.getBoundingClientRect().height));
          return {
            cls: table.className,
            wrapRight: wrap.getBoundingClientRect().right,
            wrapClientW: wrap.clientWidth,
            tableScrollW: table.scrollWidth,
            maxHeadH: Math.max(...firstRowHeads),
            maxCellHeight
          };
        });
      });
      assert.equal(tableCheck.length, 13, 'chapter-02 renders all 13 visible semantic tables (12 body + 1 lab matrix)');
      for (const t of tableCheck) {
        assert(t.wrapRight <= width + 1, `table ${t.cls} stays inside viewport at ${width}px`);
        assert(t.maxHeadH < 64, `table ${t.cls} header stays compact at ${width}px (${t.maxHeadH})`);
        assert(t.maxCellHeight < 140, `table ${t.cls} avoids narrow-column wrapping explosion at ${width}px (${t.maxCellHeight})`);
        if (width >= 1440 && t.cls === 'pic-platform-specs') {
          assert(t.tableScrollW <= t.wrapClientW + 1, `table ${t.cls} fits without horizontal scroll at ${width}px (${t.tableScrollW} > ${t.wrapClientW})`);
        }
      }
      const matrix = tableCheck.find(t => t.cls === 'selection-matrix');
      assert(matrix.tableScrollW <= matrix.wrapClientW + 1, `screening decisions fit at ${width}px`);
      const plotHealth = await ch2Page.locator('[data-sel-detail]').evaluate(detail => {
        const bounds = detail.getBoundingClientRect();
        const labels = [...detail.querySelectorAll('svg text')];
        return labels.length > 0 && labels.every(label => {
          const box = label.getBoundingClientRect();
          const svg = label.ownerSVGElement.getBoundingClientRect();
          return parseFloat(getComputedStyle(label).fontSize) * label.getScreenCTM().a >= 12
            && box.left >= svg.left && box.right <= svg.right && svg.right <= bounds.right;
        });
      });
      assert(plotHealth, `selection chart labels readable and contained at ${width}px`);
      if (screenshots && [1440, 390].includes(width)) {
        await ch2Page.screenshot({ path: join(screenshots, `${width}-chapter-02.png`) });
      }
    }

    // Mobile complex SVG zoom preview test (390px)
    await ch2Page.setViewportSize({ width: 390, height: 844 });
    await go(ch2Page, ch2Path);
    const complexFigLink = ch2Page.locator('#fig-photonic-selection-ontology .figure-link');
    await complexFigLink.scrollIntoViewIfNeeded();
    await complexFigLink.click();
    const ch2Preview = ch2Page.getByRole('dialog', { name: '插图预览' });
    await ch2Preview.waitFor({ timeout: 3000 });
    assert.equal(await ch2Preview.getAttribute('data-zoom'), 'original', 'mobile complex SVG opens in original-size zoom mode');
    const zoomMetrics = await ch2Preview.evaluate(dialog => {
      const stage = dialog.querySelector('.figure-preview-stage');
      const img = dialog.querySelector('img');
      return { imgW: img.getBoundingClientRect().width, scrollW: stage.scrollWidth, clientW: stage.clientWidth };
    });
    assert(zoomMetrics.imgW >= 900 && zoomMetrics.scrollW > zoomMetrics.clientW,
      `mobile complex SVG enlarges for readable scrolling (${JSON.stringify(zoomMetrics)})`);
    const zoomToggle = ch2Preview.locator('#figure-preview-zoom');
    assert.equal(await zoomToggle.isVisible(), true);
    assert.equal(await zoomToggle.innerText(), '适应窗口');
    await zoomToggle.click();
    assert.equal(await ch2Preview.getAttribute('data-zoom'), 'fit');
    await ch2Preview.getByRole('button', { name: '返回正文' }).click();
    await ch2Preview.waitFor({ state: 'hidden' });

    // Desktop verification: 18 figures, KaTeX, photonic-selection-v1 interactive lab, print mode, terms, and quiz
    await ch2Page.setViewportSize({ width: 1440, height: 900 });
    await go(ch2Page, ch2Path);
    const ch2Images = await ch2Page.locator('article figure img').all();
    assert.equal(ch2Images.length, 18);
    for (const image of ch2Images) {
      await image.scrollIntoViewIfNeeded();
      await image.evaluate(el => el.decode());
      assert(await image.evaluate(el => el.naturalWidth > 0));
    }
    assert.equal(await ch2Page.locator('article .case-study figure img').count(), 5);
    assert(await ch2Page.locator('article .katex').count() >= 1, 'chapter-02 renders local KaTeX compatibility formula');
    assert.equal(await ch2Page.locator(`a[data-ref="term:${ch2Meta.terms[0].id}"]`).first().getAttribute('href'),
      `../glossary/#term-${ch2Meta.terms[0].id}`);

    // Interactive lab: photonic-selection-v1
    const selLab = ch2Page.locator('[data-component="photonic-selection-v1"]');
    await selLab.scrollIntoViewIfNeeded();
    assert.equal(await selLab.locator('.lab-fallback').isVisible(), false);
    assert.equal(await selLab.locator('.selection-controls').isVisible(), true);
    const rowText = id => selLab.locator(`tr[data-row-candidate="${id}"]`).innerText();
    assert.match(await rowText('A'), /排除/);
    assert.match(await rowText('B'), /暂缓/);
    assert.match(await rowText('C'), /补测/);
    assert.match(await rowText('D'), /通过/);
    assert.match(await selLab.locator('[data-sel-summary]').innerText(), /候选 D/);
    // Switch wavelength to 905 nm -> A passes alongside D
    await selLab.locator('[data-sel-wave="905"]').click();
    assert.match(await rowText('A'), /通过/);
    assert.match(await rowText('D'), /通过/);
    assert.match(await selLab.locator('[data-sel-summary]').innerText(), /候选 A.*候选 D/);
    // Switch back to 1550 nm and temperature to 0..70 C -> C passes alongside D
    await selLab.locator('[data-sel-wave="1550"]').click();
    await selLab.locator('[data-sel-temp-preset="commercial"]').click();
    assert.match(await rowText('C'), /通过/);
    assert.match(await rowText('D'), /通过/);
    // Switch stage to research at wide temp -> B retained as research reference
    await selLab.locator('[data-sel-temp-preset="wide"]').click();
    await selLab.locator('[data-sel-stage="research"]').click();
    assert.match(await rowText('B'), /预研/);
    assert.match(await selLab.locator('[data-sel-summary]').innerText(), /候选 B/);
    await selLab.locator('[data-sel-temp-preset="room"]').click();
    await selLab.locator('[data-sel-candidate="B"]').click();
    assert.match(await rowText('B'), /预研参考/);
    assert.match(await selLab.locator('[data-sel-summary]').innerText(), /候选 B 仅作预研参考/);
    assert.match(await selLab.locator('[data-sel-detail]').innerText(), /拿不到样品/);
    assert.equal(await selLab.locator('[data-sel-stage-heading]').innerText(), '研究资料');
    await selLab.locator('[data-sel-stage="prototype"]').click();
    assert.equal(await selLab.locator('[data-sel-stage-heading]').innerText(), '样品获取');
    assert.match(await rowText('B'), /暂缓/);
    assert.match(await selLab.locator('[data-sel-summary]').innerText(), /暂时无法供样/);
    const tempInput = selLab.locator('[data-sel-tmin]');
    for (const value of ['90', '', '-65']) {
      await tempInput.fill(value);
      assert.equal(await selLab.locator('[data-sel-temp-error]').isVisible(), true);
      assert.equal(await selLab.locator('[data-sel-summary]').isVisible(), false);
      assert.equal(await selLab.locator('[data-sel-detail]').isVisible(), false);
      assert.equal(await selLab.locator('[data-sel-temp-preset][aria-pressed="true"]').count(), 0);
    }
    await selLab.locator('[data-sel-stage="research"]').click();
    assert.equal(await selLab.locator('[data-sel-results]').isVisible(), false);
    await tempInput.fill('20');
    assert.equal(await selLab.locator('[data-sel-results]').isVisible(), true);
    assert.equal(await selLab.locator('[data-sel-temp-error]').isVisible(), false);
    const rowButton = selLab.locator('tr[data-row-candidate="D"] button');
    await rowButton.press('Enter');
    assert(await rowButton.evaluate(b => document.activeElement === b));
    assert.equal(await rowButton.getAttribute('aria-pressed'), 'true');
    // Inspect candidate details and proportional range SVGs
    await selLab.locator('[data-sel-candidate="A"]').click();
    assert.match(await selLab.locator('[data-sel-detail]').innerText(), /候选 A[\s\S]*400～1100 nm/);
    assert.equal(await selLab.locator('[data-sel-detail] svg.selection-range-svg').count(), 2);
    // Reset must recover even when a field is invalid.
    await tempInput.fill('90');
    await selLab.locator('[data-sel-reset]').click();
    assert.equal(await selLab.locator('[data-sel-wave="1550"]').getAttribute('aria-pressed'), 'true');
    assert.equal(await selLab.locator('[data-sel-stage="production"]').getAttribute('aria-pressed'), 'true');
    assert.match(await rowText('A'), /排除/);
    assert.match(await rowText('B'), /暂缓/);
    assert.match(await rowText('C'), /补测/);
    assert.match(await rowText('D'), /通过/);

    assert.equal(await tempInput.inputValue(), '-40');
    assert.equal(await tempInput.getAttribute('aria-invalid'), 'false');
    assert.equal(await selLab.locator('[data-sel-candidate="C"]').getAttribute('aria-pressed'), 'true');
    const defaultAdvice = await selLab.locator('[data-sel-summary]').innerText();
    await selLab.locator('[data-sel-wave="905"]').click();
    // Print CSS shows static fallback and hides interactive controls
    await ch2Page.emulateMedia({ media: 'print' });
    assert.equal(await selLab.locator('.lab-controls').isVisible(), false);
    assert.equal(await selLab.locator('.lab-fallback').isVisible(), true);
    assert((await selLab.locator('.lab-fallback').innerText()).includes(defaultAdvice));
    await ch2Page.emulateMedia({ media: 'screen' });

    for (const q of ch2Quiz.questions) {
      await ch2Page.locator(`input[name="${q.id}"][value="${q.answer}"]`).check();
    }
    await ch2Page.getByRole('button', { name: '提交并查看解析' }).click();
    assert.equal(await ch2Page.locator('#quiz-result').innerText(), '得分 100 / 100');
    await ch2Ctx.close();

    // Chapter 02 no-JS fallback check
    const ch2NoScript = await browser.newContext({ javaScriptEnabled: false, viewport: { width: 390, height: 844 } });
    const ch2Plain = await ch2NoScript.newPage();
    await go(ch2Plain, ch2Path);
    assert.match(await ch2Plain.locator('#lidar-detector-selection-lab .lab-fallback').innerText(), /候选 A[\s\S]*候选 D[\s\S]*1550 nm/);
    assert.equal(await ch2Plain.locator('#lidar-detector-selection-lab .lab-controls').isVisible(), false);
    assert((await ch2Plain.locator('#lidar-detector-selection-lab .lab-fallback').innerText()).includes(defaultAdvice));
    await ch2NoScript.close();
    assert.deepEqual(problems, []);
    console.log('PASS chapter-02 1920/1440/1280/390/360 layout, mobile complex SVG zoom, selection lab, no-JS/print fallback, 18 figures, KaTeX, terms and quiz');
  } finally {
    if (browser) await browser.close();
    server.close();
  }
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
