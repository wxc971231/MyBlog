(() => {
  'use strict';

  const key = 'photonic-eda:v1';
  const get = id => document.getElementById(id);
  const by = selector => [...document.querySelectorAll(selector)];
  const object = value => value && typeof value === 'object' && !Array.isArray(value);
  const labels = { auto: '自动', light: '浅色', dark: '深色' };
  const nextTheme = { auto: 'light', light: 'dark', dark: 'auto' };

  function loadState() {
    try {
      const state = JSON.parse(localStorage.getItem(key));
      if (state?.schemaVersion === 1 && object(state.chapters)) {
        let migrated = Object.hasOwn(state, 'lastChapter');
        delete state.lastChapter;
        for (const [id, chapter] of Object.entries(state.chapters)) {
          if (!object(chapter)) continue;
          const readingFields = ['completed', 'lastAnchor', 'scrollY'].filter(field => Object.hasOwn(chapter, field));
          if (!readingFields.length) continue;
          for (const field of readingFields) delete chapter[field];
          if (!object(chapter.quiz)) delete state.chapters[id];
          migrated = true;
        }
        if (migrated) storeState(state);
        return state;
      }
    } catch {
      // Reading still works when storage is disabled or damaged.
    }
    return { schemaVersion: 1, theme: 'auto', chapters: {} };
  }

  function storeState(state) {
    try {
      localStorage.setItem(key, JSON.stringify(state));
    } catch {
      // Keep the controls usable for the current page.
    }
  }

  const state = loadState();
  function update(change) {
    const saved = loadState();
    change(saved);
    storeState(saved);
  }

  const themeControl = get('theme-control');
  function displayTheme(theme) {
    if (theme === 'light' || theme === 'dark') document.documentElement.dataset.theme = theme;
    else delete document.documentElement.dataset.theme;
    themeControl.textContent = '主题：' + (Object.hasOwn(labels, theme) ? labels[theme] : labels.auto);
  }
  let theme = Object.hasOwn(labels, state.theme) ? state.theme : 'auto';
  displayTheme(theme);
  themeControl.hidden = false;
  themeControl.addEventListener('click', () => {
    theme = nextTheme[theme];
    displayTheme(theme);
    update(saved => { saved.theme = theme; });
  });

  initDirectories();
  initFigurePreview();
  initTermTooltip();

  if (document.querySelector('.chapter-toc')) highlightOutline();
  const chapterData = get('chapter-data');
  if (chapterData) initChapterQuiz(JSON.parse(chapterData.textContent));
  if (get('book-search')) initSearch(get('book-search'));

  function initFigurePreview() {
    const preview = get('figure-preview');
    if (typeof preview?.showModal !== 'function') return;
    const stage = preview.querySelector('.figure-preview-stage');
    const image = preview.querySelector('img');
    const caption = preview.querySelector('p');
    const zoomBtn = get('figure-preview-zoom');
    let opener;
    let designWidth = 0;
    let zoomMode = 'fit';

    function applyZoom(mode) {
      zoomMode = mode;
      preview.dataset.zoom = mode;
      if (mode === 'original' && designWidth > 0) {
        preview.style.setProperty('--preview-img-width', `${designWidth}px`);
      } else {
        preview.style.removeProperty('--preview-img-width');
      }
      if (zoomBtn) {
        zoomBtn.textContent = mode === 'original' ? '适应窗口' : '原始尺寸';
        zoomBtn.setAttribute('aria-pressed', mode === 'original');
      }
      if (stage) {
        stage.scrollLeft = 0;
        stage.scrollTop = 0;
      }
    }

    function updateZoomControls(preferOriginal) {
      const stageWidth = stage?.clientWidth || window.innerWidth;
      const canZoom = designWidth > stageWidth + 40;
      if (zoomBtn) zoomBtn.hidden = !canZoom;
      if (canZoom && preferOriginal) applyZoom('original');
      else applyZoom('fit');
    }

    for (const link of by('article .figure-link')) {
      const thumbnail = link.querySelector('img');
      link.setAttribute('aria-haspopup', 'dialog');
      link.addEventListener('click', event => {
        if (event.defaultPrevented || event.button !== 0 || event.ctrlKey || event.metaKey
          || event.shiftKey || event.altKey || preview.open) return;
        event.preventDefault();
        opener = link;
        const attrWidth = Number(link.dataset.zoomWidth);
        designWidth = Number.isFinite(attrWidth) && attrWidth > 0 ? attrWidth : (thumbnail.naturalWidth || 0);
        const preferOriginal = window.innerWidth <= 900 && link.dataset.zoomDefault === 'original';
        image.src = link.getAttribute('href');
        image.alt = thumbnail.alt;
        caption.textContent = link.closest('figure').querySelector('figcaption')?.textContent.trim() || thumbnail.alt;
        preview.showModal();
        updateZoomControls(preferOriginal);
        if (!designWidth) {
          image.addEventListener('load', () => {
            designWidth = image.naturalWidth || 0;
            updateZoomControls(preferOriginal);
          }, { once: true });
        }
      });
    }
    if (zoomBtn) {
      zoomBtn.addEventListener('click', () => {
        applyZoom(zoomMode === 'original' ? 'fit' : 'original');
      });
    }
    preview.addEventListener('click', event => {
      if (event.target === preview) preview.close();
    });
    preview.addEventListener('close', () => {
      applyZoom('fit');
      if (!preview.open) opener?.focus({ preventScroll: true });
    });
  }

  function initTermTooltip() {
    const tooltip = get('term-tooltip');
    if (!tooltip) return;
    const title = tooltip.querySelector('strong');
    const definition = tooltip.querySelector('p');
    let activeLink, point, previousDescription, showTimer, hideTimer;

    function hide() {
      clearTimeout(showTimer);
      clearTimeout(hideTimer);
      if (activeLink && !tooltip.hidden) {
        if (previousDescription === null) activeLink.removeAttribute('aria-describedby');
        else activeLink.setAttribute('aria-describedby', previousDescription);
      }
      activeLink = null;
      tooltip.hidden = true;
    }

    function show(link) {
      title.textContent = link.dataset.termName;
      definition.textContent = link.dataset.termDefinition;
      tooltip.hidden = false;
      previousDescription = link.getAttribute('aria-describedby');
      link.setAttribute('aria-describedby', [previousDescription, tooltip.id].filter(Boolean).join(' '));

      const { left, top, bottom } = link.getBoundingClientRect();
      const x = point?.clientX ?? left;
      const margin = 8;
      const gap = 14;
      const below = Math.max(point?.clientY ?? bottom, bottom) + gap;
      const above = Math.min(point?.clientY ?? top, top) - gap;
      const { width, height } = tooltip.getBoundingClientRect();
      const { clientWidth, clientHeight } = document.documentElement;
      tooltip.style.left = `${Math.max(margin, Math.min(x + gap, clientWidth - width - margin))}px`;
      tooltip.style.top = `${Math.max(margin, below + height <= clientHeight - margin
        ? below : above - height)}px`;
    }

    function scheduleShow(link, pointer = null) {
      clearTimeout(hideTimer);
      if (activeLink === link) return;
      hide();
      activeLink = link;
      point = pointer;
      showTimer = setTimeout(() => show(link), 400);
    }

    function scheduleHide() {
      clearTimeout(hideTimer);
      if (tooltip.hidden) hide();
      else hideTimer = setTimeout(hide, 150);
    }

    for (const link of by('article a[data-term-definition]')) {
      link.addEventListener('pointerenter', event => {
        if (event.pointerType === 'mouse') scheduleShow(link, event);
      });
      link.addEventListener('pointermove', event => {
        if (event.pointerType === 'mouse' && activeLink === link && tooltip.hidden) point = event;
      });
      link.addEventListener('pointerleave', event => {
        if (event.pointerType === 'mouse' && activeLink === link) scheduleHide();
      });
      link.addEventListener('focus', () => {
        if (link.matches(':focus-visible')) scheduleShow(link);
      });
      link.addEventListener('blur', () => { if (activeLink === link) hide(); });
      link.addEventListener('click', hide);
    }
    tooltip.addEventListener('pointerenter', () => clearTimeout(hideTimer));
    tooltip.addEventListener('pointerleave', scheduleHide);
    document.addEventListener('keydown', event => { if (event.key === 'Escape') hide(); });
    window.addEventListener('scroll', hide, { passive: true });
    window.addEventListener('resize', hide);
  }

  function initDirectories() {
    const layout = document.querySelector('.layout');
    const panes = by('[data-directory-resize]').map(handle => {
      const panel = get(handle.getAttribute('aria-controls'));
      return { panel, handle, direction: panel.id === 'sidebar' ? 1 : -1 };
    });
    const minWidth = 160;
    const maxWidth = 480;
    const minReadingWidth = 560;
    const collapseWidth = 72;
    let drag;

    function widthLimit(pane) {
      const otherWidth = panes.reduce((width, other) =>
        width + (other === pane ? 0 : other.panel.offsetWidth), 0);
      return Math.max(minWidth, Math.min(maxWidth, layout.clientWidth - minReadingWidth - otherWidth));
    }

    function resize(pane, width, minimum = minWidth) {
      const bounded = Math.max(minimum, Math.min(widthLimit(pane), Math.round(width)));
      pane.panel.style.setProperty('--directory-width', `${bounded}px`);
    }

    function endDrag() {
      const { handle, id } = drag;
      drag = undefined;
      if (handle.hasPointerCapture(id)) handle.releasePointerCapture(id);
      delete handle.dataset.dragging;
      document.documentElement.classList.remove('directory-dragging');
    }

    function updateHandles() {
      for (const pane of panes) {
        if (pane.handle.offsetWidth && pane.panel.offsetWidth > widthLimit(pane)) resize(pane, pane.panel.offsetWidth);
      }
      for (const pane of panes) {
        if (!pane.handle.offsetWidth) continue;
        pane.handle.setAttribute('aria-valuemin', drag?.handle === pane.handle ? collapseWidth : minWidth);
        pane.handle.setAttribute('aria-valuemax', widthLimit(pane));
        pane.handle.setAttribute('aria-valuenow', pane.panel.offsetWidth);
      }
    }

    for (const pane of panes) {
      const { handle, panel, direction } = pane;
      handle.hidden = false;
      panel.addEventListener('toggle', updateHandles);
      handle.addEventListener('pointerdown', event => {
        if (event.button !== 0 || drag) return;
        event.preventDefault();
        handle.setPointerCapture(event.pointerId);
        drag = { handle, id: event.pointerId, x: event.clientX, width: panel.offsetWidth };
        handle.dataset.dragging = '';
        document.documentElement.classList.add('directory-dragging');
      });
      handle.addEventListener('pointermove', event => {
        if (drag?.handle !== handle || event.pointerId !== drag.id) return;
        const width = drag.width + direction * (event.clientX - drag.x);
        if (width <= collapseWidth) {
          resize(pane, drag.width);
          endDrag();
          panel.open = false;
          return;
        }
        resize(pane, width, collapseWidth);
        updateHandles();
      });
      handle.addEventListener('lostpointercapture', event => {
        if (drag?.handle !== handle || event.pointerId !== drag.id) return;
        endDrag();
        if (handle.offsetWidth) resize(pane, panel.offsetWidth);
        updateHandles();
      });
      handle.addEventListener('keydown', event => {
        const step = (event.shiftKey ? 32 : 16) * direction;
        const targets = {
          ArrowLeft: panel.offsetWidth - step, ArrowRight: panel.offsetWidth + step,
          Home: minWidth, End: widthLimit(pane)
        };
        if (!Object.hasOwn(targets, event.key)) return;
        event.preventDefault();
        resize(pane, targets[event.key]);
        updateHandles();
      });
    }

    const sidebar = get('sidebar');
    const narrow = matchMedia('(max-width: 899px)');
    let desktopOpen = sidebar.open;
    function fitSidebar({ matches }) {
      if (matches) desktopOpen = sidebar.open;
      sidebar.open = !matches && desktopOpen;
    }
    fitSidebar(narrow);
    narrow.addEventListener('change', fitSidebar);
    window.addEventListener('resize', updateHandles, { passive: true });
    updateHandles();
  }

  function initChapterQuiz({ id, contentVersion, quiz }) {
    if (!quiz) return;
    const previous = state.chapters[id];
    const data = previous?.quiz?.version === quiz.version
      && object(previous.quiz.answers) ? previous.quiz : blankQuiz(quiz);
    const save = quizState => update(saved => {
      saved.chapters[id] = { contentVersion, quiz: quizState };
    });
    if (previous?.quiz && (data !== previous.quiz || previous.contentVersion !== contentVersion)) save(data);
    initQuiz(quiz, data, save);
  }

  function highlightOutline() {
    const sections = by('article :is(h2, h3, h4, h5, h6)[id]').reverse();
    const toc = by('.chapter-toc a');
    let frame = 0;
    function activeHeading() {
      return sections.find(item => item.getBoundingClientRect().top <= 150) || sections.at(-1);
    }
    function highlight() {
      frame = 0;
      const active = activeHeading();
      for (const link of toc) {
        if (active && link.hash === '#' + active.id) link.setAttribute('aria-current', 'location');
        else link.removeAttribute('aria-current');
      }
    }
    function revealFragment() {
      const target = get(location.hash.slice(1));
      let heading = target;
      if (target?.closest('article') && !sections.includes(target)) {
        heading = sections.find(item => item.compareDocumentPosition(target) & Node.DOCUMENT_POSITION_FOLLOWING);
      }
      for (const link of toc.filter(link => heading && link.hash === '#' + heading.id)) {
        let ancestor = link.closest('li').parentElement.closest('.toc-branch');
        while (ancestor) {
          ancestor.open = true;
          ancestor = ancestor.parentElement.closest('.toc-branch');
        }
      }
    }
    revealFragment();
    highlight();
    function schedule() {
      if (!frame) frame = requestAnimationFrame(highlight);
    }
    window.addEventListener('scroll', schedule, { passive: true });
    window.addEventListener('hashchange', () => {
      revealFragment();
      schedule();
    });
  }

  function blankQuiz(quiz) {
    return { version: quiz.version, answers: {}, submitted: false, score: null, updatedAt: null };
  }

  function initQuiz(quiz, initial, save) {
    const form = get('quiz');
    const result = get('quiz-result');
    const fieldsets = [...form.querySelectorAll('fieldset')];
    const choices = new Map(quiz.questions.map(question => [
      question.id, [...form.querySelectorAll(`input[name="${question.id}"]`)]
    ]));
    let data = { ...blankQuiz(quiz), ...initial };
    const complete = answers => quiz.questions.every(q => choices.get(q.id)
      .some(input => input.value === answers[q.id]));
    const score = answers => Math.round(100 * quiz.questions.filter(q => q.answer === answers[q.id]).length
      / quiz.questions.length);
    const answersFromForm = () => Object.fromEntries([...choices].flatMap(([id, inputs]) => {
      const selected = inputs.find(input => input.checked);
      return selected ? [[id, selected.value]] : [];
    }));
    function render() {
      const submitted = data.submitted === true && complete(data.answers);
      fieldsets.forEach(fieldset => { fieldset.disabled = submitted; });
      form.querySelector('button[type="submit"]').disabled = submitted;
      for (const q of quiz.questions) {
        const explanation = get(q.id + '-explanation');
        explanation.hidden = !submitted;
        explanation.textContent = submitted
          ? `${data.answers[q.id] === q.answer ? '正确' : '错误'} · 正确答案 ${q.answer.toUpperCase()}。${q.explanation}`
          : '';
      }
      result.textContent = submitted ? `得分 ${score(data.answers)} / 100` : '';
    }
    for (const [id, inputs] of choices) for (const input of inputs) input.checked = data.answers[id] === input.value;
    if (data.submitted === true && !complete(data.answers)) data = { ...blankQuiz(quiz), answers: answersFromForm() };
    form.querySelector('.quiz-actions').hidden = false;
    render();
    form.addEventListener('change', () => {
      data.answers = answersFromForm();
      result.textContent = '';
      save(data);
    });
    form.addEventListener('submit', event => {
      event.preventDefault();
      const answers = answersFromForm();
      if (!complete(answers)) {
        result.textContent = `请先完成全部 ${quiz.questions.length} 道题。`;
        choices.get(quiz.questions.find(q => !answers[q.id]).id)[0].focus();
        return;
      }
      data = { version: quiz.version, answers, submitted: true, score: score(answers), updatedAt: new Date().toISOString() };
      save(data);
      render();
    });
    get('quiz-reset').addEventListener('click', () => {
      form.reset();
      data = blankQuiz(quiz);
      save(data);
      render();
      choices.values().next().value[0].focus();
    });
  }

  function initSearch(form) {
    const input = get('search-query');
    const results = get('search-results');
    const status = get('search-status');
    const norm = value => value.normalize('NFKC').toLowerCase();
    let index;
    let sequence = 0;
    async function search() {
      const id = ++sequence;
      const query = input.value.trim();
      results.replaceChildren();
      const url = new URL(location.href);
      if (query) url.searchParams.set('q', query);
      else url.searchParams.delete('q');
      history.replaceState(null, '', url);
      if (!query) {
        status.textContent = '';
        return;
      }
      status.textContent = '正在搜索…';
      try {
        index ??= fetch(form.dataset.index).then(response => {
          if (!response.ok) throw new Error('Cannot load search index');
          return response.json();
        });
        const entries = await index;
        if (id !== sequence) return;
        const tokens = norm(query).split(/\s+/);
        const matching = entries.map(entry => {
          const title = norm(entry.label);
          const body = norm(entry.text);
          const terms = norm(entry.tokens);
          const weights = tokens.map(token => title.includes(token) ? 5 : body.includes(token) ? 3 : terms.includes(token) ? 1 : 0);
          return { entry, weight: weights.every(Boolean) ? weights.reduce((sum, weight) => sum + weight, 0) : 0 };
        }).filter(item => item.weight).sort((a, b) => b.weight - a.weight);
        status.textContent = matching.length ? `找到 ${matching.length} 条结果${matching.length > 30 ? '，显示前 30 条' : ''}` : '未找到匹配内容。';
        for (const { entry } of matching.slice(0, 30)) {
          const li = document.createElement('li');
          const link = document.createElement('a');
          const description = document.createElement('p');
          link.href = document.body.dataset.courseBase + entry.path;
          link.textContent = entry.label === entry.chapter ? entry.label : `${entry.chapter} · ${entry.label}`;
          const offset = norm(entry.text).indexOf(tokens[0]);
          const start = Math.max(0, offset - 32);
          const text = entry.text.slice(start, start + 145);
          description.textContent = (start ? '…' : '') + text + (start + text.length < entry.text.length ? '…' : '');
          li.append(link, description);
          results.append(li);
        }
      } catch {
        index = undefined;
        if (id === sequence) status.textContent = '暂时无法加载搜索索引，请重试。';
      }
    }
    form.hidden = false;
    form.addEventListener('submit', event => {
      event.preventDefault();
      void search();
    });
    input.value = new URLSearchParams(location.search).get('q') || '';
    if (input.value) void search();
  }
})();
