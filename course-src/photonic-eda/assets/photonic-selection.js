(() => {
  'use strict';

  const maturityNames = { 'lab-sample': '实验样品', 'engineering-sample': '工程样品', production: '已量产' };
  const stageChecks = { research: '研究资料', prototype: '样品获取', production: '交付记录' };
  const statusMeta = {
    pass: { symbol: '✓', label: '通过初筛', shortLabel: '通过' },
    pending: { symbol: '?', label: '待补充资料', shortLabel: '待核实' },
    deferred: { symbol: 'Ⅱ', label: '暂缓', shortLabel: '暂缓' },
    excluded: { symbol: '×', label: '排除', shortLabel: '排除' }
  };
  const fmtTemp = v => (v < 0 ? `−${Math.abs(v)}` : String(v));
  const fmtTempRange = (a, b) => `${fmtTemp(a)}～${fmtTemp(b)} ℃`;
  const fmtWaveRange = (a, b) => `${a}～${b} nm`;

  function check(status, title, detail) {
    return { status, symbol: statusMeta[status].symbol, title, detail };
  }

  function checkStage(c, stage) {
    const maturity = c.maturityLabel || maturityNames[c.maturity];
    if (stage === 'research') {
      if (!c.maturity || !c.evidenceSources?.length) {
        return check('pending', '研究资料待核实', '需要确认资料来源和测试对象所处的研发阶段。');
      }
      if (c.maturity === 'lab-sample') {
        return check('pass', '可作预研参考', '论文中的实验样品可以用来评估技术路线。'
          + (c.prototypeAvailable === false ? '目前还拿不到样品做原型验证。' : '开展原型验证前还要确认能否拿到样品。'));
      }
      return check('pass', '可作对照', `可用${c.maturity === 'production' ? '量产型号' : maturity}的测试结果与实验样品对比。`);
    }
    if (stage === 'prototype') {
      if (c.prototypeAvailable === true) return check('pass', '可以取样', '可向供应商申请样品，在原型机上测试。');
      if (c.prototypeAvailable === false) return check('deferred', '暂时拿不到样品', '目前无法在原型机上验证这款器件。');
      return check('pending', '供样情况待核实', '需要向供应商确认能否提供样品。');
    }
    if (c.maturity === 'production' && c.hasDeliveryRecord === true) {
      return check('pass', '有交付记录', '产品已量产，有批次交付记录。');
    }
    if (c.maturity === 'lab-sample' || c.maturity === 'engineering-sample') {
      return check('deferred', '尚未量产', `目前仍是${maturity}，暂缓列入近期量产候选。`);
    }
    return check('pending', '交付证据待核实', '需要确认量产状态和批次交付记录。');
  }

  function evaluateCandidate(c, query) {
    const { wavelengthNm, tempMinC, tempMaxC, stage } = query;
    const fn = !c.functions?.length ? check('pending', '功能待核实', '需要确认是否具备探测功能。')
      : c.functions.includes('detection') ? check('pass', '功能匹配', '具备光探测功能。')
      : check('excluded', '功能不匹配', '该器件不具备光探测功能。');

    let wave;
    if (!Number.isFinite(c.lambdaMinNm) || !Number.isFinite(c.lambdaMaxNm)) {
      wave = check('pending', '响应范围待核实', '资料未给出完整的光谱响应范围。');
    } else {
      const range = fmtWaveRange(c.lambdaMinNm, c.lambdaMaxNm);
      const side = wavelengthNm < c.lambdaMinNm ? '低于下限' : wavelengthNm > c.lambdaMaxNm ? '高于上限' : '';
      wave = side
        ? check('excluded', '波长不兼容', `响应范围为 ${range}，${wavelengthNm} nm ${side}。`)
        : check('pass', '波长兼容', `${wavelengthNm} nm 落在响应范围 ${range} 内，还要核对该波长下的响应度和噪声。`);
    }

    let temp;
    if (!Number.isFinite(c.tempMinC) || !Number.isFinite(c.tempMaxC)) {
      temp = check('pending', '缺少温区记录', '需向供应商索取温区测试报告。');
    } else {
      const range = fmtTempRange(c.tempMinC, c.tempMaxC);
      const missing = [];
      if (c.tempMinC > tempMinC) missing.push(`低温端 ${fmtTemp(tempMinC)} ℃`);
      if (c.tempMaxC < tempMaxC) missing.push(`高温端 ${fmtTemp(tempMaxC)} ℃`);
      temp = missing.length
        ? check('pending', '温区证据不足', `已测 ${range}，还缺${missing.join(' 和')} 的测试数据。`)
        : check('pass', '温区已覆盖', `已测 ${range}，覆盖目标温区。`);
    }

    const checks = { fn, wave, temp, stage: checkStage(c, stage) };
    const statuses = Object.values(checks).map(item => item.status);
    const overall = ['excluded', 'deferred', 'pending'].find(s => statuses.includes(s)) || 'pass';
    // Passing the research criteria does not establish sample availability.
    const researchReference = stage === 'research' && c.maturity === 'lab-sample'
      && checks.stage.status === 'pass' && overall !== 'excluded';
    const meta = statusMeta[overall];
    const onlyTempMissing = overall === 'pending' && temp.status === 'pending'
      && statuses.filter(s => s === 'pending').length === 1;
    const shortLabel = researchReference ? '预研参考' : onlyTempMissing ? '待补测' : meta.shortLabel;
    const label = researchReference ? '预研参考' + (overall === 'pending' ? '（资料待补）' : '')
      : onlyTempMissing ? '待补测' : meta.label;
    return { candidate: c, checks, overall, symbol: meta.symbol, label, shortLabel, researchReference };
  }

  function buildRecommendation(results, query) {
    const { wavelengthNm, stage } = query;
    const names = list => list.map(r => r.candidate.name).join('、');
    const passed = results.filter(r => r.overall === 'pass' && !r.researchReference);
    const refs = results.filter(r => r.researchReference);
    const parts = [];
    if (passed.length) {
      const group = names(passed);
      parts.push({
        research: `用${group} 的测试资料对比技术路线。`,
        prototype: `向${group} 的供应商申请样品，在原型机上验证。`,
        production: `优先验证${group}。响应范围和测试温区均满足要求，也有批次交付记录。`
      }[stage]);
      if (passed.length > 1) parts.push('先在相同条件下比较响应度和噪声，再核算成本。');
    } else if (!refs.length) {
      parts.push('目前没有通过全部初筛条件的候选。');
    }
    if (refs.length) parts.push(`${names(refs)} 仅作预研参考。`);
    const pending = results.filter(r => r.overall === 'pending');
    const temp = pending.filter(r => r.checks.temp.status === 'pending');
    if (temp.length) parts.push(`${names(temp)} 还需补充目标温区的测试数据。`);
    for (const r of pending) {
      const gaps = [r.checks.fn, r.checks.wave, r.checks.stage].filter(c => c.status === 'pending');
      if (gaps.length) parts.push(`${r.candidate.name} 的${gaps.map(c => c.title).join('、')}。`);
    }
    const deferred = results.filter(r => r.overall === 'deferred');
    if (deferred.length) parts.push(names(deferred) + (stage === 'prototype' ? ' 暂时无法供样。' : ' 尚未量产。'));
    for (const r of results.filter(r => r.overall === 'excluded')) {
      parts.push(r.candidate.name + (r.checks.fn.status === 'excluded'
        ? ' 不具备光探测功能。' : ` 的响应范围不含 ${wavelengthNm} nm。`));
    }
    return parts.join('');
  }

  function evaluateSelection(config, query = {}) {
    const resolved = {
      wavelengthNm: query.wavelengthNm ?? config.defaultWavelengthNm,
      tempMinC: query.tempMinC ?? config.defaultTempMinC,
      tempMaxC: query.tempMaxC ?? config.defaultTempMaxC,
      stage: query.stage ?? config.defaultStage
    };
    const results = config.candidates.map(c => evaluateCandidate(c, resolved));
    return { query: resolved, results, recommendation: buildRecommendation(results, resolved) };
  }

  // The build uses the same decisions and wording for the print and no-JS fallback.
  if (typeof document === 'undefined') {
    module.exports = { evaluateSelection, evaluateCandidate, maturityNames, stageChecks, fmtTempRange, fmtWaveRange };
    return;
  }

  function el(tag, attrs = {}, children = []) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v === undefined || v === null) continue;
      if (k === 'text') node.textContent = v;
      else if (k === 'className') node.className = v;
      else node.setAttribute(k, String(v));
    }
    for (const child of children) {
      if (child !== undefined && child !== null) node.append(child);
    }
    return node;
  }

  function svgEl(tag, attrs = {}, children = []) {
    const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v === undefined || v === null) continue;
      if (k === 'text') node.textContent = v;
      else node.setAttribute(k, String(v));
    }
    for (const child of children) {
      if (child !== undefined && child !== null) node.append(child);
    }
    return node;
  }

  // Scale the horizontal positions only. Labels stay at their CSS font size on narrow screens.
  function rangePlot(min, max, rows, target) {
    const x = value => 4 + 92 * (value - min) / (max - min);
    const svg = svgEl('svg', {
      class: 'selection-range-svg', height: 44 * rows.length + 25, role: 'img',
      'aria-label': rows.map(row => row.label).join('，') + (target ? `，目标 ${target} nm` : '')
    });
    function textAt(pos, y, text, anchor = 'start') {
      svg.append(svgEl('text', { x: pos + '%', y, 'text-anchor': anchor, text }));
    }
    rows.forEach(({ label, from, to, style }, i) => {
      const y = 44 * i + 33;
      textAt(4, y - 17, label);
      svg.append(svgEl('line', { class: 'range-axis', x1: '4%', x2: '96%', y1: y, y2: y }));
      if (Number.isFinite(from) && Number.isFinite(to)) {
        svg.append(svgEl('rect', {
          class: 'range-bar-' + style, x: x(from) + '%', width: (x(to) - x(from)) + '%',
          y: y - 6, height: 12, rx: 2
        }));
        if (from === to) svg.append(svgEl('line', {
          class: 'range-point', x1: x(from) + '%', x2: x(from) + '%', y1: y - 6, y2: y + 6
        }));
      }
    });
    const bottom = rows.length * 44 + 17;
    const fmt = target ? String : fmtTemp;
    textAt(4, bottom, fmt(min));
    textAt(96, bottom, fmt(max), 'end');
    if (target) {
      const pos = x(target);
      svg.append(svgEl('line', {
        class: 'range-point', x1: pos + '%', x2: pos + '%', y1: 21, y2: 45
      }));
      textAt(Math.min(62, Math.max(38, pos)), bottom, `目标 ${target} nm`, 'middle');
    }
    return svg;
  }

  function renderWavelengthSvg({ candidate: c, checks }, query, scale) {
    const range = Number.isFinite(c.lambdaMinNm) ? fmtWaveRange(c.lambdaMinNm, c.lambdaMaxNm) : '待核实';
    return rangePlot(scale.minNm, scale.maxNm, [
      { label: '响应范围  ' + range, from: c.lambdaMinNm, to: c.lambdaMaxNm, style: checks.wave.status }
    ], query.wavelengthNm);
  }

  function renderTempSvg({ candidate: c, checks }, query, bounds) {
    const range = Number.isFinite(c.tempMinC) ? fmtTempRange(c.tempMinC, c.tempMaxC) : '待核实';
    return rangePlot(bounds.minC, bounds.maxC, [
      { label: '项目要求  ' + fmtTempRange(query.tempMinC, query.tempMaxC),
        from: query.tempMinC, to: query.tempMaxC, style: 'req' },
      { label: '已有测试  ' + range, from: c.tempMinC, to: c.tempMaxC, style: checks.temp.status }
    ]);
  }

  for (const lab of document.querySelectorAll('[data-component="photonic-selection-v1"]')) {
    const config = JSON.parse(lab.dataset.config);
    const find = sel => lab.querySelector(sel);
    const findAll = sel => [...lab.querySelectorAll(sel)];

    const state = {
      wavelengthNm: config.defaultWavelengthNm,
      tempMinC: config.defaultTempMinC,
      tempMaxC: config.defaultTempMaxC,
      stage: config.defaultStage,
      selectedId: config.defaultCandidateId
    };

    const waveBtns = findAll('[data-sel-wave]');
    const tempBtns = findAll('[data-sel-temp-preset]');
    const stageBtns = findAll('[data-sel-stage]');
    const candBtns = findAll('[data-sel-candidate]');
    const tMinInput = find('[data-sel-tmin]');
    const tMaxInput = find('[data-sel-tmax]');
    const tempError = find('[data-sel-temp-error]');
    const rowsEl = find('[data-sel-rows]');
    const resultsEl = find('[data-sel-results]');
    const stageHeading = find('[data-sel-stage-heading]');
    const summaryEl = find('[data-sel-summary]');
    const detailEl = find('[data-sel-detail]');
    const resetBtn = find('[data-sel-reset]');

    function syncControls() {
      for (const btn of waveBtns) {
        btn.setAttribute('aria-pressed', Number(btn.dataset.selWave) === state.wavelengthNm);
      }
      for (const btn of tempBtns) {
        btn.setAttribute('aria-pressed', tempError.hidden && Number(btn.dataset.min) === state.tempMinC && Number(btn.dataset.max) === state.tempMaxC);
      }
      for (const btn of stageBtns) {
        btn.setAttribute('aria-pressed', btn.dataset.selStage === state.stage);
      }
      for (const btn of candBtns) {
        btn.setAttribute('aria-pressed', btn.dataset.selCandidate === state.selectedId);
      }
    }

    function renderDetail(result) {
      const { candidate, checks } = result;
      const header = el('div', { className: 'selection-detail-head' }, [
        el('strong', { text: `${candidate.name} · ${candidate.material}探测器` }),
        el('span', { className: `status-badge status-${result.overall}`, text: `${result.symbol} ${result.label}` })
      ]);

      const steps = [checks.wave, checks.temp, checks.stage];
      if (checks.fn.status !== 'pass') steps.unshift(checks.fn);
      const checkList = el('ol', { className: 'selection-reasons' }, steps.map(item =>
        el('li', { className: `reason-item reason-${item.status}` }, [
          el('span', { className: `status-icon status-${item.status}`, 'aria-hidden': 'true', text: item.symbol }),
          el('div', {}, [
            el('strong', { text: item.title }),
            el('p', { text: item.detail })
          ])
        ])
      ));

      const sources = Array.isArray(candidate.evidenceSources) && candidate.evidenceSources.length
        ? el('p', { className: 'selection-sources muted', text: `依据来自${candidate.evidenceSources.join('、')}。` })
        : null;

      const charts = el('div', { className: 'selection-charts' }, [
        el('div', { className: 'selection-chart-card' }, [
          el('p', { className: 'selection-chart-title', text: '波长（nm）' }),
          renderWavelengthSvg(result, state, config.wavelengthScale)
        ]),
        el('div', { className: 'selection-chart-card' }, [
          el('p', { className: 'selection-chart-title', text: '温区（℃）' }),
          renderTempSvg(result, state, config.tempBounds)
        ])
      ]);

      detailEl.replaceChildren(header, checkList, charts, sources);
    }

    function render() {
      syncControls();
      resultsEl.hidden = !tempError.hidden;
      if (resultsEl.hidden) return;
      const { results, recommendation } = evaluateSelection(config, state);
      summaryEl.textContent = recommendation;
      stageHeading.textContent = stageChecks[state.stage];

      for (const [i, r] of results.entries()) {
        const tr = rowsEl.rows[i];
        const selected = r.candidate.id === state.selectedId;
        tr.classList.toggle('is-selected', selected);
        tr.querySelector('button').setAttribute('aria-pressed', selected);
        const { wave, temp, stage } = r.checks;
        function cell(index, title, item, label) {
          const td = tr.cells[index];
          td.replaceChildren(
            el('span', { className: 'selection-cell-label', text: title, 'aria-hidden': true }),
            el('span', { className: (index === 4 ? 'status-badge' : 'status-pill') + ' status-' + item.status,
              text: item.symbol + ' ' + label })
          );
        }
        cell(1, '波长', wave, wave.status === 'pass' ? '兼容' : wave.status === 'excluded' ? '不兼容' : '待核实');
        cell(2, '温区', temp, temp.status === 'pass' ? '覆盖' : '待补测');
        const evidence = { research: '可查', prototype: '可取样', production: '有记录' };
        const missing = state.stage === 'prototype' ? '无样品' : '未量产';
        cell(3, stageHeading.textContent, stage, stage.status === 'pass' ? evidence[state.stage]
          : stage.status === 'deferred' ? missing : '待核实');
        cell(4, '', { status: r.overall, symbol: r.symbol }, r.shortLabel);
        if (selected) renderDetail(r);
      }
    }

    function validateCustomTemp() {
      const lo = tMinInput.valueAsNumber;
      const hi = tMaxInput.valueAsNumber;
      const { minC, maxC } = config.tempBounds;
      let error = '';
      if (!Number.isFinite(lo) || !Number.isFinite(hi)) error = '请填写温度上下限。';
      else if (lo < minC || hi > maxC) error = '温度范围为 ' + fmtTempRange(minC, maxC) + '。';
      else if (lo > hi) error = '低温下限不能高于高温上限。';
      if (!error) {
        state.tempMinC = lo;
        state.tempMaxC = hi;
      }
      tempError.textContent = error;
      tempError.hidden = !error;
      for (const input of [tMinInput, tMaxInput]) input.setAttribute('aria-invalid', Boolean(error));
      render();
    }

    for (const tr of rowsEl.rows) {
      tr.querySelector('button').addEventListener('click', () => {
        state.selectedId = tr.dataset.rowCandidate;
        render();
      });
    }
    for (const btn of waveBtns) {
      btn.addEventListener('click', () => {
        state.wavelengthNm = Number(btn.dataset.selWave);
        render();
      });
    }
    for (const btn of tempBtns) {
      btn.addEventListener('click', () => {
        state.tempMinC = Number(btn.dataset.min);
        state.tempMaxC = Number(btn.dataset.max);
        tMinInput.value = String(state.tempMinC);
        tMaxInput.value = String(state.tempMaxC);
        validateCustomTemp();
      });
    }
    tMinInput.addEventListener('input', validateCustomTemp);
    tMaxInput.addEventListener('input', validateCustomTemp);
    for (const btn of stageBtns) {
      btn.addEventListener('click', () => {
        state.stage = btn.dataset.selStage;
        render();
      });
    }
    for (const btn of candBtns) {
      btn.addEventListener('click', () => {
        state.selectedId = btn.dataset.selCandidate;
        render();
      });
    }
    resetBtn.addEventListener('click', () => {
      state.wavelengthNm = config.defaultWavelengthNm;
      state.tempMinC = config.defaultTempMinC;
      state.tempMaxC = config.defaultTempMaxC;
      state.stage = config.defaultStage;
      state.selectedId = config.defaultCandidateId;
      tMinInput.value = String(state.tempMinC);
      tMaxInput.value = String(state.tempMaxC);
      validateCustomTemp();
    });

    render();
    const fallback = find('.lab-fallback');
    if (fallback) fallback.hidden = true;
    find('.lab-controls').hidden = false;
  }
})();
