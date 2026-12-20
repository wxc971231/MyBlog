'use strict';

const { escapeHtml } = require('./render.cjs');

const validStages = new Set(['research', 'prototype', 'production']);
const validMaturities = new Set(['lab-sample', 'engineering-sample', 'production']);
const { evaluateSelection, evaluateCandidate, maturityNames, stageChecks,
  fmtTempRange: formatTempRange, fmtWaveRange: formatWaveRange } = require('./assets/photonic-selection.js');

function validate(lab) {
  const { id, config } = lab;
  const check = (cond, msg) => {
    if (!cond) throw new Error(`${id}: photonic-selection-v1 ${msg}`);
  };
  const {
    wavelengthOptions, defaultWavelengthNm, tempPresets, defaultTempMinC, defaultTempMaxC,
    tempBounds, stages, defaultStage, defaultCandidateId, wavelengthScale, candidates
  } = config || {};

  check(Array.isArray(wavelengthOptions) && wavelengthOptions.length > 0
    && wavelengthOptions.every(v => Number.isFinite(v) && v > 0)
    && new Set(wavelengthOptions).size === wavelengthOptions.length,
  'expects unique positive wavelengthOptions');
  check(wavelengthOptions.includes(defaultWavelengthNm), 'expects defaultWavelengthNm in wavelengthOptions');

  check(tempBounds && Number.isFinite(tempBounds.minC) && Number.isFinite(tempBounds.maxC)
    && tempBounds.minC < tempBounds.maxC, 'expects valid tempBounds');
  check(Array.isArray(tempPresets) && tempPresets.length > 0
    && new Set(tempPresets.map(p => p?.id)).size === tempPresets.length
    && tempPresets.every(p => typeof p?.id === 'string' && p.id.trim()
      && typeof p.label === 'string' && p.label.trim()
      && Number.isFinite(p.minC) && Number.isFinite(p.maxC)
      && p.minC <= p.maxC && p.minC >= tempBounds.minC && p.maxC <= tempBounds.maxC),
  'expects valid tempPresets inside tempBounds');
  check(Number.isFinite(defaultTempMinC) && Number.isFinite(defaultTempMaxC)
    && defaultTempMinC <= defaultTempMaxC
    && defaultTempMinC >= tempBounds.minC && defaultTempMaxC <= tempBounds.maxC,
  'expects default temperature range inside tempBounds');

  check(Array.isArray(stages) && stages.length > 0
    && new Set(stages.map(s => s?.id)).size === stages.length
    && stages.every(s => validStages.has(s?.id) && typeof s.label === 'string' && s.label.trim()),
  'expects valid stages');
  check(stages.some(s => s.id === defaultStage), 'expects defaultStage in stages');

  check(wavelengthScale && Number.isFinite(wavelengthScale.minNm) && Number.isFinite(wavelengthScale.maxNm)
    && wavelengthScale.minNm > 0 && wavelengthScale.minNm < wavelengthScale.maxNm,
  'expects valid wavelengthScale');

  check(wavelengthOptions.every(nm => nm >= wavelengthScale.minNm && nm <= wavelengthScale.maxNm),
    'expects wavelengths inside wavelengthScale');
  check(Array.isArray(candidates) && candidates.length > 0
    && new Set(candidates.map(c => c?.id)).size === candidates.length,
  'expects nonempty candidates with unique IDs');

  for (const c of candidates) {
    check(typeof c?.id === 'string' && /^[a-z0-9-]+$/i.test(c.id), 'expects valid candidate ID');
    check(typeof c.name === 'string' && c.name.trim()
      && typeof c.material === 'string' && c.material.trim(), `expects name and material for ${c.id}`);
    check(Array.isArray(c.functions) && c.functions.every(fn => typeof fn === 'string' && fn.trim()),
      `expects functions array for ${c.id}`);
    const hasWave = c.lambdaMinNm !== null && c.lambdaMinNm !== undefined
      || c.lambdaMaxNm !== null && c.lambdaMaxNm !== undefined;
    if (hasWave) {
      check(Number.isFinite(c.lambdaMinNm) && Number.isFinite(c.lambdaMaxNm)
        && c.lambdaMinNm >= wavelengthScale.minNm && c.lambdaMinNm <= c.lambdaMaxNm && c.lambdaMaxNm <= wavelengthScale.maxNm, `expects valid wavelength range for ${c.id}`);
    }
    const hasTemp = c.tempMinC !== null && c.tempMinC !== undefined
      || c.tempMaxC !== null && c.tempMaxC !== undefined;
    if (hasTemp) {
      check(Number.isFinite(c.tempMinC) && Number.isFinite(c.tempMaxC)
        && c.tempMinC >= tempBounds.minC && c.tempMinC <= c.tempMaxC && c.tempMaxC <= tempBounds.maxC, `expects valid temperature range for ${c.id}`);
    }
    if (c.maturity !== null && c.maturity !== undefined) {
      check(validMaturities.has(c.maturity), `expects valid maturity for ${c.id}`);
    }
    if (c.prototypeAvailable !== null && c.prototypeAvailable !== undefined) {
      check(typeof c.prototypeAvailable === 'boolean', `expects boolean prototypeAvailable for ${c.id}`);
    }
    if (c.hasDeliveryRecord !== null && c.hasDeliveryRecord !== undefined) {
      check(typeof c.hasDeliveryRecord === 'boolean', `expects boolean hasDeliveryRecord for ${c.id}`);
    }
    if (c.evidenceSources !== undefined) {
      check(Array.isArray(c.evidenceSources) && c.evidenceSources.every(s => typeof s === 'string' && s.trim()),
        `expects string array evidenceSources for ${c.id}`);
    }
  }
  check(candidates.some(c => c.id === defaultCandidateId), 'expects defaultCandidateId in candidates');
}

function renderStaticFallback(lab, evaluation, fallbackHtml) {
  const { query, results, recommendation } = evaluation;
  const rows = results.map(r => {
    const c = r.candidate;
    const waveText = Number.isFinite(c.lambdaMinNm) ? formatWaveRange(c.lambdaMinNm, c.lambdaMaxNm) : '待核实';
    const tempText = Number.isFinite(c.tempMinC) ? formatTempRange(c.tempMinC, c.tempMaxC) : '待核实';
    const deliveryText = c.hasDeliveryRecord === true ? '有' : c.hasDeliveryRecord === false ? '无' : '待核实';
    const maturityText = c.maturityLabel || maturityNames[c.maturity] || '未披露';
    return `<tr>
      <th scope="row">${escapeHtml(c.name)}</th>
      <td>${escapeHtml(c.material)}</td>
      <td><span class="nowrap">${escapeHtml(waveText)}</span></td>
      <td><span class="nowrap">${escapeHtml(tempText)}</span></td>
      <td>${escapeHtml(maturityText)} / ${deliveryText}交付记录</td>
      <td><strong>${r.symbol} ${escapeHtml(r.label)}</strong></td>
    </tr>`;
  }).join('\n');

  const reasons = results.map(({ candidate, checks }) => {
    const steps = Object.values(checks).filter(item => item !== checks.fn || item.status !== 'pass');
    return `<li><strong>${escapeHtml(candidate.name)}</strong>　${steps.map(item => escapeHtml(item.detail)).join('')}</li>`;
  }).join('\n');

  return `<div class="lab-fallback">
    ${fallbackHtml}
    <p><strong>默认项目需求</strong>　发射波长 <span class="nowrap">${query.wavelengthNm} nm</span>，目标工作温区 <span class="nowrap">${formatTempRange(query.tempMinC, query.tempMaxC)}</span>，项目阶段为<strong>${escapeHtml(lab.config.stages.find(s => s.id === query.stage).label)}</strong>。</p>
    <div class="table-wrap">
      <table class="selection-fallback-table">
        <thead>
          <tr>
            <th scope="col">候选</th>
            <th scope="col">探测材料</th>
            <th scope="col">光谱响应范围</th>
            <th scope="col">已有测试温区</th>
            <th scope="col">状态与交付</th>
            <th scope="col">默认筛选结论</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    </div>
    <p><strong>工程建议　</strong>${escapeHtml(recommendation)}</p>
    <ul>${reasons}</ul>
  </div>`;
}

function render(lab, fallbackHtml) {
  const { id, title, config, assumptions } = lab;
  const evaluation = evaluateSelection(config);
  const { query } = evaluation;
  const payload = escapeHtml(JSON.stringify(config));

  return `<div class="lab selection-lab" data-component="photonic-selection-v1" data-lab-id="${escapeHtml(id)}" data-config="${payload}">
    ${renderStaticFallback(lab, evaluation, fallbackHtml)}
    <fieldset class="lab-controls selection-controls" hidden>
      <legend class="selection-legend">${escapeHtml(title)}</legend>
      <div class="selection-inputs">
        <div class="selection-group" role="group" aria-label="激光发射波长">
          <span class="selection-group-label">发射波长</span>
          <div class="presets">
            ${config.wavelengthOptions.map(nm => `<button type="button" data-sel-wave="${nm}" aria-pressed="${nm === query.wavelengthNm}">${nm} nm</button>`).join('')}
          </div>
        </div>

        <div class="selection-group" role="group" aria-label="目标工作温区">
          <span class="selection-group-label">目标温区</span>
          <div class="presets">
            ${config.tempPresets.map(p => `<button type="button" data-sel-temp-preset="${escapeHtml(p.id)}" data-min="${p.minC}" data-max="${p.maxC}" aria-pressed="${p.minC === query.tempMinC && p.maxC === query.tempMaxC}">${escapeHtml(p.label)} <span class="nowrap">${formatTempRange(p.minC, p.maxC)}</span></button>`).join('')}
          </div>
          <div class="selection-custom-temp">
            <label for="${escapeHtml(id)}-tmin">下限</label>
            <input id="${escapeHtml(id)}-tmin" type="number" data-sel-tmin min="${config.tempBounds.minC}" max="${config.tempBounds.maxC}" step="any" aria-describedby="${escapeHtml(id)}-error" value="${query.tempMinC}">
            <span>～</span>
            <label for="${escapeHtml(id)}-tmax">上限</label>
            <input id="${escapeHtml(id)}-tmax" type="number" data-sel-tmax min="${config.tempBounds.minC}" max="${config.tempBounds.maxC}" step="any" aria-describedby="${escapeHtml(id)}-error" value="${query.tempMaxC}">
            <span>℃</span>
            <span id="${escapeHtml(id)}-error" class="selection-temp-error" data-sel-temp-error role="alert" hidden></span>
          </div>
        </div>

        <div class="selection-group" role="group" aria-label="项目阶段">
          <span class="selection-group-label">项目阶段</span>
          <div class="presets">
            ${config.stages.map(s => `<button type="button" data-sel-stage="${escapeHtml(s.id)}" aria-pressed="${s.id === query.stage}">${escapeHtml(s.label)}</button>`).join('')}
          </div>
        </div>
      </div>

      <button type="button" class="selection-reset" data-sel-reset>恢复初始条件</button>
      <div data-sel-results>
        <div class="table-wrap selection-table-wrap">
          <table class="selection-matrix">
            <thead>
              <tr>
                <th scope="col">候选器件</th>
                <th scope="col">波长兼容</th>
                <th scope="col">温区证据</th>
                <th scope="col" data-sel-stage-heading>${stageChecks[query.stage]}</th>
                <th scope="col">筛选结论</th>
              </tr>
            </thead>
            <tbody data-sel-rows>
              ${config.candidates.map(c => `<tr data-row-candidate="${escapeHtml(c.id)}">
                <th scope="row"><button type="button" class="selection-row-btn">${escapeHtml(c.name)} · ${escapeHtml(c.material.split('（')[0])}</button></th>
                <td></td><td></td><td></td><td></td>
              </tr>`).join('')}
            </tbody>
          </table>
        </div>

        <div class="selection-recommendation" role="status" aria-live="polite">
          <p class="selection-rec-title">工程建议</p>
          <p data-sel-summary>${escapeHtml(evaluation.recommendation)}</p>
        </div>

        <div class="selection-detail-bar">
          <span class="selection-group-label">查看判断依据</span>
          <div class="presets" role="group" aria-label="选择候选器件查看详情">
            ${config.candidates.map(c => `<button type="button" data-sel-candidate="${escapeHtml(c.id)}" aria-pressed="${c.id === config.defaultCandidateId}">${escapeHtml(c.name)}</button>`).join('')}
          </div>
        </div>

        <div class="selection-detail" data-sel-detail></div>
      </div>
    </fieldset>
    <p class="muted">${escapeHtml(assumptions)}</p>
  </div>`;
}

module.exports = {
  photonicSelection: { validate, render },
  evaluateSelection,
  evaluateCandidate
};
