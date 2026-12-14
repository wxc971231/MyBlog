'use strict';

const { escapeHtml } = require('./render.cjs');

const factor = 1.239841984;
const defaultMaterials = [
  { id: 'Si', label: 'Si（硅）', egEv: 1.12 },
  { id: 'GaAs', label: 'GaAs（砷化镓）', egEv: 1.42 },
  { id: 'InGaAs', label: 'InGaAs（示例组分）', egEv: 0.75 },
  { id: 'HgCdTe', label: 'HgCdTe（示例组分）', egEv: 0.12 }
];
const presets = [
  [0.55, '可见光'], [1.55, '光通信'], [4, '中波红外'], [10, '长波红外']
];

function onGrid(value, minUm, stepUm) {
  const steps = (value - minUm) / stepUm;
  return Math.abs(steps - Math.round(steps)) < 1e-8;
}

function validate({ id, config: { minUm, maxUm, stepUm, defaultUm, materials, transitionLabel, noTransitionLabel } }) {
  if (![minUm, maxUm, stepUm, defaultUm].every(Number.isFinite) || minUm <= 0 || maxUm <= minUm
    || stepUm <= 0 || defaultUm < minUm || defaultUm > maxUm
    || !onGrid(defaultUm, minUm, stepUm) || !onGrid(maxUm, minUm, stepUm)) {
    throw new Error(`${id}: photon-energy-v1 expects a positive range and a default and maximum on the slider grid`);
  }
  if (materials !== undefined && (!Array.isArray(materials) || materials.length === 0
    || !materials.every(material => typeof material?.id === 'string' && /^[a-z][a-z0-9-]*$/i.test(material.id)
      && typeof material.label === 'string' && material.label.trim()
      && Number.isFinite(material.egEv) && material.egEv > 0)
    || new Set(materials.map(material => material.id)).size !== materials.length)) {
    throw new Error(`${id}: photon-energy-v1 expects materials with unique IDs, labels and positive egEv values`);
  }
  if (materials?.some(({ exampleUm }) => exampleUm !== undefined &&
    (!Number.isFinite(exampleUm) || exampleUm < minUm || exampleUm > maxUm || !onGrid(exampleUm, minUm, stepUm)))) {
    throw new Error(`${id}: photon-energy-v1 expects example wavelengths on the slider grid`);
  }
  if (![transitionLabel, noTransitionLabel].every(label =>
    label === undefined || (typeof label === 'string' && label.trim()))) {
    throw new Error(`${id}: photon-energy-v1 expects nonempty transition labels`);
  }
}

function render(lab, fallback) {
  const { id, title, config, assumptions } = lab;
  const { minUm, maxUm, stepUm, defaultUm, materials = defaultMaterials,
    transitionLabel = '能跨过带隙', noTransitionLabel = '能量不足以跨过带隙' } = config;
  const energy = (factor / defaultUm).toFixed(3);
  return `<div class="lab" data-component="photon-energy-v1" data-factor="${factor}">
    <div class="lab-fallback">${fallback}</div>
    <fieldset class="lab-controls" hidden>
      <legend>${escapeHtml(title)}</legend>
      <label>材料 <select data-material>${materials.map(({ id, label, egEv, exampleUm }) =>
        `<option value="${id}" data-gap="${egEv}"${exampleUm === undefined ? '' : ` data-example-um="${exampleUm}"`}>${escapeHtml(label)}</option>`).join('')}</select></label>
      ${materials.some(material => material.exampleUm !== undefined)
        ? '<p class="lab-hint muted">切换材料时会载入示例波长。也可以拖动滑块或点选波长，比较同一材料在不同波长下的结果。</p>' : ''}
      <label for="${id}-lambda">真空波长 <output data-wavelength for="${id}-lambda">${defaultUm} μm</output></label>
      <input id="${id}-lambda" data-slider type="range" min="${minUm}" max="${maxUm}" step="${stepUm}" value="${defaultUm}">
      <div class="presets">${presets.filter(([value]) => value >= minUm && value <= maxUm && onGrid(value, minUm, stepUm))
        .map(([value, label]) => `<button data-wave="${value}" type="button" aria-pressed="${value === defaultUm}">${label} ${value} μm</button>`).join('')}</div>
      <svg class="energy-diagram" viewBox="0 0 560 150" role="img" aria-label="光子能量与带隙比较，纵向位置为示意">
        <title>光子能量与材料带隙比较</title>
        <path class="wave" d="M25 75 Q40 55 55 75 T85 75 T115 75 T145 75 T175 75 T205 75"></path>
        <text x="115" y="42" text-anchor="middle">入射光子</text>
        <text x="115" y="113" text-anchor="middle" data-wave-energy>${energy} eV</text>
        <path class="band" d="M260 42H520 M260 115H520"></path>
        <text x="490" y="32" text-anchor="middle">导带</text>
        <text x="490" y="137" text-anchor="middle">价带</text>
        <path class="transition" d="M360 111V50 m-5 7 5-7 5 7" data-transition visibility="hidden"></path>
        <text x="418" y="83" text-anchor="middle">带隙</text>
        <text class="transition-label" x="373" y="105" data-transition-label="${escapeHtml(transitionLabel)}"
          data-no-transition-label="${escapeHtml(noTransitionLabel)}"></text>
      </svg>
      <p class="lab-readout">光子能量 <strong data-energy>${energy} eV</strong>　示例带隙 <strong data-gap-value>${materials[0].egEv.toFixed(3)} eV</strong></p>
      <p data-result role="status"></p>
    </fieldset>
    <p class="muted">${escapeHtml(assumptions)}</p>
  </div>`;
}

module.exports = { photonEnergy: { validate, render } };
