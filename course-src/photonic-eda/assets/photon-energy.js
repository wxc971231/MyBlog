(() => {
  'use strict';

  for (const lab of document.querySelectorAll('[data-component="photon-energy-v1"]')) {
    const find = selector => lab.querySelector(selector);
    const slider = find('[data-slider]');
    const material = find('[data-material]');
    const factor = Number(lab.dataset.factor);
    const transition = find('[data-transition]');
    const label = find('[data-transition-label]');
    const presets = lab.querySelectorAll('[data-wave]');
    function render() {
      const wavelength = slider.valueAsNumber;
      const gap = Number(material.selectedOptions[0].dataset.gap);
      const energy = factor / wavelength;
      const enough = energy >= gap;
      find('[data-wavelength]').textContent = `${wavelength.toFixed(2)} μm`;
      find('[data-energy]').textContent = `${energy.toFixed(3)} eV`;
      find('[data-wave-energy]').textContent = `${energy.toFixed(3)} eV`;
      find('[data-gap-value]').textContent = `${gap.toFixed(3)} eV`;
      for (const button of presets) {
        button.setAttribute('aria-pressed', Number(button.dataset.wave) === wavelength);
      }
      transition.setAttribute('visibility', enough ? 'visible' : 'hidden');
      label.textContent = enough ? label.dataset.transitionLabel : label.dataset.noTransitionLabel;
      find('[data-result]').textContent = enough
        ? '满足带间光吸收门槛：光子能量足以把价带电子激发到导带（发生电子跃迁），材料能吸收该波段光并产生光电流，可用于感光探测。'
        : '不满足带间光吸收门槛：光子能量低于带隙，无法激发电子跃迁，材料对该波段透明，无法直接感光探测。';
    }
    slider.addEventListener('input', render);
    material.addEventListener('change', () => {
      const { exampleUm } = material.selectedOptions[0].dataset;
      if (exampleUm !== undefined) slider.value = exampleUm;
      render();
    });
    for (const button of presets) {
      button.addEventListener('click', () => {
        slider.value = button.dataset.wave;
        render();
      });
    }
    render();
    const fallback = find('.lab-fallback');
    if (fallback) fallback.hidden = true;
    find('.lab-controls').hidden = false;
  }
})();
