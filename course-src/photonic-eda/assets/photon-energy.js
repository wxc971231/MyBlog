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
      // Adjacent wavelengths can straddle the gap but round to the same reading.
      const digits = energy.toFixed(3) === gap.toFixed(3) ? 4 : 3;
      const energyText = `${energy.toFixed(digits)} eV`;
      find('[data-wavelength]').textContent = `${wavelength.toFixed(2)} μm`;
      find('[data-energy]').textContent = energyText;
      find('[data-wave-energy]').textContent = energyText;
      find('[data-gap-value]').textContent = `${gap.toFixed(3)} eV`;
      for (const button of presets) {
        button.setAttribute('aria-pressed', Number(button.dataset.wave) === wavelength);
      }
      transition.setAttribute('visibility', enough ? 'visible' : 'hidden');
      label.textContent = enough ? label.dataset.transitionLabel : label.dataset.noTransitionLabel;
      find('[data-result]').textContent = enough
        ? '满足带间光吸收的能量条件。光子有足够的能量把电子从价带推到导带，实际能吸收多少光还要看材料和器件结构。'
        : '不满足带间光吸收的能量条件。单个光子的能量低于示例带隙，无法靠这种方式把电子从价带推到导带。';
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
