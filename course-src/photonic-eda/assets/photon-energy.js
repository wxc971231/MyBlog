(() => {
  'use strict';

  for (const lab of document.querySelectorAll('[data-component="photon-energy-v1"]')) {
    const find = selector => lab.querySelector(selector);
    const slider = find('[data-slider]');
    const material = find('[data-material]');
    const factor = Number(lab.dataset.factor);
    function render() {
      const wavelength = slider.valueAsNumber;
      const gap = Number(material.selectedOptions[0].dataset.gap);
      const energy = factor / wavelength;
      const enough = energy >= gap;
      find('[data-wavelength]').textContent = `${wavelength.toFixed(2)} μm`;
      find('[data-energy]').textContent = `${energy.toFixed(3)} eV`;
      find('[data-wave-energy]').textContent = `${energy.toFixed(3)} eV`;
      find('[data-gap-value]').textContent = `${gap.toFixed(3)} eV`;
      find('[data-transition]').setAttribute('visibility', enough ? 'visible' : 'hidden');
      find('[data-result]').textContent = enough
        ? '满足带间吸收的基本能量条件。'
        : '不满足普通带间吸收的能量条件。';
    }
    slider.addEventListener('input', render);
    material.addEventListener('change', render);
    for (const button of lab.querySelectorAll('[data-wave]')) {
      button.addEventListener('click', () => {
        slider.value = button.dataset.wave;
        render();
      });
    }
    render();
    find('.lab-controls').hidden = false;
  }
})();
