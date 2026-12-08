/* global hexo */

'use strict';

const { join } = require('node:path');
const { buildCourse } = require('../course-src/photonic-eda/build.cjs');

hexo.extend.generator.register('photonic-eda', function () {
  const courseDir = join(this.base_dir, 'course-src', 'photonic-eda');
  const { pages, notices } = buildCourse(courseDir);
  for (const notice of notices) this.log.info(`[photonic-eda] ${notice}`);
  return pages.map(({ path, data }) => ({ path: `courses/photonic-eda/${path}`, data }));
});
