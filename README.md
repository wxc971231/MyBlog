# 云端fff的博客

本站使用 Hexo 7 与仓库内的 Fluid 主题（`themes/fluid/`）。博客文章位于 `source/_posts/`，《AI 从业者的光电行业技术指南》的章节源码位于 `course-src/photonic-eda/chapters/`。

## 本地构建和预览

```bash
npm ci
npm run build
npm run server
```

本地博客入口为 `http://localhost:4000/MyBlog/`，从导航栏的「光电电子书」进入课程。Hexo 将博客和课程一起写入 `public/` 供预览和部署使用。

## 迁移到 WSL

推送 `source` 分支后，在 WSL 的 Linux 文件系统中克隆到一个新目录，并使用 WSL 内的 Linux 版 Node.js 和 npm。

```bash
git clone --branch source git@github.com:wxc971231/MyBlog.git ~/Hexo
cd ~/Hexo
node -p process.platform
npm ci
npm run build
npm test
npm run check:ebook
npm run server
```

`node -p process.platform` 应输出 `linux`。构建所需的源码和主题均随仓库克隆，依赖与站点产物在 WSL 上重新生成。内部交接资料 `_handoff/` 和本地草稿 `_tmp/` 由 Git 忽略，需要时从原工作区单独复制。

## 电子书维护

在 `course-src/photonic-eda/course.json` 登记章节及发布状态。每章在 `chapters/chapter-XX/` 维护元数据、正文 HTML 和按需使用的图、测验与实验。其完整内容协议和工程说明见本地交付目录 `_handoff/photonic-eda-ebook/`。

```bash
npm test
npm run check:ebook
```

链接检查在构建后运行，默认读取 `public/` 和 `/MyBlog/`。也可传入另一构建目录与根路径，例如 `npm run check:ebook -- path/to/public /`。
