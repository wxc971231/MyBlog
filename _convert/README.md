# CSDN 文章转换器

`csdn_converter.py` 将本地 Markdown 整理为 Hexo 文章，生成 Front Matter，并把正文中的网络图片保存到博客图片目录。

## 在仓库根目录运行

```bash
python3 -m pip install -r _convert/requirements.txt
python3 _convert/csdn_converter.py '_convert/raw/文章.md' 'https://blog.csdn.net/用户名/article/details/文章编号'
```

默认把脚本所在的 Hexo 仓库作为输出根目录，也可传入 `--base-dir /path/to/hexo`。相对输入路径按当前目录解析。原文链接会写入文章的首发链接。

转换后的文章存入 `source/_posts/`，下载的图片存入 `source/img/<文章名>/`。转换时以输入文件名作为文章标题，同名输出会被覆盖。转换后请填写 Front Matter 的标签、分类和描述。

在 Windows 中可以用 `py -3` 代替 `python3`。更多示例见 [使用说明.md](使用说明.md)。
