# 学习笔记汇总

学习笔记，用 VuePress 2 + vuepress-theme-hope 构建。

## 环境要求

- Node.js 20.19+ 或 22.12+（Vite 8 的要求）

## 常用命令

```bash
npm install          # 装依赖（首次或 package.json 变更后）
npm run docs:dev     # 本地开发，默认 http://localhost:8080/books/
npm run docs:build   # 构建静态站点，输出到 src/.vuepress/dist
npm run docs:clean-dev  # 清掉缓存再启动（改了主题配置、样式不生效时用）
```

## 写作约定

- **不同书的笔记存放在不同目录中。** 例如 `src/computer_network` 目录存放“计算机网络”笔记，`src/data_structure` 目录存放“数据结构”笔记
- **图片如何管理。**  存放在 `src/.vuepress/public/assets/{书名称}` 中，正文在插入图片时 `![alt](/assets/{书籍名}/{图片文件名})`
- **文章标题。** 每页的标题写在 frontmatter 的 `title` 里，正文不再写一级标题
- **参考文献。** 参考文献用脚注：正文写 `[^1]`，文末写 `[^1]: [题名](链接)`
- **navbar&sidebar。** 当添加了book、book 章节，需要修改 `src/.vuepress/navbar/index.ts` 和 `src/.vuepress/sidebar/index.ts`
- **vuepress frontmatter。** 可用的 icon：[地址](https://icon-sets.iconify.design/)；`title` 、`author` 是必须的，其他的可选，frontmatter 还能写什么，请自行查阅 vuepress 文档

```markdown
---
title: 章节名称
author:
icon:
comment: false
---
```
