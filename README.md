# LLM 推理手册

一份关于大模型推理加速的学习笔记，用 VuePress 2 + vuepress-theme-hope 构建。

## 环境要求

- Node.js 20.19+ 或 22.12+（Vite 8 的要求）
- **只使用 npm**，不要用 pnpm / yarn 安装依赖——项目里没有 `pnpm-lock.yaml`，唯一有效的 lockfile 是 `package-lock.json`

## 常用命令

```bash
npm install          # 装依赖（首次或 package.json 变更后）
npm run docs:dev     # 本地开发，默认 http://localhost:8080/llm_infer_book/
npm run docs:build   # 构建静态站点，输出到 src/.vuepress/dist
npm run docs:clean-dev  # 清掉缓存再启动（改了主题配置、样式不生效时用）
```

构建产物在 `src/.vuepress/dist`，部署时整个目录上传即可。注意站点 `base` 是 `/llm_infer_book/`，必须挂在同名子路径下，否则资源 404。

## 目录结构

```
src/
├── README.md                 首页
├── infer_accelerate/         正文
│   ├── README.md             前言
│   ├── ch01-background.md    第 1 章 背景（推理为什么慢）
│   └── ch02-quantization/    第 2 章 量化
├── .vuepress/
│   ├── config.ts             站点配置
│   ├── theme.ts              主题配置（navbar / sidebar 从这里引入）
│   ├── client.ts             客户端增强（目录高亮）
│   ├── navbar/ sidebar/      导航与侧边栏
│   ├── styles/               自定义样式
│   └── public/assets/        图片资源
```

新增页面时，除了 md 文件本身，还要在 `src/.vuepress/sidebar/index.ts` 和 `navbar/index.ts` 里登记，否则侧边栏不会出现入口。

## 写作约定

- 每页的标题写在 frontmatter 的 `title` 里，正文不再写一级标题
- 图片放 `src/.vuepress/public/assets/` 下，引用写 `/assets/...`（构建时自动加 `base` 前缀）
- 参考文献用脚注：正文写 `[^1]`，文末写 `[^1]: [题名](链接)`
