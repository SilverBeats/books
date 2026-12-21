import { hopeTheme } from "vuepress-theme-hope";

import { zhNavbar } from "./navbar/index.js";
import { zhSidebar } from "./sidebar/index.js";

export default hopeTheme({
  hostname: "https://silverbeats.github.io",

  author: {
    name: "silverbeats",
    url: "https://github.com/silverbeats",
  },

  logo: "/logo.svg",

  repo: "silverbeats/books",

  // 文档在仓库中的位置，决定"在 GitHub 上编辑此页"的链接路径
  docsRepo: "silverbeats/books",
  docsBranch: "main",
  docsDir: "src",

  locales: {
    "/": {
      // navbar
      navbar: zhNavbar,

      // sidebar
      sidebar: zhSidebar,

      footer: "内容持续更新中 · 欢迎在 GitHub 上提 Issue 纠错",
      displayFooter: true,

      // page meta
      metaLocales: {
        editLink: "在 GitHub 上编辑此页",
      },
    },
  },

  markdown: {
    align: true,
    attrs: true,
    codeTabs: true,
    component: true,
    demo: true,
    figure: true,
    imgLazyload: true,
    imgSize: true,
    // GFM 警告
    gfm: true,
    include: true,
    // 提示容器
    hint: true,
    // 可以使用 ::: steps
    steps: true,
    // 可使用 == 进行高亮
    mark: true,
    // 思维导图 npm i -D markmap-lib markmap-toolbar markmap-view
    markmap: true,
    // Mermaid 流程图（需要安装 mermaid 包）
    mermaid: true,
    stylize: [
      {
        matcher: "重点",
        // oxlint-disable-next-line typescript/consistent-return
        replacer: ({ tag }) => {
          if (tag === "em") {
            return {
              tag: "Badge",
              attrs: { type: "tip" },
              content: "重点",
            };
          }
        },
      },
    ],
    sub: true,
    sup: true,
    tabs: true,
    tasklist: true,
    vPre: true,
    // KaTeX 渲染公式
    math: {
      type: "katex",
      copy: true,
      mhchem: true
    },
  },

  plugins: {
    // 关闭"滚动时自动把 URL 同步成当前小节的 hash"。
    // 该插件每次跨过一个小标题就 router.replace 一次 hash，
    // 触发路由的 scrollBehavior 平滑滚回该标题，阅读时页面会自己上下跳。
    activeHeaderLinks: false,

    components: {
      components: ["Badge", "VPCard"],
    },

    icon: {
      prefix: "fa6-solid:",
    },

    // 站内搜索：需先安装依赖
    // npm install -D @vuepress/plugin-search
    // 然后在下面开启：
    search: true,

    // 评论（Giscus）：需先在 GitHub 仓库开启 Discussions，再填入 repoId / categoryId
    comment: {
      provider: "Giscus",
      repo: "silverbeats/books",
      repoId: "R_kgDOWG_iWA",
      category: "Q&A",
      categoryId: "DIC_kwDOWG_iWM4DMu50",
    },

    // PWA：需先安装 @vuepress/plugin-pwa
    // pwa: {
    //   favicon: "/favicon.ico",
    //   cacheHTML: true,
    //   cacheImage: true,
    //   appendBase: true,
    //   apple: {
    //     icon: "/assets/icon/apple-icon-152.png",
    //     statusBarColor: "black",
    //   },
    //   msTile: {
    //     image: "/assets/icon/ms-icon-144.png",
    //     color: "#ffffff",
    //   },
    //   manifest: {
    //     icons: [
    //       {
    //         src: "/assets/icon/chrome-mask-512.png",
    //         sizes: "512x512",
    //         purpose: "maskable",
    //         type: "image/png",
    //       },
    //       {
    //         src: "/assets/icon/chrome-192.png",
    //         sizes: "192x192",
    //         type: "image/png",
    //       },
    //     ],
    //   },
    // },
  },
});
