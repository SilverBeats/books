import { defineClientConfig } from "vuepress/client";

/**
 * 目录高亮跟随阅读位置。
 *
 * 主题原本靠 @vuepress/plugin-active-header-links 在滚动时改 URL 的 hash，
 * 再由路由的 scrollBehavior 滚回标题——这正是"滚动条自己乱跑"的根源，
 * 该插件已在 theme.ts 里关掉。这里接管"高亮"这一半功能：
 * 只改 DOM 上的 class，不碰 URL，也就不触发任何滚动。
 */

/** 视口顶部留出的余量：导航栏高度 + 一点呼吸空间 */
const OFFSET = 90;

const ITEM_SELECTOR = "#toc .vp-toc-item";
const LINK_SELECTOR = "#toc a.vp-toc-link";

function syncActiveToc(): void {
  const links = Array.from(document.querySelectorAll<HTMLAnchorElement>(LINK_SELECTOR));
  if (links.length === 0) return;

  // 找出最后一个"已经滚到视口顶部之上"的标题
  let current: HTMLAnchorElement | undefined;

  for (const link of links) {
    const id = decodeURIComponent(link.hash.replace(/^#/, ""));
    const heading = id ? document.getElementById(id) : null;
    if (!heading) continue;

    if (heading.getBoundingClientRect().top - OFFSET <= 0) current = link;
    else break;
  }

  for (const item of document.querySelectorAll(ITEM_SELECTOR)) {
    item.classList.remove("active");
  }

  const activeItem = current?.closest(ITEM_SELECTOR);
  if (activeItem) activeItem.classList.add("active");
}

export default defineClientConfig({
  enhance({ router }) {
    if (__VUEPRESS_SSR__) return;

    let ticking = false;

    const onScroll = (): void => {
      if (ticking) return;
      ticking = true;
      requestAnimationFrame(() => {
        ticking = false;
        syncActiveToc();
      });
    };

    window.addEventListener("scroll", onScroll, { passive: true });

    // 换页后重新算一次（此时目录 DOM 是新的）
    router.afterEach(() => {
      requestAnimationFrame(() => requestAnimationFrame(syncActiveToc));
    });
  },
});
