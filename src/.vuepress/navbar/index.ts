import { navbar } from "vuepress-theme-hope";
import { infer_accelerate_navbar } from "./infer_accelerate.js";
import { speculative_decoding_navbar } from "./speculative_decoding.js"

export const zhNavbar = navbar([
  { text: "首页", icon: "home", link: "" },
  infer_accelerate_navbar,
  speculative_decoding_navbar
]);