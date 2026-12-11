import { sidebar } from "vuepress-theme-hope";
import { infer_accelerate_sidebar } from "./infer_accelerate.js";
import { speculative_decoding_sidebar } from "./speculative_decoding.js"
export const zhSidebar = sidebar({
  "/infer_accelerate/": infer_accelerate_sidebar,
  "/speculative_decoding": speculative_decoding_sidebar
});
