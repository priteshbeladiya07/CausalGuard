// Brief confirmations and errors, announced to screen readers through the live region.
import { h } from "./dom.js";

export function toast(message, kind = "info", timeout = 5000) {
  const region = document.getElementById("toasts");
  if (!region) return;
  const close = h("button", { type: "button", "aria-label": "Dismiss" }, "×");
  const node = h("div", { class: `toast${kind === "error" ? " toast--error" : ""}` }, h("span", {}, message), close);
  const remove = () => node.remove();
  close.addEventListener("click", remove);
  region.append(node);
  if (timeout) setTimeout(remove, kind === "error" ? timeout * 1.6 : timeout);
}
