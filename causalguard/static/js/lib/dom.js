// Small DOM and formatting helpers shared by every page.

const SVG_NS = "http://www.w3.org/2000/svg";

/** Create an element. Text children are inserted as text, never as HTML. */
export function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  setAttrs(el, attrs);
  append(el, children);
  return el;
}

/** Create an SVG element. */
export function s(tag, attrs = {}, ...children) {
  const el = document.createElementNS(SVG_NS, tag);
  setAttrs(el, attrs);
  append(el, children);
  return el;
}

function setAttrs(el, attrs) {
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") el.setAttribute("class", value);
    else if (key === "text") el.textContent = value;
    else if (key === "dataset") Object.assign(el.dataset, value);
    else if (key.startsWith("on") && typeof value === "function") el.addEventListener(key.slice(2), value);
    else if (value === true) el.setAttribute(key, "");
    else el.setAttribute(key, String(value));
  }
}

function append(el, children) {
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    el.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
}

export function clear(el) {
  while (el.firstChild) el.removeChild(el.firstChild);
  return el;
}

export function show(el, visible = true) {
  if (el) el.hidden = !visible;
}

/** Read the JSON data block a template embedded in the page. */
export function pageData(id = "page-data") {
  const node = document.getElementById(id);
  return node ? JSON.parse(node.textContent) : {};
}

// ------------------------------------------------------------------ icons
const ICONS = {
  flag: "M4 14V2.5M4 3h7.2l-1.4 2.6L11.2 8.2H4",
  check: "M3.5 8.4l3 3 6-6.4",
  cross: "M4 4l8 8M12 4l-8 8",
  link: "M6.6 9.4a3 3 0 004.2 0l2-2a3 3 0 00-4.2-4.2l-.6.6M9.4 6.6a3 3 0 00-4.2 0l-2 2a3 3 0 004.2 4.2l.6-.6",
  download: "M8 2.5v8M4.8 7.6L8 10.8l3.2-3.2M3 13.5h10",
  refresh: "M13 3.5v3.2H9.8M3 12.5V9.3h3.2M12.6 6.7A5 5 0 004 5.2M3.4 9.3A5 5 0 0012 10.8",
  trash: "M3 4.5h10M6.5 4.5V3h3v1.5M4.5 4.5l.6 8.5h5.8l.6-8.5",
  dice: "M3 3h10v10H3zM5.6 5.6h.01M10.4 5.6h.01M8 8h.01M5.6 10.4h.01M10.4 10.4h.01",
};

export function icon(name) {
  return s("svg", { viewBox: "0 0 16 16", "aria-hidden": "true", focusable: "false" },
    s("path", { d: ICONS[name], fill: "none", stroke: "currentColor", "stroke-width": name === "dice" ? 1.6 : 1.8,
      "stroke-linecap": "round", "stroke-linejoin": "round" }));
}

// ------------------------------------------------------------------ numbers
const MINUS = "−";

export function num(value, digits = 3) {
  if (value === null || value === undefined || Number.isNaN(value)) return "n/a";
  const text = Math.abs(value).toFixed(digits);
  return (value < 0 && Number(text) !== 0 ? MINUS : "") + text;
}

export function signed(value, digits = 3) {
  if (value === null || value === undefined || Number.isNaN(value)) return "n/a";
  const text = Math.abs(value).toFixed(digits);
  if (Number(text) === 0) return text;
  return (value < 0 ? MINUS : "+") + text;
}

export function pct(value, digits = 1) {
  if (value === null || value === undefined || Number.isNaN(value)) return "n/a";
  return (value * 100).toFixed(digits) + "%";
}

export function int(value) {
  if (value === null || value === undefined) return "n/a";
  return Math.round(value).toLocaleString("en-US");
}

export function range(low, high, digits = 3, formatter = num) {
  if (low === null || low === undefined || high === null || high === undefined) return "n/a";
  return `${formatter(low, digits)} to ${formatter(high, digits)}`;
}

/** Digits needed so a quantity of this size shows three significant figures. */
export function digitsFor(value) {
  const size = Math.abs(value);
  if (!size || size >= 0.1) return 3;
  return Math.min(6, 2 + Math.ceil(-Math.log10(size)));
}

export function when(iso) {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString(undefined, { day: "numeric", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit" });
}

export function duration(ms) {
  if (ms === null || ms === undefined) return "";
  return ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(1)} s`;
}

export function plural(count, one, many = one + "s") {
  return `${int(count)} ${count === 1 ? one : many}`;
}
