// Form plumbing: field errors, busy buttons, and reading values.
import { h } from "./dom.js";

/** Show one message under its field and mark the field invalid. */
export function setFieldError(form, name, message) {
  const field = form.querySelector(`[data-field="${name}"]`);
  if (!field) return false;
  const error = field.querySelector(".field__error");
  const control = field.querySelector("input, select, textarea");
  field.classList.toggle("field--invalid", Boolean(message));
  if (error) {
    error.textContent = message || "";
    error.hidden = !message;
  }
  if (control) {
    // Tie the message to the control so a screen reader announces it with the field.
    if (error && !error.id) error.id = `error-${form.id || "form"}-${name}`;
    if (control.dataset.describedBy === undefined) control.dataset.describedBy = control.getAttribute("aria-describedby") || "";
    const described = [control.dataset.describedBy, message && error ? error.id : ""].filter(Boolean).join(" ");
    if (described) control.setAttribute("aria-describedby", described);
    else control.removeAttribute("aria-describedby");
    if (message) control.setAttribute("aria-invalid", "true");
    else control.removeAttribute("aria-invalid");
  }
  return true;
}

export function clearErrors(form) {
  form.querySelectorAll("[data-field]").forEach((field) => setFieldError(form, field.dataset.field, ""));
  const summary = form.querySelector("[data-form-error]");
  if (summary) summary.hidden = true;
}

/**
 * Show server-side or client-side errors. Returns the first invalid control so the caller can focus it.
 * Messages for fields that are not on the form go into the summary.
 */
export function showErrors(form, fields = {}, message = "") {
  clearErrors(form);
  const orphans = [];
  let first = null;
  for (const [name, text] of Object.entries(fields)) {
    if (setFieldError(form, name, text)) {
      const field = form.querySelector(`[data-field="${name}"]`);
      const details = field.closest("details");
      if (details) details.open = true;
      first = first || field.querySelector("input, select, textarea");
    } else {
      orphans.push(text);
    }
  }
  const summary = form.querySelector("[data-form-error]");
  const text = [message && !Object.keys(fields).length ? message : "", ...orphans].filter(Boolean).join(" ");
  if (summary && (text || first)) {
    summary.textContent = text || message || "Some fields need attention.";
    summary.hidden = false;
  }
  if (first) first.focus();
  else if (summary && !summary.hidden) summary.focus?.();
  return first;
}

/** Put a button into its working state; returns a function that restores it. */
export function busy(button, label) {
  const original = Array.from(button.childNodes);
  button.disabled = true;
  button.setAttribute("aria-busy", "true");
  button.replaceChildren(h("span", { class: "spinner", "aria-hidden": "true" }), document.createTextNode(label));
  return () => {
    button.disabled = false;
    button.removeAttribute("aria-busy");
    button.replaceChildren(...original);
  };
}

export function values(form) {
  const out = {};
  for (const [key, value] of new FormData(form).entries()) {
    if (typeof value === "string") out[key] = value.trim();
  }
  return out;
}

export const EMAIL_PATTERN = /^[^@\s]+@[^@\s]+\.[^@\s]{2,}$/;
