// Sign in and create account.
import { api } from "../lib/api.js";
import { pageData } from "../lib/dom.js";
import { EMAIL_PATTERN, busy, clearErrors, showErrors, values } from "../lib/forms.js";

const { mode, next } = pageData();
const form = document.getElementById("auth-form");
const creating = mode === "create-account";

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  clearErrors(form);
  const data = values(form);
  data.password = form.elements.password.value;      // passwords are sent exactly as typed
  const errors = {};
  if (creating && data.name.length < 2) errors.name = "Enter your name.";
  if (!EMAIL_PATTERN.test(data.email)) errors.email = "Enter an email address like name@example.com.";
  if (creating && data.password.length < 10) errors.password = "Use at least 10 characters.";
  if (!creating && !data.password) errors.password = "Enter your password.";
  if (Object.keys(errors).length) { showErrors(form, errors); return; }

  const done = busy(form.querySelector('button[type="submit"]'), creating ? "Creating your account" : "Signing in");
  try {
    await api.post(creating ? "/api/auth/register" : "/api/auth/login", data);
    window.location.assign(next || "/runs");
  } catch (error) {
    done();
    showErrors(form, error.fields, error.message);
    if (!Object.keys(error.fields || {}).length) form.elements.password.focus();
  }
});
