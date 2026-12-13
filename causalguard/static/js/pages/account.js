// Account settings: name, password, deletion.
import { api } from "../lib/api.js";
import { busy, clearErrors, showErrors, values } from "../lib/forms.js";
import { toast } from "../lib/toast.js";

function wire(id, label, send, after) {
  const form = document.getElementById(id);
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    clearErrors(form);
    const done = busy(form.querySelector('button[type="submit"]'), label);
    try {
      await send(form);
      after(form);
      done();
    } catch (error) {
      done();
      showErrors(form, error.fields, error.message);
    }
  });
}

wire("profile-form", "Saving", (form) => {
  const name = values(form).name;
  if (name.length < 2) throw Object.assign(new Error(""), { fields: { name: "Enter your name." } });
  return api.patch("/api/account", { name });
}, () => toast("Name saved."));

wire("password-form", "Changing your password", (form) => {
  const current = form.elements.current_password.value;
  const next = form.elements.new_password.value;
  const fields = {};
  if (!current) fields.current_password = "Enter your current password.";
  if (next.length < 10) fields.new_password = "Use at least 10 characters.";
  if (Object.keys(fields).length) throw Object.assign(new Error(""), { fields });
  return api.post("/api/account/password", { current_password: current, new_password: next });
}, (form) => { form.reset(); toast("Password changed."); });

wire("delete-form", "Deleting your account", (form) => {
  const password = form.elements.password.value;
  if (!password) throw Object.assign(new Error(""), { fields: { password: "Type your password to confirm." } });
  return api.delete("/api/account", { password });
}, () => window.location.assign("/"));
