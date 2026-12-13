// The contact form.
import { api } from "../lib/api.js";
import { EMAIL_PATTERN, busy, clearErrors, showErrors, values } from "../lib/forms.js";

const form = document.getElementById("contact-form");
const sent = document.getElementById("contact-done");

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  clearErrors(form);
  const data = values(form);
  const errors = {};
  if (data.name.length < 2) errors.name = "Enter your name.";
  if (!EMAIL_PATTERN.test(data.email)) errors.email = "Enter an email address we can reply to.";
  if (!data.topic) errors.topic = "Choose what your message is about.";
  if (data.message.length < 20) errors.message = "Write at least 20 characters so we can help.";
  if (Object.keys(errors).length) { showErrors(form, errors); return; }

  const done = busy(form.querySelector('button[type="submit"]'), "Sending");
  try {
    await api.post("/api/contact", data);
    done();
    form.hidden = true;
    sent.hidden = false;
    sent.focus();
  } catch (error) {
    done();
    showErrors(form, error.fields, error.message);
  }
});

document.getElementById("contact-again").addEventListener("click", () => {
  form.elements.message.value = "";
  form.elements.topic.value = "";
  sent.hidden = true;
  form.hidden = false;
  form.elements.topic.focus();
});
