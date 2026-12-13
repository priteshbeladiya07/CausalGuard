// Runs on every page: the mobile menu and signing out.
import { api } from "../lib/api.js";
import { toast } from "../lib/toast.js";

const toggle = document.querySelector("[data-nav-toggle]");
const nav = document.getElementById("site-nav");
if (toggle && nav) {
  const setOpen = (open) => {
    nav.classList.toggle("is-open", open);
    toggle.setAttribute("aria-expanded", String(open));
    toggle.textContent = open ? "Close" : "Menu";
  };
  toggle.addEventListener("click", () => setOpen(!nav.classList.contains("is-open")));
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && nav.classList.contains("is-open")) {
      setOpen(false);
      toggle.focus();
    }
  });
}

const signOut = document.querySelector("[data-sign-out]");
if (signOut) {
  signOut.addEventListener("click", async () => {
    signOut.disabled = true;
    try {
      await api.post("/api/auth/logout");
      window.location.assign("/");
    } catch (error) {
      signOut.disabled = false;
      toast(error.message, "error");
    }
  });
}
