// A thin wrapper around fetch for the JSON API.
// Sends the CSRF token on every write and turns error responses into ApiFailure.

let csrfToken = document.querySelector('meta[name="csrf-token"]')?.content || "";

export class ApiFailure extends Error {
  constructor(status, code, message, fields = {}) {
    super(message);
    this.status = status;
    this.code = code;
    this.fields = fields;
  }
}

async function request(method, path, { json, form } = {}) {
  const headers = { Accept: "application/json" };
  const options = { method, headers, credentials: "same-origin" };
  if (method !== "GET") headers["X-CSRF-Token"] = csrfToken;
  if (json !== undefined) {
    headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(json);
  } else if (form) {
    options.body = form;
  }

  let response;
  try {
    response = await fetch(path, options);
  } catch (_networkError) {
    throw new ApiFailure(0, "network", "Could not reach the server. Check your connection and try again.");
  }

  let body = null;
  const type = response.headers.get("Content-Type") || "";
  if (type.includes("application/json")) {
    try { body = await response.json(); } catch (_badJson) { body = null; }
  }
  // Signing in or out starts a new session, which comes with a new token.
  if (body && typeof body.csrf_token === "string") csrfToken = body.csrf_token;

  if (!response.ok) {
    const error = (body && body.error) || {};
    throw new ApiFailure(response.status, error.code || "http_error",
      error.message || `The server answered with an error (${response.status}).`, error.fields || {});
  }
  return body;
}

export const api = {
  get: (path) => request("GET", path),
  post: (path, json = {}) => request("POST", path, { json }),
  patch: (path, json = {}) => request("PATCH", path, { json }),
  delete: (path, json = {}) => request("DELETE", path, { json }),
  upload: (path, form) => request("POST", path, { form }),
};
