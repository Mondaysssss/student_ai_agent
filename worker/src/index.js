/**
 * Gemini-compatible reverse proxy for the course lecture RAG app.
 *
 * The app already sends its key as `x-goog-api-key` and builds request URLs as
 * `{base_url}/{api_version}/models/{model}:{method}`, so pointing
 * GEMINI_BASE_URL at this Worker is enough: no application code changes.
 *
 * What this Worker does:
 *   - swaps the caller's shared trial token for the real provider key
 *   - keeps the real key in Cloudflare secrets only (never in the repo, never local)
 *   - refuses models and methods the app does not use
 *   - caps output length and request size, and times the upstream request out
 *   - masks upstream error bodies so account details never reach the caller
 */

const UPSTREAM_BASE = "https://api.lk888.ai";
const DEFAULT_ALLOWED_MODEL = "gem-3.8-flash";
const MAX_BODY_BYTES = 256 * 1024;
const MAX_OUTPUT_TOKENS = 2048;
const UPSTREAM_TIMEOUT_MS = 60_000;

/** The only generation methods this app calls. Streaming is not used. */
const ALLOWED_METHODS = new Set(["generateContent"]);
const ALLOWED_VERSIONS = new Set(["v1", "v1beta"]);

const MODEL_PATH = /^\/(v1|v1beta)\/models\/([^/:]+):([A-Za-z]+)$/;

export default {
  async fetch(request, env) {
    return handle(request, env);
  },
};

/**
 * Route one request. `fetchImpl` is injectable so tests never touch the network.
 */
export async function handle(request, env, fetchImpl = fetch) {
  const url = new URL(request.url);

  if (request.method === "GET" && url.pathname === "/healthz") {
    return json({ ok: true, service: "student-ai-gateway", model: allowedModel(env) }, 200);
  }

  if (request.method !== "POST") {
    return fail(405, "method not allowed");
  }

  const match = MODEL_PATH.exec(url.pathname);
  if (!match) {
    return fail(404, "not found");
  }
  const [, version, model, method] = match;

  if (!ALLOWED_VERSIONS.has(version)) {
    return fail(400, "unsupported api version");
  }
  if (!ALLOWED_METHODS.has(method)) {
    return fail(400, "unsupported method");
  }
  if (model !== allowedModel(env)) {
    return fail(400, "unsupported model");
  }

  const secret = env.LK888_KEY;
  if (!secret) {
    console.error("LK888_KEY is not configured; refusing to proxy");
    return fail(500, "gateway is not configured");
  }

  const presented = readToken(request);
  if (!tokens(env).some((candidate) => constantTimeEquals(candidate, presented))) {
    return fail(401, "invalid trial token");
  }

  const raw = await request.text();
  if (new TextEncoder().encode(raw).length > MAX_BODY_BYTES) {
    return fail(413, "request too large");
  }

  let payload;
  try {
    payload = JSON.parse(raw);
  } catch {
    return fail(400, "invalid JSON body");
  }

  let upstream;
  try {
    upstream = await fetchImpl(`${UPSTREAM_BASE}/${version}/models/${model}:${method}`, {
      method: "POST",
      headers: { "content-type": "application/json", "x-goog-api-key": secret },
      body: JSON.stringify(clampOutput(payload)),
      signal: AbortSignal.timeout(UPSTREAM_TIMEOUT_MS),
    });
  } catch (error) {
    // Name only: an error message could carry the URL, and never the key.
    console.error("upstream request failed:", error && error.name);
    return fail(502, "upstream unreachable");
  }

  if (!upstream.ok) {
    // The upstream body may describe the account or the key; keep it in the log.
    console.error("upstream responded", upstream.status);
    return fail(502, "upstream error");
  }

  return new Response(upstream.body, {
    status: upstream.status,
    headers: { "content-type": upstream.headers.get("content-type") || "application/json" },
  });
}

function allowedModel(env) {
  return (env && env.ALLOWED_MODEL) || DEFAULT_ALLOWED_MODEL;
}

/** Split the comma separated TRIAL_TOKENS secret into usable entries. */
function tokens(env) {
  return String((env && env.TRIAL_TOKENS) || "")
    .split(",")
    .map((entry) => entry.trim())
    .filter(Boolean);
}

/** Accept the header the Google Gen AI SDK sends, plus a plain bearer token. */
function readToken(request) {
  const direct = request.headers.get("x-goog-api-key");
  if (direct && direct.trim()) {
    return direct.trim();
  }
  const authorization = request.headers.get("authorization") || "";
  const match = /^Bearer\s+(.+)$/i.exec(authorization.trim());
  return match ? match[1].trim() : "";
}

function constantTimeEquals(left, right) {
  if (!left || !right || left.length !== right.length) {
    return false;
  }
  let difference = 0;
  for (let index = 0; index < left.length; index += 1) {
    difference |= left.charCodeAt(index) ^ right.charCodeAt(index);
  }
  return difference === 0;
}

/**
 * Cap the answer length so one caller cannot spend an unbounded amount of quota.
 * The app never sets this field, so the default applies.
 */
function clampOutput(payload) {
  const body = payload && typeof payload === "object" && !Array.isArray(payload) ? payload : {};
  const config =
    body.generationConfig && typeof body.generationConfig === "object" ? body.generationConfig : {};
  const requested = Number(config.maxOutputTokens);
  config.maxOutputTokens =
    Number.isFinite(requested) && requested > 0
      ? Math.min(Math.trunc(requested), MAX_OUTPUT_TOKENS)
      : MAX_OUTPUT_TOKENS;
  body.generationConfig = config;
  return body;
}

function json(body, status) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json; charset=utf-8" },
  });
}

/** Error bodies carry a short reason and never echo the token or the key. */
function fail(status, message) {
  return json({ error: { code: status, message } }, status);
}
