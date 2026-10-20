import assert from "node:assert/strict";
import test from "node:test";

import { handle } from "../src/index.js";

const REAL_KEY = "real-provider-key-do-not-leak";
const BASE_ENV = {
  LK888_KEY: REAL_KEY,
  TRIAL_TOKENS: "tok-alice, tok-bob",
  ALLOWED_MODEL: "gem-3.8-flash",
};
const MODEL_PATH = "/v1beta/models/gem-3.8-flash:generateContent";

const DEFAULT_BODY = JSON.stringify({
  contents: [{ parts: [{ text: "什么是线性回归？" }] }],
});

/**
 * Build a request for the Worker. `body: null` means "no body at all", because a
 * default parameter would otherwise re-add one and GET requests must not carry one.
 */
function makeRequest({
  method = "POST",
  path = MODEL_PATH,
  token = "tok-alice",
  authorization,
  body,
} = {}) {
  const headers = { "content-type": "application/json" };
  if (token) {
    headers["x-goog-api-key"] = token;
  }
  if (authorization) {
    headers.authorization = authorization;
  }
  const init = { method, headers };
  if (body !== null) {
    init.body = body ?? DEFAULT_BODY;
  }
  return new Request(`https://gateway.test${path}`, init);
}

/** A fake upstream that records calls, so no test ever reaches the network. */
function fakeFetch(responder) {
  const calls = [];
  const impl = async (url, init) => {
    calls.push({ url, init });
    if (responder) {
      return responder(url, init);
    }
    return new Response(JSON.stringify({ candidates: [] }), {
      status: 200,
      headers: { "content-type": "application/json" },
    });
  };
  impl.calls = calls;
  return impl;
}

async function readJson(response) {
  return JSON.parse(await response.text());
}

test("forwards an allowed request to the provider with the real key", async () => {
  const fetcher = fakeFetch();
  const response = await handle(makeRequest(), BASE_ENV, fetcher);

  assert.equal(response.status, 200);
  assert.equal(fetcher.calls.length, 1);
  assert.equal(
    fetcher.calls[0].url,
    "https://api.lk888.ai/v1beta/models/gem-3.8-flash:generateContent",
  );
  assert.equal(fetcher.calls[0].init.method, "POST");
  assert.equal(fetcher.calls[0].init.headers["x-goog-api-key"], REAL_KEY);
});

test("returns the upstream answer unchanged", async () => {
  const answer = { candidates: [{ content: { parts: [{ text: "拟合一条直线" }] } }] };
  const fetcher = fakeFetch(
    () =>
      new Response(JSON.stringify(answer), {
        status: 200,
        headers: { "content-type": "application/json" },
      }),
  );

  const response = await handle(makeRequest(), BASE_ENV, fetcher);
  assert.deepEqual(await readJson(response), answer);
});

test("accepts a plain bearer token as well as the SDK header", async () => {
  const fetcher = fakeFetch();
  const response = await handle(
    makeRequest({ token: null, authorization: "Bearer tok-bob" }),
    BASE_ENV,
    fetcher,
  );
  assert.equal(response.status, 200);
  assert.equal(fetcher.calls.length, 1);
});

test("rejects a request with no token", async () => {
  const fetcher = fakeFetch();
  const response = await handle(makeRequest({ token: null }), BASE_ENV, fetcher);

  assert.equal(response.status, 401);
  assert.equal(fetcher.calls.length, 0, "must not call upstream without a valid token");
});

test("rejects an unknown token", async () => {
  const fetcher = fakeFetch();
  const response = await handle(makeRequest({ token: "tok-mallory" }), BASE_ENV, fetcher);

  assert.equal(response.status, 401);
  assert.equal(fetcher.calls.length, 0);
});

test("rejects an empty TRIAL_TOKENS list", async () => {
  const fetcher = fakeFetch();
  const response = await handle(makeRequest(), { ...BASE_ENV, TRIAL_TOKENS: "" }, fetcher);

  assert.equal(response.status, 401);
  assert.equal(fetcher.calls.length, 0);
});

test("refuses a model the app does not use", async () => {
  const fetcher = fakeFetch();
  const response = await handle(
    makeRequest({ path: "/v1beta/models/gemini-2.0-flash:generateContent" }),
    BASE_ENV,
    fetcher,
  );

  assert.equal(response.status, 400);
  assert.equal(fetcher.calls.length, 0);
});

test("refuses a streaming call", async () => {
  const fetcher = fakeFetch();
  const response = await handle(
    makeRequest({ path: "/v1beta/models/gem-3.8-flash:streamGenerateContent" }),
    BASE_ENV,
    fetcher,
  );

  assert.equal(response.status, 400);
  assert.equal(fetcher.calls.length, 0);
});

test("refuses an unknown api version", async () => {
  const fetcher = fakeFetch();
  const response = await handle(
    makeRequest({ path: "/v2/models/gem-3.8-flash:generateContent" }),
    BASE_ENV,
    fetcher,
  );

  assert.equal(response.status, 404);
  assert.equal(fetcher.calls.length, 0);
});

test("answers health checks without a token", async () => {
  const response = await handle(
    makeRequest({ method: "GET", path: "/healthz", token: null, body: null }),
    BASE_ENV,
    fakeFetch(),
  );

  assert.equal(response.status, 200);
  assert.deepEqual(await readJson(response), {
    ok: true,
    service: "student-ai-gateway",
    model: "gem-3.8-flash",
  });
});

test("rejects non-POST traffic to the model path", async () => {
  const response = await handle(
    makeRequest({ method: "GET", body: null }),
    BASE_ENV,
    fakeFetch(),
  );
  assert.equal(response.status, 405);
});

test("rejects an oversized body before parsing it", async () => {
  const fetcher = fakeFetch();
  const response = await handle(
    makeRequest({ body: "a".repeat(300_000) }),
    BASE_ENV,
    fetcher,
  );

  assert.equal(response.status, 413);
  assert.equal(fetcher.calls.length, 0);
});

test("rejects a body that is not JSON", async () => {
  const fetcher = fakeFetch();
  const response = await handle(makeRequest({ body: "{not json" }), BASE_ENV, fetcher);

  assert.equal(response.status, 400);
  assert.equal(fetcher.calls.length, 0);
});

test("caps the output length so one caller cannot drain the quota", async () => {
  const fetcher = fakeFetch();
  const body = JSON.stringify({
    contents: [{ parts: [{ text: "长问题" }] }],
    generationConfig: { maxOutputTokens: 999_999 },
  });

  await handle(makeRequest({ body }), BASE_ENV, fetcher);

  const forwarded = JSON.parse(fetcher.calls[0].init.body);
  assert.equal(forwarded.generationConfig.maxOutputTokens, 2048);
});

test("applies the default output cap when the app sends none", async () => {
  const fetcher = fakeFetch();
  await handle(makeRequest(), BASE_ENV, fetcher);

  const forwarded = JSON.parse(fetcher.calls[0].init.body);
  assert.equal(forwarded.generationConfig.maxOutputTokens, 2048);
  assert.deepEqual(forwarded.contents, [{ parts: [{ text: "什么是线性回归？" }] }]);
});

test("keeps a smaller requested output cap", async () => {
  const fetcher = fakeFetch();
  const body = JSON.stringify({ generationConfig: { maxOutputTokens: 256 } });

  await handle(makeRequest({ body }), BASE_ENV, fetcher);

  assert.equal(JSON.parse(fetcher.calls[0].init.body).generationConfig.maxOutputTokens, 256);
});

test("masks an upstream failure instead of passing it through", async () => {
  const fetcher = fakeFetch(
    () =>
      new Response(JSON.stringify({ error: { message: `key ${REAL_KEY} is invalid` } }), {
        status: 400,
        headers: { "content-type": "application/json" },
      }),
  );

  const response = await handle(makeRequest(), BASE_ENV, fetcher);
  const body = await response.text();

  assert.equal(response.status, 502);
  assert.equal(body.includes(REAL_KEY), false);
  assert.equal(body.includes("invalid"), false);
});

test("reports an unreachable upstream as 502", async () => {
  const fetcher = fakeFetch(() => {
    throw new TypeError("network down");
  });

  const response = await handle(makeRequest(), BASE_ENV, fetcher);
  assert.equal(response.status, 502);
  assert.equal((await response.text()).includes(REAL_KEY), false);
});

test("refuses to run without the real key configured", async () => {
  const fetcher = fakeFetch();
  const response = await handle(makeRequest(), { TRIAL_TOKENS: "tok-alice" }, fetcher);

  assert.equal(response.status, 500);
  assert.equal(fetcher.calls.length, 0);
});

test("never leaks the real key or the presented token in any error body", async () => {
  const scenarios = [
    [{}, makeRequest({ token: null })],
    [{}, makeRequest({ token: "tok-mallory" })],
    [{ ...BASE_ENV, LK888_KEY: "" }, makeRequest()],
    [{ ...BASE_ENV, TRIAL_TOKENS: "" }, makeRequest()],
  ];

  for (const [env, request] of scenarios) {
    const response = await handle(request, env, fakeFetch());
    const body = await response.text();
    assert.equal(body.includes(REAL_KEY), false);
    assert.equal(body.includes("tok-alice"), false);
  }
});
