# 试用网关（Cloudflare Worker）

把真正的 API Key 藏在 Cloudflare 上，朋友只拿到你签发的试用 token。

## 为什么可以零改代码

本项目用 `google-genai` 调用服务商，我确认过它 1.75.0 的实现：

- key 走请求头 `x-goog-api-key`
- 请求地址是 `{base_url}/{api_version}/models/{model}:{method}`

而这两项都来自 `.env`，所以把 `GEMINI_BASE_URL` 指向 Worker 就够了，应用代码一行都不用动。

## 部署

```powershell
cd worker
npm install
npx wrangler login
npx wrangler secret put LK888_KEY       # 粘贴真正的服务商 key
npx wrangler secret put TRIAL_TOKENS    # 粘贴试用 token 列表，逗号分隔
npm run deploy
```

部署成功会打印一个地址，形如 `https://student-ai-gateway.<你的子域>.workers.dev`。

## 签发和撤销 token

token 可以是任意随机串，建议这样生成：

```powershell
python -c "import secrets; print('trial-' + secrets.token_urlsafe(16))"
```

- **加人**：重新执行 `wrangler secret put TRIAL_TOKENS`，把新 token 追加进逗号分隔的列表
- **踢人**：同上，只删掉他那一条，其他人不受影响
- **全部作废**：写入空值

给每个朋友单独一个 token，出问题只停掉一个人的。

## 验证部署

```powershell
curl https://<你的地址>/healthz
```

返回 `{"ok":true,"service":"student-ai-gateway","model":"gem-3.8-flash"}` 就说明活着。这个接口不需要 token。

## 查看日志

```powershell
npm run tail
```

能看到上游返回的状态码。日志**不记录** prompt 内容，也不记录任何密钥。

## 自带的保护

| 保护 | 行为 |
| --- | --- |
| 模型白名单 | 只放行 `gem-3.8-flash`，其它模型直接 400 |
| 方法白名单 | 只放行 `generateContent`，不转发流式请求 |
| 请求体上限 | 超过 256 KB 返回 413 |
| 单次回答上限 | 强制 `maxOutputTokens ≤ 2048`，防一次问出天价 |
| 上游超时 | 60 秒，超时返回 502 而不是一直挂着 |
| 错误脱敏 | 上游报错原文只进日志，返回给调用方的是通用错误 |
| token 比较 | 固定时间比较，长度不同直接拒绝 |

## 本地测试

```powershell
cd worker
node --test
```

20 个用例，不需要联网，也不需要先装 wrangler。

## 这套方案的边界

- 它隐藏的是**你的真 key**，不是"免费额度"。朋友拿到试用 token 后，仍然可以绕过应用直接调你的网关，消耗的是你的账。要按人限额，需要在 `src/index.js` 的 `handle` 里接 KV 或 Durable Object 做计数。
- 免费额度对小范围试用通常够用，具体以 Cloudflare 官网为准。
- 朋友本地的 PDF、向量和问答记录都不经过 Worker，只在你朋友的机器上。

## 排错

| 现象 | 原因 |
| --- | --- |
| 应用报"回答服务暂时不可用" | token 错、token 已撤销，或 Worker 没配 `LK888_KEY`；先 `curl /healthz` 再 `npm run tail` |
| 401 invalid trial token | `.env` 里的 `GEMINI_API_KEY` 和 `TRIAL_TOKENS` 对不上 |
| 400 unsupported model | 客户端 `GEMINI_MODEL` 和 Worker 的 `ALLOWED_MODEL` 不一致 |
| 502 upstream error | 服务商侧问题，看 `wrangler tail` 里的状态码 |
