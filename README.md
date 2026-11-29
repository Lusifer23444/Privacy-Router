# privacy-router

A Python SDK and OpenAI-compatible HTTP proxy that decides, per request, where an AI call may go:

| Request | Route |
|---|---|
| Contains PII, financial data, secrets, medical/banking content, or anything it cannot inspect | `LOCAL` (e.g. Ollama). Nothing leaves the machine. |
| Clean and simple | `CLOUD_CHEAP` |
| Clean and complex (code, architecture, deep reasoning) | `CLOUD_STRONG` |

## How it works

```
messages + attachments + retrieved context
        │  every segment, not just the last message
        ▼
  normalize (digit scripts, zero-width chars)
        ▼
  detectors ──► findings        complexity scorer ──► score
        └────────────┬──────────────────┘
                     ▼
        decide(findings, complexity)      ← pure function, no I/O
                     ▼
   Decision(route, reasons, candidates)
                     ▼
   pipeline: circuit breakers → backend → zero-prompt audit record
```

Core engineering decisions:

- **Pure router.** `decide()` is `findings + complexity -> Decision`. It makes no network calls; backends never choose routes.
- **Fail closed.** Any finding, detector exception, scoring failure, or uninspectable content (images, unknown fields) routes `LOCAL`.
- **No cloud fallback for sensitive requests.** A sensitive decision has exactly one candidate, `LOCAL`. If it is down or its breaker is open, the call raises `LocalBackendUnavailable` (HTTP 503). Clean requests fall back between `CLOUD_CHEAP` and `CLOUD_STRONG` when a breaker is open.
- **Checksums before patterns.** Aadhaar must pass Verhoeff (spaced, hyphenated, Devanagari and full-width digits are normalised first); cards must pass Luhn (13-19 digits); PAN requires a valid holder-type letter; UPI IDs exclude mail-provider handles and anything with a dotted domain.
- **Secrets:** `sk-`, `ghp_`/`github_pat_`, `AIza`, `xoxb-`, `AKIA`, Bearer tokens, JWTs, private-key headers, credentials in URLs, plus `password = "..."` style assignments (placeholders like `os.environ[...]` are ignored).
- **Keyword tier** (English, Hinglish, Hindi) for banking and medical talk with no structured value. This is the main source of false positives, by design.
- **Zero prompt logging.** Audit records are built from an allowlist of fields; strings must match strict patterns or become `INVALID`. Exceptions carry no prompt text. `tests/test_audit.py` checks this with canary strings across success and failure paths.
- **Complexity** is a noisy-OR of heuristic signals (code fences, tracebacks, coding verbs, architecture terms, reasoning terms, length, Hindi/Hinglish technical phrases).

## Quickstart: SDK

```bash
pip install -e .            # or: pip install -r requirements.txt
```

```python
import asyncio
from privacy_router import PrivacyRouter, Settings

router = PrivacyRouter.from_settings(Settings.from_env())   # Ollama + OpenAI-compatible cloud

async def main():
    r = await router.chat([{"role": "user", "content": "What is the capital of France?"}])
    print(r.route, r.model, r.reasons, r.cost_usd)

    plan = router.plan([{"role": "user", "content": "my PAN is ..."}])   # dry run, no network
    print(plan.decision.route, plan.decision.reasons)

asyncio.run(main())
```

Try it offline with no models: `PRIVACY_ROUTER_FAKE=1`.

## Quickstart: HTTP service

```bash
cp .env.example .env        # set OLLAMA_BASE_URL, PRIVACY_ROUTER_CLOUD_BASE_URL, ...
privacy-router --port 8000  # or: uvicorn "privacy_router.server:app"
```

```bash
curl localhost:8000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Implement an LRU cache in Python"}]}'
# response header: x-privacy-router-route: CLOUD_STRONG
```

Point any OpenAI SDK at `http://localhost:8000/v1`. The client's `model` field is ignored. `stream: true` is buffered into a single chunk. `tools`, `functions`, `response_format` and `n>1` are rejected with 400 rather than silently dropped. `GET /healthz` reports breaker states. Set `PRIVACY_ROUTER_API_KEY` to require a bearer token.

`CloudKeyswapBackend` speaks the OpenAI chat format; leave `PRIVACY_ROUTER_CLOUD_API_KEY` empty when your key-swapper proxy injects credentials.

## Tests and evaluation

```bash
pip install -e ".[dev]"
pytest                                   # 259 tests
python eval/run_eval.py --fail-on-fn     # regenerates eval/results.md
```

Latest run (full report, per-tag breakdown and caveats in [`eval/results.md`](eval/results.md)):

| Metric | Value |
|---|---|
| Prompts | 174 (89 sensitive, 85 clean) |
| False negatives | 0 / 89 |
| False positives | 4 / 85 (all in the deliberately hard "educational" set) |
| Routed LOCAL | 53.4% (dataset is sensitive-heavy by construction) |
| Estimated cost vs. everything to `CLOUD_STRONG` | 56.3% lower |
| Estimated cost vs. privacy routing without a cheap tier | 32.3% lower |
| Detector scan latency (median / p95) | 0.071 / 0.210 ms per prompt |

## Limitations

- The dataset is small, synthetic, and written by the same author as the detectors. 0 false negatives here is a regression guard, not a guarantee on real traffic. Novel formats, names, addresses and free-text PII are not detected by the rule engine; add the optional Presidio adapter (`pip install "privacy-router[presidio]"`, plus a spaCy model) for broader coverage.
- Keyword rules over-route general questions about banking or health to `LOCAL`.
- Pure-Python scanning runs at roughly 0.9 MB/s; inputs over 50k characters are scanned in a worker thread, and the default cap is 1M characters.
- Prices are configurable illustrative defaults (`prices_as_of` in the registry); verify before relying on cost figures. Local inference is costed at $0.
- Images and other non-text content are treated as sensitive. No streaming passthrough, tool calls, or multi-choice output yet.

## License

MIT
