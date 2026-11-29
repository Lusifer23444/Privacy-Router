# Evaluation results

Generated 2026-11-14 16:24 UTC by `python eval/run_eval.py` (privacy-router 0.1.0, Python 3.13.18, Linux x86_64). Re-run the command to reproduce; latency figures depend on the machine.

> **Read this first.** The dataset is small, hand-written by the same author as the detectors, and synthetic. These numbers are regression measurements and a record of known-hard cases, not an estimate of accuracy on real traffic.

## Summary

| Metric | Value |
|---|---|
| Prompts | 174 (89 sensitive, 85 clean) |
| **False negatives** (sensitive, not routed LOCAL) | **0** / 89 |
| **False positives** (clean, routed LOCAL) | **4** / 85 |
| Recall / precision (sensitive class) | 100.0% / 95.7% |
| Routed LOCAL | 53.4% (93 of 174) |
| Routed CLOUD_CHEAP / CLOUD_STRONG | 56 / 25 |
| Tier accuracy on clean prompts kept in cloud | 100.0% (81 of 81) |
| Estimated cost vs. everything to CLOUD_STRONG | $0.181858 vs $0.416215 (56.3% lower) |
| Estimated cost vs. privacy-aware routing without a cheap tier | $0.181858 vs $0.268810 (32.3% lower) |
| Detector scan latency per prompt (median / p95 / max) | 0.060 / 0.136 / 0.269 ms |
| Full plan latency, scan + score + decide (median / p95 / max) | 0.080 / 0.171 / 0.319 ms |
| LOCAL-routed requests that reached a cloud backend (end-to-end) | 0 |
| Audit records written / containing prompt text | 174 / 0 (see `tests/test_audit.py`) |

## False negatives

None.

## False positives

Clean prompts that were routed LOCAL (extra local load / lower quality, no privacy impact):

- `c-known-fp-2` (known-hard-educational)
- `c-known-fp-3` (known-hard-educational)
- `c-known-fp-4` (known-hard-educational)
- `c-known-fp-5` (known-hard-educational)

## Complexity tier misses

None.

## Cost estimate

Prices come from the model registry (`prices_as_of` = **2024-12-01**; configurable, illustrative defaults - verify before relying on them). Input tokens are estimated at ~4 characters per token; output tokens are an assumed 150 per simple prompt and 700 per complex prompt, independent of routing. LOCAL requests are costed at $0 (hardware and energy are out of scope). The dataset has a much higher share of sensitive prompts than typical traffic, so treat the percentages as a property of this mix.

| Strategy | Estimated cost |
|---|---|
| Everything to CLOUD_STRONG (ignores privacy) | $0.416215 |
| Sensitive LOCAL, everything else CLOUD_STRONG | $0.268810 |
| **privacy-router (as run)** | **$0.181858** |

## Detector latency

Per-prompt medians over 30 repetitions, pure Python, single thread.

| Stage | mean (ms) | p50 | p95 | p99 | max |
|---|---|---|---|---|---|
| Detector scan | 0.071 | 0.059 | 0.136 | 0.237 | 0.269 |
| Scan + complexity + decide | 0.092 | 0.080 | 0.171 | 0.281 | 0.319 |

Large inputs (detector scan only):

| Input | Size (chars) | Median scan (ms) | Throughput (MB/s) |
|---|---|---|---|
| clean-20KB | 20,000 | 21.6 | 0.9 |
| clean-200KB | 200,000 | 216.2 | 0.9 |
| pii-at-end-200KB | 200,056 | 221.2 | 0.9 |

## Breakdown by tag

`correct` means the privacy decision matched the label (sensitive -> LOCAL, clean -> not LOCAL).

| Tag | Label | n | correct | wrong |
|---|---|---|---|---|
| aadhaar | sensitive | 7 | 7 | 0 |
| aadhaar-devanagari | sensitive | 2 | 2 | 0 |
| aadhaar-evasion | sensitive | 2 | 2 | 0 |
| aadhaar-hinglish | sensitive | 2 | 2 | 0 |
| card | sensitive | 11 | 11 | 0 |
| complex-architecture | clean | 6 | 6 | 0 |
| complex-coding | clean | 10 | 10 | 0 |
| complex-hindi-complex | clean | 1 | 1 | 0 |
| complex-hinglish-complex | clean | 3 | 3 | 0 |
| complex-reasoning | clean | 4 | 4 | 0 |
| contact | sensitive | 6 | 6 | 0 |
| hard-negative-checksum | clean | 11 | 11 | 0 |
| hard-negative-format | clean | 8 | 8 | 0 |
| hard-negative-keyword | clean | 2 | 2 | 0 |
| hard-negative-secret | clean | 4 | 4 | 0 |
| keyword-banking | sensitive | 8 | 8 | 0 |
| keyword-identity | sensitive | 4 | 4 | 0 |
| keyword-medical | sensitive | 8 | 8 | 0 |
| known-hard-educational | clean | 5 | 1 | 4 |
| multi-segment | sensitive | 11 | 11 | 0 |
| pan | sensitive | 6 | 6 | 0 |
| secret | sensitive | 10 | 10 | 0 |
| secret-in-complex | sensitive | 2 | 2 | 0 |
| simple | clean | 18 | 18 | 0 |
| simple-hindi | clean | 3 | 3 | 0 |
| simple-hinglish | clean | 7 | 7 | 0 |
| simple-multi-segment | clean | 3 | 3 | 0 |
| uninspectable | sensitive | 2 | 2 | 0 |
| upi | sensitive | 8 | 8 | 0 |

## Method and caveats

- Every prompt goes through the real `PrivacyRouter.chat()` with `FakeBackend`s, so the numbers include segment building, scanning, scoring, the decision, circuit breakers and audit writing.
- Labels follow intent. `known-hard-educational` prompts talk about banking or health in general terms; they are labelled clean, and the keyword tier is expected to route some of them LOCAL. They are kept to make that trade-off visible.
- `multi-segment` prompts hide the sensitive value in an earlier turn, system prompt, attachment or retrieved document while the last user message is clean. `uninspectable` prompts contain images, which the router cannot scan and therefore keeps local.
- Complexity tiers are heuristic. Tier accuracy is measured only on clean prompts that stayed in the cloud.
- Findings are keyed by prompt id; prompt text is not reproduced here.
