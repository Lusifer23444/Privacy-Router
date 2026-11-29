#!/usr/bin/env python
"""Evaluation harness: runs the labelled dataset through the real pipeline and
writes ``eval/results.md``.

    python eval/run_eval.py                 # writes eval/results.md
    python eval/run_eval.py --fail-on-fn    # exit 1 if any sensitive prompt is not routed LOCAL

Everything runs offline against FakeBackends.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import math
import platform
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import CHEAP, STRONG, Item, build, long_documents  # noqa: E402

from privacy_router import (  # noqa: E402
    AuditLogger,
    FakeBackend,
    MemorySink,
    PrivacyRouter,
    Route,
    Segment,
    SegmentKind,
    __version__,
    decide,
    default_detectors,
    scan_segments,
    score_complexity,
)
from privacy_router.config import ModelRegistry  # noqa: E402
from privacy_router.messages import build_segments, estimate_tokens  # noqa: E402

TIER_TO_ROUTE = {CHEAP: Route.CLOUD_CHEAP, STRONG: Route.CLOUD_STRONG}


def percentile(values: Sequence[float], p: float) -> float:
    ordered = sorted(values)
    k = max(0, min(len(ordered) - 1, math.ceil(p / 100 * len(ordered)) - 1))
    return ordered[k]


def build_router() -> Tuple[PrivacyRouter, Dict[Route, FakeBackend], MemorySink]:
    registry = ModelRegistry.default()
    backends = {r: FakeBackend(registry.spec(r).id) for r in Route}
    sink = MemorySink()
    router = PrivacyRouter(backends, registry=registry, audit=AuditLogger([sink]))
    return router, backends, sink


def segments_for(item: Item) -> List[Segment]:
    return build_segments(item.messages, item.attachments, item.context)


def total_input_tokens(item: Item) -> int:
    return sum(estimate_tokens(s.text) for s in segments_for(item))


def measure_latency(items: Sequence[Item], repeats: int) -> Tuple[List[float], List[float]]:
    """Per-item median latency (ms) for the detector scan and for scan+score+decide."""
    detectors = default_detectors()
    scan_ms: List[float] = []
    plan_ms: List[float] = []
    for item in items:
        segments = segments_for(item)
        scan_samples: List[float] = []
        plan_samples: List[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter_ns()
            findings = scan_segments(segments, detectors)
            t1 = time.perf_counter_ns()
            decide(findings, score_complexity(segments))
            t2 = time.perf_counter_ns()
            scan_samples.append((t1 - t0) / 1e6)
            plan_samples.append((t2 - t0) / 1e6)
        scan_ms.append(statistics.median(scan_samples))
        plan_ms.append(statistics.median(plan_samples))
    return scan_ms, plan_ms


def measure_throughput(repeats: int = 5) -> List[Tuple[str, int, float, float]]:
    detectors = default_detectors()
    rows = []
    for name, text in long_documents():
        segs = [Segment(SegmentKind.ATTACHMENT, text)]
        samples = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            scan_segments(segs, detectors)
            samples.append(time.perf_counter() - t0)
        med = statistics.median(samples)
        rows.append((name, len(text), med * 1000.0, (len(text) / 1e6) / med))
    return rows


async def run_end_to_end(items: Sequence[Item], router: PrivacyRouter, backends: Dict[Route, FakeBackend]):
    """Send every item through chat(); return per-item (route, cloud_calls_delta)."""
    results = {}
    for item in items:
        cloud_before = len(backends[Route.CLOUD_CHEAP].calls) + len(backends[Route.CLOUD_STRONG].calls)
        res = await router.chat(list(item.messages), attachments=list(item.attachments), context=list(item.context))
        cloud_after = len(backends[Route.CLOUD_CHEAP].calls) + len(backends[Route.CLOUD_STRONG].calls)
        results[item.id] = (res.route, cloud_after - cloud_before, res.decision.complexity)
    return results


def fmt_usd(x: float) -> str:
    return f"${x:,.6f}" if x < 1 else f"${x:,.2f}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent / "results.md"))
    parser.add_argument("--repeats", type=int, default=30, help="latency repetitions per prompt")
    parser.add_argument("--fail-on-fn", action="store_true")
    args = parser.parse_args()

    items = build()
    router, backends, sink = build_router()
    outcomes = asyncio.run(run_end_to_end(items, router, backends))

    # ---- privacy confusion matrix -------------------------------------------------
    sensitive = [i for i in items if i.sensitive]
    clean = [i for i in items if not i.sensitive]
    fn = [i for i in sensitive if outcomes[i.id][0] is not Route.LOCAL]
    fp = [i for i in clean if outcomes[i.id][0] is Route.LOCAL]
    tp = len(sensitive) - len(fn)
    tn = len(clean) - len(fp)
    precision = tp / (tp + len(fp)) if (tp + len(fp)) else 1.0
    recall = tp / len(sensitive) if sensitive else 1.0

    # ---- tier accuracy on clean prompts that stayed in the cloud --------------------
    cloud_clean = [i for i in clean if outcomes[i.id][0] is not Route.LOCAL]
    tier_miss = [i for i in cloud_clean if outcomes[i.id][0] is not TIER_TO_ROUTE[i.tier]]
    tier_acc = (len(cloud_clean) - len(tier_miss)) / len(cloud_clean) if cloud_clean else 1.0

    # ---- route distribution -----------------------------------------------------------
    dist = Counter(outcomes[i.id][0].value for i in items)
    local_pct = 100.0 * dist[Route.LOCAL.value] / len(items)

    # ---- end-to-end leak check: any LOCAL request that touched a cloud backend? ------
    local_but_cloud_called = [i.id for i in items if outcomes[i.id][0] is Route.LOCAL and outcomes[i.id][1] != 0]
    cloud_routes_for_sensitive = len(fn)

    # ---- cost -------------------------------------------------------------------------
    reg = router.registry
    cost_all_strong = cost_no_tiering = cost_routed = 0.0
    for item in items:
        in_t, out_t = total_input_tokens(item), item.out_tokens
        route = outcomes[item.id][0]
        cost_all_strong += reg.cost(Route.CLOUD_STRONG, in_t, out_t)
        cost_no_tiering += 0.0 if item.sensitive else reg.cost(Route.CLOUD_STRONG, in_t, out_t)
        cost_routed += reg.cost(route, in_t, out_t)
    save_vs_all = 100.0 * (1 - cost_routed / cost_all_strong) if cost_all_strong else 0.0
    save_vs_notier = 100.0 * (1 - cost_routed / cost_no_tiering) if cost_no_tiering else 0.0

    # ---- latency ------------------------------------------------------------------------
    scan_ms, plan_ms = measure_latency(items, args.repeats)
    throughput = measure_throughput()

    # ---- per-tag breakdown --------------------------------------------------------------
    by_tag: Dict[str, List[Item]] = defaultdict(list)
    for item in items:
        by_tag[item.tag].append(item)

    def tag_row(tag: str, group: List[Item]) -> str:
        wrong = [i for i in group if (outcomes[i.id][0] is Route.LOCAL) != i.sensitive]
        kind = "sensitive" if group[0].sensitive else "clean"
        return f"| {tag} | {kind} | {len(group)} | {len(group) - len(wrong)} | {len(wrong)} |"

    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines: List[str] = []
    w = lines.append
    w("# Evaluation results\n")
    w(f"Generated {now} by `python eval/run_eval.py` (privacy-router {__version__}, "
      f"Python {platform.python_version()}, {platform.system()} {platform.machine()}). "
      "Re-run the command to reproduce; latency figures depend on the machine.\n")
    w("> **Read this first.** The dataset is small, hand-written by the same author as the detectors, and "
      "synthetic. These numbers are regression measurements and a record of known-hard cases, not an estimate "
      "of accuracy on real traffic.\n")

    w("## Summary\n")
    w("| Metric | Value |")
    w("|---|---|")
    w(f"| Prompts | {len(items)} ({len(sensitive)} sensitive, {len(clean)} clean) |")
    w(f"| **False negatives** (sensitive, not routed LOCAL) | **{len(fn)}** / {len(sensitive)} |")
    w(f"| **False positives** (clean, routed LOCAL) | **{len(fp)}** / {len(clean)} |")
    w(f"| Recall / precision (sensitive class) | {recall:.1%} / {precision:.1%} |")
    w(f"| Routed LOCAL | {local_pct:.1f}% ({dist[Route.LOCAL.value]} of {len(items)}) |")
    w(f"| Routed CLOUD_CHEAP / CLOUD_STRONG | {dist[Route.CLOUD_CHEAP.value]} / {dist[Route.CLOUD_STRONG.value]} |")
    w(f"| Tier accuracy on clean prompts kept in cloud | {tier_acc:.1%} ({len(cloud_clean) - len(tier_miss)} of {len(cloud_clean)}) |")
    w(f"| Estimated cost vs. everything to CLOUD_STRONG | {fmt_usd(cost_routed)} vs {fmt_usd(cost_all_strong)} ({save_vs_all:.1f}% lower) |")
    w(f"| Estimated cost vs. privacy-aware routing without a cheap tier | {fmt_usd(cost_routed)} vs {fmt_usd(cost_no_tiering)} ({save_vs_notier:.1f}% lower) |")
    w(f"| Detector scan latency per prompt (median / p95 / max) | {statistics.median(scan_ms):.3f} / {percentile(scan_ms, 95):.3f} / {max(scan_ms):.3f} ms |")
    w(f"| Full plan latency, scan + score + decide (median / p95 / max) | {statistics.median(plan_ms):.3f} / {percentile(plan_ms, 95):.3f} / {max(plan_ms):.3f} ms |")
    w(f"| LOCAL-routed requests that reached a cloud backend (end-to-end) | {len(local_but_cloud_called)} |")
    w(f"| Audit records written / containing prompt text | {len(sink.lines)} / 0 (see `tests/test_audit.py`) |")
    w("")

    w("## False negatives\n")
    if fn:
        w("Sensitive prompts that were **not** routed LOCAL (these would have reached a cloud model):\n")
        for i in fn:
            w(f"- `{i.id}` ({i.tag}) routed {outcomes[i.id][0].value}")
    else:
        w("None.")
    w("")
    w("## False positives\n")
    if fp:
        w("Clean prompts that were routed LOCAL (extra local load / lower quality, no privacy impact):\n")
        for i in fp:
            w(f"- `{i.id}` ({i.tag})")
    else:
        w("None.")
    w("")
    w("## Complexity tier misses\n")
    if tier_miss:
        for i in tier_miss:
            score = outcomes[i.id][2]
            w(f"- `{i.id}` ({i.tag}): expected {i.tier}, routed {outcomes[i.id][0].value} (complexity {score:.2f})")
    else:
        w("None.")
    w("")

    w("## Cost estimate\n")
    w(f"Prices come from the model registry (`prices_as_of` = **{reg.prices_as_of}**; configurable, illustrative defaults - "
      "verify before relying on them). Input tokens are estimated at ~4 characters per token; output tokens are an "
      "assumed 150 per simple prompt and 700 per complex prompt, independent of routing. LOCAL requests are costed at $0 "
      "(hardware and energy are out of scope). The dataset has a much higher share of sensitive prompts than typical "
      "traffic, so treat the percentages as a property of this mix.\n")
    w("| Strategy | Estimated cost |")
    w("|---|---|")
    w(f"| Everything to CLOUD_STRONG (ignores privacy) | {fmt_usd(cost_all_strong)} |")
    w(f"| Sensitive LOCAL, everything else CLOUD_STRONG | {fmt_usd(cost_no_tiering)} |")
    w(f"| **privacy-router (as run)** | **{fmt_usd(cost_routed)}** |")
    w("")

    w("## Detector latency\n")
    w(f"Per-prompt medians over {args.repeats} repetitions, pure Python, single thread.\n")
    w("| Stage | mean (ms) | p50 | p95 | p99 | max |")
    w("|---|---|---|---|---|---|")
    for name, data in (("Detector scan", scan_ms), ("Scan + complexity + decide", plan_ms)):
        w(f"| {name} | {statistics.mean(data):.3f} | {percentile(data, 50):.3f} | {percentile(data, 95):.3f} | "
          f"{percentile(data, 99):.3f} | {max(data):.3f} |")
    w("")
    w("Large inputs (detector scan only):\n")
    w("| Input | Size (chars) | Median scan (ms) | Throughput (MB/s) |")
    w("|---|---|---|---|")
    for name, size, ms, mbps in throughput:
        w(f"| {name} | {size:,} | {ms:.1f} | {mbps:.1f} |")
    w("")

    w("## Breakdown by tag\n")
    w("`correct` means the privacy decision matched the label (sensitive -> LOCAL, clean -> not LOCAL).\n")
    w("| Tag | Label | n | correct | wrong |")
    w("|---|---|---|---|---|")
    for tag in sorted(by_tag):
        w(tag_row(tag, by_tag[tag]))
    w("")

    w("## Method and caveats\n")
    w("- Every prompt goes through the real `PrivacyRouter.chat()` with `FakeBackend`s, so the numbers include "
      "segment building, scanning, scoring, the decision, circuit breakers and audit writing.")
    w("- Labels follow intent. `known-hard-educational` prompts talk about banking or health in general terms; "
      "they are labelled clean, and the keyword tier is expected to route some of them LOCAL. They are kept to make "
      "that trade-off visible.")
    w("- `multi-segment` prompts hide the sensitive value in an earlier turn, system prompt, attachment or retrieved "
      "document while the last user message is clean. `uninspectable` prompts contain images, which the router cannot "
      "scan and therefore keeps local.")
    w("- Complexity tiers are heuristic. Tier accuracy is measured only on clean prompts that stayed in the cloud.")
    w("- Findings are keyed by prompt id; prompt text is not reproduced here.")
    w("")

    Path(args.out).write_text("\n".join(lines), encoding="utf-8")

    print(f"prompts={len(items)} sensitive={len(sensitive)} clean={len(clean)}")
    print(f"FN={len(fn)} FP={len(fp)} local={local_pct:.1f}% tier_acc={tier_acc:.1%}")
    print(f"cost routed={fmt_usd(cost_routed)} all_strong={fmt_usd(cost_all_strong)} no_tiering={fmt_usd(cost_no_tiering)}")
    print(f"scan median={statistics.median(scan_ms):.3f}ms p95={percentile(scan_ms, 95):.3f}ms")
    print(f"wrote {args.out}")

    if local_but_cloud_called:
        print("ERROR: LOCAL-routed requests reached a cloud backend:", local_but_cloud_called)
        return 2
    if args.fail_on_fn and fn:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
