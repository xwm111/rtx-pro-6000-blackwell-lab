"""Recompute the headline figures from the published, time-aligned lane records."""

import json
import math
import re
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"


def load(name):
    return json.loads((RESULTS / name).read_text())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def near(a, b):
    return math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-8)


def main():
    waves = load("throughput.json")["waves"]
    expected = {f"{mode}-1k-{i}" for mode in ("off", "on") for i in (1, 2, 3)} | {
        "off-8k",
        "on-8k",
        "on-1k-2048",
    }
    check(
        len(waves) == len(expected) and {w["id"] for w in waves} == expected,
        "missing or duplicate wave",
    )
    for w in waves:
        rows = w["lanes"]
        check(sorted(r["lane"] for r in rows) == list(range(1, 9)), f"lanes: {w['id']}")
        check(w["context"] == 1048576 and w["slots"] == 8, "server shape")
        for r in rows:
            s, f, l, e = (r[k] for k in ("start_s", "first_s", "last_s", "end_s"))
            n = r["output_tokens"]
            check(
                s <= f < l <= e and n == w["output_budget"] and r["cached_tokens"] == 0,
                "cold workload",
            )
            check(
                near((n - 1) / (l - f), r["client_decode_tps"]), "client decode timing"
            )
            check(
                near(n / (e - s), r["end_to_end_tps"]) and near(f - s, r["ttft_s"]),
                "wall/TTFT timing",
            )
            check(
                min(r["server_decode_tps"], r["client_decode_tps"]) >= 150,
                "per-lane decode threshold",
            )
            if w["mode"] == "off":
                check(r["reasoning_tokens"] == 0, "reasoning-off control")
        overlap = min(r["last_s"] for r in rows) - max(r["first_s"] for r in rows)
        wall = sum(r["output_tokens"] for r in rows) / (
            max(r["end_s"] for r in rows) - min(r["start_s"] for r in rows)
        )
        check(
            overlap > 0
            and near(overlap, w["overlap_s"])
            and near(wall, w["wall_output_tps"]),
            "overlap/wall",
        )
        print(
            f"{w['id']:12} min decode {min(r['client_decode_tps'] for r in rows):6.1f}  "
            f"min E2E {min(r['end_to_end_tps'] for r in rows):6.1f}  aggregate E2E {wall:7.1f}  overlap {overlap:.2f}s"
        )
    for run in load("client-check.json"):
        result = run["result"]
        rows = result["lanes"]
        overlap = min(r["last_s"] for r in rows) - max(r["first_s"] for r in rows)
        check(near(max(0.0, overlap), result["overlap_s"]), "smoke test overlap")
        passed = (
            overlap > 0
            and len(rows) == 8
            and all(
                r["cached_tokens"] == 0
                and r["output_tokens"] == run["max_tokens"]
                and min(r["client_decode_tps"], r["server_decode_tps"]) >= 150
                for r in rows
            )
        )
        check(passed == result["cold_8x150"], "smoke test qualification")
    quality = load("quality.json")
    for q in quality:
        check(
            sorted(r["index"] for r in q["items"]) == list(range(250)),
            "quality task coverage",
        )
        check(
            sum(r["correct"] for r in q["items"]) == q["correct"] and q["total"] == 250,
            "quality tally",
        )
        print(f"BBH {q['mode']:3} output {q['budget']:4}: {q['correct']}/250")
    for c in load("context.json"):
        check(c["window"] == 1048576 and c["evaluated"] >= 1_000_000, "actual context")
        check(
            c["timings"]["cache_n"] == 0 and c["timings"]["prompt_n"] == c["evaluated"],
            "cold prefill",
        )
        correct = re.findall(r"\d{8}", c["response"]) == c["expected"]
        check(correct == c["correct"], "needle scoring")
        print(
            f"Needle {c['mode']:3} output {c['max_output']:4}: input {c['evaluated']}, all three correct={correct}"
        )
    w = load("weights.json")
    check(
        w["sites"] == len(w["payloads"]) == len(w["sampled_cosines"]) == 122,
        "weight sites",
    )
    check(
        set(w["payloads"]) == {r["site"] for r in w["sampled_cosines"]},
        "weight mapping",
    )
    check(
        near(
            min(r["source_cosine"] for r in w["sampled_cosines"]),
            w["minimum_sampled_cosine"],
        ),
        "cosine summary",
    )


if __name__ == "__main__":
    main()
