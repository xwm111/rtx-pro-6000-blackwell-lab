"""Run the public version of the eight-stream, needle and BBH workloads."""

import argparse
import concurrent.futures as futures
import json
import math
import random
import re
import sys
import threading
import time
import urllib.request
import uuid
from pathlib import Path

from paths import BASALT, SHARDS, WORK

MODEL = "qwen4-35b-a3b-uncensored"
BBH_REV = "9ee07bd481feebf959a6b59d61ea57bdcf30964d"
TOPICS = (
    "reducing food waste in a restaurant",
    "designing a city's bus timetable",
    "editing an undergraduate physics textbook",
    "planning a long-distance bicycle trip",
    "teaching geometry through drawing",
    "organizing a local history archive",
    "planning scientific field observations",
    "improving the acoustics of a classroom",
)


class Client:
    def __init__(self, origin, mode):
        self.origin = origin.rstrip("/")
        self.mode = mode

    def request(self, path, payload=None):
        data = None if payload is None else json.dumps(payload).encode()
        req = urllib.request.Request(
            self.origin + path, data=data, headers={"Content-Type": "application/json"}
        )
        return urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
            req, timeout=5400
        )

    def chat(self, prompt, **options):
        payload = {
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            **options,
        }
        if self.mode == "off":
            payload["reasoning_effort"] = "none"
        return self.request("/v1/chat/completions", payload)


def get_tokenizer():
    sys.path.insert(0, str(BASALT / "tools"))
    from tokenizer import Tokenizer

    return Tokenizer.from_gguf(SHARDS[0])


def writing_prompt(tokenizer, lane, topic, desired, case):
    ask = f"Write a detailed 1800-word practical guide on {topic}. Include original examples, concrete steps and common mistakes."
    note = f"Field notes from a workshop on {topic}.\n"
    if case:
        note = f"Workshop {case}-{lane}. " + note
    text = "".join(
        f"Session {case}{lane}-{j}: collect participant feedback, document examples, and review open questions before the next visit.\n"
        for j in range(desired // 8 + 20)
    )
    extra = desired - len(tokenizer.encode(note + ask, parse_special=True)) - 2
    if extra <= 0:
        raise ValueError("Input budget is too short for the writing task")
    return (
        note
        + tokenizer.decode(tokenizer.encode(text, parse_special=True)[:extra])
        + "\n\n"
        + ask
    )


def speed(args, client):
    tokenizer = get_tokenizer()
    prompts = [
        writing_prompt(tokenizer, i, topic, args.input, args.case_id)
        for i, topic in enumerate(TOPICS, 1)
    ]
    gate = threading.Barrier(len(prompts))

    def lane(item):
        i, prompt = item
        gate.wait(timeout=30)
        start = time.monotonic()
        first = last = first_visible = last_visible = None
        text = []
        usage = timings = finish = None
        closed = False
        with client.chat(
            prompt,
            temperature=0.7,
            seed=157 + i,
            max_tokens=args.max_tokens,
            stream=True,
            stream_options={"include_usage": True},
        ) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                event = line[5:].strip()
                if event == b"[DONE]":
                    closed = True
                    break
                data = json.loads(event)
                if data.get("error"):
                    raise RuntimeError(data["error"])
                usage = data.get("usage") or usage
                timings = data.get("timings") or timings
                for choice in data.get("choices", []):
                    finish = choice.get("finish_reason") or finish
                    delta = choice.get("delta", {})
                    visible = delta.get("content")
                    if (
                        visible
                        or delta.get("reasoning_content")
                        or delta.get("reasoning")
                    ):
                        last = time.monotonic()
                        if first is None:
                            first = last
                        if visible:
                            if first_visible is None:
                                first_visible = last
                            last_visible = last
                            text.append(visible)
        end = time.monotonic()
        if not closed or not usage or not timings or first is None or last <= first:
            raise RuntimeError(f"Incomplete SSE or timing data in lane {i}")
        count = usage["completion_tokens"]
        visible_tokens = (
            len(tokenizer.encode("".join(text), parse_special=True)) if text else 0
        )
        visible_span = last_visible - first_visible if first_visible is not None else 0
        return dict(
            lane=i,
            start_s=start,
            first_s=first,
            last_s=last,
            end_s=end,
            input_tokens=usage["prompt_tokens"],
            output_tokens=count,
            cached_tokens=usage["prompt_tokens_details"]["cached_tokens"],
            reasoning_tokens=usage["completion_tokens_details"]["reasoning_tokens"],
            client_decode_tps=(count - 1) / (last - first),
            server_decode_tps=timings["predicted_per_second"],
            ttft_s=first - start,
            visible_ttft_s=first_visible - start if first_visible is not None else None,
            end_to_end_tps=count / (end - start),
            visible_tokens_reencoded=visible_tokens,
            visible_end_to_end_tps=visible_tokens / (end - start),
            visible_decode_tps=(visible_tokens - 1) / visible_span
            if visible_tokens > 1 and visible_span > 0
            else None,
            drafted=timings.get("draft_n"),
            accepted=timings.get("draft_n_accepted"),
            finish_reason=finish,
        )

    with futures.ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        rows = list(pool.map(lane, enumerate(prompts, 1)))
    origin = min(r["start_s"] for r in rows)
    for row in rows:
        for key in ("start_s", "first_s", "last_s", "end_s"):
            row[key] -= origin
    span = max(r["end_s"] for r in rows)
    overlap = max(0.0, min(r["last_s"] for r in rows) - max(r["first_s"] for r in rows))
    passed = overlap > 0 and all(
        r["cached_tokens"] == 0
        and (args.mode != "off" or r["reasoning_tokens"] == 0)
        and r["output_tokens"] == args.max_tokens
        and min(r["client_decode_tps"], r["server_decode_tps"]) >= 150
        for r in rows
    )
    return dict(
        case_id=args.case_id,
        output_budget=args.max_tokens,
        overlap_s=overlap,
        wall_output_tps=sum(r["output_tokens"] for r in rows) / span,
        slowest_decode_tps=min(r["client_decode_tps"] for r in rows),
        cold_8x150=passed,
        lanes=rows,
    )


def context(args, client, window):
    tokenizer = get_tokenizer()
    encode = lambda s: tokenizer.encode(s, parse_special=True)
    rng = random.Random(args.seed)
    codes = [str(rng.randrange(10000000, 100000000)) for _ in range(3)]
    notes = ["The archive contains routine site inspection reports.\n"]
    for i in range(2048):
        site = rng.choice(["north", "east", "south", "west"])
        action = rng.choice(
            [
                "checked the bridge",
                "logged a visit",
                "counted the containers",
                "repaired the fence",
            ]
        )
        notes.append(
            f"Record {i}: the {site} team {action} on day {rng.randint(1, 365)}.\n"
        )
    filler = encode("".join(notes))
    ids = encode("Read this archive. Memorize the three named project codes.\n")
    tail = encode(
        "\nReturn the authorization codes for Cedar, Ember and Harbor in that order. Output just the codes."
    )
    budget = window - args.max_tokens - 64

    def fill_to(pos):
        n = pos - len(ids)
        if n < 0:
            raise ValueError("Context too small for the document")
        ids.extend((filler * math.ceil(n / len(filler)))[:n])

    for name, depth, code in zip(
        ["Cedar", "Ember", "Harbor"], [0.08, 0.48, 0.88], codes
    ):
        fill_to(int(budget * depth))
        ids.extend(encode(f"\nThe authorization code for project {name} is {code}.\n"))
    fill_to(budget - len(tail))
    ids.extend(tail)
    start = time.monotonic()
    with client.chat(
        tokenizer.decode(ids), max_tokens=args.max_tokens, temperature=0, seed=173
    ) as response:
        result = json.load(response)
    answer = result["choices"][0]["message"].get("content") or ""
    usage = result["usage"]
    if not window - args.max_tokens - 192 <= usage["prompt_tokens"] < window:
        raise RuntimeError(
            f"Unexpected evaluated prompt length: {usage['prompt_tokens']}"
        )
    return dict(
        seed=args.seed,
        expected=codes,
        response=answer,
        evaluated=usage["prompt_tokens"],
        correct=re.findall(r"\d{8}", answer) == codes,
        usage=usage,
        seconds=time.monotonic() - start,
        finish_reason=result["choices"][0]["finish_reason"],
        timings=result.get("timings"),
    )


def quality(args, client):
    directory = WORK / "bbh"
    examples = json.loads((directory / "date_understanding.json").read_text())[
        "examples"
    ]
    if len(examples) != 250:
        raise ValueError("Expected the full 250-item test set")
    shots = (
        (directory / "date_understanding_cot.txt")
        .read_text()
        .split("-----", 1)[1]
        .strip()
    )

    def score(item):
        i, row = item
        prompt = shots + "\n\nQ: " + row["input"] + "\nA: Let's think step by step."
        with client.chat(
            prompt, temperature=0, max_tokens=args.max_tokens, stop=["\n\nQ:", "\nQ:"]
        ) as response:
            result = json.load(response)
        choice = result["choices"][0]
        answer = (choice["message"].get("content") or "").strip()
        letters = re.findall(r"(?i)(?:the )?answer is\s*[:* ]*\(([A-F])\)", answer)
        return dict(
            index=i,
            correct=bool(letters and "(" + letters[-1].upper() + ")" == row["target"]),
            empty_answer=not answer,
            finish_reason=choice["finish_reason"],
            completion_tokens=result["usage"]["completion_tokens"],
            reasoning_tokens=result["usage"]["completion_tokens_details"][
                "reasoning_tokens"
            ],
        )

    with futures.ThreadPoolExecutor(8) as pool:
        items = list(pool.map(score, enumerate(examples)))
    return dict(
        task="BBH date_understanding",
        revision=BBH_REV,
        correct=sum(i["correct"] for i in items),
        total=len(items),
        items=items,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("test", choices=["speed", "context", "quality"])
    p.add_argument(
        "--url",
        default="http://127.0.0.1:8080",
        help="NInfer server origin, without /v1",
    )
    p.add_argument(
        "--mode",
        choices=["server", "off"],
        default="server",
        help="Use the server default or explicitly disable thinking",
    )
    p.add_argument(
        "--input",
        type=int,
        default=1024,
        help="Approximate user-message tokens in the speed workload",
    )
    p.add_argument(
        "--case-id",
        default=None,
        help="Unique prefix used by speed; generated if omitted",
    )
    p.add_argument("--seed", type=int, default=930145, help="Needle document seed")
    p.add_argument("--max-tokens", type=int, default=None)
    p.add_argument("--save", type=Path, required=True)
    args = p.parse_args()
    if args.max_tokens is None:
        args.max_tokens = {"speed": 512, "quality": 384, "context": 64}[args.test]
    if args.case_id is None:
        args.case_id = uuid.uuid4().hex[:10]
    client = Client(args.url, args.mode)
    with client.request("/monitor/info") as response:
        info = json.load(response)
    model = info["model"]
    if model["id"] != MODEL:
        p.error(f"Expected {MODEL}, got {model['id']}")
    if args.test == "speed":
        result = speed(args, client)
    elif args.test == "context":
        if model["max_context"] != 1048576:
            p.error("The 1M workload expects a 1,048,576-token window")
        result = context(args, client, model["max_context"])
    else:
        result = quality(args, client)
    run = dict(
        test=args.test,
        mode=args.mode,
        max_tokens=args.max_tokens,
        window=model["max_context"],
        slots=model["max_concurrency"],
        server_thinking=info["configuration"]["generation.thinking"],
        result=result,
    )
    args.save.parent.mkdir(parents=True, exist_ok=True)
    args.save.write_text(
        json.dumps(run, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ("items", "lanes")},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
