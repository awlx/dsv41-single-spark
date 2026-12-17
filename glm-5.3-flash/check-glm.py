#!/usr/bin/env python3
"""Smoke and sanity checks for a GLM-5.3-Flash TensorFold server: logprob of known prose, chat, code, tool call, speed."""
import json
import math
import sys
import time
import urllib.request

BASE = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "http://127.0.0.1:8888"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "glm-5.3-flash"

PROSE = (
    "The Industrial Revolution was the transition to new manufacturing processes in Great Britain, continental Europe, "
    "and the United States, that occurred during the period from around 1760 to about 1820-1840. This transition "
    "included going from hand production methods to machines, new chemical manufacturing and iron production "
    "processes, the increasing use of steam power and water power, the development of machine tools and the rise of "
    "the mechanized factory system. Output greatly increased, and a result was an unprecedented rise in population "
    "and in the rate of population growth."
)


def post(path, body, timeout=900):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r), time.time() - t


def chat(msgs, **kw):
    body = {"model": MODEL, "messages": msgs, "temperature": 0, "max_tokens": kw.pop("max_tokens", 512)}
    body.update(kw)
    out, dt = post("/v1/chat/completions", body)
    m = out["choices"][0]["message"]
    n = out.get("usage", {}).get("completion_tokens", 0)
    return m, n, dt


def main():
    ok = True
    try:
        out, _ = post("/v1/completions", {"model": MODEL, "prompt": PROSE, "max_tokens": 1, "prompt_logprobs": 1, "temperature": 0})
        lps = [x for x in (out["choices"][0].get("prompt_logprobs") or []) if x is not None]
        vals = []
        for x in lps:
            if isinstance(x, dict):
                v = x.get("logprob")
                if v is None and x:
                    v = next(iter(x.values()))
                    v = v.get("logprob") if isinstance(v, dict) else v
                if isinstance(v, (int, float)):
                    vals.append(v)
            elif isinstance(x, (int, float)):
                vals.append(x)
        if vals:
            mean = sum(vals) / len(vals)
            print(f"prose: {len(vals)} tokens, mean logprob {mean:.3f}, ppl {math.exp(-mean):.2f}")
            ok &= mean > -2.5
        else:
            print("prose: no prompt_logprobs returned:", json.dumps(out)[:300])
            ok = False
    except Exception as e:  # noqa: BLE001
        print("prose logprobs failed:", e)
        ok = False

    m, n, dt = chat([{"role": "user", "content": "What is the capital of Australia? Answer in one word."}], max_tokens=2048)
    print(f"capital: {n} tok in {dt:.1f}s -> {(m.get('content') or '').strip()[:200]!r}")
    ok &= "canberra" in (m.get("content") or "").lower()

    m, n, dt = chat([{"role": "user", "content": "Compute 17 * 23. Reply with just the number."}], max_tokens=2048)
    print(f"math: {n} tok in {dt:.1f}s -> {(m.get('content') or '').strip()[:200]!r}")
    ok &= "391" in (m.get("content") or "")

    tools = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
              "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    m, n, dt = chat([{"role": "user", "content": "What's the weather in Munich right now?"}], tools=tools, max_tokens=2048)
    calls = m.get("tool_calls") or []
    print(f"tool: {n} tok in {dt:.1f}s -> {json.dumps(calls)[:300]}")
    ok &= bool(calls) and calls[0]["function"]["name"] == "get_weather" and "munich" in calls[0]["function"]["arguments"].lower()

    m, n, dt = chat([{"role": "user", "content": "Write a Python function that returns the n-th Fibonacci number iteratively. Code only."}],
                    max_tokens=1024, chat_template_kwargs={"enable_thinking": False})
    print(f"code: {n} tok in {dt:.1f}s ({n / dt:.1f} tok/s) -> {(m.get('content') or '')[:400]!r}")
    ok &= "def " in (m.get("content") or "")

    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
