"""Synthetic checks for a fresh, idle instance of the local Nano recipe."""
import base64
from concurrent.futures import ThreadPoolExecutor
import json
import urllib.request
import struct
import time
import zlib

if not __debug__:
    raise SystemExit("Run without -O to enable the checks.")


def request(path, body=None):
    req = urllib.request.Request("http://127.0.0.1:8000" + path,
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=180)


def chat(prompt, **options):
    return {"model": "mistral5-nano", "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}, **options}


def complete(body):
    with request("/v1/chat/completions", body) as response:
        result = json.load(response)
    assert result["model"] == body["model"] and result["choices"]
    return result


def metrics():
    with request("/metrics") as response:
        return {k: float(v) for k, v in (s.split() for s in response.read().decode().splitlines()
                if s.startswith("tensorfold:") and "{" not in s and len(s.split()) == 2)}


def cached(result):
    assert result["tensorfold"]["prefill_seconds"] > 0
    return result["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)


def solid_png(color):
    pixel = {"red": b"\xff\0\0", "blue": b"\0\0\xff"}[color]
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    image = (b"\x89PNG\r\n\x1a\n" +
             chunk(b"IHDR", struct.pack(">IIBBBBB", 256, 256, 8, 2, 0, 0, 0)) +
             chunk(b"IDAT", zlib.compress((b"\0" + pixel * 256) * 256)) +
             chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(image).decode()


before = metrics()
short = [chat(f"Retention probe {i}. Reply with OK.", max_tokens=3) for i in range(12)]
for body in short:
    assert not cached(complete(body))
again = complete(short[0])
assert cached(again) == again["usage"]["prompt_tokens"]
after = metrics()
print("states", after["tensorfold:prompt_cache_states"])
assert 12 <= after["tensorfold:prompt_cache_states"] <= 48
assert after["tensorfold:request_prefill_seconds_count"] - before["tensorfold:request_prefill_seconds_count"] == 13
assert after["tensorfold:request_prefill_seconds_sum"] > before["tensorfold:request_prefill_seconds_sum"]

red_digest = None
for color in ("red", "blue", "red"):
    body = chat("", max_tokens=12, draft=True)
    body["messages"][0]["content"] = [
        {"type": "text", "text": "Background:" + " one two three four" * 2400 +
         "\nName the solid color in this image. Reply with one word."},
        {"type": "image_url", "image_url": {"url": solid_png(color)}},
    ]
    result = complete(body)
    hit = cached(result)
    print(color, result["usage"]["prompt_tokens"], hit, result["tensorfold"]["prefill_seconds"])
    # A new image reuses the text before it. The same image again reuses the full prompt.
    seen = color == "red" and red_digest is not None
    assert hit == (0 if red_digest is None else result["usage"]["prompt_tokens"] if seen else 8192)
    assert result["choices"][0]["message"]["content"].strip().lower().rstrip(".") == color
    if color == "red":
        if red_digest is not None:
            assert red_digest == result["tensorfold"]["token_sha256"]
        red_digest = result["tensorfold"]["token_sha256"]


def long_prompt(n):
    return complete(chat(f"Slice {n}:" + " cat dog bird fish" * 6200, max_tokens=1))


events = []
with ThreadPoolExecutor(2) as pool:
    with request("/v1/chat/completions", chat(
            "Count from 1 to 10000 in order.", max_tokens=256, ignore_eos=True, stream=True)) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            if any(c["delta"].get("content") for c in json.loads(line[6:]).get("choices", [])):
                events.append(time.monotonic())
                if len(events) == 1:
                    jobs = [pool.submit(long_prompt, n) for n in range(2)]
    assert len(events) > 10, f"Only {len(events)} content events"
    for job in jobs:
        assert not cached(job.result())
gap = max(b - a for a, b in zip(events, events[1:]))
print("stream events", len(events), "largest gap", gap)
assert gap < 6, gap
assert metrics()["tensorfold:prompt_cache_bytes"] <= 4 * 1024**3 + 2**26
