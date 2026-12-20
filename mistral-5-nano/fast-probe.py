"""Measure fixed-seed concurrent sampling and cold prefill. Keep no prompt text."""
from concurrent.futures import ThreadPoolExecutor
import json
import statistics
import threading
import time
import urllib.request


if not __debug__:
    raise SystemExit("Run without -O to enable the checks.")


def chat(prompt, **options):
    return {"model": "mistral5-nano", "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}, **options}


def complete(body):
    req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as response:
        result = json.load(response)
    assert result["model"] == body["model"] and result["choices"]
    return result


rates, hashes = {}, []
for size in (2, 12):
    runs = []
    for i in range(3):
        prompt = f"Probe {size}-{i}:" + " one two three four" * (size * 256 - 8)
        r = complete(chat(prompt, max_tokens=16, ignore_eos=True))
        usage, runtime = r["usage"], r["tensorfold"]
        assert usage["prompt_tokens_details"]["cached_tokens"] == 0
        assert abs(usage["prompt_tokens"] - size * 1024) < 48
        runs.append(usage["prompt_tokens"] / runtime["time_to_first_token"])
        hashes.append(runtime["token_sha256"])
    rates[f"{size}K"] = statistics.median(runs)

for n in (2, 4):
    bodies = [chat(f"Describe ocean currents in detail. Case {i}.", max_tokens=192,
                   seed=420+i, temperature=0.7, top_k=20, ignore_eos=True) for i in range(n)]
    runs = []
    for repeat in range(3):
        barrier = threading.Barrier(n)

        def call(body):
            barrier.wait(timeout=10)
            return complete(body)

        with ThreadPoolExecutor(n) as pool:
            start = time.monotonic()
            results = list(pool.map(call, bodies))
            elapsed = time.monotonic() - start
        assert all(r["usage"]["completion_tokens"] == 192 for r in results)
        hashes.extend(r["tensorfold"]["token_sha256"] for r in results)
        runs.append(n * 192 / elapsed)
    rates[f"sample_x{n}"] = statistics.median(runs)

assert len(hashes) == 24
print(json.dumps(dict(rates=rates, hashes=hashes), indent=2))
