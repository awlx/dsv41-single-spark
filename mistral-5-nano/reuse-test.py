"""Compare sampled prefix reuse on two isolated, freshly started Nano builds."""
import argparse
import json
from pathlib import Path
import urllib.request

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("mode", choices=["reference", "candidate"])
parser.add_argument("directory", type=Path)
args = parser.parse_args()
if not __debug__:
    parser.error("Run without -O so validation is enabled.")
mode, root = args.mode, args.directory
root.mkdir(parents=True, exist_ok=True)
if (root / f"reuse-{mode}.json").exists():
    parser.error("Use a new output directory for each comparison.")
reference = json.loads((root / "reuse-reference.json").read_text()) if mode == "candidate" else {}
rows = {}


def counters():
    names = {"tensorfold:prompt_cache_states", "tensorfold:prompt_cache_bytes",
             "tensorfold:prefix_cache_hits_total", "tensorfold:prompt_tokens_cached_total"}
    with urllib.request.urlopen("http://127.0.0.1:8000/metrics", timeout=5) as response:
        return {s.split()[0]: int(float(s.split()[1])) for s in response.read().decode().splitlines()
                if s.split() and s.split()[0] in names}


def measure(label, prompt, seed=4213, tools=False, draft=True):
    body = {
        "model": "mistral-5-nano", "messages": [{"role": "user", "content": prompt}],
        "seed": seed, "temperature": 0.7, "top_k": 20, "max_tokens": 64,
        "draft": draft, "chat_template_kwargs": {"enable_thinking": False},
    }
    if tools:
        body["tools"] = [{"type": "function", "function": {
            "name": "lookup", "description": "Look up a city.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                           "required": ["city"]}}}]
    before = counters()
    request = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions",
                                     json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=180) as response:
        result = json.load(response)
    assert result["model"] == body["model"] and result["choices"], label
    after = counters()
    usage = result["usage"]
    cached = usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
    runtime = result["tensorfold"]
    assert runtime["engine"] == "mistral5" and runtime["sampling"] != "greedy"
    assert usage["completion_tokens"] > 0 and len(runtime["token_sha256"]) == 64
    for counter in ("tensorfold:prefix_cache_hits_total", "tensorfold:prompt_tokens_cached_total"):
        assert after[counter] - before[counter] == cached, (label, counter, cached, before, after)
    row = dict(prompt=usage["prompt_tokens"], cached=cached, ttft=runtime["time_to_first_token"],
               digest=runtime["token_sha256"], states=after["tensorfold:prompt_cache_states"],
               bytes=after["tensorfold:prompt_cache_bytes"])
    rows[label] = row
    print(mode, label, row["prompt"], cached, round(row["ttft"], 3), row["states"], flush=True)
    if mode == "candidate":
        assert row["digest"] == reference[label]["digest"], label
        assert row["prompt"] == reference[label]["prompt"], label
    return row


for name, repeats, tools in (("short", 200, False), ("medium", 2500, False), ("tools", 24500, True)):
    prefix = f"Document {name}:" + " red green blue yellow" * repeats
    text = prefix + "\nWrite a sentence about the colors."
    cold = measure(name + "-cold", text, tools=tools)
    warm = measure(name + "-repeat", text, tools=tools)
    other = measure(name + "-seed", text, seed=98, tools=tools)
    assert cold["cached"] == 0 and cold["digest"] == warm["digest"]
    if mode == "candidate":
        assert warm["cached"] == other["cached"] == cold["prompt"], name
        assert warm["states"] > 0 and warm["bytes"] > 0
    if tools:
        suffix = measure("tools-append", text + " Give an example.", tools=True)
        early = measure("tools-edit", prefix[:len(prefix)//3] + " Rewrite the ending.", tools=True)
        new = measure("tools-change-start", "Different start. " + text, tools=True)
        assert new["cached"] == 0
        if mode == "candidate":
            assert 0 < suffix["cached"] < suffix["prompt"]
            assert 8192 <= early["cached"] < early["prompt"]
plain = "Describe a calm lake in winter."
measure("plain-cold", plain, draft=False)
repeat = measure("plain-repeat", plain, draft=False)
if mode == "candidate":
    assert repeat["cached"] == repeat["prompt"]
    assert rows.keys() == reference.keys()
with (root / f"reuse-{mode}.json").open("x") as out:
    json.dump(rows, out, indent=2)
