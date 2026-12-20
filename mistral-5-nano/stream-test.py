"""Check incremental tool arguments and the complete response on an idle server."""
import json
import time
import urllib.request

if not __debug__:
    raise SystemExit("Run without -O to enable the checks.")

payload = " ".join(f"line-{i:04d}" for i in range(320))
tool = {"name": "save_text", "description": "Save the exact text supplied by the user.",
        "parameters": {"type": "object", "properties": {"text": {"type": "string"}},
                       "required": ["text"]}}
body = {
    "model": "mistral5-nano", "temperature": 0, "max_tokens": 4096,
    "chat_template_kwargs": {"enable_thinking": False},
    "messages": [{"role": "user", "content":
                  "Call save_text once. Copy this entire text verbatim, without abbreviation:\n" + payload}],
    "tools": [{"type": "function", "function": tool}],
    "tool_choice": {"type": "function", "function": {"name": tool["name"]}},
}


def request(stream):
    req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions",
                                 data=json.dumps({**body, "stream": stream}).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=240)


parts, times, names, finishes = [], [], [], []
started = time.monotonic()
with request(True) as response:
    for line in response:
        if line.strip() == b"data: [DONE]":
            break
        if not line.startswith(b"data: "):
            continue
        event = json.loads(line[6:])
        assert "error" not in event, event.get("error")
        for choice in event["choices"]:
            if choice.get("finish_reason"):
                finishes.append(choice["finish_reason"])
            for call in choice["delta"].get("tool_calls", []):
                assert call["index"] == 0
                fn = call["function"]
                if fn.get("name"):
                    names.append(fn["name"])
                if fn.get("arguments"):
                    parts.append(fn["arguments"])
                    times.append(time.monotonic() - started)
    else:
        raise RuntimeError("Missing stream terminator")

assert finishes == ["tool_calls"] and names == [tool["name"]]
assert len(parts) > 10 and times[0] < times[-1] / 2
raw = "".join(parts)
assert len(json.loads(raw)["text"]) > 512
with request(False) as response:
    choice = json.load(response)["choices"][0]
assert choice["finish_reason"] == "tool_calls"
calls = choice["message"]["tool_calls"]
assert len(calls) == 1 and calls[0]["function"]["name"] == tool["name"]
assert calls[0]["function"]["arguments"] == raw
print(f"{len(parts)} fragments; first argument at {times[0]:.3f} s; last at {times[-1]:.3f} s")
