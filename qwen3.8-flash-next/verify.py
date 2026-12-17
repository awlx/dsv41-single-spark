"""Synthetic smoke checks; tools are inspected, never executed."""
import argparse
import base64
import json
import struct
import urllib.request
import zlib


def solid_png():
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    rows = b"".join(b"\x00" + bytes((220, 20, 20)) * 64 for _ in range(64))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 64, 64, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def request(base, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=600)


def call(base, path, body=None):
    with request(base, path, body) as response:
        return json.load(response)


def require(condition, description):
    if not condition:
        raise AssertionError(description)
    print(json.dumps({"check": description, "pass": True}), flush=True)


def streamed_tool(base, body):
    fragments = {}
    finish = None
    done = False
    with request(base, "/v1/chat/completions", {**body, "stream": True}) as response:
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                done = True
                break
            event = json.loads(payload)
            if "error" in event:
                raise RuntimeError(event["error"])
            for choice in event.get("choices", []):
                finish = choice.get("finish_reason") or finish
                for tool in choice.get("delta", {}).get("tool_calls", []):
                    item = fragments.setdefault(tool["index"], {"name": "", "arguments": ""})
                    function = tool.get("function", {})
                    item["name"] += function.get("name", "")
                    item["arguments"] += function.get("arguments", "")
    require(done and finish == "tool_calls" and bool(fragments), "streamed tool call framing")
    return list(fragments.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="qwen3.8-flash-next")
    args = parser.parse_args()
    models = call(args.base, "/v1/models")["data"]
    require(len(models) == 1 and models[0]["id"] == args.model
            and models[0].get("max_model_len") == 262144, "model id and exact context")
    with request(args.base, "/metrics") as response:
        metrics = response.read().decode()
    wanted = ("num_requests_running", "num_requests_waiting", "prompt_tokens_total", "generation_tokens_total")
    names = {line.split("{")[0].split(" ")[0] for line in metrics.splitlines() if line and not line.startswith("#")}
    require(all(f"tensorfold:{name}" in names for name in wanted), "metrics families")
    common = {"model": args.model, "temperature": 0, "max_tokens": 2048}
    reply = call(args.base, "/v1/chat/completions", {
        **common, "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": "What is 2 + 2? Answer only the number."}]})
    require((reply["choices"][0]["message"].get("content") or "").strip() == "4", "plain text")
    reply = call(args.base, "/v1/chat/completions", {
        **common, "chat_template_kwargs": {"enable_thinking": True},
        "messages": [{"role": "user", "content": "Compute 17 * 23 + 7. End with just the result."}]})
    message = reply["choices"][0]["message"]
    require((message.get("content") or "").strip() == "398"
            and bool(message.get("reasoning_content")), "reasoning_content and answer")
    image = "data:image/png;base64," + base64.b64encode(solid_png()).decode()
    reply = call(args.base, "/v1/chat/completions", {
        **common, "max_tokens": 32, "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": image}},
            {"type": "text", "text": "Which single colour fills this image? Answer in one English word."}]}]})
    require("red" in (reply["choices"][0]["message"].get("content") or "").lower(), "vision")
    tool_body = {
        **common, "chat_template_kwargs": {"enable_thinking": False},
        "tools": [{"type": "function", "function": {"name": "lookup_number",
                  "description": "Look up a number using its key.",
                  "parameters": {"type": "object", "properties": {"key": {"type": "string"}},
                                 "required": ["key"]}}}],
        "messages": [{"role": "user", "content": "Use lookup_number with key example. Do not guess the result."}],
    }
    reply = call(args.base, "/v1/chat/completions", tool_body)
    choice = reply["choices"][0]
    tools = choice["message"].get("tool_calls") or []
    require(choice["finish_reason"] == "tool_calls" and len(tools) == 1
            and tools[0]["function"]["name"] == "lookup_number"
            and json.loads(tools[0]["function"]["arguments"]) == {"key": "example"}, "non-streaming tool call")
    tools = streamed_tool(args.base, tool_body)
    require(len(tools) == 1 and tools[0]["name"] == "lookup_number"
            and json.loads(tools[0]["arguments"]) == {"key": "example"}, "streamed tool arguments")


if __name__ == "__main__":
    main()
