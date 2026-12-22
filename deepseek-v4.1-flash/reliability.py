"""Reliability checks for DeepSeek on one DGX Spark. Exit code 1 if a check fails."""
import base64, concurrent.futures as cf, glob, io, json, os, random, re, sys, threading, time, urllib.error, urllib.request

from PIL import Image, ImageDraw, ImageFont

U = os.environ.get("DSV41_URL", "http://127.0.0.1:8000")
MODEL = "deepseek-v4.1-flash-1214"
KEY = os.environ.get("TENSORFOLD_API_KEY", "")
LONG = [int(x) for x in os.environ.get("LONG_WORDS", "20000,90000").split(",")]
WORDS = [w.strip().lower() for w in open("/usr/share/dict/words") if 3 < len(w.strip()) < 10 and w.strip().isalpha()]
FONT = ImageFont.truetype(sorted(glob.glob("/usr/share/fonts/**/*Bold*.ttf", recursive=True))[0], 90)
rng = random.Random(1214)
low, failed, stop = [1e9], [], threading.Event()


def watch():
    while not stop.is_set():
        kb = next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemAvailable"))
        low[0] = min(low[0], kb / 1048576)
        time.sleep(0.25)


def post(messages, max_tokens=256, timeout=1800, think=False, **kw):
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": think}, **kw}
    req = urllib.request.Request(U + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
    return urllib.request.urlopen(req, timeout=timeout)


def ask(messages, **kw):
    return json.load(post(messages, **kw))


def text(r):
    return r["choices"][0]["message"].get("content") or ""


def user(content):
    return [{"role": "user", "content": content}]


def number(n):
    i = Image.new("RGB", (420, 280), "white")
    ImageDraw.Draw(i).text((60, 80), n, font=FONT, fill="black")
    b = io.BytesIO()
    i.save(b, "PNG")
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()}}


def needle(words, code, seed):
    r = random.Random(seed)
    w = [r.choice(WORDS) for _ in range(words)]
    w.insert(int(words * r.uniform(0.2, 0.8)), f"\nThe secret code is {code}.\n")
    return user(" ".join(w) + "\n\nWhat is the secret code? Reply with the code only.")


def check(name, fn):
    t = time.time()
    try:
        ok, note = fn()
    except urllib.error.HTTPError as e:
        ok, note = False, f"HTTP {e.code}: {e.read()[:200]!r}"
    except Exception as e:
        ok, note = False, f"{type(e).__name__}: {e}"
    if not ok:
        failed.append(name)
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {time.time() - t:.1f}s  {note}  low {low[0]:.2f} GiB", flush=True)


def images(n):
    want = [str(rng.randrange(100, 999)) for _ in range(n)]
    r = ask(user([number(x) for x in want] + [{"type": "text", "text": "Each image shows one number. List the numbers in order, comma separated, nothing else."}]))
    got = re.findall(r"\d{3}", text(r))
    return got == want, f"{sum(a == b for a, b in zip(got, want))}/{n} correct"


def long(words):
    code = str(rng.randrange(10**6, 10**7))
    r = ask(needle(words, code, words), max_tokens=40)
    return code in text(r), f"{r['usage']['prompt_tokens']} tokens"


def parallel():
    codes = [str(rng.randrange(10**6, 10**7)) for _ in range(4)]
    with cf.ThreadPoolExecutor(4) as p:
        out = list(p.map(lambda i: text(ask(needle(12000 + 3000 * i, codes[i], i), max_tokens=40)), range(4)))
    good = sum(c in o for c, o in zip(codes, out))
    return good == 4, f"{good}/4 correct"


def tools():
    tool = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    good = 0
    for city in ["Munich", "Oslo", "Tokyo", "Lima", "Cairo", "Paris", "Quito", "Perth", "Delhi", "Boston"]:
        calls = ask(user(f"What is the weather in {city}?"), tools=tool)["choices"][0]["message"].get("tool_calls") or []
        good += len(calls) == 1 and json.loads(calls[0]["function"]["arguments"]).get("city", "").startswith(city)
    return good == 10, f"{good}/10 correct"


def schema():
    fmt = {"type": "json_schema", "json_schema": {"name": "p", "strict": True, "schema": {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}}, "required": ["name", "age"], "additionalProperties": False}}}
    d = json.loads(text(ask(user("Anna is 31 years old. Extract the name and age."), response_format=fmt)))
    return d == {"name": "Anna", "age": 31}, str(d)


def cancel():
    for i in range(8):
        r = post(user("Write a long story about the sea."), max_tokens=2000, stream=True)
        for _ in range(1 + 6 * i):
            r.readline()
        r.close()
    time.sleep(5)
    m = urllib.request.urlopen(urllib.request.Request(U + "/metrics", headers={"Authorization": "Bearer " + KEY})).read().decode()
    run = next(float(l.split()[-1]) for l in m.splitlines() if l.startswith("tensorfold:requests_running "))
    return run == 0 and "391" in text(ask(user("What is 17*23? Number only."))), f"running {run:.0f}"


def repeat():
    out = {text(ask(user("List the planets in order, one per line."), max_tokens=100)) for _ in range(3)}
    return len(out) == 1 and "Neptune" in out.pop(), "same greedy answer 3 times"


def loops():
    bad = 0
    for q in ["Explain how a heat pump works.", "Erkläre, wie ein Router IPv6-Pakete weiterleitet.", "Write a Python LRU cache class with tests.", "Summarize the causes of World War I."]:
        t = text(ask(user(q), max_tokens=1500, temperature=0.6))
        tail = t[-60:]
        bad += len(t) < 200 or (len(t) > 600 and t.count(tail) > 2)
    return bad == 0, f"{bad} looping or empty answers"


threading.Thread(target=watch, daemon=True).start()
check("tool calls", tools)
check("JSON schema", schema)
check("repeat", repeat)
check("no loops", loops)
check("1 image", lambda: images(1))
check("16 images", lambda: images(16))
for n in LONG:
    check(f"needle, {n} words", lambda n=n: long(n))
check("4 long prompts in parallel", parallel)
check("cancel", cancel)
stop.set()
print(f"lowest MemAvailable {low[0]:.2f} GiB; failed: {failed or 'none'}")
sys.exit(bool(failed))
