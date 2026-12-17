"""GLM image checks with synthetic PNG data URLs. Usage: python3 vision-check.py [URL]
Requires Pillow. Prints PASS/FAIL and exits 1 on any failure."""
import base64, io, json, sys, time, urllib.request
from PIL import Image, ImageDraw, ImageFont

U = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "http://127.0.0.1:8888"


def font(size):
    for p in ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/Helvetica.ttc",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            pass
    return ImageFont.load_default()


def png(img):
    b = io.BytesIO(); img.save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def text_img():
    im = Image.new("RGB", (640, 240), "white"); d = ImageDraw.Draw(im)
    d.text((40, 70), "INVOICE 7316", fill="black", font=font(72))
    return im


def shapes_img():
    im = Image.new("RGB", (512, 512), (30, 60, 200)); d = ImageDraw.Draw(im)
    d.ellipse((156, 156, 356, 356), fill=(220, 20, 20))
    return im


def count_img():
    im = Image.new("RGB", (640, 320), "white"); d = ImageDraw.Draw(im)
    for i in range(5):
        x = 40 + i * 120; d.rectangle((x, 110, x + 80, 190), fill=(20, 150, 40))
    return im


CASES = [
    ("text", text_img(), "Read the text in this image exactly. Reply with the text only.", lambda a: "7316" in a and "INVOICE" in a.upper()),
    ("shapes", shapes_img(), "What shape is in the middle, what colour is it, and what colour is the background? Answer in one short sentence.",
     lambda a: "circle" in a.lower() and "red" in a.lower() and "blue" in a.lower()),
    ("count", count_img(), "How many green squares are in this image? Reply with a single number.", lambda a: "5" in a or "five" in a.lower()),
]


def ask(img, q):
    body = {"model": "glm-5.3-flash", "max_tokens": 400, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": png(img)}}, {"type": "text", "text": q}]}]}
    t = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(U + "/v1/chat/completions", json.dumps(body).encode(),
                                                               {"Content-Type": "application/json"}), timeout=600))
    return r["choices"][0]["message"].get("content") or "", r.get("usage", {}), time.time() - t


bad = 0
for name, img, q, ok in CASES:
    try:
        a, u, dt = ask(img, q)
    except urllib.error.HTTPError as e:
        a, u, dt = f"HTTP {e.code}: {e.read().decode()[:200]}", {}, 0
    good = ok(a)
    bad += not good
    print(f"{'PASS' if good else 'FAIL'} {name}: {a.strip()[:160]!r} (prompt {u.get('prompt_tokens')} tokens, {dt:.1f}s)", flush=True)
sys.exit(1 if bad else 0)
