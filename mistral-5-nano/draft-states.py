#!/usr/bin/env python3
"""Generate text so that a server with TF_NANO_DRAFT_TAP=1 records draft states.

Usage: draft-states.py [URL] [API key file]
Then stop the server cleanly. It writes /states/draft-states.bin for draft-pca.py.
"""
import json
import sys
import urllib.request

PROMPTS = """Erkläre einem Anfänger ausführlich, wie ein Mesh-Netzwerk funktioniert.
Schreibe eine Geschichte über einen Bäcker in München.
Fasse die Vor- und Nachteile von Wärmepumpen ausführlich zusammen.
Wie richte ich unter Linux einen WireGuard-Tunnel ein? Erkläre jeden Schritt.
Schreibe eine höfliche E-Mail an den Vermieter wegen einer defekten Heizung.
Erstelle eine Markdown-Tabelle mit zehn bayerischen Städten, Einwohnerzahl und Fluss.
Explain in detail how mesh networks work.
Write a story about a lighthouse keeper.
Compare heat pumps and gas heating in detail.
Summarize the history of the printing press in ten bullet points.
Prove that there are infinitely many primes, in LaTeX.
Write a Go HTTP middleware that limits requests per client IP. Include tests.
Write a Python LRU cache with expiry and unit tests.
Write a Zig function that parses CIDR prefixes, with tests.
Write a TypeScript React component for a sortable table.
Write a SQL schema for a library with five tables and sample queries.
Write a bash script that backs up a PostgreSQL database and rotates old files.
Return only JSON: an inventory of 15 network switches with model, location, ports and firmware.
Return only YAML: a docker compose file with five services, volumes and health checks.
Explique en détail le fonctionnement d'un réseau maillé.
Escribe un cuento sobre un faro.
Spiega come funziona una pompa di calore.
Wyjaśnij, jak działa sieć kratowa.
Поясни, як працює mesh-мережа.
请详细解释网状网络的工作原理。
ヒートポンプの仕組みを説明してください。""".splitlines()

url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
headers = {"Content-Type": "application/json"}
if len(sys.argv) > 2:
    headers["Authorization"] = "Bearer " + open(sys.argv[2]).read().strip()
for seed, prompt in enumerate(PROMPTS * 2):
    body = dict(model="mistral5-nano", messages=[dict(role="user", content=prompt)],
                max_tokens=512, temperature=0.7, top_k=20, seed=seed)
    request = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), headers)
    usage = json.load(urllib.request.urlopen(request, timeout=300))["usage"]
    print(seed + 1, "of", 2 * len(PROMPTS), usage["completion_tokens"], "tokens", flush=True)
