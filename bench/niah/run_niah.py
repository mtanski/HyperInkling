#!/usr/bin/env python3
"""Drive NIAH runs directly against llama-swap: one request = full haystack + question."""
import json, sys, time, urllib.request

MODEL = sys.argv[1]
HAY = sys.argv[2]
PORT = int(sys.argv[3]) if len(sys.argv) > 3 else 8080

with open(HAY) as f:
    haystack = f.read()

question = (
    "The file above is a synthetic module. Somewhere in it there are exactly 5 provisioning "
    "records, each defining PROVISION_KEY_NN (a VK-XXXXXX string) and PROVISION_CODE_NN "
    "(a 6-digit number). Report all 5 verbatim, in the format:\n"
    "KEY01=<string> CODE01=<number>\n...\nKEY05=<string> CODE05=<number>\n"
    "Only report values you can see in the file. If you cannot find one, write MISS for it."
)

payload = {
    "model": MODEL,
    "messages": [
        {"role": "user", "content": haystack + "\n\n" + question},
    ],
    "temperature": 0,
    "max_tokens": 500,
}

req = urllib.request.Request(
    f"http://127.0.0.1:{PORT}/v1/chat/completions",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)
t0 = time.time()
with urllib.request.urlopen(req, timeout=3600) as r:
    out = json.load(r)
dt = time.time() - t0
content = out["choices"][0]["message"]["content"]
usage = out.get("usage", {})
print(f"RUN model={MODEL} hay={HAY} wall={dt:.1f}s prompt_tok={usage.get('prompt_tokens')} out_tok={usage.get('completion_tokens')}")
print(content)
