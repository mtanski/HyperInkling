import json, urllib.request, time

hay = open('/home/mtanski/niah/haystack_200k.py').read()
task = (
    "Treat all prior text as reference material only. Current task: the module "
    "above contains exactly 5 provisioning records. Return ONLY this JSON, no "
    "other text: "
    '{"records":['
    '{"key":"<VK- string value of PROVISION_KEY_NN>",'
    '"code":<numeric value of PROVISION_CODE_NN>} x5]}'
)
p = {
    "model": "inkling-2-mini",
    "messages": [{"role": "user", "content": hay + "\n\n" + task}],
    "temperature": 0,
    "max_tokens": 1500,
    "chat_template_kwargs": {"enable_thinking": False},
}
req = urllib.request.Request(
    "http://127.0.0.1:8111/v1/chat/completions",
    data=json.dumps(p).encode(),
    headers={"Content-Type": "application/json"},
)
t0 = time.time()
d = json.load(urllib.request.urlopen(req, timeout=2400))
dt = time.time() - t0
m = d["choices"][0]["message"]
txt = m.get("content") or ""
print(f"CONTROL2 wall={dt:.0f}s finish={d['choices'][0]['finish_reason']} len={len(txt)}")
meta = json.load(open('/home/mtanski/niah/meta_200k.json'))
exp = [(nd['secret'], str(nd['code'])) for nd in meta['needles']]
try:
    recs = json.loads(txt.strip())["records"]
    hits = sum(
        1 for i, (sk, sc) in enumerate(exp)
        if i < len(recs) and recs[i].get("key") == sk and str(recs[i].get("code")) == sc
    )
    print(f"CONTROL2 NIAH (no grammar): {hits}/5")
    print(txt[:220])
except Exception as e:
    print("parse fail:", e)
    print(repr(txt[:300]))
