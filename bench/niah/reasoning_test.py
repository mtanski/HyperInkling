#!/usr/bin/env python3
"""Long-context reasoning quality test: multi-hop reasoning + loop detection at depth.

Builds a haystack of interlinked records (dependency chains), then asks questions
that require combining 2-3 records spread across the context. Detects:
  - correct multi-hop answers (exact match)
  - repetition loops (repeated n-grams / lines)
  - instruction drift (didn't follow output format)
Scoring is automatic.
"""
import json, re, sys, time, urllib.request

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8111
MODEL = "inkling-2-mini"

# ---------- build the reasoning haystack ----------
import random
random.seed(7)

def make_chain_haystack(target_tokens=200000):
    """Records: REC_{i}: owner=X, bucket=Y, amount=N; chains: REC_i inherits from REC_j."""
    n_records = int(target_tokens / 28)  # ~28 tokens per record line
    owners = ["aster", "borealis", "cinder", "dusk", "ember", "flint", "gale",
              "harbor", "ivory", "jasper", "kite", "lumen", "mirth", "noor",
              "onyx", "prism", "quill", "raven", "slate", "tundra"]
    buckets = ["alpha", "bravo", "charlie", "delta", "echo", "fox", "golf", "hotel"]
    records = {}
    lines = []
    for i in range(n_records):
        inherits = None
        if i >= 5 and random.random() < 0.3:
            inherits = random.randrange(0, i - 2)
        records[i] = {
            "owner": random.choice(owners),
            "bucket": random.choice(buckets),
            "amount": random.randrange(100, 9999),
            "inherits": inherits,
        }
        inh = f" inherits from REC_{inherits:05d};" if inherits is not None else ""
        lines.append(
            f"    REC_{i:05d}: owner = {records[i]['owner']}; bucket = {records[i]['bucket']}; "
            f"amount = {records[i]['amount']};{inh} status = settled."
        )
    # plant 3 multi-hop questions with verifiable answers:
    # Q1: root amount of a 3-hop chain (follow inherits twice)
    # Q2: total amount of all records owned by a specific owner (aggregate ~20-40 records)
    # Q3: bucket of the record a specific record inherits from
    hops = [r for r in records if records[r]["inherits"] is not None
            and records[records[r]["inherits"]]["inherits"] is not None]
    q1_mid = random.choice(hops)
    q1_root = records[records[q1_mid]["inherits"]]["inherits"]
    owner_counts = {}
    for r, rec in records.items():
        owner_counts.setdefault(rec["owner"], []).append(r)
    q2_owner = max(owner_counts, key=lambda o: len(owner_counts[o]))
    q2_total = sum(records[r]["amount"] for r in owner_counts[q2_owner])
    q2_n = len(owner_counts[q2_owner])
    q3_rec = random.choice(list(records))
    q3_target = records[q3_rec]["inherits"]
    questions = [
        {"q": f"Follow the inheritance chain starting at REC_{q1_mid:05d}: REC_{q1_mid:05d} inherits from another record, which itself inherits from a root record. What is the amount of that ROOT record? Answer with just the number.",
         "a": str(records[q1_root]["amount"]), "type": "3-hop-chain", "probe": f"REC_{q1_root:05d}"},
        {"q": f"Sum the amount of every record whose owner is {q2_owner}. Answer with just the total number.",
         "a": str(q2_total), "type": "aggregate", "probe": f"{q2_n} records"},
        {"q": f"REC_{q3_rec:05d} inherits from another record. What bucket does THAT record (the one it inherits from) belong to? Answer with just the bucket name.",
         "a": records[q3_target]["bucket"], "type": "1-hop", "probe": f"REC_{q3_target:05d}"},
    ]
    meta = {"records": n_records, "questions": questions,
            "q1_chain": [q1_mid, records[q1_mid]["inherits"], q1_root]}
    return "\n".join(lines), meta

hay, meta = make_chain_haystack()
print(f"haystack: {meta['records']} records, {len(hay)//4} est tokens")

def ask(question, max_tokens=400):
    prompt = hay + "\n\n" + question
    p = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
         "temperature": 0, "max_tokens": max_tokens}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(p).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    d = json.load(urllib.request.urlopen(req, timeout=2400))
    dt = time.time() - t0
    m = d["choices"][0]["message"]
    txt = (m.get("content") or "")
    reasoning = (m.get("reasoning") or "")
    return txt, reasoning, dt, d.get("usage", {})

def loop_metrics(text, reasoning):
    """Detect repetition loops in combined output."""
    full = (text + "\n" + reasoning).strip()
    if not full:
        return {"loop_score": 0.0, "max_repeat": 0, "distinct_ratio": 1.0}
    lines = [l for l in full.split("\n") if l.strip()]
    line_counts = {}
    for l in lines:
        line_counts[l] = line_counts.get(l, 0) + 1
    max_repeat = max(line_counts.values())
    # 8-gram repetition in the flat text
    words = full.split()
    grams = [" ".join(words[i:i+8]) for i in range(0, max(0, len(words)-8))]
    gc = {}
    for g in grams:
        gc[g] = gc.get(g, 0) + 1
    gmax = max(gc.values()) if gc else 0
    distinct_ratio = len(set(lines)) / len(lines) if lines else 1.0
    loop_score = min(1.0, (max_repeat - 1) / 10.0 + (gmax - 1) / 20.0)
    return {"loop_score": round(loop_score, 3), "max_line_repeat": max_repeat,
            "max_8gram_repeat": gmax, "distinct_ratio": round(distinct_ratio, 3)}

print("\n=== reasoning probes ===")
results = {"port": PORT, "probes": []}
for i, q in enumerate(meta["questions"]):
    txt, reasoning, dt, usage = ask(q["q"])
    lm = loop_metrics(txt, reasoning)
    num = re.findall(r"-?\d[\d,]*", txt.replace(",", ""))
    bucket_m = re.findall(r"\b(alpha|bravo|charlie|delta|echo|fox|golf|hotel)\b", txt, re.I)
    got = None
    if q["type"] != "aggregate":
        cands = [n for n in num if n != q["a"]]
        got = q["a"] if q["a"] in [n for n in num] else None
        if q["type"] == "1-hop":
            got = (bucket_m[0].lower() if bucket_m else None)
            ok = got == q["a"].lower()
        else:
            ok = q["a"] in [n for n in num]
    else:
        ok = q["a"] in [n for n in num]
    res = {"probe": q["type"], "expected": q["a"], "ok": ok, "wall_s": round(dt, 1),
           "prompt_tok": usage.get("prompt_tokens"), **lm}
    results["probes"].append(res)
    print(f"{q['type']:12s} ok={ok} loop={lm['loop_score']} wall={dt:.0f}s (expect {q['a']})")

# a 4th probe: pure instruction-following at depth (the drift test)
txt, reasoning, dt, usage = ask(
    "List the bucket names of records REC_00003, REC_00004 and REC_00005. "
    "Output ONLY three lines: REC_00003=<bucket> / REC_00004=<bucket> / REC_00005=<bucket>."
)
lm = loop_metrics(txt, reasoning)
fmt_ok = bool(re.search(r"REC_00003=\w+", txt)) and len(re.findall(r"REC_0000[345]=\w+", txt)) == 3
results["probes"].append({"probe": "format-3line", "expected": "3 lines", "ok": fmt_ok,
                          "wall_s": round(dt, 1), **lm})
print(f"format-3line ok={fmt_ok} loop={lm['loop_score']}")

loopy = sum(1 for p in results["probes"] if p["loop_score"] > 0.15)
correct = sum(1 for p in results["probes"] if p["ok"])
print(f"\nSUMMARY: correct={correct}/{len(results['probes'])} probes_with_loops={loopy}")
json.dump(results, open("/home/mtanski/niah/loop_results.json", "w"), indent=1)
print("saved: ~/niah/loop_results.json")
