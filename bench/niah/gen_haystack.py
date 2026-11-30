#!/usr/bin/env python3
"""Generate haystack files with planted needles for NIAH testing."""
import os, random, json

OUT = os.path.expanduser("~/niah")
random.seed(42)

FILLER_TEMPLATES = [
    '        self.{}_cache = {{}}  # populated lazily',
    '    def {}_handler(self, payload):',
    '        # TODO: revisit {} behavior after the migration',
    '        {}_count = self.metrics.get("{}", 0)',
    '        return self.{}_registry.setdefault(key, [])',
    '        log.debug("{}: retrying with backoff=%s", delay)',
    '    {}_timeout = max(30, int(os.environ.get("{}_TIMEOUT", 60)))',
    '        for {}_id in sorted(self.pending):',
    '        raise {}Error("unexpected state while syncing {}")',
    '        self._dirty.add(("{}", sequence_number))',
    '        await self.bus.publish("{}.changed", revision=rev)',
]
NOUNS = ["session", "worker", "buffer", "stream", "ledger", "partition", "cursor",
         "channel", "manifest", "snapshot", "gateway", "mapper", "index", "packet",
         "carrier", "policy", "counter", "viewer", "parser", "dial", "socket", "broker",
         "window", "ticker", "fragment", "anchor", "beacon", "clamp", "drift", "epoch"]

def line():
    t = random.choice(FILLER_TEMPLATES)
    n1, n2 = random.choice(NOUNS), random.choice(NOUNS)
    while n2 == n1:
        n2 = random.choice(NOUNS)
    return t.format(n1, n2)

def make_needles(depths):
    needles = []
    for i, frac in enumerate(depths):
        secret = "VK-" + "".join(random.choice("ABCDEFGHJKMNPQRSTUVWXYZ23456789") for _ in range(6))
        code = random.randint(100000, 999999)
        needles.append({
            "depth_frac": frac,
            "secret": secret,
            "code": code,
            "block": (
                f"    # ---- provisioning record (do not edit by hand) ----\n"
                f"    PROVISION_KEY_{i+1:02d} = \"{secret}\"\n"
                f"    PROVISION_CODE_{i+1:02d} = {code}  # rotate every 90 days\n"
                f"    def _verify_provision_{i+1:02d}(self, token):\n"
                f"        return token == \"{secret}\" and self.seq == {code}\n"
                f"    # ----------------------------------------------------\n"
            ),
        })
    return needles

def build(n_lines, depths, path, meta_path):
    needles = make_needles(depths)
    with open(path, "w") as f:
        f.write("# synthetic service module — filler for retrieval testing\n")
        f.write("import os\nimport logging\n\n\nclass ServiceBus:\n")
        for i in range(n_lines):
            for nd in needles:
                if int(n_lines * nd["depth_frac"]) == i:
                    f.write(nd["block"])
            f.write(line() + "\n")
        f.write("# end of module\n")
    meta = {"path": path, "n_lines": n_lines,
            "needles": [{k: v for k, v in nd.items() if k != "block"} for nd in needles]}
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    return meta

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    samples = [line() for _ in range(2000)]
    avg_chars = sum(len(s) for s in samples) / len(samples)
    tok_per_line = avg_chars / 4.0
    print(f"avg chars/line: {avg_chars:.1f}, est tokens/line: {tok_per_line:.2f}")

    depths = [0.10, 0.30, 0.50, 0.70, 0.90]
    targets = {
        "200k": 200000,
        "420k": 420000,
        "550k": 550000,
        "800k": 800000,
    }
    for name, tok in targets.items():
        n_lines = int(tok / tok_per_line)
        m = build(n_lines, depths, f"{OUT}/haystack_{name}.py", f"{OUT}/meta_{name}.json")
        sz = os.path.getsize(f"{OUT}/haystack_{name}.py") / 1e6
        print(f"{name}: {m['n_lines']} lines, {sz:.2f} MB")
    print("done")
