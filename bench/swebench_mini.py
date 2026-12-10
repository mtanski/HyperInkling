#!/usr/bin/env python3
"""Minimal but correct SWE-bench_Verified subset runner.

Fixes vs. the ad-hoc /tmp harness:
- structured read_file/grep tools (bounded, line-ranged) instead of raw cat/grep dumps
- edit_file requires a unique exact match (no silent first-match replacement)
- in-loop targeted test execution by the agent, 50-step budget by default
- retrieval prelude: BM25-lite over repo .py files from the issue text only
  (no ground-truth test_patch leakage into the agent context)
- scoring with the exact FAIL_TO_PASS labels (+ optional PASS_TO_PASS sample),
  after resetting tests/ and applying the ground-truth test patch
- Django env: venv with setuptools (distutils shim for Python 3.12)

Usage:
  python3 bench/swebench_mini.py [--limit 5] [--steps 50] [--temperature 0.6]
                                 [--base-url http://127.0.0.1:8080] [--model inkling-2-mini]
                                 [--workdir /tmp/swebench_mini] [--ptp 15]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import time
import urllib.request
from collections import Counter, defaultdict

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a bash command in the repository root. Output is truncated; prefer read_file/grep for exploration.",
            "parameters": {
                "type": "object",
                "properties": {"cmd": {"type": "string"}},
                "required": ["cmd"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file with line numbers. Use offset (1-indexed) and limit (max 400).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "offset": {"type": "integer"},
                    "limit": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": "Search .py files for a regex pattern. Returns at most 120 matches with file:line.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace a unique exact string in a file. Fails if old_str is missing or occurs more than once — include more context to disambiguate.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_str": {"type": "string"},
                    "new_str": {"type": "string"},
                },
                "required": ["path", "old_str", "new_str"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "done",
            "description": "Call when the fix is complete and targeted tests pass (or as far as you can verify).",
            "parameters": {
                "type": "object",
                "properties": {"summary": {"type": "string"}},
                "required": ["summary"],
            },
        },
    },
]

STOPWORDS = set(
    "the a an and or of to in is are was were be been it its this that with for on as at by from".split()
)


def tokenize(text: str) -> list[str]:
    return [
        t
        for t in re.findall(r"[a-zA-Z_][a-zA-Z0-9_]{2,}", text.lower())
        if t not in STOPWORDS
    ]


def retrieve_candidates(repo: str, issue: str, topn: int = 8) -> list[str]:
    """BM25-lite over django/ .py files (and tests/) using issue tokens only."""
    q_tokens = tokenize(issue)
    q_counts = Counter(q_tokens)
    docs: dict[str, Counter] = {}
    df: Counter = Counter()
    root = os.path.join(repo, "django")
    if not os.path.isdir(root):
        root = repo
    for dirpath, _dirs, files in os.walk(root):
        if "__pycache__" in dirpath:
            continue
        for fn in files:
            if not fn.endswith(".py"):
                continue
            path = os.path.join(dirpath, fn)
            try:
                text = open(path, encoding="utf-8", errors="ignore").read()
            except OSError:
                continue
            rel = os.path.relpath(path, repo)
            # Filename weight: identifiers in the path itself
            counts = Counter(tokenize(text))
            for tok in tokenize(rel.replace("/", " ")):
                counts[tok] += 3
            docs[rel] = counts
            for tok in counts:
                df[tok] += 1
    n_docs = max(1, len(docs))
    scores: dict[str, float] = defaultdict(float)
    for tok, qf in q_counts.items():
        idf = math.log(1 + (n_docs - df.get(tok, 0) + 0.5) / (df.get(tok, 0) + 0.5))
        for rel, counts in docs.items():
            tf = counts.get(tok, 0)
            if tf:
                scores[rel] += qf * idf * (1 + math.log(tf))
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    return [p for p, _ in ranked[:topn]]


def fetch_tasks(repo_filter: str, limit: int) -> list[dict]:
    picked: list[dict] = []
    for offset in (0, 100, 200):
        if len(picked) >= limit:
            break
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=princeton-nlp%2FSWE-bench_Verified&config=default&split=test&offset={offset}&length=100"
        )
        with urllib.request.urlopen(url, timeout=30) as r:
            data = json.loads(r.read())
        for x in data["rows"]:
            row = x["row"]
            if repo_filter and repo_filter not in row["repo"]:
                continue
            picked.append(
                {
                    "instance_id": row["instance_id"],
                    "repo": row["repo"],
                    "base_commit": row["base_commit"],
                    "problem_statement": row["problem_statement"],
                    "test_patch": row["test_patch"],
                    "FAIL_TO_PASS": row["FAIL_TO_PASS"],
                    "PASS_TO_PASS": row["PASS_TO_PASS"],
                }
            )
            if len(picked) >= limit:
                break
    return picked


def parse_labels(raw) -> list[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw]
    try:
        v = json.loads(raw)
        return [str(x) for x in v] if isinstance(v, list) else []
    except Exception:
        return []


class Harness:
    def __init__(self, repo: str, py: str, base_url: str, model: str, llm=None):
        self.repo = repo
        self.py = py
        self.base_url = base_url
        self.model = model
        self.llm = llm

    # --- tools -------------------------------------------------------------
    def run_bash(self, cmd: str) -> str:
        try:
            p = subprocess.run(
                ["bash", "-lc", cmd], cwd=self.repo, capture_output=True, text=True, timeout=120
            )
            out = (p.stdout + "\n" + p.stderr).strip()
            if len(out) > 8000:
                out = out[:5000] + "\n...[truncated]...\n" + out[-2500:]
            return out or f"(exit {p.returncode}, no output)"
        except subprocess.TimeoutExpired:
            return "Error: command timed out after 120s"
        except Exception as e:  # noqa: BLE001
            return f"Error: {e}"

    def run_read(self, path: str, offset: int = 1, limit: int = 200) -> str:
        fp = path if os.path.isabs(path) else os.path.join(self.repo, path)
        try:
            lines = open(fp, encoding="utf-8", errors="replace").read().splitlines()
        except OSError as e:
            return f"Error: {e}"
        offset = max(1, int(offset or 1))
        limit = min(max(1, int(limit or 200)), 400)
        chunk = lines[offset - 1 : offset - 1 + limit]
        body = "\n".join(f"{offset + i}: {line}" for i, line in enumerate(chunk))
        return f"{path} ({len(lines)} lines, showing {offset}-{offset + len(chunk) - 1}):\n{body}"

    def run_grep(self, pattern: str, path: str = "") -> str:
        target = os.path.join(self.repo, path) if path else self.repo
        try:
            p = subprocess.run(
                ["rg", "-n", "--max-count=5", "-g", "*.py", pattern, target],
                capture_output=True,
                text=True,
                timeout=30,
            )
            out = p.stdout.strip()
            if not out:
                p2 = subprocess.run(
                    ["grep", "-rn", "--include=*.py", "-E", pattern, target],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                out = p2.stdout.strip()
        except FileNotFoundError:
            p = subprocess.run(
                ["grep", "-rn", "--include=*.py", "-E", pattern, target],
                capture_output=True,
                text=True,
                timeout=30,
            )
            out = p.stdout.strip()
        lines = out.splitlines()
        if len(lines) > 120:
            lines = lines[:120] + [f"... [{len(lines) - 120} more matches truncated]"]
        # Make paths repo-relative for readability
        return "\n".join(
            line.replace(self.repo + "/", "") for line in lines
        ) or "(no matches)"

    def run_edit(self, path: str, old_str: str, new_str: str) -> str:
        fp = path if os.path.isabs(path) else os.path.join(self.repo, path)
        try:
            s = open(fp, encoding="utf-8").read()
        except OSError as e:
            return f"Error: {e}"
        n = s.count(old_str)
        if n == 0:
            return f"Error: old_str not found in {path} (read the exact lines first)"
        if n > 1:
            return f"Error: old_str occurs {n} times in {path}; include more surrounding context to make it unique"
        open(fp, "w", encoding="utf-8").write(s.replace(old_str, new_str, 1))
        return f"Edited {path}"

    def run_tool(self, name: str, args: dict) -> str:
        if name == "bash":
            return self.run_bash(str(args.get("cmd", "")))
        if name == "read_file":
            return self.run_read(
                str(args.get("path", "")), int(args.get("offset") or 1), int(args.get("limit") or 200)
            )
        if name == "grep":
            return self.run_grep(str(args.get("pattern", "")), str(args.get("path") or ""))
        if name == "edit_file":
            return self.run_edit(
                str(args.get("path", "")), str(args.get("old_str", "")), str(args.get("new_str", ""))
            )
        return "ok"

    # --- agent loop ----------------------------------------------------------
    def chat(self, messages: list[dict], temperature: float, max_tokens: int) -> dict:
        if self.llm is not None:
            from vllm import SamplingParams

            out = self.llm.chat(
                [messages],
                SamplingParams(temperature=temperature, max_tokens=max_tokens),
                tools=TOOLS,
                use_tqdm=False,
            )[0].outputs[0]
            tcs = []
            for tc in getattr(out, "tool_calls", []) or []:
                fn = tc.function
                tcs.append(
                    {
                        "id": getattr(tc, "id", "call_offline"),
                        "type": "function",
                        "function": {
                            "name": fn.name,
                            "arguments": fn.arguments if isinstance(fn.arguments, str) else json.dumps(fn.arguments),
                        },
                    }
                )
            return {"role": "assistant", "content": out.text, "tool_calls": tcs}
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(
                {
                    "model": self.model,
                    "messages": messages,
                    "tools": TOOLS,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                }
            ).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=180) as r:
            return json.loads(r.read())["choices"][0]["message"]

    def solve(self, task: dict, steps: int, temperature: float) -> tuple[int, int]:
        subprocess.run(
            ["git", "-C", self.repo, "reset", "--hard", task["base_commit"]],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            ["git", "-C", self.repo, "clean", "-fd"], check=True, capture_output=True
        )
        cands = retrieve_candidates(self.repo, task["problem_statement"])
        cand_txt = "\n".join(f"- {c}" for c in cands) or "(none)"
        msgs = [
            {
                "role": "system",
                "content": (
                    "You are a software engineer fixing a bug in a Django checkout. "
                    "Workflow: grep/read to locate the bug, make a minimal edit with edit_file, "
                    f"then run targeted tests with bash using exactly: {self.py} tests/runtests.py <dotted.test.labels> "
                    "and iterate on failures. Do not edit tests. Call `done` only after targeted tests pass."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"{task['problem_statement']}\n\n"
                    f"Candidate files (retrieved from the issue text, verify before trusting):\n{cand_txt}"
                ),
            },
        ]
        nudges = 0
        for step in range(steps):
            msg = self.chat(msgs, temperature, 4096)
            msgs.append(msg)
            tcs = msg.get("tool_calls") or []
            if not tcs:
                nudges += 1
                if nudges > 3:
                    break
                msgs.append(
                    {
                        "role": "user",
                        "content": "Continue with tools (`grep`/`read_file`/`edit_file`/`bash`) to fix and test, or call `done`.",
                    }
                )
                continue
            finished = False
            for tc in tcs:
                fn = tc["function"]["name"]
                try:
                    args = json.loads(tc["function"]["arguments"] or "{}")
                except Exception:
                    args = {}
                if fn == "done":
                    finished = True
                    res = "done"
                else:
                    res = self.run_tool(fn, args)
                msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": res})
            if finished:
                return step + 1, nudges
        return steps, nudges


def git_out(repo: str, *args: str, input_text: str | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", repo, *args],
        input=input_text,
        capture_output=True,
        text=True,
        timeout=120,
    )


def score_task(h: Harness, task: dict, ptp_sample: int) -> dict:
    repo = h.repo
    patch = git_out(repo, "diff").stdout
    # Reset tests/ to base, then apply ground-truth test patch for scoring only.
    git_out(repo, "checkout", task["base_commit"], "--", "tests")
    git_out(repo, "clean", "-fd", "tests")
    ap = git_out(repo, "apply", "-", input_text=task["test_patch"])
    if ap.returncode != 0:
        return {"passed": False, "patch_bytes": len(patch), "rc": ap.returncode, "stage": "apply_test_patch"}

    f2p = parse_labels(task["FAIL_TO_PASS"])
    tr = subprocess.run(
        [h.py, "tests/runtests.py", "--verbosity", "1", *f2p],
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=300,
    )
    f2p_ok = tr.returncode == 0 and bool(patch.strip())
    result = {
        "passed": bool(f2p_ok),
        "patch_bytes": len(patch),
        "rc": tr.returncode,
        "stage": "f2p",
        "f2p": f2p,
        "f2p_rc": tr.returncode,
    }
    if ptp_sample > 0:
        ptp = parse_labels(task["PASS_TO_PASS"])[:ptp_sample]
        if ptp:
            tp = subprocess.run(
                [h.py, "tests/runtests.py", "--verbosity", "1", *ptp],
                cwd=repo,
                capture_output=True,
                text=True,
                timeout=300,
            )
            result["ptp_rc"] = tp.returncode
            result["passed"] = bool(f2p_ok and tp.returncode == 0)
            result["stage"] = "f2p+ptp"
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="inkling-2-mini")
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--repo-filter", default="django/django")
    ap.add_argument("--workdir", default="/tmp/swebench_mini")
    ap.add_argument("--ptp", type=int, default=0, help="sample size for PASS_TO_PASS check (0=off)")
    ap.add_argument("--out", default="")
    ap.add_argument("--offline", action="store_true", help="run an in-process LLM only for this eval (no server)")
    ap.add_argument("--offline-model", default="/home/mtanski/hyperinkling/models/Inkling-2-Mini-W4A16-g128-gptq")
    ap.add_argument("--offline-max-len", type=int, default=8192)
    args = ap.parse_args()

    os.makedirs(args.workdir, exist_ok=True)
    repo = os.path.join(args.workdir, "django")
    if not os.path.isdir(os.path.join(repo, ".git")):
        subprocess.run(
            ["git", "clone", "--quiet", "https://github.com/django/django.git", repo], check=True
        )
    venv_py = os.path.join(args.workdir, "venv", "bin", "python")
    if not os.path.exists(venv_py):
        subprocess.run(
            ["uv", "venv", "-q", os.path.join(args.workdir, "venv"), "--python", "3.12"], check=True
        )
        subprocess.run(
            ["uv", "pip", "install", "-q", "--python", venv_py, "asgiref", "sqlparse", "pytz", "setuptools"],
            check=True,
        )
    else:
        # setuptools provides the distutils shim Django needs on Python 3.12
        subprocess.run(
            ["uv", "pip", "install", "-q", "--python", venv_py, "setuptools"], check=False
        )

    llm = None
    if args.offline:
        from vllm import LLM

        # Minimal experiment footprint: one in-process engine, 1 seq, 8K ctx,
        # eager (no CUDA-graph capture), exits with this script. Does not
        # touch the user-facing llama-swap service on :8080.
        llm = LLM(
            args.offline_model,
            max_model_len=args.offline_max_len,
            max_num_seqs=1,
            max_num_batched_tokens=2048,
            kv_cache_dtype="fp8",
            gpu_memory_utilization=0.88,
            limit_mm_per_prompt={"image": 0},
            enforce_eager=True,
        )

    # Wait for server health (llama-swap may be cold-loading a recipe).
    for _ in range(120 if llm is None else 0):
        try:
            with urllib.request.urlopen(f"{args.base_url}/health", timeout=2) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(2)
    else:
        if llm is None:
            raise RuntimeError(f"Server not healthy at {args.base_url} after 240s")

    tasks = fetch_tasks(args.repo_filter, args.limit)
    print(f"Selected {len(tasks)} tasks:", [t["instance_id"] for t in tasks], flush=True)

    h = Harness(repo, venv_py, args.base_url, args.model, llm=llm)
    results = []
    for task in tasks:
        t0 = time.perf_counter()
        steps_used, nudges = h.solve(task, args.steps, args.temperature)
        dt = time.perf_counter() - t0
        sc = score_task(h, task, args.ptp)
        sc.update(
            {
                "instance_id": task["instance_id"],
                "steps": steps_used,
                "nudges": nudges,
                "time_s": round(dt, 1),
            }
        )
        results.append(sc)
        print(
            f"{task['instance_id']}: passed={sc['passed']} rc={sc['rc']} stage={sc['stage']} "
            f"patch_bytes={sc['patch_bytes']} steps={steps_used} nudges={nudges} time={dt:.1f}s",
            flush=True,
        )

    n_pass = sum(1 for r in results if r["passed"])
    print(f"\nSUMMARY: {n_pass}/{len(results)} passed (F2P exact labels{', +PTP sample' if args.ptp else ''})")
    out = args.out or os.path.join(args.workdir, "results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results written to {out}")


if __name__ == "__main__":
    main()
