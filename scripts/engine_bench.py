#!/usr/bin/env python3
"""engine_bench.py: compare local inference engines through their OpenAI-compatible endpoint.

Works against llama-server, inferzero, Magnitude, OpenVINO Model Server, vLLM: anything that serves
POST {base_url}/chat/completions with streaming. Standard library only.

For each prompt size it measures, on a cold request:
  - prompt tokens (from the server's usage report, else an estimate)
  - time to first token (TTFT) and prompt-reading speed (prompt tokens / TTFT)
  - decode speed (completion tokens after the first / time after the first token)
then repeats the same prompt with a short new question appended, to show what the prompt cache saves.
It then runs N tool-call turns and counts well-formed calls, and records MemAvailable before and after.

Example:
  python3 scripts/engine_bench.py --base-url http://127.0.0.1:8080/v1 --model qwen3.6 --label llamacpp \
      --corpus ~/llm-scaler --sizes 500,8000,32000 --max-tokens 400 --tool-turns 50 --out results.jsonl
"""
import argparse, json, os, sys, time, urllib.request, urllib.error, datetime, platform

CHARS_PER_TOKEN = 3.6  # rough for mixed code and prose; the real count is read back from the server

TOOLS = [
    {"type": "function", "function": {"name": "read_file", "description": "Read a text file and return its contents.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "run_command", "description": "Run a shell command and return its output.",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}, "timeout_s": {"type": "integer"}}, "required": ["command"]}}},
    {"type": "function", "function": {"name": "write_file", "description": "Write text to a file, replacing it.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}},
    {"type": "function", "function": {"name": "search_code", "description": "Search the repository for a regular expression.",
        "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}, "glob": {"type": "string"}}, "required": ["pattern"]}}},
]
TOOL_TASKS = [
    ("Show me what is in the file README.md.", "read_file"),
    ("List the files in the current directory using the shell.", "run_command"),
    ("Create a file named notes.txt containing the single line: hello.", "write_file"),
    ("Find every place in the repository where the word TODO appears.", "search_code"),
    ("Print the last 20 lines of the file /var/log/app.log.", None),
    ("Check how much free disk space this machine has.", "run_command"),
    ("Open src/main.py so we can review it.", "read_file"),
    ("Look for the function named parse_args across all Python files.", "search_code"),
    ("Save the text 'version = 2' into config.ini.", "write_file"),
    ("Run the test suite with pytest and show the result.", "run_command"),
]
REQUIRED = {t["function"]["name"]: t["function"]["parameters"]["required"] for t in TOOLS}
LEAK_MARKERS = ("<tool_call", "<function=", "</tool_call>", '"tool_calls"', "<|tool_call")


def mem_available_gib():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return round(int(line.split()[1]) / 1048576, 2)
    except OSError:
        pass
    return None


def build_corpus(path, need_chars):
    """Concatenate text files under path until need_chars is reached. Falls back to synthetic text."""
    chunks, total = [], 0
    path = os.path.expanduser(path) if path else None
    files = []
    if path and os.path.isfile(path):
        files = [path]
    elif path and os.path.isdir(path):
        for root, dirs, names in os.walk(path):
            dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in ("node_modules", "__pycache__", "build", "dist"))
            for n in sorted(names):
                if n.endswith((".md", ".py", ".sh", ".txt", ".c", ".cpp", ".h", ".rs", ".js", ".ts", ".yaml", ".yml", ".toml")):
                    files.append(os.path.join(root, n))
    for f in files:
        try:
            if os.path.getsize(f) > 400_000:
                continue
            text = open(f, encoding="utf-8", errors="ignore").read()
        except OSError:
            continue
        chunks.append(f"\n\n### FILE: {os.path.relpath(f, path) if os.path.isdir(path) else os.path.basename(f)}\n{text}")
        total += len(chunks[-1])
        if total >= need_chars:
            break
    i = 0
    while total < need_chars:  # not enough real text: pad with numbered filler so it cannot be deduplicated
        filler = f"\nLine {i}: the service reads configuration, validates each field, and logs result {i * 7919 % 10007}."
        chunks.append(filler); total += len(filler); i += 1
    return "".join(chunks)


def stream_chat(base_url, payload, api_key, timeout):
    """POST a streaming chat completion. Returns a dict of timings, text, tool calls and usage."""
    body = dict(payload, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})
    t0 = time.perf_counter()
    t_first = None
    pieces, content, reasoning, usage, finish = 0, [], [], None, None
    calls = {}
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        return {"error": f"HTTP {e.code}: {e.read()[:300].decode(errors='ignore')}"}
    except Exception as e:  # connection refused, timeout
        return {"error": f"{type(e).__name__}: {e}"}
    with resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                ev = json.loads(data)
            except ValueError:
                continue
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                got = False
                if d.get("content"):
                    content.append(d["content"]); got = True
                r = d.get("reasoning_content") or d.get("reasoning")
                if r:
                    reasoning.append(r); got = True
                for tc in d.get("tool_calls") or []:
                    got = True
                    slot = calls.setdefault(tc.get("index", 0), {"name": "", "arguments": ""})
                    fn = tc.get("function") or {}
                    slot["name"] += fn.get("name") or ""
                    slot["arguments"] += fn.get("arguments") or ""
                if got:
                    pieces += 1
                    if t_first is None:
                        t_first = time.perf_counter()
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
    t_end = time.perf_counter()
    return {"ttft_s": None if t_first is None else t_first - t0, "total_s": t_end - t0, "pieces": pieces,
            "content": "".join(content), "reasoning": "".join(reasoning), "usage": usage, "finish": finish,
            "tool_calls": [calls[k] for k in sorted(calls)]}


def speed_run(args, size, corpus_text, suffix):
    need = int(size * CHARS_PER_TOKEN)
    doc = corpus_text[:need]
    # A unique first line per run and per size: without it the 32K prompt would start with the 8K prompt
    # and an engine's prefix cache would hide the true cold cost. The cached repeat reuses the same line.
    msgs = [{"role": "system", "content": f"[bench {args.nonce} size {size}] You are a careful engineering assistant."},
            {"role": "user", "content": f"{doc}\n\n---\n{suffix}"}]
    payload = {"model": args.model, "messages": msgs, "max_tokens": args.max_tokens, "temperature": args.temperature, "top_p": 0.95}
    r = stream_chat(args.base_url, payload, args.api_key, args.timeout)
    if "error" in r:
        return {"size_target": size, "error": r["error"]}
    u = r["usage"] or {}
    ptoks = u.get("prompt_tokens") or int(len(json.dumps(msgs)) / CHARS_PER_TOKEN)
    ctoks = u.get("completion_tokens") or r["pieces"]
    cached = ((u.get("prompt_tokens_details") or {}).get("cached_tokens"))
    ttft = r["ttft_s"]
    gen_time = (r["total_s"] - ttft) if ttft is not None else None
    return {"size_target": size, "prompt_tokens": ptoks, "prompt_tokens_exact": bool(u.get("prompt_tokens")),
            "cached_tokens": cached, "completion_tokens": ctoks, "ttft_s": None if ttft is None else round(ttft, 3),
            "prompt_tok_s": None if not ttft else round(ptoks / ttft, 1),
            "decode_tok_s": None if not gen_time or ctoks < 2 else round((ctoks - 1) / gen_time, 2),
            "total_s": round(r["total_s"], 2), "finish": r["finish"]}


def tool_run(args, turn):
    task, expect = TOOL_TASKS[turn % len(TOOL_TASKS)]
    msgs = [{"role": "system", "content": "You are a coding agent. Use the provided tools to act; do not describe what you would do."},
            {"role": "user", "content": f"{task} (request {turn + 1})"}]
    payload = {"model": args.model, "messages": msgs, "tools": TOOLS, "tool_choice": "auto", "max_tokens": 512, "temperature": args.temperature}
    r = stream_chat(args.base_url, payload, args.api_key, args.timeout)
    if "error" in r:
        return {"turn": turn, "ok": False, "why": "request_error", "detail": r["error"][:200]}
    leaked = any(m in r["content"] for m in LEAK_MARKERS)
    if not r["tool_calls"]:
        return {"turn": turn, "ok": False, "why": "leaked_into_text" if leaked else "no_tool_call", "detail": r["content"][:160]}
    c = r["tool_calls"][0]
    if c["name"] not in REQUIRED:
        return {"turn": turn, "ok": False, "why": "unknown_tool", "detail": c["name"][:80]}
    try:
        a = json.loads(c["arguments"] or "{}")
    except ValueError:
        return {"turn": turn, "ok": False, "why": "arguments_not_json", "detail": c["arguments"][:160]}
    if not isinstance(a, dict) or any(k not in a for k in REQUIRED[c["name"]]):
        return {"turn": turn, "ok": False, "why": "missing_required_argument", "detail": c["arguments"][:160]}
    return {"turn": turn, "ok": True, "tool": c["name"], "expected_tool": expect, "matched_expected": expect in (None, c["name"]),
            "also_leaked_text": leaked, "finish": r["finish"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", required=True, help="e.g. http://127.0.0.1:8080/v1")
    ap.add_argument("--model", required=True, help="model id the server expects")
    ap.add_argument("--label", required=True, help="name for this engine in the results, e.g. llamacpp or inferzero")
    ap.add_argument("--corpus", default=None, help="file or directory of text to build long prompts from")
    ap.add_argument("--sizes", default="500,8000,32000", help="target prompt sizes in tokens")
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--tool-turns", type=int, default=50)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--timeout", type=float, default=900.0, help="seconds per request")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "none"))
    ap.add_argument("--out", default="engine_bench_results.jsonl")
    ap.add_argument("--skip-cached", action="store_true", help="skip the cached-prompt repeat")
    args = ap.parse_args()

    args.nonce = f"{int(time.time())}-{os.getpid()}"
    sizes = [int(s) for s in args.sizes.split(",") if s.strip()]
    corpus_text = build_corpus(args.corpus, int(max(sizes) * CHARS_PER_TOKEN) + 1000)
    run = {"label": args.label, "model": args.model, "base_url": args.base_url, "host": platform.node(),
           "started": datetime.datetime.now().isoformat(timespec="seconds"), "mem_available_gib_before": mem_available_gib(),
           "speed": [], "cached": [], "tools": None}
    print(f"== {args.label}  model={args.model}  {args.base_url}   MemAvailable before: {run['mem_available_gib_before']} GiB")
    print(f"{'target':>7} {'prompt':>7} {'TTFT s':>8} {'read tok/s':>11} {'decode tok/s':>13} {'out':>5}  note")
    for size in sizes:
        r = speed_run(args, size, corpus_text, "Summarise the material above in about 250 words, then list three concrete risks.")
        run["speed"].append(r)
        if "error" in r:
            print(f"{size:>7} ERROR {r['error'][:110]}"); continue
        note = "" if r["prompt_tokens_exact"] else "prompt tokens estimated"
        print(f"{size:>7} {r['prompt_tokens']:>7} {r['ttft_s']!s:>8} {r['prompt_tok_s']!s:>11} {r['decode_tok_s']!s:>13} {r['completion_tokens']:>5}  {note}")
        if not args.skip_cached:
            c = speed_run(args, size, corpus_text, "Now name the single most important file mentioned above and say why, in two sentences.")
            run["cached"].append(c)
            if "error" not in c:
                print(f"{'':>7} {'cached':>7} {c['ttft_s']!s:>8} {'':>11} {c['decode_tok_s']!s:>13} {c['completion_tokens']:>5}  same prompt, new question (cached_tokens={c['cached_tokens']})")
    if args.tool_turns > 0:
        results = [tool_run(args, i) for i in range(args.tool_turns)]
        ok = sum(1 for x in results if x["ok"])
        why = {}
        for x in results:
            if not x["ok"]:
                why[x["why"]] = why.get(x["why"], 0) + 1
        run["tools"] = {"turns": len(results), "well_formed": ok, "matched_expected_tool": sum(1 for x in results if x.get("matched_expected")),
                        "also_leaked_text": sum(1 for x in results if x.get("also_leaked_text")), "failures": why,
                        "examples": [x for x in results if not x["ok"]][:5]}
        print(f"tool calls: {ok}/{len(results)} well formed; failures: {why or 'none'}")
    run["mem_available_gib_after"] = mem_available_gib()
    print(f"MemAvailable after: {run['mem_available_gib_after']} GiB")
    with open(args.out, "a") as f:
        f.write(json.dumps(run) + "\n")
    print(f"appended to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
