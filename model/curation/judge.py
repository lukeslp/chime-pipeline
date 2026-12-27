#!/usr/bin/env python3
"""Chime 3 curation: a local model marks public C4 sentences for "would someone type this to a friend?". Luke Steuber.

One request per sentence to a local Ollama model. The model answers with one digit, 0 to 5, and the
row keeps the probability it gave each digit, so the mark is a number between 0 and 5, not only the top digit.
Output TSV: line number in the input, top digit, expected mark, p0 to p5. Resumable: rows already in the
output are skipped. Nothing leaves the machine.

    judge.py --in sample.txt --out marks.tsv [--model gemma4:12b-mlx] [--limit N]
"""
import argparse, json, math, sys, time, urllib.request

PROMPT = """How much does this sentence read like something a person typed on their phone to someone they know (a text, a chat message, a quick reply)? Judge the register, not the polish: fragments, lowercase, slang, typos and bluntness are fine, and tidy grammar earns nothing.

5 = a message to a specific person: it addresses them, answers them, asks them something, or makes plans with them.
4 = personal and chatty: a reaction, a feeling, an opinion or everyday news, said the way people say it to friends.
3 = casual first-person writing, but told to an audience, like a blog post, a forum post or a review.
2 = ordinary general prose: neutral statements, explanations, narration, instructions.
1 = formal or professional writing: news, business, academic, technical.
0 = not sentences people write to each other: marketing, product listings, search-engine filler, legal text, headings, lists, fragments of names or numbers.

Answer with one digit.

Sentence: {s}
Digit:"""
LEVELS = 6


def ask(model, sentence, url, timeout=120):
    req = dict(model=model, messages=[{"role": "user", "content": PROMPT.format(s=sentence)}], stream=False, think=False,
               logprobs=True, top_logprobs=8, options=dict(temperature=0, num_predict=1), keep_alive="4h")
    r = urllib.request.Request(url + "/api/chat", data=json.dumps(req).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=timeout) as f:
        d = json.load(f)
    p = [0.0] * LEVELS
    for t in d["logprobs"][0]["top_logprobs"]:
        tok = t["token"].strip()
        if len(tok) == 1 and tok.isdigit() and int(tok) < LEVELS: p[int(tok)] += math.exp(t["logprob"])
    z = sum(p)
    if z < 0.5: raise ValueError(f"digits hold only {z:.2f} of the probability")
    p = [x / z for x in p]
    return max(range(LEVELS), key=p.__getitem__), sum(i * x for i, x in enumerate(p)), p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="gemma4:12b-mlx"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--url", default="http://localhost:11434")
    a = ap.parse_args()
    lines = [l.rstrip("\n") for l in open(a.inp, encoding="utf-8")]
    if a.limit: lines = lines[:a.limit]
    done = set()
    try:
        for row in open(a.out): done.add(int(row.split("\t")[0]))
    except FileNotFoundError: pass
    todo = [i for i in range(len(lines)) if i not in done]
    out = open(a.out, "a"); t0 = time.time(); n = bad = 0
    for i in todo:
        res = None
        for attempt in range(3):
            try: res = ask(a.model, lines[i], a.url); break
            except Exception as e: err = e; time.sleep(2 * attempt)
        if res is None:
            bad += 1; print(f"line {i} failed: {err}", file=sys.stderr, flush=True)
            if bad > 200 and bad > n: sys.exit("too many failures, stopping")
            continue
        top, exp, p = res
        out.write(f"{i}\t{top}\t{exp:.4f}\t" + "\t".join(f"{x:.4f}" for x in p) + "\n"); n += 1
        if n % 200 == 0:
            out.flush(); dt = time.time() - t0
            print(f"{n}/{len(todo)} marked, {bad} failed, {n / dt:.2f} lines/s, about {(len(todo) - n) / (n / dt) / 3600:.1f} h left", file=sys.stderr, flush=True)
    out.flush(); dt = time.time() - t0
    print(f"done: {n} marked, {bad} failed, {dt:.0f}s, {n / max(dt, 1e-9):.2f} lines/s")


if __name__ == "__main__":
    main()
