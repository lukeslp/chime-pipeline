#!/usr/bin/env python3
"""Chime 3 curation: a small fast model learns the judge's marks and scores the whole C4 pool. Luke Steuber.

The local model can mark about five sentences a second, so it marks a random sample and this script carries its
judgment to all 10.8 million pool sentences. A ridge regression on hashed word and character n-grams is fitted to
the judge's expected mark. One tenth of the marked sample is held out to report how well the fast model agrees
with the judge.

    student.py fit   --sample run/sample.txt --marks run/sample-marks.tsv --out run/student
    student.py score --model run/student --pool data/c4pool-20261114/pool.txt --out run/pool-scores.f32
    student.py choose --pool data/c4pool-20261114/pool.txt --scores run/pool-scores.f32 --k 1000000 --out run/c4judged-20261130
"""
import argparse, hashlib, json, time
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import hstack
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import Ridge

WORDS = HashingVectorizer(n_features=1 << 20, analyzer="word", ngram_range=(1, 2), lowercase=False, token_pattern=r"\S+", alternate_sign=False, norm="l2")
CHARS = HashingVectorizer(n_features=1 << 20, analyzer="char_wb", ngram_range=(2, 5), lowercase=False, alternate_sign=False, norm="l2")


def features(lines):
    return hstack([WORDS.transform(lines), CHARS.transform(lines)]).tocsr()


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""): h.update(block)
    return h.hexdigest()


def fit(a):
    lines = [l.rstrip("\n") for l in open(a.sample, encoding="utf-8")]
    rows = [r.split("\t") for r in open(a.marks)]
    idx = np.array([int(r[0]) for r in rows]); y = np.array([float(r[2]) for r in rows])
    held = np.array([int(hashlib.sha256(f"chime3-student\t{i}".encode()).hexdigest()[:8], 16) % 10 == 0 for i in idx])
    X = features([lines[i] for i in idx])
    best = None
    for alpha in (0.3, 1.0, 3.0):
        m = Ridge(alpha=alpha, solver="sag", random_state=20261130, max_iter=200).fit(X[~held], y[~held])
        p = m.predict(X[held]); rho = spearmanr(p, y[held]).statistic
        print(f"alpha {alpha}: held-out Spearman {rho:.3f}, Pearson {np.corrcoef(p, y[held])[0, 1]:.3f}")
        if best is None or rho > best[0]: best = (rho, alpha, m, p)
    rho, alpha, m, p = best
    yh = y[held]; top = p >= np.quantile(p, 0.9)
    report = dict(marked=len(y), held_out=int(held.sum()), alpha=alpha, spearman=round(float(rho), 4),
                  judge_mean_all=round(float(yh.mean()), 3), judge_mean_in_students_top_tenth=round(float(yh[top].mean()), 3),
                  share_of_students_top_tenth_the_judge_marks_3_or_more=round(float((yh[top] >= 3).mean()), 3),
                  share_of_all_the_judge_marks_3_or_more=round(float((yh >= 3).mean()), 3))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    joblib.dump(m, Path(a.out) / "ridge.joblib"); (Path(a.out) / "fit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def score(a):
    m = joblib.load(Path(a.model) / "ridge.joblib"); out = open(a.out, "wb"); t0 = time.time(); n = 0; buf = []
    def flush():
        nonlocal n
        if buf: m.predict(features(buf)).astype("<f4").tofile(out); n += len(buf); buf.clear()
    for line in open(a.pool, encoding="utf-8"):
        buf.append(line.rstrip("\n"))
        if len(buf) == 200_000: flush(); print(f"{n} scored, {time.time() - t0:.0f}s", flush=True)
    flush(); print(f"done: {n} scored in {time.time() - t0:.0f}s")


def choose(a):
    s = np.fromfile(a.scores, dtype="<f4"); order = np.argsort(-s, kind="stable")[:a.k]; keep = np.zeros(len(s), bool); keep[order] = True
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); words = 0; n = 0
    with open(out / "c4judged.txt", "w", encoding="utf-8") as f:
        for i, line in enumerate(open(a.pool, encoding="utf-8")):
            if keep[i]: f.write(line); words += len(line.split()); n += 1
    assert i + 1 == len(s), "scores and pool differ in length"
    manifest = dict(schema="localtype-c4-judged-v1", author="Luke Steuber", purpose="Chime 3 curation: pool sentences a local model's judgment ranks highest",
                    pool_sha256=sha256_of(a.pool), k=n, lowest_score_kept=round(float(s[order[-1]]), 4), mean_words=round(words / n, 2),
                    method="top k by a ridge regression fitted to a local model's marks (see fit.json and model/SELECTION.md)",
                    files={"c4judged.txt": dict(lines=n, sha256=sha256_of(out / "c4judged.txt"))})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n"); print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fit"); p.add_argument("--sample", required=True); p.add_argument("--marks", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("score"); p.add_argument("--model", required=True); p.add_argument("--pool", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("choose"); p.add_argument("--pool", required=True); p.add_argument("--scores", required=True); p.add_argument("--k", type=int, default=1_000_000); p.add_argument("--out", required=True)
    a = ap.parse_args(); dict(fit=fit, score=score, choose=choose)[a.cmd](a)
