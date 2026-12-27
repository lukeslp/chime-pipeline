"""Chime retrain Stage 6: a private corpus of collected text messages steers which public sentences Chime trains on. Luke Steuber.

The rule was fixed on November 14, 2026, before any line was chosen; model/SELECTION.md has it. Three steps:

    message_filter.py pool --c4 SHARD.json.gz ... --reference FILE ... --private-reference LABEL=FILE ... --out <root>/c4pool-20261114
        Public. Sentences from C4 documents, after corpus.clean, corpus.filter_reason and 3 to 25 words, deduped
        against the references and within the pool. Also counts, per lowercase word, how often it is capitalized
        where it does not start a sentence, for the proper-noun rule.

    message_filter.py choose --pool <pool dir> --messages <private pool.txt> --vocab vocab.txt --k 1000000 --seed 20261114
                             --private-out <dir under localtype-eval> --out <root>/c4chosen-20261114
        The filter. Importance resampling with hashed n-grams (Xie et al., 2023): bucket distributions for the
        messages and for the pool, a line's log-weight is the sum of log p(messages) - log p(pool) over its features,
        and C1 is a Gumbel top-k on those log-weights. C0 is a uniform draw of the same size. Only the two lists of
        public lines are written outside the private folder; the bucket counts stay in it.

    message_filter.py extra --stage3 <root>/extra-20261113 --chosen <root>/c4chosen-20261114 --out <root>/extra-20261114
        The Stage 3 extra lines byte for byte, then the C1 lines (source c4filtered) and the C0 lines (c4random), in
        model/extra_sources.py's layout, ready for its tokenize step.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import time
from collections import Counter
from pathlib import Path

from model import corpus
from model.extra_sources import reference_keys, sha256_of, word_key

SENTENCE_END = re.compile(r'(?<=[.!?])\s+')
MIN_WORDS, MAX_WORDS = 3, 25
BUCKETS = 1 << 16
PROPER_SHARE = 0.5
REPO = Path(__file__).resolve().parents[1]
RULE = 'model/SELECTION.md, the rule fixed November 14, 2026 (Stage 6)'
C4 = dict(
    name='C4 English (allenai/c4, en), two training shards', human_written=False, license='ODC-BY',
    license_page='https://huggingface.co/datasets/allenai/c4', checked='2026-11-14',
    attribution='C4 (Raffel et al., 2020), English variant from allenai/c4, ODC-BY; text drawn from Common Crawl',
    note='The dataset card: "We are releasing this dataset under the terms of ODC-BY. By using this, you are also '
         'bound by the Common Crawl terms of use in respect of the content contained in the dataset."')


def c4_documents(path: Path, counts: Counter):
    """The text of every document in one C4 shard (JSON lines, gzip)."""
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        for raw in f:
            counts['documents'] += 1
            yield json.loads(raw)['text']


def sentences(text: str):
    """Sentences of one document: each paragraph split after . ! or ? followed by whitespace."""
    for paragraph in text.split('\n'):
        for piece in SENTENCE_END.split(paragraph):
            piece = piece.strip()
            if piece:
                yield piece


def pool(a) -> dict:
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f'{out} exists; a new build goes under a new name')
    private = {}
    for item in a.private_reference:
        label, sep, path = item.partition('=')
        if not sep or not label:
            raise SystemExit('--private-reference takes LABEL=FILE')
        private[label] = Path(path)
    started = time.time()
    refs, public_read = reference_keys([Path(p) for p in a.reference])
    private_keys, private_read = reference_keys(private.values())
    refs |= private_keys
    counts, seen = Counter(), set()
    caps: dict[str, list[int]] = {}
    tmp = Path(str(out) + f'.{os.getpid()}.tmp')
    tmp.mkdir(parents=True)
    shards = [Path(p) for p in a.c4]
    with open(tmp / 'pool.txt', 'w', encoding='utf-8', newline='\n') as text:
        for shard in shards:
            for doc in c4_documents(shard, counts):
                for raw in sentences(doc):
                    counts['sentences'] += 1
                    line = corpus.clean(raw)
                    reason = corpus.filter_reason(line)
                    if reason:
                        counts['filter_' + reason] += 1
                        continue
                    words = corpus.WORD_RE.findall(line)
                    if not MIN_WORDS <= len(words) <= MAX_WORDS:
                        counts['length'] += 1
                        continue
                    key = word_key(line)
                    if key in refs:
                        counts['duplicate_of_reference'] += 1
                        continue
                    if key in seen:
                        counts['duplicate_within'] += 1
                        continue
                    seen.add(key)
                    counts['kept'] += 1
                    text.write(line + '\n')
                    for w in words[1:]:
                        c = caps.setdefault(w.lower(), [0, 0])
                        c[1] += 1
                        if w[0].isupper():
                            c[0] += 1
    proper = sorted(w for w, (up, n) in caps.items() if up > PROPER_SHARE * n)
    (tmp / 'proper.txt').write_text(''.join(w + '\n' for w in proper), encoding='utf-8')
    manifest = dict(
        schema='localtype-c4-pool-v1', author='Luke Steuber', purpose='Chime retrain Stage 6, the public pool',
        rule=RULE, source=C4,
        shards={p.name: dict(sha256=sha256_of(p), bytes=p.stat().st_size) for p in shards},
        steps=['paragraphs, then sentences after . ! or ? and whitespace', 'corpus.clean', 'corpus.filter_reason',
               f'{MIN_WORDS} to {MAX_WORDS} words (corpus.WORD_RE)', 'exact dedupe against the references',
               'exact dedupe within the pool, first kept wins'],
        proper_noun_rule=f'a lowercase word capitalized in more than {PROPER_SHARE:.0%} of its pool occurrences '
                         'that do not start a line', proper_nouns=len(proper),
        references=[dict(r, file=str(p)) for p, r in zip(a.reference, public_read)]
                   + [dict(r, label=label) for label, r in zip(private, private_read)],
        counts=dict(counts), lines=counts['kept'],
        files={n: dict(sha256=sha256_of(tmp / n), bytes=(tmp / n).stat().st_size) for n in ('pool.txt', 'proper.txt')},
        seconds=round(time.time() - started, 1), built_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        script_sha256=sha256_of(Path(__file__)), corpus_py_sha256=sha256_of(Path(corpus.__file__)))
    (tmp / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    tmp.rename(out)
    return {k: v for k, v in manifest.items() if k not in ('references',)}


def check_private_out(out: Path) -> None:
    """The messages and anything counted from them stay under a localtype-eval folder outside the repository."""
    resolved = out.resolve()
    if resolved == REPO or REPO in resolved.parents:
        raise SystemExit(f"{out} is inside the repository; the messages never go there")
    if 'localtype-eval' not in resolved.parts:
        raise SystemExit(f'{out} is not under a localtype-eval folder')


def allowed_words(vocab_path: Path, proper: set[str]) -> dict[str, int]:
    """Word -> index for vocabulary words the filter may see: whole lowercase words, minus the pool's proper nouns."""
    words = {}
    for line in vocab_path.read_text(encoding='utf-8').splitlines():
        if line and line == line.lower() and corpus.WORD_RE.fullmatch(line) and line not in proper:
            words[line] = len(words)
    return words


def mix(keys):
    """splitmix64 of an unsigned 64-bit array, the bucket hash."""
    import numpy as np
    with np.errstate(over='ignore'):
        z = keys.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def features(lines, words: dict[str, int]):
    """Per-line feature buckets as (buckets, line index of each). A feature is a seen word or two adjacent seen words."""
    from array import array
    import numpy as np
    ids, starts = array('q'), array('q', [0])
    for line in lines:
        ids.extend(words.get(w.lower(), -1) for w in corpus.WORD_RE.findall(line))
        starts.append(len(ids))
    ids = np.frombuffer(ids, dtype=np.int64)
    starts = np.frombuffer(starts, dtype=np.int64)
    line_of = np.repeat(np.arange(len(starts) - 1), np.diff(starts))
    uni = ids >= 0
    pair = np.zeros(len(ids), dtype=bool)
    if len(ids) > 1:
        same = line_of[:-1] == line_of[1:]
        pair[:-1] = uni[:-1] & uni[1:] & same
    one = ids[uni] + 1
    two = (ids[:-1][pair[:-1]] + 1) * (1 << 20) + (ids[1:][pair[:-1]] + 1) + (1 << 42)
    buckets = np.concatenate([mix(one), mix(two)]) % np.uint64(BUCKETS)
    owner = np.concatenate([line_of[uni], line_of[:-1][pair[:-1]]])
    return buckets.astype(np.int64), owner, len(starts) - 1


def choose(a) -> dict:
    import numpy as np
    pool_dir, out, private_out = Path(a.pool), Path(a.out), Path(a.private_out)
    check_private_out(Path(a.messages))
    check_private_out(private_out)
    if out.exists() or private_out.exists():
        raise SystemExit('the output folders must be new')
    pool_manifest = json.loads((pool_dir / 'manifest.json').read_text())
    for name, entry in pool_manifest['files'].items():
        if sha256_of(pool_dir / name) != entry['sha256']:
            raise SystemExit(f'{name} changed since the pool was built')
    proper = set((pool_dir / 'proper.txt').read_text(encoding='utf-8').split())
    words = allowed_words(Path(a.vocab), proper)
    lines = (pool_dir / 'pool.txt').read_text(encoding='utf-8').splitlines()
    messages = Path(a.messages).read_text(encoding='utf-8').splitlines()
    if a.k > len(lines):
        raise SystemExit(f'--k {a.k} is more than the pool\'s {len(lines)} lines')
    r_buckets, r_owner, n = features(lines, words)
    t_buckets, _, _ = features(messages, words)
    raw = np.bincount(r_buckets, minlength=BUCKETS).astype(np.float64)
    target = np.bincount(t_buckets, minlength=BUCKETS).astype(np.float64)
    llr = np.log((target + 1) / (target.sum() + BUCKETS)) - np.log((raw + 1) / (raw.sum() + BUCKETS))
    logw = np.bincount(r_owner, weights=llr[r_buckets], minlength=n)
    has = np.bincount(r_owner, minlength=n) > 0
    keys = logw + np.random.default_rng(a.seed).gumbel(size=n)
    keys[~has] = -np.inf
    if int(has.sum()) < a.k:
        raise SystemExit('fewer lines with a feature than --k')
    filtered = np.sort(np.argpartition(-keys, a.k - 1)[:a.k])
    uniform = np.sort(np.random.default_rng(a.seed).choice(n, size=a.k, replace=False))
    old = os.umask(0o077)
    try:
        private_out.mkdir(parents=True, mode=0o700)
        np.savez(private_out / 'buckets.npz', target=target, raw=raw)
        stats = dict(messages=len(messages), message_features=int(len(t_buckets)), pool_lines=n,
                     pool_lines_with_a_feature=int(has.sum()), allowed_words=len(words), proper_nouns_dropped=len(proper),
                     logw_quantiles={q: float(np.quantile(logw[has], q)) for q in (0.01, 0.5, 0.9, 0.99)},
                     chosen_logw_median=float(np.median(logw[filtered])))
        (private_out / 'manifest.json').write_text(json.dumps(dict(
            rule=RULE, messages_sha256=sha256_of(Path(a.messages)),
            pool_manifest_sha256=sha256_of(pool_dir / 'manifest.json'), stats=stats,
            files={'buckets.npz': sha256_of(private_out / 'buckets.npz')}), indent=2) + '\n')
    finally:
        os.umask(old)
    tmp = Path(str(out) + f'.{os.getpid()}.tmp')
    tmp.mkdir(parents=True)
    picked = {}
    for name, idx in (('c4filtered.txt', filtered), ('c4random.txt', uniform)):
        with open(tmp / name, 'w', encoding='utf-8', newline='\n') as f:
            for i in idx:
                f.write(lines[i] + '\n')
        words_in = [len(corpus.WORD_RE.findall(lines[i])) for i in idx]
        picked[name] = dict(lines=len(idx), mean_words=round(sum(words_in) / len(words_in), 2),
                            overlap_with_other=None, sha256=sha256_of(tmp / name))
    both = len(np.intersect1d(filtered, uniform, assume_unique=True))
    for entry in picked.values():
        entry['overlap_with_other'] = both
    manifest = dict(
        schema='localtype-c4-chosen-v1', author='Luke Steuber', purpose='Chime retrain Stage 6, the two chosen lists',
        rule=RULE,
        pool_manifest_sha256=sha256_of(pool_dir / 'manifest.json'), source=C4, k=a.k, seed=a.seed, buckets=BUCKETS,
        method=dict(c4filtered='Gumbel top-k on the sum over a line\'s features of log p(messages) - log p(pool), '
                                'add-one smoothed hashed unigram and bigram buckets over vocab-v3 words minus the '
                                'pool\'s proper nouns; the messages\' counts stay private',
                    c4random='a uniform draw without replacement, same size and seed'),
        files=picked)
    (tmp / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    tmp.rename(out)
    return dict(public=manifest['files'], private_stats=stats)


def extra(a) -> dict:
    stage3, chosen, out = Path(a.stage3), Path(a.chosen), Path(a.out)
    if out.exists():
        raise SystemExit(f'{out} exists; a new build goes under a new name')
    s3 = json.loads((stage3 / 'manifest.json').read_text())
    ch = json.loads((chosen / 'manifest.json').read_text())
    for folder, manifest in ((stage3, s3), (chosen, ch)):
        for name, entry in manifest['files'].items():
            if sha256_of(folder / name) != entry['sha256']:
                raise SystemExit(f'{folder / name} changed since it was built')
    tmp = Path(str(out) + f'.{os.getpid()}.tmp')
    tmp.mkdir(parents=True)
    new = {'c4filtered': 'c4filtered.txt', 'c4random': 'c4random.txt'}
    lines = s3['lines']
    with open(tmp / 'train.txt', 'w', encoding='utf-8', newline='\n') as text, \
            open(tmp / 'train.sources.txt', 'w', encoding='utf-8', newline='\n') as labels:
        with open(stage3 / 'train.txt', encoding='utf-8') as f:
            for line in f:
                text.write(line)
        with open(stage3 / 'train.sources.txt', encoding='utf-8') as f:
            for line in f:
                labels.write(line)
        for source, name in new.items():
            with open(chosen / name, encoding='utf-8') as f:
                for line in f:
                    text.write(line)
                    labels.write(source + '\n')
                    lines += 1
    manifest = dict(
        schema='localtype-extra-lines-v1', author='Luke Steuber', purpose='Chime retrain Stage 6, the messages filter',
        rule=RULE,
        source_order=list(s3['source_order']) + list(new),
        sources=dict(s3['sources'], **{src: dict(C4, chosen=ch['method'][src], lines=ch['files'][f]['lines'])
                                       for src, f in new.items()}),
        stage3_manifest_sha256=sha256_of(stage3 / 'manifest.json'), chosen_manifest_sha256=sha256_of(chosen / 'manifest.json'),
        steps=['the Stage 3 extra lines byte for byte', 'then c4filtered, then c4random, each as chosen'],
        files={n: dict(sha256=sha256_of(tmp / n), bytes=(tmp / n).stat().st_size) for n in ('train.txt', 'train.sources.txt')},
        lines=lines, built_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), script_sha256=sha256_of(Path(__file__)))
    (tmp / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    tmp.rename(out)
    return dict(lines=lines, sources=manifest['source_order'])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    b = sub.add_parser('pool')
    b.add_argument('--c4', action='append', required=True)
    b.add_argument('--reference', action='append', default=[])
    b.add_argument('--private-reference', action='append', default=[])
    b.add_argument('--out', required=True)
    c = sub.add_parser('choose')
    c.add_argument('--pool', required=True)
    c.add_argument('--messages', required=True)
    c.add_argument('--vocab', required=True)
    c.add_argument('--k', type=int, required=True)
    c.add_argument('--seed', type=int, required=True)
    c.add_argument('--private-out', required=True)
    c.add_argument('--out', required=True)
    e = sub.add_parser('extra')
    e.add_argument('--stage3', required=True)
    e.add_argument('--chosen', required=True)
    e.add_argument('--out', required=True)
    a = p.parse_args(argv)
    result = {'pool': pool, 'choose': choose, 'extra': extra}[a.command](a)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
