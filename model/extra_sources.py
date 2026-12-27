"""Extra human-written training lines for the Chime retrain's Stage 3. Luke Steuber.

Tatoeba's English sentences and the user turns of MultiWOZ 2.2's training
dialogues (model/SELECTION.md says which released model used what). Each line passes model/corpus.py's own clean(); Tatoeba lines that
name one of its stock characters are dropped first; then corpus.filter_reason()
and exact dedupe on the corpus's word key, within the new lines (Tatoeba read
first) and against every line of the reference files.

`build` writes a corpus directory the token cache understands (train.txt and
train.sources.txt) and manifest.json. `tokenize` then fills the token cache with
the vocabulary and tokenizer a package was built on, refusing any other.

    python -m model.extra_sources build --tatoeba FILE --multiwoz-commit SHA --multiwoz DIR \
        --reference FILE ... --private-reference LABEL=FILE ... --out DIR
    python -m model.extra_sources tokenize --out DIR --vocab FILE --expect-fingerprint PREFIX
"""
from __future__ import annotations

import argparse
import bz2
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import time
from typing import Iterable, Iterator

from model import corpus

# Tatoeba's stock characters, each in more than a thousand of its English
# sentences (counted 2026-11-13); together they fill a third of them. A
# keyboard trained on those lines would learn to offer these names.
STOCK_NAMES = ('Tom', 'Mary', 'John', 'Alice', 'Sami', 'Layla', 'Mennad', 'Baya', 'Yanni', 'Skura', 'Ziri', 'Rima',
               'Fadil', 'Dania', 'Linda', 'Jackson', 'Martha', 'Isabella', 'Sandra')
STOCK_RE = re.compile(r'\b(?:' + '|'.join(STOCK_NAMES) + r')\b')
SOURCE_ORDER = ('tatoeba', 'multiwoz')
SOURCES = {
    'tatoeba': dict(
        name="Tatoeba English sentences", human_written=True, license='CC BY 2.0 FR',
        license_page='https://tatoeba.org/en/downloads', checked='2026-11-13',
        attribution='Sentences from Tatoeba (https://tatoeba.org), CC BY 2.0 FR',
        note='The download page: "These files are released under CC BY 2.0 FR."'),
    'multiwoz': dict(
        name='MultiWOZ 2.2, user turns of the training dialogues', human_written=True,
        license='Apache-2.0 (dataset card, huggingface.co/datasets/pfb30/multi_woz_v22); MIT (repository LICENSE)',
        license_page='https://github.com/budzianowski/multiwoz', checked='2026-11-13',
        attribution='MultiWOZ (Budzianowski et al., 2018; v2.2 Zang et al., 2020)',
        note='Crowd workers typed the user side in a Wizard-of-Oz setup. The dev and test dialogues are not read.'),
}
KEY_NOTE = ("corpus.normalized_key (lowercase word tokens) hashed to 64 bits with BLAKE2b; a hash collision "
            "drops a line wrongly with probability near 1e-5 at these sizes")


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_tatoeba(path: Path, counts: Counter) -> Iterator[str]:
    """Sentence text from Tatoeba's per-language export: id, language, text, tab-separated."""
    with bz2.open(path, 'rt', encoding='utf-8', newline='\n') as f:
        for row in f:
            parts = row.rstrip('\n').split('\t')
            if len(parts) != 3 or parts[1] != 'eng':
                counts['malformed'] += 1
                continue
            yield parts[2]


def read_multiwoz(train_dir: Path, counts: Counter) -> Iterator[str]:
    """The user side of every MultiWOZ 2.2 training dialogue, in file order."""
    files = sorted(Path(train_dir).glob('dialogues_*.json'))
    if not files:
        raise SystemExit(f'no dialogues_*.json in {train_dir}')
    for path in files:
        for dialogue in json.loads(path.read_text(encoding='utf-8')):
            counts['dialogues'] += 1
            for turn in dialogue['turns']:
                if turn['speaker'] == 'USER':
                    yield turn['utterance']


def word_key(line: str) -> int:
    return int.from_bytes(hashlib.blake2b(corpus.normalized_key(line).encode('utf-8'), digest_size=8).digest(), 'big')


def reference_keys(paths: Iterable[Path]) -> tuple[set[int], list[dict]]:
    """Every reference line's key, and what was read (lines and SHA-256 per file)."""
    keys: set[int] = set()
    read = []
    for path in paths:
        n = 0
        with open(path, encoding='utf-8') as f:
            for line in f:
                keys.add(word_key(line.rstrip('\n')))
                n += 1
        read.append(dict(lines=n, sha256=sha256_of(path)))
    return keys, read


def select(sources: list[tuple[str, Iterable[str], bool]], refs: set[int]) -> Iterator[tuple[str, str, Counter]]:
    """(source, line, that source's counts) for every kept line, in the order given.

    Each line: clean(), then the stock-character filter where asked, then
    filter_reason(), then exact dedupe against the references and every line kept before it.
    """
    seen: set[int] = set()
    for name, lines, stock in sources:
        counts = Counter()
        for raw in lines:
            counts['raw'] += 1
            line = corpus.clean(raw)
            if stock and STOCK_RE.search(line):
                counts['stock_names'] += 1
                continue
            reason = corpus.filter_reason(line)
            if reason:
                counts['filter_' + reason] += 1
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
            counts['kept_words'] += len(corpus.WORD_RE.findall(line))
            yield name, line, counts
        yield name, None, counts


def build(a) -> dict:
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f'{out} exists; a new build goes under a new name')
    tatoeba, multiwoz = Path(a.tatoeba), Path(a.multiwoz)
    public = [Path(p) for p in a.reference]
    private = {}
    for item in a.private_reference:
        label, sep, path = item.partition('=')
        if not sep or not label:
            raise SystemExit('--private-reference takes LABEL=FILE')
        private[label] = Path(path)
    started = time.time()
    refs, public_read = reference_keys(public)
    private_keys, private_read = reference_keys(private.values())
    refs |= private_keys
    source_counts = {name: Counter() for name in SOURCE_ORDER}
    plan = [('tatoeba', read_tatoeba(tatoeba, source_counts['tatoeba']), True),
            ('multiwoz', read_multiwoz(multiwoz, source_counts['multiwoz']), False)]
    tmp = Path(str(out) + f'.{os.getpid()}.tmp')
    tmp.mkdir(parents=True)
    counts = {}
    with open(tmp / 'train.txt', 'w', encoding='utf-8', newline='\n') as text, \
            open(tmp / 'train.sources.txt', 'w', encoding='utf-8', newline='\n') as labels:
        for name, line, c in select(plan, refs):
            if line is None:
                counts[name] = dict(c, **source_counts[name])
                continue
            text.write(line + '\n')
            labels.write(name + '\n')
    manifest = dict(
        schema='localtype-extra-lines-v1', author='Luke Steuber', purpose='Chime retrain Stage 3, first lever',
        rule='model/SELECTION.md, the extra lines (Stage 3)', source_order=list(SOURCE_ORDER),
        sources={
            'tatoeba': dict(SOURCES['tatoeba'], file=tatoeba.name, sha256=sha256_of(tatoeba), bytes=tatoeba.stat().st_size,
                            fetched_utc=a.tatoeba_fetched, stock_names=list(STOCK_NAMES), counts=counts['tatoeba']),
            'multiwoz': dict(SOURCES['multiwoz'], commit=a.multiwoz_commit, path='data/MultiWOZ_2.2/train',
                             files={p.name: sha256_of(p) for p in sorted(multiwoz.glob('dialogues_*.json'))},
                             counts=counts['multiwoz']),
        },
        steps=['corpus.clean', 'Tatoeba only: drop a line naming a stock character', 'corpus.filter_reason',
               'exact dedupe against the references', 'exact dedupe within the new lines, first kept wins'],
        dedupe_key=KEY_NOTE,
        references=[dict(r, file=str(p)) for p, r in zip(public, public_read)]
                   + [dict(r, label=label) for label, r in zip(private, private_read)],
        files={name: dict(sha256=sha256_of(tmp / name), bytes=(tmp / name).stat().st_size)
               for name in ('train.txt', 'train.sources.txt')},
        lines=sum(c.get('kept', 0) for c in counts.values()), seconds=round(time.time() - started, 1),
        built_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        script_sha256=sha256_of(Path(__file__)), corpus_py_sha256=sha256_of(Path(corpus.__file__)))
    (tmp / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    tmp.rename(out)
    return manifest


def tokenize(a) -> dict:
    """Fill the token cache for <out>/train.txt with a package's vocabulary and tokenizer, and record it."""
    from model import cifg
    out = Path(a.out).resolve()
    manifest = json.loads((out / 'manifest.json').read_text())
    for name, entry in manifest['files'].items():
        if sha256_of(out / name) != entry['sha256']:
            raise SystemExit(f'{name} changed since it was built')
    if 'tokens' in manifest:
        raise SystemExit('already tokenized')
    vocab = cifg.Vocab.load(a.vocab)
    _, source = cifg.load_tokenizer(vocab)
    root = str(corpus.DATA_ROOT)
    fingerprint = cifg.cache_fingerprint(vocab, source, root, str(out))
    if fingerprint.split('-')[0] != a.expect_fingerprint:
        raise SystemExit(f'vocabulary and tokenizer fingerprint {fingerprint.split("-")[0]} is not the package\'s {a.expect_fingerprint}')
    meta = cifg.prepare_split(root, vocab, fingerprint, 'train', None, a.workers, corpus=str(out))
    cache = Path(cifg.cache_dir(root, fingerprint))
    if meta['lines'] != manifest['lines']:
        raise SystemExit(f"tokenized {meta['lines']} lines, the build kept {manifest['lines']}")
    manifest['tokens'] = dict(vocab=a.vocab, vocab_sha256=sha256_of(Path(a.vocab)), tokenizer=source, fingerprint=fingerprint,
                              cache=str(cache), lines=meta['lines'], tokens=meta['tokens'], unk_tokens=meta['unk_tokens'],
                              empty_lines=meta['empty_lines'],
                              files={f'train.{k}.npy': sha256_of(cache / f'train.{k}.npy') for k in ('tokens', 'offsets')})
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest['tokens']


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    b = sub.add_parser('build')
    b.add_argument('--tatoeba', required=True)
    b.add_argument('--tatoeba-fetched', required=True, help='UTC time the export was downloaded')
    b.add_argument('--multiwoz', required=True, help='data/MultiWOZ_2.2/train of a checkout')
    b.add_argument('--multiwoz-commit', required=True)
    b.add_argument('--reference', action='append', default=[], help='A file whose lines no new line may repeat')
    b.add_argument('--private-reference', action='append', default=[],
                   help='LABEL=FILE: as --reference, recorded by label and digest only (a scored set)')
    b.add_argument('--out', required=True)
    t = sub.add_parser('tokenize')
    t.add_argument('--out', required=True)
    t.add_argument('--vocab', required=True)
    t.add_argument('--expect-fingerprint', required=True)
    t.add_argument('--workers', type=int, default=8)
    a = p.parse_args()
    result = build(a) if a.command == 'build' else tokenize(a)
    print(json.dumps({k: v for k, v in result.items() if k != 'references'} if a.command == 'build' else result, indent=2))


if __name__ == '__main__':
    main()
