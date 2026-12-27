"""model/extra_sources.py on invented lines: readers, the stock-character filter, dedupe order, the manifest."""
import bz2
from collections import Counter
import json
from types import SimpleNamespace

import pytest

from model import corpus, extra_sources as ex


def test_stock_names_match_whole_words_and_possessives_only():
    assert ex.STOCK_RE.search("Tom's bag is here.")
    assert ex.STOCK_RE.search('I told Mary.')
    assert not ex.STOCK_RE.search('Tomorrow is fine.')
    assert not ex.STOCK_RE.search('Tommy and Maryland')
    assert not ex.STOCK_RE.search('tom is lowercase here')


def test_select_cleans_filters_and_keeps_the_first_of_each_key():
    refs = {ex.word_key('Thank you.')}
    lines = ['  See you   soon! ', 'see you soon', 'Tom is here.', 'THANK YOU', 'Visit https://example.com now',
             'Call me later.']
    kept, counts = [], None
    for name, line, c in ex.select([('tatoeba', iter(lines), True), ('multiwoz', iter(['Call me later!', 'Tom is here.']), False)], refs):
        if line is None:
            counts = counts or {}
            counts[name] = dict(c)
        else:
            kept.append((name, line))
    assert kept == [('tatoeba', 'See you soon!'), ('tatoeba', 'Call me later.'), ('multiwoz', 'Tom is here.')]
    assert counts['tatoeba'] == dict(raw=6, kept=2, kept_words=6, duplicate_within=1, stock_names=1,
                                     duplicate_of_reference=1, filter_url=1)
    # The stock filter is Tatoeba's alone, and a line repeating an earlier source's line is a duplicate.
    assert counts['multiwoz'] == dict(raw=2, kept=1, kept_words=3, duplicate_within=1)


def test_readers(tmp_path):
    tsv = tmp_path / 'eng_sentences.tsv.bz2'
    with bz2.open(tsv, 'wt', encoding='utf-8') as f:
        f.write('1\teng\tHello there.\n2\teng\tWhere are you?\nbad line\n3\tfra\tBonjour.\n')
    counts = Counter()
    assert list(ex.read_tatoeba(tsv, counts)) == ['Hello there.', 'Where are you?']
    assert counts == Counter(malformed=2)
    train = tmp_path / 'train'
    train.mkdir()
    dialogues = [dict(dialogue_id='a', turns=[dict(speaker='USER', utterance='I need a train.'),
                                              dict(speaker='SYSTEM', utterance='Where to?'),
                                              dict(speaker='USER', utterance='Cambridge.')])]
    (train / 'dialogues_001.json').write_text(json.dumps(dialogues))
    counts = Counter()
    assert list(ex.read_multiwoz(train, counts)) == ['I need a train.', 'Cambridge.']
    assert counts == Counter(dialogues=1)


def test_build_writes_a_corpus_directory_and_records_scored_sets_by_label_only(tmp_path):
    tsv = tmp_path / 'eng_sentences.tsv.bz2'
    with bz2.open(tsv, 'wt', encoding='utf-8') as f:
        f.write('1\teng\tHello there.\n2\teng\tMary went home.\n3\teng\tI am on my way.\n')
    train = tmp_path / 'mw' / 'train'
    train.mkdir(parents=True)
    (train / 'dialogues_001.json').write_text(json.dumps([dict(dialogue_id='a', turns=[
        dict(speaker='USER', utterance='hello there'), dict(speaker='USER', utterance='Book it for two people.')])]))
    reference = tmp_path / 'corpus-train.txt'
    reference.write_text('I am on my way.\n')
    scored = tmp_path / 'scored-dev.txt'
    scored.write_text('Book it for two people\n')
    a = SimpleNamespace(out=str(tmp_path / 'extra'), tatoeba=str(tsv), tatoeba_fetched='2026-11-14T02:59:31Z',
                        multiwoz=str(train), multiwoz_commit='fe0c8e65', reference=[str(reference)],
                        private_reference=[f'phone-written-dev={scored}'])
    manifest = ex.build(a)
    out = tmp_path / 'extra'
    assert (out / 'train.txt').read_text() == 'Hello there.\n'
    assert (out / 'train.sources.txt').read_text() == 'tatoeba\n'
    assert manifest['lines'] == 1
    assert manifest['sources']['tatoeba']['counts'] == dict(raw=3, kept=1, kept_words=2, stock_names=1, duplicate_of_reference=1)
    assert manifest['sources']['multiwoz']['counts'] == dict(raw=2, duplicate_within=1, duplicate_of_reference=1, dialogues=1)
    labels = [r.get('label') for r in manifest['references']]
    assert labels == [None, 'phone-written-dev']
    assert str(scored) not in (out / 'manifest.json').read_text(), 'a scored set is named by label, never by path'
    assert json.loads((out / 'manifest.json').read_text()) == manifest
    with pytest.raises(SystemExit):
        ex.build(a)
