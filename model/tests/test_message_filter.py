"""Stage 6's filter: the public pool, the private choice and the extra-lines folder, on invented text."""
import gzip
import json

import numpy as np
import pytest

from model import message_filter as mf


def shard(path, docs):
    with gzip.open(path, 'wt', encoding='utf-8') as f:
        for text in docs:
            f.write(json.dumps({'text': text, 'url': 'https://example.com', 'timestamp': '2019'}) + '\n')


def test_sentences_split_paragraphs_and_ends():
    assert list(mf.sentences('One two three. Four five six!\nSeven eight nine? Ten')) == \
        ['One two three.', 'Four five six!', 'Seven eight nine?', 'Ten']


def build_pool(tmp_path, docs, references=(), private=()):
    c4 = tmp_path / 'c4-train.00000-of-01024.json.gz'
    shard(c4, docs)
    out = tmp_path / 'pool'
    args = ['pool', '--c4', str(c4), '--out', str(out)]
    for r in references:
        args += ['--reference', str(r)]
    for label, r in private:
        args += ['--private-reference', f'{label}={r}']
    assert mf.main(args) == 0
    return out


def test_pool_keeps_three_to_twenty_five_words_deduped_and_finds_proper_nouns(tmp_path):
    ref = tmp_path / 'ref.txt'
    ref.write_text('This line is already in the corpus.\n')
    secret = tmp_path / 'secret.txt'
    secret.write_text('a private line nobody should see\n')
    docs = ['We flew to Paris last spring. This line is already in the corpus. Too short.',
            'We went to Paris again in May. we went to paris again in may',
            'a private line nobody should see. ' + ' '.join(['word'] * 30) + '.']
    out = build_pool(tmp_path, docs, [ref], [('scored', secret)])
    lines = (out / 'pool.txt').read_text().splitlines()
    assert lines == ['We flew to Paris last spring.', 'We went to Paris again in May.']
    manifest = json.loads((out / 'manifest.json').read_text())
    assert manifest['counts']['duplicate_of_reference'] == 2 and manifest['counts']['duplicate_within'] == 1
    assert manifest['counts']['length'] == 2 and manifest['lines'] == 2
    assert 'paris' in (out / 'proper.txt').read_text().split() and 'may' in (out / 'proper.txt').read_text().split()
    text = (out / 'manifest.json').read_text()
    assert 'nobody should see' not in text and str(secret) not in text and 'scored' in text


def test_features_ignore_words_outside_the_allowed_list_and_cross_no_line():
    words = {'see': 0, 'you': 1, 'soon': 2}
    buckets, owner, n = mf.features(['see you soon', 'See you in Paris', 'nothing here'], words)
    assert n == 3
    assert np.bincount(owner, minlength=3).tolist() == [5, 3, 0]   # 3 words + 2 pairs; 2 words + 1 pair; none
    again, _, _ = mf.features(['see you soon'], words)
    assert sorted(again.tolist()) == sorted(buckets[owner == 0].tolist())
    # "soon" ending one line and "see" starting the next is not a pair.
    joined, owner2, _ = mf.features(['see you soon', 'see you soon'], words)
    assert np.bincount(owner2).tolist() == [5, 5]


def choose_setup(tmp_path):
    texting = [f'lol see you soon {w}' for w in ('ok', 'thanks', 'babe', 'haha', 'yes')]
    formal = [f'The committee approved the annual budget report {w}.' for w in ('today', 'again', 'quickly', 'finally', 'early')]
    proper = ['We met Bob at the station today.', 'Bob said the train was late again.']
    docs = [' '.join(s if s.endswith('.') else s + '.' for s in texting + formal + proper)]
    pool_dir = build_pool(tmp_path, docs)
    vocab = tmp_path / 'vocab.txt'
    vocab.write_text('\n'.join(['<pad>', '<s>', '</s>', '<unk>', '.', 'Bob'] +
                               sorted({w.lower() for s in texting + formal + proper for w in mf.corpus.WORD_RE.findall(s)})) + '\n')
    private = tmp_path / 'localtype-eval' / 'filter'
    private.mkdir(parents=True)
    messages = private / 'pool.txt'
    messages.write_text('lol see you soon\nok see you soon haha\nbob bob bob\nthanks lol\n')
    return pool_dir, vocab, messages


def test_choose_prefers_lines_like_the_messages_keeps_counts_private_and_ignores_names(tmp_path):
    pool_dir, vocab, messages = choose_setup(tmp_path)
    out, private_out = tmp_path / 'chosen', tmp_path / 'localtype-eval' / 'choice'
    assert mf.main(['choose', '--pool', str(pool_dir), '--messages', str(messages), '--vocab', str(vocab),
                    '--k', '5', '--seed', '20261114', '--private-out', str(private_out), '--out', str(out)]) == 0
    chosen = (out / 'c4filtered.txt').read_text().splitlines()
    assert len(chosen) == 5 and sum(line.startswith('lol see you soon') for line in chosen) >= 4
    assert not any('Bob' in line for line in chosen)
    assert len((out / 'c4random.txt').read_text().splitlines()) == 5
    public = (out / 'manifest.json').read_text()
    for line in messages.read_text().splitlines():
        assert line not in public
    assert (private_out.stat().st_mode & 0o777) == 0o700 and (private_out / 'buckets.npz').exists()
    assert not (out / 'buckets.npz').exists()
    # Bob is a proper noun in the pool, so "bob" in the messages counts for nothing.
    assert 'bob' in (pool_dir / 'proper.txt').read_text().split()
    assert 'bob' not in mf.allowed_words(vocab, set((pool_dir / 'proper.txt').read_text().split()))


def test_choose_refuses_a_private_folder_in_the_repository_or_unmarked(tmp_path):
    pool_dir, vocab, messages = choose_setup(tmp_path)
    for bad in (mf.REPO / 'localtype-eval' / 'x', tmp_path / 'plain'):
        with pytest.raises(SystemExit):
            mf.main(['choose', '--pool', str(pool_dir), '--messages', str(messages), '--vocab', str(vocab), '--k', '2',
                     '--seed', '1', '--private-out', str(bad), '--out', str(tmp_path / 'chosen-x')])
        assert not bad.exists() and not (tmp_path / 'chosen-x').exists()


def test_extra_appends_both_lists_after_the_stage3_lines(tmp_path):
    pool_dir, vocab, messages = choose_setup(tmp_path)
    chosen, private_out = tmp_path / 'chosen', tmp_path / 'localtype-eval' / 'choice'
    mf.main(['choose', '--pool', str(pool_dir), '--messages', str(messages), '--vocab', str(vocab), '--k', '3',
             '--seed', '7', '--private-out', str(private_out), '--out', str(chosen)])
    stage3 = tmp_path / 'stage3'
    stage3.mkdir()
    (stage3 / 'train.txt').write_text('a tatoeba line\na multiwoz line\n')
    (stage3 / 'train.sources.txt').write_text('tatoeba\nmultiwoz\n')
    files = {n: dict(sha256=mf.sha256_of(stage3 / n)) for n in ('train.txt', 'train.sources.txt')}
    (stage3 / 'manifest.json').write_text(json.dumps(dict(source_order=['tatoeba', 'multiwoz'], lines=2, files=files,
                                                          sources={'tatoeba': {}, 'multiwoz': {}})))
    out = tmp_path / 'extra'
    assert mf.main(['extra', '--stage3', str(stage3), '--chosen', str(chosen), '--out', str(out)]) == 0
    labels = (out / 'train.sources.txt').read_text().splitlines()
    assert labels == ['tatoeba', 'multiwoz'] + ['c4filtered'] * 3 + ['c4random'] * 3
    text = (out / 'train.txt').read_text().splitlines()
    assert text[:2] == ['a tatoeba line', 'a multiwoz line']
    assert text[2:5] == (chosen / 'c4filtered.txt').read_text().splitlines()
    manifest = json.loads((out / 'manifest.json').read_text())
    assert manifest['source_order'] == ['tatoeba', 'multiwoz', 'c4filtered', 'c4random'] and manifest['lines'] == 8
