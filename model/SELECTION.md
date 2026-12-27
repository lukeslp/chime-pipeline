# Choosing the extra training text

How the sentences that Chime 1.2, Chime 2 and one later experiment added to the base corpus were
picked. `corpus.py` builds that base corpus. The scripts here only choose lines; none of them trains.

| Script | What it does | Used in |
| --- | --- | --- |
| `extra_sources.py` | Filters and deduplicates Tatoeba's English sentences and MultiWOZ 2.2 user turns | Tatoeba: Chime 1.2 and Chime 2. MultiWOZ: no released model |
| `message_filter.py` | Builds a pool of C4 sentences, then draws one list by weight and one at random | The weighted list: Chime 2. The random list: its matched control |
| `curation/judge.py`, `curation/student.py` | A local model rates a sample of the pool, and a ridge regression carries the ratings to all of it | A later experiment that tied with Chime 2. Nothing from it shipped |

## The message filter

The rule was fixed on November 14, 2026, before any line was chosen or scored.

1. **Pool.** Two of C4's 1,024 English training shards (`c4-train.00000` and `00001`) are split into
   sentences, cleaned and filtered with `corpus.py`'s own rules, held to 3 to 25 words, and
   deduplicated against the corpus, the scoring sets and each other. 15,157,437 sentences became
   10,847,777.
2. **Features.** Lowercase vocabulary words and pairs of neighboring ones, hashed into 65,536
   buckets. A word that the pool capitalizes in more than half of its uses away from the start of a
   line is ignored, so a name in the messages can't steer the choice.
3. **Weights.** Data selection by importance resampling ([Xie et al., 2023](https://arxiv.org/abs/2302.03169)).
   A line's log-weight is the sum over its features of log p(messages) - log p(pool), both with
   add-one smoothing.
4. **Choice.** 1,000,000 lines by Gumbel top-k on those log-weights, and 1,000,000 drawn uniformly
   with the same seed (20261114) as the control.

`choose` learned from 41,832 of my own sent messages. They are private and won't be released, so the
published list can't be rebuilt. To run the filter on your own text, give `--messages` a file with one
message per line. The script keeps that file, and the word counts it takes from it, under a folder
named `localtype-eval` outside this repository, and refuses to run otherwise. The chosen list still
reflects how the writer writes, so treat it as personal if your messages are.

```sh
python -m model.message_filter pool --c4 c4-train.00000-of-01024.json.gz --c4 c4-train.00001-of-01024.json.gz \
  --reference "$LOCALTYPE_MODEL_DATA/corpus-v3/train.txt" --out "$LOCALTYPE_MODEL_DATA/c4pool"
python -m model.message_filter choose --pool "$LOCALTYPE_MODEL_DATA/c4pool" \
  --messages ~/localtype-eval/messages.txt --vocab "$LOCALTYPE_MODEL_DATA/vocab-v3/vocab.txt" \
  --k 1000000 --seed 20261114 --private-out ~/localtype-eval/filter --out "$LOCALTYPE_MODEL_DATA/c4chosen"
```

`message_filter.py extra` then appends both lists to the lines `extra_sources.py` built.

## The judge

`judge.py` asks a local Gemma 4 12B model, through Ollama, how much a sentence reads like a message to
someone you know, from 0 to 5, and keeps the probability of each digit. `student.py` fits a ridge
regression on hashed word and character n-grams to those ratings, scores the pool and keeps the top
million. The regression's rank correlation with the judge was 0.81 on 14,990 held-out ratings. No
private text is read.

```sh
python model/curation/judge.py --in sample.txt --out marks.tsv
python model/curation/student.py fit --sample sample.txt --marks marks.tsv --out student
python model/curation/student.py score --model student --pool "$LOCALTYPE_MODEL_DATA/c4pool/pool.txt" --out scores.f32
python model/curation/student.py choose --pool "$LOCALTYPE_MODEL_DATA/c4pool/pool.txt" --scores scores.f32 --out c4judged
```

`student.py` needs the packages in `curation/requirements.txt`.

## What isn't here

- My messages, and any count, weight or list made from them.
- The pool, the chosen lists, the ratings and the fitted regression.
- The scripts that built the scoring sets. One of them reads a Messages database.
- The step that packs the extra lines for the CUDA trainer.

These four scripts are copies of the ones that ran, with private paths and references to private notes
taken out. The check on private folders moved into `message_filter.py`, and it no longer names a
folder on my own machine. The selection code is unchanged.

Sources and terms: Tatoeba is CC BY 2.0 FR, C4 is ODC-BY with the Common Crawl terms of use, and
MultiWOZ's repository is MIT while its dataset card says Apache-2.0. No text from any of them is in
this repository.
