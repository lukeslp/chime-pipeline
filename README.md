# Chime pipeline

By Luke Steuber

I built [Chime-SMS-2M](https://huggingface.co/lukeslp/chime-sms-2m) to rank next words and word
completions for [LocalType](https://dr.eamer.dev/downloads/apps/localtype/), my Android keyboard.
You can download the 2 MB model, vocabulary and NumPy loader from Hugging Face.

LocalType's current model is [Chime 2](https://huggingface.co/lukeslp/chime).
A filter built from a private corpus of collected text messages chose its C4 sentences
([`model/SELECTION.md`](model/SELECTION.md)). None of that corpus is in the training text.

The Chime-SMS-2M pipeline turns five public text sources into an int8 model.

1. `model/corpus.py` downloads, filters, deduplicates and splits the pinned datasets
   (`python -m model.corpus --preset v3`).
2. `model/vocab.py` builds a 16,384-entry vocabulary from the corpus and a keyboard word list.
   It gives extra weight to human writing.
3. `model/tokenize.py` defines the tokenizer used by the Kotlin and browser ports.
4. `model/train.py` trains the CIFG-LSTM with MLX on Apple silicon. `cuda/train_cuda.py` uses
   PyTorch on CUDA with the same equations and sampler.
5. `model/export.py` writes the int8 file and reference outputs. `model/prior.py` builds the
   word-pair probabilities the keyboard's n-gram ranker uses alongside the model.

I don't distribute corpus text, typing logs or weights here.
[`DATASET.md`](DATASET.md) describes the corpus. [`model/licenses.md`](model/licenses.md)
lists each source, its license, the pinned version and the text I used.

## The model

Chime-SMS-2M has one CIFG-LSTM layer with 670 units and a recurrent projection to 96 dimensions.
The input and output share a 96-dimensional embedding. The model has 2,025,114 parameters and
takes 2,221,879 bytes as int8 with the vocabulary.

On a Pixel 9a, a next-word prediction took 3.09 ms at p95 with the model
already running and the context in memory.

## Setup

Use Python 3.12 or later. See `model/pyproject.toml` for minimum dependency versions.

- Corpus processing uses NumPy, PyArrow, xxhash and `huggingface_hub`. The prior needs NumPy.
- MLX training, export and corpus counts require MLX on a supported Mac.
- For CUDA training, install NumPy, PyTorch, safetensors and CUDA.
- Tests use pytest and skip MLX modules when MLX is absent.

Run commands from this directory. Use package imports (`from model import tokenize`) and
`python -m model.<module>` so `model/tokenize.py` doesn't hide Python's standard library module.
Set `LOCALTYPE_MODEL_DATA` to change the default data directory, `~/.local/share/localtype-model`.

Imports never download data or start training. Only the corpus command below downloads datasets.
Builds overwrite their outputs. Use fresh names for the corpus, vocabulary and run.
`train.py` can't resume a stopped run.

## Training and export

These commands follow `reference_recipe.json` to rebuild the corpus and vocabulary, then train
and export the MLX reference model. The vocabulary command reads the dev and test splits to
report coverage.

```sh
export LOCALTYPE_MODEL_DATA="$HOME/.local/share/localtype-model-reproduction"
python -m model.corpus --preset v3
python -m model.vocab --corpus "$LOCALTYPE_MODEL_DATA/corpus-v3" --out "$LOCALTYPE_MODEL_DATA/vocab-v3" \
  --size 16384 --weights nus=0.125,taskmaster=0.125,oasst2=0.125,taskmaster3=0.125,soda=0.5 \
  --cover app/src/main/assets/words_en.txt --cover-share 0.5 --cover-min-count 5
python -m model.train train --name reproduction-4x --corpus "$LOCALTYPE_MODEL_DATA/corpus-v3" \
  --vocab "$LOCALTYPE_MODEL_DATA/vocab-v3/vocab.txt" --human-oversample 4 --oversample taskmaster3=1 \
  --select-on human-macro --max-steps 96423 --eval-every 1000
python -m model.export --name reproduction-4x --check-lines 5000
```

I trained Chime-SMS-2M with CUDA. The input files listed in `cuda/required_inputs.json`
aren't included. See [`cuda/README.md`](cuda/README.md) for the training command.
For input and output hashes and details about `cifg_data.py`, see `cuda/source_provenance.json`.
Neither trainer guarantees identical weights across builds.

## Tests

```sh
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider model/tests
cd cuda && PYTHONDONTWRITEBYTECODE=1 python source_tests.py && python train_cuda.py --help
```

The tests use synthetic data and the included word lists. The CUDA tests run on the CPU.

## Licenses

- I license the source code in `model/` and `cuda/` under the Apache License 2.0.
  See [`LICENSE`](LICENSE).
- `app/src/main/assets/words_en.txt` and `words_en_profanity.txt` derive from
  [FrequencyWords](https://github.com/hermitdave/FrequencyWords) (OpenSubtitles 2018)
  under CC BY-SA 4.0. I wrote `words_en_modern.txt` and `emoji_en.txt` and use the same license.
  See [`NOTICE`](NOTICE).
- NUS SMS Corpus, Taskmaster-1, Taskmaster-3 and SODA retain their CC BY 4.0 licenses.
  OpenAssistant Conversations 2 retains Apache-2.0. None of the dataset authors endorse this work.
- Chime 2 also uses Tatoeba (CC BY 2.0 FR) and C4 (ODC-BY 1.0 with the Common Crawl terms of use).
- The [model page](https://huggingface.co/lukeslp/chime-sms-2m) provides the weights and vocabulary
  under CC BY-SA 4.0 and the reference inference code under Apache-2.0.

For license terms, use `LICENSE` and `NOTICE`. The `LICENSE-REVIEW.md` entries and `license_status`
fields in `provenance-mlx-package-manifest.json` and `cuda/provenance-package-manifest.json`
don't grant a license.
