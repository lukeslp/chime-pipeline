---
language:
  - en
license: other
license_name: mixed-cc-by-4.0-and-apache-2.0
license_link: https://github.com/lukeslp/chime-pipeline/blob/main/model/licenses.md
pretty_name: Chime training corpus (recipe)
task_categories:
  - text-generation
size_categories:
  - 100M<n<1B
tags:
  - keyboard
  - next-word-prediction
  - sms
  - dialogue
---

# Chime training corpus

By Luke Steuber

I trained [Chime-SMS-2M](https://huggingface.co/lukeslp/chime-sms-2m) on English text from five
public sources. I don't redistribute the text. To rebuild the corpus from the versions below,
run `python -m model.corpus --preset v3` in the
[pipeline repository](https://github.com/lukeslp/chime-pipeline).
`model/licenses.md` records each source's license.

## Sources

| Source | Written by | License | Pinned version | Text I used |
| --- | --- | --- | --- | --- |
| NUS SMS Corpus, English portion | Volunteers, mostly in Singapore, who donated real text messages from 2003 to 2015 | CC BY 4.0 | release 2015.03.09, GitHub mirror commit `bf0a365` | All `en` messages with the release's redaction tags removed |
| Taskmaster-1, written self-dialogs | Crowd workers who typed both sides of a conversation | CC BY 4.0 | commit `d92cb6a` (2024-03-19) | `USER` turns in `self-dialogs.json` |
| OpenAssistant Conversations 2 | Volunteers writing requests to an assistant | Apache-2.0 | revision `179dd21` (2024-01-11) | English `prompter` turns, excluding synthetic or deleted text and turns that failed review |
| Taskmaster-3 (TicketTalk) self-dialogs | Crowd workers writing both sides of a movie ticket purchase | CC BY 4.0 | commit `d92cb6a` | `user` turns |
| SODA | GPT-3.5, using commonsense triples | CC BY 4.0 | revision `fdc848a` (2023-01-04) | Every `dialogue` turn in train, valid and test |

I exclude sources with a NonCommercial clause, an unclear license or no license.
I also exclude model output presented as human writing.

## Processing

Each line holds one turn or message. The filter looks for phone numbers, email addresses,
URLs and possible credentials. It removes matching lines, but it can't guarantee anonymity.
It also drops empty or overly long lines, lines without words, code, markup and lines made
mostly of symbols. It filters for Latin script.

I remove exact duplicates first, then lines that differ only in names, then near duplicates.
I split the text by dialog or message. No normalized line appears in multiple splits.
With capitalized words masked, 0.04% of dev and test lines with eight or more words match
a training line.

## Counts

| Split | Lines | Words | Unique words |
| --- | ---: | ---: | ---: |
| train | 7,858,648 | 161,625,719 | 97,883 |
| dev | 79,810 | 1,636,229 | 20,920 |
| test | 80,290 | 1,652,754 | 21,112 |

| Source | Raw utterances | Kept lines | Words | train / dev / test lines |
| --- | ---: | ---: | ---: | --- |
| NUS SMS | 55,835 | 46,651 | 526,296 | 45,697 / 463 / 491 |
| Taskmaster-1 | 85,693 | 57,692 | 527,196 | 56,541 / 567 / 584 |
| OASST2 | 22,741 | 21,386 | 421,533 | 20,935 / 261 / 190 |
| Taskmaster-3 | 239,439 | 139,762 | 1,493,272 | 136,813 / 1,587 / 1,362 |
| SODA | 11,333,873 | 7,753,257 | 161,946,405 | 7,598,662 / 76,932 / 77,663 |

People wrote 265,491 lines (3.31%) and 2,968,297 words (1.80%).
I give the four human sources half the weight when ranking words for the vocabulary.

## Limits

- SODA supplies 98% of the lines, so most of the dialog is synthetic.
- NUS SMS mainly reflects Singapore English. Some senders appear in multiple
  splits, which inflates NUS dev and test scores.
- Taskmaster-3 covers only movie tickets. I remove exact duplicates such as "yes" and "ok",
  which account for 38% of the original user turns.
- The training set contains 635 lines (0.008%) with Chinese characters or garbled text.
  One garbled token occupies a vocabulary slot.

## Intended use

I built this corpus for small on-device models that predict and complete words in English
messages. It contains no personal typing logs. It isn't a chat or instruction dataset.

## Citation and credits

The authors of NUS SMS, Taskmaster, OpenAssistant and SODA do not endorse this work.
Please cite the original sources.

- NUS SMS by Chen and Kan (2013)
- Taskmaster-1 and TicketTalk by Byrne et al. (2019) and (2021)
- OpenAssistant by Köpf et al. (2023)
- SODA by Kim et al. (2023)
