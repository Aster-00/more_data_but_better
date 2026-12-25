# Sentiment data

Data for the sentiment track (interim, started 2026-10-13 while the full MLADI data is pending). The dialect track's data is in `../data.md`. Raw and processed data live in `data/` (gitignored). Counts below are from `results/data_stats/sentiment/arsarcasm_v2_stats.json`; reasons for each step are in `../decisions.md` (shared log, tag `[SA]`).

## Sources

| Source | What | Where | Used for |
|---|---|---|---|
| ArSarcasm-v2 (Abu Farha, Zaghouani & Magdy, WANLP 2021) | 15,548 tweets, human-labelled for sentiment (POS/NEG/NEU), sarcasm and region dialect (msa/egypt/levant/gulf/magreb). Official split 12,548 train / 3,000 test. MIT license. Cloned 2026-10-13 from `github.com/iabufarha/ArSarcasm-v2`, commit `eb85513` | `data/datasets/both/ArSarcasm-v2/ArSarcasm-v2/{training,testing}_data.csv` (moved from `data/raw/` 2026-10-28; S1 rebuild byte-identical) | Training, dev (carved from train), final test |

Raw files as released:
- **Train (12,548):** NEU 5,747 / NEG 4,621 / POS 2,180; sarcastic 2,168; msa 8,562 / egypt 2,675 / gulf 644 / levant 624 / magreb 43.
- **Test (3,000):** NEG 1,677 / NEU 748 / POS 575; sarcastic 821; msa 2,323 / gulf 322 / egypt 306 / levant 47 / magreb 2.
- Train is NEU-heavy, test NEG-heavy: expect a gap between dev and test scores; use macro F1.
- Links and @mentions are raw in the text (`http` in 4,831 train tweets).

## Versions

Generated sets are named by prompt style and corpus (D-029): SG01 zero-shot, SG02 few-shot, SG03 and SG04 minimal pairs. Every set so far is an ArSarcasm-v2 generation; a set for another corpus keeps the SG label, with the corpus in `generation_corpus`.

| ID | Files | SHA-256 (first 12) | Texts | Contents | Built by |
|---|---|---|---|---|---|
| S1 | `data/processed/sentiment/arsarcasm_v2_train.jsonl` | `8244d8a1ed18` | 11,208 | Official train, deduplicated on cleaned text, 25 sentiment-conflict texts (50 rows) and 4 test-overlapping texts dropped, minus dev. Links → `URL`, mentions → `USER`; no other normalization | `python -m src.sentiment.build_dataset` (seed 42, dev fraction 0.1) |
| S1 | `data/processed/sentiment/arsarcasm_v2_dev.jsonl` | `38713d095d1d` | 1,246 | 10% of the cleaned train, stratified by sentiment × sarcasm | same |
| S1 | `data/processed/sentiment/arsarcasm_v2_test.jsonl` | `53ed8f4dc09a` | 3,000 | Official test, all rows kept as released, same cleaning | same |
| S1-2k | `data/processed/sentiment/arsarcasm_v2_train2k.jsonl` | `beceb256efbd` | 2,001 | Balanced subset of S1 train (D-046): 667 per sentiment, balanced inside every dialect (MSA 699, Egypt 600, Levant 363, Gulf 321, Maghreb 18) | `python -m src.data.balanced_subset --field dialect --cross sentiment --quotas msa=233 egypt=200 gulf=107 levant=121 magreb=6` (seed 42) |
| S1-2k | `data/processed/sentiment/arsarcasm_v2_dev2k.jsonl` | `298331922d81` | 222 | Balanced subset of S1 dev (D-046): 74 per sentiment (MSA 79, Egypt 66, Levant 39, Gulf 36, Maghreb 2: 1 NEG, 1 NEU). An earlier cut without Maghreb is kept as `arsarcasm_v2_dev2k_nomaghreb.jsonl` | `python -m src.data.balanced_subset --field dialect --cross sentiment --quotas msa:NEG=26 msa:NEU=26 msa:POS=27 egypt=22 gulf=12 levant=13 magreb:NEG=1 magreb:NEU=1` (seed 42) |

The build is deterministic: a rerun gives byte-identical files.

## S1 at a glance

| Split | n | NEG | NEU | POS | Sarcastic | msa / egypt / gulf / levant / magreb |
|---|---|---|---|---|---|---|
| train | 11,208 | 4,116 (36.7%) | 5,139 (45.9%) | 1,953 (17.4%) | 1,930 | 7,678 / 2,385 / 568 / 540 / 37 |
| dev | 1,246 | 458 (36.8%) | 571 (45.8%) | 217 (17.4%) | 215 | 809 / 276 / 74 / 81 / 6 |
| test | 3,000 | 1,677 (55.9%) | 748 (24.9%) | 575 (19.2%) | 821 | 2,323 / 306 / 322 / 47 / 2 |

- **Duplicates in train:** 62 groups after cleaning (59 on raw text). 25 disagree on sentiment and are dropped entirely; the rest keep one copy. 20 kept texts had copies disagreeing on sarcasm or dialect; the first copy's labels are kept and the field is listed in `label_conflict`.
- **Test overlap:** 4 train texts match a test text after cleaning (2 on raw text) and are dropped from train (raw rows 4312, 6168, 7450, 11322).
- **Test duplicates:** 5 texts after cleaning (4 on raw text), kept because the official test set is not modified.
- **Cross-split overlap** (cleaned text): train&dev 0, train&test 0, dev&test 0.
- **Dialect coverage is thin:** 68% of train is MSA; magreb has 37 train / 6 dev / 2 test tweets, so dialect is not a usable control factor on this dataset beyond msa vs egypt (and maybe gulf/levant).

## Record format

One JSON object per line: `text_id` (hash of cleaned text), `text` (cleaned), `text_raw`, `source` (`real`), `origin` (`ArSarcasm-v2`), `split`, `sentiment` (NEG/NEU/POS), `sarcasm` (bool), `dialect`, `raw_rows` (0-based row numbers in the raw CSV), `label_conflict`, `cleaning`.

## Synthetic sets (S2, open condition, 2026-10-16)

Built by `scripts/queues/sentiment/queue_sg_open.sh` (decision SD-004, run SG01 in `progress.md`). Zero-shot, template `prompts/sentiment/open_v1.json` (SHA-256 `b2a5012c6764`), seed 42. Every record carries `source: "synthetic"`, the generator, its prompt, raw output, sampling settings and the cell (`controls.variety`, `controls.sentiment`); kept separate from the real S1 files. Selection = seeded sample of 500 per variety × sentiment cell from the filtered texts.

| ID | Generator | File | SHA-256 (first 12) | Texts |
|---|---|---|---|---|
| S2-SG01-jais2 | Jais-2-8B | `data/synthetic/sentiment/sg01_jais2.jsonl` (all outputs) | `6d9499722a86` | 15,600 |
| S2-SG01-jais2 | | `sg01_jais2.selected.jsonl` | `c9f7f95a4aa8` | 3,402 (cells short; not used for training) |
| S2-SG01-fanar | Fanar-1-9B | `sg01_fanar.jsonl` | `35261df56889` | 7,800 |
| S2-SG01-fanar | | `sg01_fanar.selected.jsonl` (SR02) | `cbb9ffe3a0a8` | 6,000 |
| S2-SG01-qwen3 | Qwen3-8B | `sg01_qwen3.jsonl` | `be1438c04e1e` | 7,800 |
| S2-SG01-qwen3 | | `sg01_qwen3.selected.jsonl` (SR02) | `2cf037f87f4c` | 6,000 |
| S2-SG01-aya | Aya-Expanse-8B | `sg01_aya.jsonl` | `568c0a02a012` | 7,800 |
| S2-SG01-aya | | `sg01_aya.selected.jsonl` (SR02) | `118e5dcda679` | 6,000 |

- Each selected set: 500 per cell over msa/egypt/gulf/levant × NEG/NEU/POS (2,000 per class), no sarcasm label (`sarcasm: null`, not controlled).
- `.filtered.jsonl` / `.rejected.jsonl` next to each file hold the filter outcome per record; counts in `results/filtering/`.
- Same cleaning as S1 (links → `URL`, mentions → `USER`, original in `text_raw`); `**` markers and same-line English translations removed before that (`translation_stripped`).
- Files were renamed on 2026-10-16 to the SG01/SR02 numbering (map: `results/sentiment/renames_2026-10-16.json`); contents were not edited, so `set_name`, `request_id`, `config_file` inside the records and `run_name` / `synthetic_data` inside the train logs still show the first names (sg02_fanar, sr03_marbertv2_seed42, …).
- No selected text matches an official test text exactly (reported, not filtered).

## Synthetic sets (S3, open condition, few-shot k = 5, 2026-10-28)

Built by `scripts/queues/sentiment/queue_sg02.sh` (decision D-020, run SG02 in `progress.md`). Template `prompts/sentiment/open_fewshot_v1.json` (SHA-256 `acdaa34d2411`), seed 42; otherwise as S2. Every prompt shows 5 real S1-train tweets of the requested cell, drawn per request; their ids are in `few_shot_ids`. `set_name` inside the records is `sg02k5_<generator>` (the SG01 records already use `sg02_*` from the old numbering).

| ID | Generator | File | SHA-256 (first 12) | Texts |
|---|---|---|---|---|
| S3-SG02-fanar | Fanar-1-9B | `data/synthetic/sentiment/sg02_fanar.jsonl` (all outputs) | `db89eb32838b` | 7,800 |
| S3-SG02-fanar | | `sg02_fanar.selected.jsonl` (SR04) | `211243c22104` | 6,000 |
| S3-SG02-qwen3 | Qwen3-8B | `sg02_qwen3.jsonl` | `f2d0e8d85f61` | 7,800 |
| S3-SG02-qwen3 | | `sg02_qwen3.selected.jsonl` (SR04) | `746d20735295` | 6,000 |
| S3-SG02-aya | Aya-Expanse-8B | `sg02_aya.jsonl` | `b5b6de576a9d` | 7,800 |
| S3-SG02-aya | | `sg02_aya.selected.jsonl` (SR04) | `be18269f69f1` | 6,000 |

- Each selected set: 500 per cell over msa/egypt/gulf/levant × NEG/NEU/POS, `sarcasm: null`.
- The filter's check against S1 train also catches copies of the shown examples (Qwen3: 24 removed; Fanar, Aya: 0).
- No selected text matches an official test text exactly (reported, not filtered).

## Relabelling sheet for the dev agreement study (SD-008)

Built 2026-10-23 by `python -m src.sentiment.make_relabel_sheet` (seed 42). Files in `data/annotation/sentiment/` (gitignored): `relabel_dev_v1.csv` (sheet: item, text, label, note; UTF-8 with BOM), `relabel_dev_v1.key.jsonl` (gold labels, part, SR03 votes per item), `relabel_dev_v1.meta.json`. Source: S1 dev (`38713d095d1d`).

| Part | Tweets | Content |
|---|---|---|
| A, random | 150 | Stratified by gold: NEG 55 / NEU 69 / POS 26 |
| B, model errors | 138 | Every dev NEG tweet that ≥ 1 of 36 SR03 runs predicted POS |
| Overlap | 16 | In both parts, labelled once |
| **Sheet** | **272** | Shuffled; text only, no gold, part or prediction shown |

- **Bias to handle in the analysis:** Ammar already saw 22 part-B tweets with their gold labels and Claude's reading (2026-10-22, the ≥ 18/36 tweets). Report part-B results with and without those 22.

## Mawqif (M1), second sentiment dataset (D-022)

Built 2026-10-31 by `python -m src.sentiment.build_mawqif` (dev fraction 0.15, seed 42); statistics `results/data_stats/sentiment/mawqif_stats.json`. Source `data/datasets/sa/Mawqif-Arabic-Stance-main/Data/Mawqif_AllTargets_{Train,Test}.csv`. Same cleaning as S1 (links → URL, mentions → USER).

| Split | Texts | NEG / NEU / POS | Women empowerment / COVID vaccine / Digital transformation |
|---|---|---|---|
| Train | 2,963 | 794 / 919 / 1,250 | 1,008 / 990 / 965 |
| Dev | 525 | 141 / 163 / 221 | 179 / 175 / 171 |
| Test | 619 | 171 / 191 / 257 | 210 / 206 / 203 |

- Train: 3,502 rows → 3,493 unique texts; 5 rows dropped (copies disagree on sentiment), 3 dropped (also in test). No text in two splits.
- Fields kept: target, stance, sarcasm, sentiment and stance confidence, date. `dialect` is null (Mawqif has no dialect label).

## EESA test (E1), evaluation only (D-028)

Built 2026-11-07 by `python -m src.sentiment.build_eesa`; statistics `results/data_stats/sentiment/eesa_stats.json`. Source `data/datasets/sa/EESA-Corpus-main/EESA-Test.csv` (no header row). Output `data/processed/sentiment/eesa_test.jsonl`. Same cleaning as S1 (links → URL, mentions → USER). All rows kept as released, including mostly English comments.

- 818 texts: NEG 197, NEU 258, POS 363. 2 repeated texts after cleaning, kept.
- Train and dev are not built: EESA is not used for training here.

## EESA train and dev (E2), for the SRxx-EESA runs (D-032)

Built 2026-11-08 by `python -m src.sentiment.build_eesa` (now builds all three splits); statistics `results/data_stats/sentiment/eesa_stats_e2.json` (E1 statistics stay in `eesa_stats.json`). Sources `EESA-{Train,Dev,Test}.csv`, official splits, same cleaning as E1. Test file byte-identical to E1.

| Split | Texts | NEG / NEU / POS |
|---|---|---|
| Train | 2,463 | 594 / 778 / 1,091 |
| Dev | 818 | 197 / 258 / 363 |
| Test | 818 | 197 / 258 / 363 |

- Train: 2,464 rows; 1 dropped (also in dev). No text in two splits. Repeats within a split kept (test 2).
- Train and dev ids hash the split as well as the row number; test ids keep the E1 form.
- Synthetic subsets for these runs: `data/synthetic/sentiment/{sg01,sg03,sg03r}_<generator>.eesa_ratio.jsonl` (1,320 / 880 / 880 texts, seed 0; `src.sentiment.eesa_ratio_subsets`).
