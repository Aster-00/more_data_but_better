# Data

Every data set used in training or measurement, with its version ID. Raw and processed data live in `data/` (gitignored, never uploaded). Counts below are from the stats files in `results/data_stats/`. The reasons behind each step are in `decisions.md` (D-002 to D-004, D-006).

## Sources

| Source | What | Where | Used for |
|---|---|---|---|
| NADI 2020 / 2021 / 2023 tweets | Single-label, geolocation-labelled tweets over 18 countries | `MLADI/train/` | Training text |
| LahjatBERT labels | Automatic multi-label annotation (18 dialects) of the same tweets | `LahjatBERT_-main/data/stage_1_and_gpt_with_ids.csv` | Training labels |
| MLADI dev | 120 sentences, human multi-label gold for 8 dialects | `MLADI/dev/NADI2024_subtask1_dev2.tsv` | Model selection, scorer validation |
| MLADI test | 1,000 sentences, 11 dialects, labels private | Leaderboard Space only | Final evaluation only |

Sentiment data (ArSarcasm-v2) is documented separately in `docs/sentiment/data.md`.

## Versions

| ID | File | SHA-256 (first 12) | Texts | Contents | Built by |
|---|---|---|---|---|---|
| D1 | `data/processed/nadi_lahjatbert.jsonl` | `d299edd78f3d` | 58,384 | Unique NADI 2020/2021/2023 texts with the 18 LahjatBERT labels. Links → `URL`, mentions → `USER`, double-escaped quotes restored. No other normalization. All-18 and zero-label texts kept. **Default training set.** | `src/data/build_dataset.py` |
| D2 | `data/processed/nadi_lahjatbert_card1to17.jsonl` | `47bedd182435` | 48,471 | D1 without the 2,271 zero-label and 7,642 all-18 texts | `src/data/filter_cardinality.py --min-card 1 --max-card 17` |
| D3 | `data/processed/nadi_lahjatbert_card0to17.jsonl` | `128bd0bf6e0d` | 50,742 | D1 without the 7,642 all-18 texts (zero-label kept) | `filter_cardinality --min-card 0 --max-card 17` |
| D4 | `data/processed/nadi_lahjatbert_card1to18.jsonl` | `5e3e642f6fb9` | 56,113 | D1 without the 2,271 zero-label texts (all-18 kept) | `filter_cardinality --min-card 1 --max-card 18` |
| DA1 | `data/processed/dialect/dart_{train,dev,test}.jsonl` | train `189053553ff9`, dev `9c73980c53f7`, test `056931eccb65` | 19,469 / 2,435 / 2,435 | DART (Alsarsour et al., LREC 2018), 5 region dialects, single label. Our own split (D-042); candidate DI dataset, not yet decided. Links → `URL`, mentions → `USER`. | `src/data/build_dart.py` (config `configs/dialect/dart_v1.json`) |

Other files:
- `data/processed/d1_g01match_seed42.jsonl`: 20 single-label D1 tweets, 4 for each of the 5 G01 dialects. The size-matched real reference for Q02.
- `data/synthetic/g01_<model>.jsonl`: the 20 G01 sentences per generator after the pipeline's parser (`scripts/generation/g01_to_records.py`). Scored in Q02.
- `data/topics/pool/universal_v1.jsonl` (SHA-256 `1fcd8fd7bcd6`, 555,820 texts, 2026-10-28): the universal topic pool. Unique Arabic-script texts (at least 70% Arabic letters) from the 19 included datasets of CLAUDE.md "Universal topic pool", stored unchanged with a `dataset` field. Built by `scripts/topics/build_topic_pool.py`; counts per dataset (rows, kept, not Arabic script, repeats) in `universal_v1.meta.json`. Topic-pool use only, not training data.
- `data/topics/<name>/` (2026-10-28): frozen E5 topic lists `d1_k30_seed0`, `d1_clean_k50_seed0` and `universal_clean_k50_seed0` (centroids, assignments, meta; embeddings for the last two). Files are read-only; SHA-256 of each in `data/topics/SHA256SUMS.txt`. Backup in the private Hub dataset `Ammar-06/thesis-topic-embeddings`: the derived files, plus the three `report.md` files and the pool `universal_v1.jsonl`, which hold raw text under access agreements (uploaded with Ammar's approval because the repo is private, 2026-10-28). Keep the repo private.

## DA1 at a glance (DART, split of 2026-12-14, D-042)

From `results/data_stats/dart_stats_v1.json`. Raw archive `data/datasets/di/DART/DART.zip`, SHA-256 `beff0cd24e4d` (checked by the build). DART has no official split and its paper trains no classifier.

| Split | Texts | EGY | GLF | IRQ | LEV | MGH | 3/3 agreement | 2/3 agreement | Quiz (`gold`) | Native-checked (`eval-acc`) |
|---|---|---|---|---|---|---|---|---|---|---|
| Train | 19,469 | 4,278 | 4,651 | 4,100 | 3,208 | 3,232 | 12,792 | 5,388 | 1,289 | 0 |
| Dev | 2,435 | 535 | 582 | 513 | 401 | 404 | 2,435 | 0 | 0 | 0 |
| Test | 2,435 | 535 | 582 | 513 | 401 | 404 | 1,980 | 0 | 0 | 455 |

- **Records:** one per copy group. Copies: 109 rows with the same text after the `RT @user:` prefix, links, mentions and the cut-off mark are removed; 391 cut-off texts that are the start of another text; 24 groups joined because DART lists the same tweet ID twice.
- **Dropped:** 11 groups with two dialect labels; 41 groups that a native speaker marked OTHER or MSA.
- **Native-speaker files:** 540 quiz tweets and 96 confirmed `eval-acc` tweets are not in the crowd-labelled file; they are added with the native label (quiz to train, confirmed to test) and have no agreement score.
- **Order:** inside each dialect, SHA-256 of `42:<smallest tweet ID of the group>`; the confirmed `eval-acc` tweets enter test first, then 3/3 groups in hash order fill test and dev.
- **Rebuild:** `python -m src.data.build_dart`; `--check` compares a fresh build with the files on disk (passed 2026-12-14). Manifest without text: `configs/dialect/dart_v1_split.tsv` (text ID, split, dialect, tweet IDs).
- **Low-resource train subset:** `data/processed/dialect/dart_train_2500.jsonl` (SHA-256 `1b8de6ad382c`), 500 per dialect, taken only from train texts with 3/3 agreement or a native speaker's label (Ammar, 2026-12-14), in a hash order of its own (`subset:42:<text id>`); IDs in `configs/dialect/dart_v1_train_2500.tsv`. 2,350 texts at 3/3, 56 quiz tweets the crowd rated 2/3, 94 with a native label only. The training set of every condition; the full train is used for one real-only upper reference.
- **Low-resource dev subset:** `data/processed/dialect/dart_dev_800.jsonl` (SHA-256 `fe2316162d3e`), 160 per dialect, all 3/3; IDs in `configs/dialect/dart_v1_dev_800.tsv`. The dev set for model selection in the low-resource runs (Ammar, 2026-12-14); about a third of the train subset, as EESA's 818 to 2,463. The full dev (2,435) is for analysis only, such as confusion tables.
- **Tracking phrases:** 94% of the texts in every split contain a tracking phrase of their own dialect (test 2,298 of 2,435), because DART was collected by matching these phrases. Field `tracking_phrase` in every record.
- **Frozen** once the first model is trained on it; a different split gets a new version name (the script refuses to overwrite).

## D1 at a glance

From `results/data_stats/nadi_lahjatbert_stats.json`:
- **Join:** 58,768 NADI tweets → 58,386 unique texts, 58,384 of them labelled (2 tweets have no label). 21 texts had conflicting labels across copies; majority per dialect, ties counted as valid (D-002).
- **Cleaning:** links replaced in 4,819 texts, mentions in 1,202. 268 texts became identical to another text after cleaning; they are kept.
- **Valid dialects per text:** 0 → 2,271; 1 → 13,065; 2 → 11,421; 3–5 → 10,160; 6–11 → 4,251; 12–17 → 9,574; all 18 → 7,642.
- **Country imbalance** in the original single labels: largest / smallest country = 6.85 (Egypt 9,756 vs Bahrain and Sudan 1,425 each).
- **Overlap with MLADI dev:** 0 exact text matches.

TODO: `decisions.md` D-004 says 365 quoted tweets were restored; the stats file says 364 (`cleaning.unescaped_quoted_texts`). The stats file was written at commit `4150272`. Check which number is right for the current D1.

## MA1 at a glance (MADAR Corpus-26, draft, 2026-12-14)

MADAR is a candidate DI dataset, not decided. Built by `python -m src.data.build_madar` from `configs/dialect/madar_v1.json`; `--check` rebuilds and compares.

- **Source:** MADAR Parallel Corpora v1.1, Corpus-26: 2,000 travel sentences, each translated into 25 city dialects. Cite Bouamor et al. (LREC 2018).
- **Classes:** cities grouped into 5 regions (EGY 3 cities, GLF 4, IRQ 3, LEV 6, MGH 7). Khartoum, Sanaa and MSA left out.
- **Balance (Ammar, 2026-12-14):** 2,000 sentences per class, shared equally between the cities of the class. Each sentence is used once per class, in one city's version, so the five classes hold the same 2,000 sentences.
- **Split:** the official shared-task split by sentence: train 8,000 (1,600 per class), dev 1,000, test 1,000 (200 per class each). No sentence is in two splits.
- **Files:** `data/processed/dialect/madar_{train,dev,test}.jsonl` (SHA-256 starts `5cfe5158f499`, `e3fec268e469`, `b29c40e0b53f`), manifest `configs/dialect/madar_v1_split.tsv`, stats `results/data_stats/madar_stats_v1.json`.
- Text kept exactly as in the corpus. The earlier `madar_smoke_*.jsonl` files are a scratch split for the smoke test only.

### MA1-2k: 2,000 real training texts and 25% synthetic subsets (2026-12-23, D-045)

- **Real:** `data/processed/dialect/madar_train_2000.jsonl`, 400 per region drawn from MA1 train (SHA-256 starts `5cfe5158f499`) by `python -m src.data.balanced_subset --data data/processed/dialect/madar_train.jsonl --field dialect --per-class 400 --seed 42`; SHA-256 starts `1f3d4e05a41e`. Rows unchanged. Dev and test as MA1.
- **Synthetic:** `data/synthetic/dialect/<set>_madar2k_<generator>.selected.jsonl`, a 25% of each MA1 selected set by `python -m src.data.subsample_synthetic --fraction 0.25 --seed 42`, stratified by region (DG01, DG02: 1,080 texts, 216 per region) or by pair type and direction with whole pairs (DG03: 360 pairs = 720 texts, GLF 360, others 90; DG03-random: 720 texts, 144 per region). Records unchanged; a `.subsample.json` beside each file holds input and output SHA-256. Output SHA-256 starts: dg01_madar2k_aya `a86a9687c33f`, dg01_madar2k_fanar `9d51f89f4efe`, dg01_madar2k_qwen3 `c99fcf3cd2af`, dg02_madar2k_aya `7a0fca99bc3c`, dg02_madar2k_fanar `0f4ffbbe031a`, dg02_madar2k_qwen3 `dba9f5e9d40c`, dg03_madar2k_aya `fd3ac81c78e8`, dg03_madar2k_fanar `a00fa6d7647a`, dg03_madar2k_qwen3 `2e43c89493b9`, dg03r_madar2k_aya `1c2893db40e8`, dg03r_madar2k_fanar `c305be56f589`, dg03r_madar2k_qwen3 `a57aee035ae2`.
- **Training sets as used:** real + DG01 / DG02 subset: 616 per region; real + DG03-random subset: 544 per region; real + DG03 subset: GLF 760, others 490 (imbalance 1.55, from the targeted design).
