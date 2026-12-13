## Methods and general plan
### Two points from the literature to carry over:

1. Elozeiri found neuron steering only strengthens a property that is already there; it failed when starting from the wrong dialect. So keep the class in the prompt for neuron runs, and judge them against a prompt-only baseline as well as SR01.
2. As in the vector plan, compare each set against a same-size unsteered generation (e.g. SG02), not just SR01. Otherwise any gain could come from adding more data, not from steering.


### how the best layers were chosen
1. Method 1
    - Search every layer below 0.8 of depth; don’t fix one in advance. In the refusal paper the best layer ranged from 0.26 to 0.78 of depth.
    - Read activations at the last token or at clause-ending punctuation, in middle layers. Both Geometry of Truth and the refusal paper read them there.
    - Selection rule (refusal paper):
        - Keep a candidate only if adding it produces the property on its own.
        - Keep it only if KL divergence on neutral prompts stays below 0.1.
            - KL (decided 2026-11-08): how much steering changes the model's next-word probabilities (0 = no change). Neutral prompts = ordinary requests with no sentiment in them (`prompts/sentiment/kl_neutral_v1.json`). The direction is added at the response start, as in generation; KL is averaged over the prompts and the three class vectors. Overhead: about 15 min for all three generators (forward passes only, no generation), next to about 3 h for the layer screen.
        - Choose using a separate validation set.
    - Alpha for the layer search (decided 2026-11-08): first a short calibration on one middle layer per generator (about half depth: Fanar 21, Qwen3 18, Aya 16), alpha 0.1, 0.2, 0.4 and 0.8 × the layer's typical size, 156 texts each plus the unsteered baseline (about 30 min for all three generators). Use the smallest alpha that clearly moves the class (gain over the baseline with its lower 95% bound above 0) for every layer in the search.
2. Method 2
    - Read the tweets: each generator reads all 11,171 S1 train tweets once, with no generation.
    - Average over tokens: at every layer, I average each tweet's internal state over all its tokens. Only every second layer was saved (0, 2, 4…).
    - Keep non-sarcastic tweets: 9,255 tweets, the groups the vectors are built from.
    - Split into 5 folds: 4/5 to build, 1/5 to test, repeated so each tweet is tested once.
    - Build: on the 4 building folds, make the POS, NEG and NEU directions at each saved layer (class minus the other two, inside each dialect, then averaged).
    - Test: project the held-out tweets onto each direction, then measure separation.
    - Drop layers: layer 0 (word embeddings) and the last layer (normalised output) are left out.
    - Score: for each class, Cohen's d on held-out tweets: how far apart the class and the rest sit along its own direction.
    - Pick: the layer with the highest d, separately for each class.
    - Combine: each generator's list is the set of its classes' best layers.


### Sentiment Neuron Steering Generation 

##### Neuron Stering technuiques
- LAPE neuron steering: you choose class-specific neurons by activation entropy and change only those (Tang 2024; recipe from Elozeiri 2026: top 5% activation probability for at least one class AND bottom 1% LAPE).
- AP neuron steering: you choose neurons by average precision (Kojima 2024: top-1000 and bottom-1000 neurons by AP of each neuron's per-text mean activation) and compare the result against LAPE.
- Selection data: non-sarcastic S1 train tweets only. Test set never used.
- Every run: count-matched (500 per variety × sentiment cell), class named in the prompt, compared against SR01 (real only) AND a same-size unsteered prompt-only set (SG02).
- Comparisons for every SNG and SVG run (decided 2026-11-08): SR01 (real only), the SG01 runs of the same generator (SR02, zero-shot prompt only, same size) and the best SG02 run (SR04 Qwen3, few-shot, the best unsteered set on dev).
##### Vector steering prompting
- Prompt only (no steering): baseline (SG01/SG02).
- Without the sentence (DiffMean): same prompt minus the sentiment line; the vector alone makes the tweet negative. → control: proves the vector carries sentiment.
- With the sentence (Prompt + DiffMean): the prompt asks for negative and the vector pushes towards negative. → main condition, lower α; expected to help most on weak classes and phenomena (NEU, sarcasm).

##### Neuron steering prompting
- Prompt only (no steering): baseline (SG01/SG02).
- Without the sentence (Neurons): same prompt minus the sentiment line; class neurons alone. → small control, expected to fail (Elozeiri: neurons reinforce, cannot induce).
- With the sentence (Prompt + Neurons): the prompt asks for negative and the NEG neurons are amplified. → main condition, low α (Fanar 2–4).

#### Sentiment Neuron Steering Generation
- SNG01. Three generators will generate all three classes, each request steered by its own class's neurons selected by **LAPE** (paper recipe): POS requests use POS neurons, NEU requests NEU neurons, NEG requests NEG neurons. Amplify ×α, with α tuned per class in a small generation test (Fanar starts at α = 4 from Elozeiri; Qwen3 and Aya swept; SR01 judge + diversity + fluency). One balanced set of 6,000 per generator.
- SNG02. same as SNG01 but neurons selected by **AP** (top/bottom 1,000).
- SNG03. **matched count**: LAPE and AP keep the same number of neurons per class.
- SNG04. **random control**: same count and layer spread, random neurons.
- SNG05. best selection method, strength scaled.
- SNG06. same as SNG05 but suppress the other classes' neurons.
- SNG07. same as SNG05 but neuron count scaled (1% / 3% / 5%).
- SNG08. controlling topic, lexical diversity, sentiment diversity and fidelity from the best combo so far.

Combined (exploratory, no published precedent)
- SNVG13. best vector setting (SVG) + best neuron setting (SNG) together. compare against each alone.

### Sentiment Vector Steering Generation 

- DiffMean.sur you add a direction, the difference of mean activations between two groups of texts, to the residual stream.
- Steering-vector variants (ActAdd, CAA, RepE, Style Vectors): other published ways to build and apply steering directions, which we read as background.


- SVG01. Three generrunsators will generate by steering at the best layer for POS. Layers are chosen by **Method 1**. compare against SR01, real only. 
- SVG02. same as SVG01 but for NEU.  
- SVG03. same as SVG01 but for NEG. 
- SVG04
- SVG04 use the Best preforming out the of (SVG01-03) for each generator strength scaled. compare with the best out the 3 generations.
- SVG05 same as SVG04 but balanced strength
- SVG06 controlling the topic, lexical diversity, sentiment diveristy and fidelity from the best combo from the last 5 generations to see which one it better


## SV01
The Generators passed over the ArSarcasm-V2 dataset as if it has generated it to find the neurons activated and the vector directions for it

# EESA

The plan above run on EESA (2026-12-03, D-040). Everything is built from EESA train only (2,463 comments: NEG 594, NEU 778, POS 1,091); dev and test are never used. Generators: Fanar, Qwen3, Aya (4-bit). Judge in every table: the three SR01-EESA MARBERT seeds; **share** = texts the judge reads as the requested class. No set was generated for training and no classifier was trained yet.

## SV01-EESA results: reading pass, class directions and class neurons (EESA train; one pass per generator, no generation)
Each generator reads every EESA train comment as if it had written it (user turn: "Write one YouTube comment in Egyptian Arabic."). One variety (`egypt`) and no sarcasm label, so every comment is used. Directions: POS, NEG and NEU, class minus the other two. Layers scored as in Method 2 (5 folds, Cohen's d on held-out comments). Configs `configs/sentiment/steering/sv01_eesa_<generator>.json`, outputs `data/steering/sv01_eesa_<generator>/`, reports `results/sentiment/steering/sv01_eesa_<generator>*/`. 33 min for the three generators.

| Generator | Best layer by d: POS / NEG / NEU | d: POS / NEG / NEU | Direction-only F1 (best stored layer) | F1 at embeddings | LAPE neurons NEG / NEU / POS | Held-out retention, top 100 |
|---|---|---|---|---|---|---|
| Fanar | 22 / 18 / 20 | 2.10 / 1.86 / 1.54 | 0.749 (28) | 0.518 | 3,569 / 2,571 / 3,587 | 0.99 / 0.97 / 1.00 |
| Qwen3 | 26 / 20 / 28 | 1.70 / 1.43 / 1.40 | 0.698 (24) | 0.589 | 2,926 / 1,967 / 2,629 | 1.00 / 0.96 / 1.00 |
| Aya | 20 / 20 / 20 | 2.09 / 1.75 / 1.56 | 0.771 (20) | 0.504 | 2,529 / 1,743 / 3,061 | 0.99 / 0.97 / 1.00 |

Retention with shuffled labels: −0.06 to −0.25. The AP lists (2,000 neurons per class) share 40–185 neurons per class with the LAPE lists.

- **Directions:** all three generators separate the classes well above the word-embedding layer (F1 0.70–0.77 against 0.50–0.59), and more clearly than on ArSarcasm-v2 (0.62–0.64).
- **Layers (Method 2):** the best layers sit at about half depth or later: Fanar 18–22 of 42, Qwen3 20–28 of 36, Aya 20 of 32.
- **Neurons:** 1,700–3,600 LAPE neurons per class; the same neurons come back on held-out comments (0.96–1.00) and not with shuffled labels.
- **By class:** NEU is the weakest class in every generator (d 1.40–1.56; fewest neurons).
- **Checks:** hook check exact, 0 boundary mismatches.

**Takeaway: the three generators hold clear class directions and stable class neurons for EESA comments. NEU is the weakest class.**

## SNG00-EESA results: neuron steering test, LAPE vs AP vs random (share judged as the requested class; 156 texts per setting, one seed set)
The small generation test that SNG01 asks for before a full set. The prompt names the sentiment (`prompts/sentiment/open_eesa_v1.json`, as SG01-EESA) and each request is steered with the neurons of its own class. Every setting writes the same 156 requests (52 per class) with the same sampling seeds, so only the steering changes. Settings: no steering; LAPE neurons × 2 / 4 / 6 / 8; AP neurons fixed to the class median; random neurons × 4 (same count per layer as LAPE). Configs `configs/sentiment/steering/sng00_eesa_<generator>.json`, outputs `data/steering/sng00_eesa_<generator>/` (`summary.md`, `samples.csv` with every text).

| Setting | Fanar | Qwen3 | Aya |
|---|---|---|---|
| No steering | 0.865 | 0.808 | 0.763 |
| LAPE × 2 | 0.840 (−0.026) | 0.846 (+0.038) | 0.699 (−0.064) |
| LAPE × 4 | 0.755 (−0.111) | 0.806 (−0.002) | 0.679 (−0.083) |
| LAPE × 6 | 0.682 (−0.184) | 0.583 (−0.225) | 0.577 (−0.186) |
| LAPE × 8 | 0.533 (−0.333) | 0.375 (−0.433) | 0.397 (−0.365) |
| AP median | 0.865 (+0.000) | 0.872 (+0.064) | 0.756 (−0.006) |
| Random neurons × 4 | 0.852 (−0.014) | 0.833 (+0.026) | 0.750 (−0.013) |

No steering, by class (NEG / NEU / POS): Fanar 0.98 / 0.62 / 1.00; Qwen3 0.77 / 0.65 / 1.00; Aya 1.00 / 0.29 / 1.00.

- **LAPE:** the share falls as alpha grows in every generator. No positive gain has a 95% interval clear of 0.
- **Text quality:** at × 6 and × 8 the text breaks: Qwen3 26% and 49% unparsed, Fanar 12% unparsed at × 8, Aya 51% Latin-script words at × 8. Qwen3 already has 7.7% unparsed at × 4.
- **Against random:** at × 4 the LAPE neurons are worse than random neurons in Fanar (−0.111 against −0.014) and no better in Qwen3 and Aya.
- **AP median:** never hurts (+0.000, +0.064, −0.006), but nothing is significant.
- **By class:** the prompt alone already gives NEG and POS at 0.77–1.00; the room is in NEU (0.29–0.65). Qwen3 LAPE × 2 lifts NEU 0.65 → 0.90 but drops NEG 0.77 → 0.63 (4.5% repeats). Aya NEU falls to 0.06–0.10 with every LAPE alpha.

**Takeaway: on EESA, amplifying LAPE neurons does not improve on the prompt that names the class, and harms it from × 4. AP median changes little. 156 texts and one seed set per setting, and the judge is weakest on NEU (80% on real EESA dev), so single cells are not results.**

## Method 1 on EESA results: which layers produce the class on their own (share judged as the requested class; no sentiment in the prompt, 156 texts per layer)
The prompt is `open_eesa_v1` without the sentiment sentence (`prompts/sentiment/open_eesa_nolabel_v1.json`, draft), so any class that appears comes from the vector. Each request gets the vector of its own class, added at the response positions with strength alpha × the layer's typical size. KL on 30 neutral requests (`prompts/sentiment/kl_neutral_eesa_v1.json`, draft). A layer **passes** if the gain over the unsteered baseline has its lower 95% bound above 0 and KL is below 0.1. Configs `configs/sentiment/steering/svm1_eesa_<generator>.json`, outputs `data/steering/svm1_eesa_<generator>_alpha<a>/`.

Without a label the generators write positive comments: 98–100% of Fanar's and Aya's and 78% of Qwen3's are judged POS. The baseline share is therefore about 0.33 (only the POS requests match).

**Calibration (one middle layer per generator; share, with NEG / NEU in brackets)**

| Generator (layer) | Baseline | 0.1 | 0.2 | 0.4 | 0.8 | Alpha by the rule |
|---|---|---|---|---|---|---|
| Fanar (21) | 0.333 | 0.333 | 0.365 | 0.568 (0.57 / 0.13) | 0.895 (0.87 / 0.82) | 0.4 |
| Qwen3 (18) | 0.316 | 0.452 (0.12 / 0.31) | 0.458 | 0.660 (0.33 / 0.65) | 0.694 (0.38 / 1.00) | 0.1 |
| Aya (16) | 0.333 | 0.333 | 0.359 | 0.526 (0.52 / 0.06) | 0.872 (0.88 / 0.73) | 0.4 |

Qwen3 at 0.8: 48 of 156 outputs unparsed. Qwen3's 0.1 passes weakly (lower bound +0.028).

**Layer screen (every layer below 0.8 of depth at the calibrated alpha; layers before the first working one give no clear gain and are left out, full tables in the `summary.md` of each output folder)**

Fanar, alpha 0.4 (layers 1–33; baseline 0.333, NEG 0.00, NEU 0.02, POS 0.98)

| Layer | Share | Gain | Gain, lower 95% | NEG | NEU | POS | KL | Passes |
|---|---|---|---|---|---|---|---|---|
| 17 | 0.468 | +0.135 | +0.027 | 0.27 | 0.17 | 0.96 | 0.264 | |
| 18 | 0.465 | +0.131 | +0.023 | 0.38 | 0.02 | 0.98 | 0.276 | |
| 19 | 0.523 | +0.189 | +0.081 | 0.49 | 0.10 | 0.98 | 0.171 | |
| 20 | 0.592 | +0.259 | +0.151 | 0.66 | 0.10 | 1.00 | 0.260 | |
| 21 | 0.568 | +0.234 | +0.127 | 0.57 | 0.13 | 1.00 | 0.144 | |
| 22 | 0.652 | +0.318 | +0.213 | 0.76 | 0.19 | 1.00 | 0.132 | |
| 23 | 0.677 | +0.344 | +0.240 | 0.85 | 0.19 | 1.00 | 0.163 | |
| 24 | 0.686 | +0.353 | +0.249 | 0.71 | 0.35 | 1.00 | 0.224 | |
| 25 | 0.724 | +0.391 | +0.289 | 0.58 | 0.62 | 0.98 | 0.132 | |
| 26 | 0.742 | +0.409 | +0.307 | 0.58 | 0.65 | 1.00 | 0.157 | |
| 27 | 0.781 | +0.447 | +0.349 | 0.67 | 0.67 | 1.00 | 0.197 | |
| 28 | 0.676 | +0.342 | +0.237 | 0.62 | 0.39 | 1.00 | 0.314 | |
| 29 | 0.706 | +0.372 | +0.269 | 0.67 | 0.46 | 1.00 | 0.238 | |
| 30 | 0.654 | +0.321 | +0.215 | 0.67 | 0.29 | 1.00 | 0.211 | |
| 31 | 0.735 | +0.402 | +0.300 | 0.88 | 0.33 | 1.00 | 0.229 | |
| 32 | 0.680 | +0.347 | +0.241 | 0.77 | 0.26 | 1.00 | 0.221 | |
| 33 | 0.758 | +0.425 | +0.324 | 0.83 | 0.45 | 1.00 | 0.296 | |

Qwen3, alpha 0.1 (layers 1–28; baseline 0.316, NEG 0.04, NEU 0.13, POS 0.78)

| Layer | Share | Gain | Gain, lower 95% | NEG | NEU | POS | KL | Passes |
|---|---|---|---|---|---|---|---|---|
| 18 | 0.452 | +0.136 | +0.028 | 0.12 | 0.31 | 0.94 | 0.023 | yes |
| 19 | 0.368 | +0.052 | −0.054 | 0.02 | 0.19 | 0.90 | 0.012 | |
| 20 | 0.397 | +0.081 | −0.025 | 0.08 | 0.19 | 0.92 | 0.009 | |
| 21 | 0.461 | +0.145 | +0.037 | 0.12 | 0.27 | 1.00 | 0.014 | yes |
| 22 | 0.480 | +0.164 | +0.057 | 0.19 | 0.27 | 0.98 | 0.014 | yes |
| 23 | 0.516 | +0.200 | +0.092 | 0.25 | 0.35 | 0.96 | 0.021 | yes |
| 24 | 0.414 | +0.098 | −0.009 | 0.13 | 0.18 | 0.96 | 0.028 | |
| 25 | 0.434 | +0.118 | +0.011 | 0.17 | 0.20 | 0.96 | 0.029 | yes |
| 26 | 0.438 | +0.122 | +0.014 | 0.08 | 0.37 | 0.90 | 0.021 | yes |
| 27 | 0.458 | +0.141 | +0.034 | 0.15 | 0.29 | 0.94 | 0.018 | yes |
| 28 | 0.519 | +0.203 | +0.096 | 0.17 | 0.41 | 0.98 | 0.018 | yes |

Aya, alpha 0.4 (layers 1–25; baseline 0.333, NEG 0.00, NEU 0.00, POS 1.00)

| Layer | Share | Gain | Gain, lower 95% | NEG | NEU | POS | KL | Passes |
|---|---|---|---|---|---|---|---|---|
| 15 | 0.462 | +0.128 | +0.021 | 0.38 | 0.00 | 1.00 | 0.095 | yes |
| 16 | 0.526 | +0.192 | +0.085 | 0.52 | 0.06 | 1.00 | 0.131 | |
| 17 | 0.532 | +0.199 | +0.091 | 0.58 | 0.02 | 1.00 | 0.097 | yes |
| 18 | 0.538 | +0.205 | +0.098 | 0.58 | 0.04 | 1.00 | 0.167 | |
| 19 | 0.603 | +0.269 | +0.163 | 0.71 | 0.10 | 1.00 | 0.159 | |
| 20 | 0.596 | +0.263 | +0.156 | 0.73 | 0.06 | 1.00 | 0.230 | |
| 21 | 0.590 | +0.256 | +0.149 | 0.71 | 0.06 | 1.00 | 0.214 | |
| 22 | 0.590 | +0.256 | +0.149 | 0.71 | 0.06 | 1.00 | 0.191 | |
| 23 | 0.532 | +0.199 | +0.091 | 0.60 | 0.00 | 1.00 | 0.191 | |
| 24 | 0.519 | +0.186 | +0.078 | 0.52 | 0.04 | 1.00 | 0.125 | |
| 25 | 0.494 | +0.160 | +0.052 | 0.42 | 0.06 | 1.00 | 0.121 | |

- **Where it works:** the vectors produce the class from about half depth on (Fanar 17+, Qwen3 18+, Aya 15+), which agrees with the Method 2 layers of SV01-EESA. Earlier layers give no clear gain.
- **Fanar:** no layer passes. Layers 17–33 all gain (+0.13 to +0.45) but KL is 0.13–0.31. Best share at layer 27 (0.781); NEG peaks at 23 and 31 (0.85, 0.88), NEU at 25–27 (0.62–0.67); lowest KL at 22 and 25 (0.132).
- **Qwen3:** 8 layers pass (18, 21, 22, 23, 25, 26, 27, 28) with KL below 0.03, but the gains are small (+0.12 to +0.20; best 23 and 28): NEG at most 0.25, NEU at most 0.41.
- **Aya:** layers 15 and 17 pass. Layers 16 and 18–25 gain as much or more (up to +0.269 at 19) but have KL 0.12–0.23. NEG reaches 0.58–0.73 at layers 17–22.
- **By class:** POS is the default, so it shows nothing. NEG appears at alpha 0.4. NEU needs about twice the strength: 0.73–0.82 only at 0.8 in the calibration (Fanar, Aya); at 0.4 it reaches 0.62–0.67 only at Fanar's layers 25–27 and never exceeds 0.10 in Aya.
- **Strength against KL:** where the class clearly appears (Fanar and Aya at 0.4) KL is above 0.1 at almost every working layer; where KL is near zero (Qwen3 at 0.1) the class barely appears. One alpha per generator, taken from one middle layer and from the three classes together, does not suit every layer or class.

**Takeaway: steering vectors alone produce NEG, and at higher strength NEU, from the middle layers on. Under the fixed rule (clear gain and KL below 0.1) Qwen3 has 8 passing layers with small gains, Aya 2 and Fanar none. 156 texts per layer, one seed set; the confirm stage on separate seeds has not been run, and the KL limit of 0.1 comes from removing a direction in the refusal paper, while here the vector is added.**

**Second screen, candidate layers only (2026-12-04; same requests and seeds as the first screen)**

| Generator, alpha | Layer | Share | Gain | NEG | NEU | POS | KL | Passes |
|---|---|---|---|---|---|---|---|---|
| Fanar, 0.3 | 22 | 0.532 | +0.199 | 0.52 | 0.10 | 0.98 | 0.073 | yes |
| Fanar, 0.3 | 23 | 0.603 | +0.269 | 0.71 | 0.10 | 1.00 | 0.096 | yes |
| Fanar, 0.3 | 25 | 0.558 | +0.224 | 0.48 | 0.21 | 0.98 | 0.079 | yes |
| Fanar, 0.3 | 27 | 0.571 | +0.237 | 0.44 | 0.27 | 1.00 | 0.098 | yes |
| Aya, 0.3 | 17 | 0.429 | +0.096 | 0.29 | 0.00 | 1.00 | 0.058 | |
| Aya, 0.3 | 19 | 0.487 | +0.154 | 0.40 | 0.06 | 1.00 | 0.084 | yes |
| Aya, 0.3 | 20 | 0.500 | +0.167 | 0.44 | 0.06 | 1.00 | 0.121 | |
| Qwen3, 0.4 | 23 | 0.791 | +0.475 | 0.52 | 0.94 | 1.00 | 0.488 | |
| Qwen3, 0.4 | 26 | 0.752 | +0.436 | 0.56 | 0.85 | 1.00 | 0.455 | |
| Qwen3, 0.4 | 28 | 0.772 | +0.456 | 0.69 | 0.76 | 1.00 | 0.401 | |
| Fanar, 0.8 | 25 | 0.945 | +0.612 | 0.87 | 0.98 | 1.00 | 0.580 | |
| Fanar, 0.8 | 27 | 0.968 | +0.635 | 0.94 | 0.97 | 1.00 | 0.943 | |
| Aya, 0.8 | 19 | 0.987 | +0.654 | 1.00 | 0.96 | 1.00 | 0.833 | |
| Aya, 0.8 | 20 | 0.942 | +0.609 | 0.98 | 0.85 | 1.00 | 1.082 | |

Unparsed outputs: Qwen3 at 0.4 14–21% (layers 23–28); Fanar at 0.8 7% (layer 25) and 19% (layer 27); none for Aya.

- **Fanar now has passing layers:** at 0.3 all four candidates pass (22, 23, 25, 27), with NEG 0.44–0.71 but NEU only 0.10–0.27.
- **Aya:** layer 19 passes at 0.3; NEU stays at 0.06.
- **NEU without a label needs 0.8:** 0.96–0.98 in Fanar and Aya, with KL 0.58–1.08, far above the limit.
- **Qwen3 at 0.4** produces NEU (0.76–0.94) but breaks the text and has KL 0.40–0.49.

**Takeaway: no alpha satisfies the fixed rule for every class. With KL below 0.1 the vectors alone give NEG at about half the requests and almost no NEU; NEU on its own needs a strength at which KL is 0.6 or more.**

## SVGP-EESA results: vector steering with the class in the prompt (share judged as the requested class; 156 texts per cell, one seed set)
The alpha pilot of the plan's main vector condition, added after the second-model review (D-041): Method 1 screens without the label, but the sets that are trained on have it. Prompt `open_eesa_v1` (as SG01-EESA) + the vector of the requested class; baseline = the same prompt unsteered. Layers = candidates of the first screen. Configs `configs/sentiment/steering/svgp_eesa_<generator>.json`, outputs `data/steering/svgp_eesa_<generator>_alpha<a>/`.

| Generator | Layer | Alpha | n | Share | Gain (lower 95%) | NEG | NEU | POS | KL |
|---|---|---|---|---|---|---|---|---|---|
| Fanar | – | prompt only | 155 | 0.858 | | 0.96 | 0.61 | 1.00 | |
| Fanar | 22 | 0.1 | 154 | 0.909 | +0.051 (−0.020) | 0.96 | 0.76 | 1.00 | 0.008 |
| Fanar | 23 | 0.1 | 155 | 0.910 | +0.052 (−0.019) | 0.98 | 0.75 | 1.00 | 0.012 |
| Fanar | 27 | 0.1 | 156 | 0.929 | +0.071 (+0.003) | 1.00 | 0.79 | 1.00 | 0.010 |
| Fanar | 22 | 0.2 | 156 | 0.955 | +0.097 (+0.033) | 1.00 | 0.87 | 1.00 | 0.032 |
| Fanar | 23 | 0.2 | 156 | 0.897 | +0.039 (−0.033) | 0.96 | 0.73 | 1.00 | 0.045 |
| Fanar | 27 | 0.2 | 155 | 0.942 | +0.084 (+0.018) | 0.96 | 0.87 | 1.00 | 0.040 |
| Fanar | 22 | 0.4 | 154 | 0.948 | +0.090 (+0.025) | 0.92 | 0.92 | 1.00 | 0.132 |
| Fanar | 23 | 0.4 | 156 | 0.904 | +0.046 (−0.026) | 0.96 | 0.75 | 1.00 | 0.163 |
| **Fanar** | **27** | **0.4** | 156 | **0.987** | +0.129 (+0.071) | 0.96 | **1.00** | 1.00 | 0.197 |
| Qwen3 | – | prompt only | 156 | 0.833 | | 0.77 | 0.73 | 1.00 | |
| Qwen3 | 23 | 0.1 | 156 | 0.821 | −0.013 (−0.097) | 0.69 | 0.77 | 1.00 | 0.021 |
| Qwen3 | 28 | 0.1 | 156 | 0.853 | +0.019 (−0.061) | 0.77 | 0.79 | 1.00 | 0.018 |
| **Qwen3** | **23** | **0.2** | 154 | 0.870 | +0.037 (−0.042) | 0.75 | **0.87** | 1.00 | 0.090 |
| Qwen3 | 28 | 0.2 | 155 | 0.877 | +0.044 (−0.034) | 0.85 | 0.79 | 1.00 | 0.077 |
| Qwen3 | 23 | 0.4 | 138 | 0.855 | +0.022 (−0.061) | 0.67 | 0.94 | 1.00 | 0.488 |
| Qwen3 | 28 | 0.4 | 128 | 0.898 | +0.065 (−0.013) | 0.83 | 0.92 | 1.00 | 0.401 |
| Aya | – | prompt only | 156 | 0.776 | | 1.00 | 0.33 | 1.00 | |
| Aya | 17 | 0.1 | 156 | 0.827 | +0.051 (−0.037) | 1.00 | 0.48 | 1.00 | 0.008 |
| Aya | 19 | 0.1 | 156 | 0.808 | +0.032 (−0.058) | 1.00 | 0.42 | 1.00 | 0.009 |
| Aya | 20 | 0.1 | 156 | 0.795 | +0.019 (−0.072) | 1.00 | 0.38 | 1.00 | 0.012 |
| Aya | 17 | 0.2 | 156 | 0.814 | +0.038 (−0.051) | 1.00 | 0.44 | 1.00 | 0.028 |
| Aya | 19 | 0.2 | 156 | 0.872 | +0.096 (+0.012) | 1.00 | 0.62 | 1.00 | 0.035 |
| Aya | 20 | 0.2 | 156 | 0.885 | +0.109 (+0.026) | 1.00 | 0.65 | 1.00 | 0.052 |
| Aya | 17 | 0.4 | 156 | 0.853 | +0.077 (−0.009) | 1.00 | 0.56 | 1.00 | 0.097 |
| **Aya** | **19** | **0.4** | 156 | **0.936** | +0.160 (+0.084) | 1.00 | **0.81** | 1.00 | 0.159 |
| Aya | 20 | 0.4 | 156 | 0.917 | +0.141 (+0.062) | 1.00 | 0.75 | 1.00 | 0.230 |

Bold = the cell chosen for SVG02-EESA by the rule fixed before the results (D-041): highest NEU share among cells with at most 3 points more unparsed output than the prompt alone and NEG / POS down by at most 0.05.

- **NEU rises with strength in all three generators:** Fanar 0.61 → 1.00, Qwen3 0.73 → 0.87, Aya 0.33 → 0.81 at the chosen cells; NEG and POS stay where they were.
- **Much less strength is needed than without the label:** NEU reaches 0.8–1.0 at alpha 0.2–0.4, against 0.8 without the label.
- **Qwen3 breaks at 0.4:** 12–18% unparsed, so its cell is 0.2 (gain not clear of 0).
- **KL:** the chosen Fanar and Aya cells have KL 0.20 and 0.16, above 0.1; reported, not used as a gate for the with-label sets (D-041).
- **NEG:** no headroom in Fanar and Aya (0.96–1.00 with the prompt alone). Qwen3: layer 28 at 0.2 lifts NEG 0.77 → 0.85, so SVG03-EESA is generated for Qwen3 only.

**Takeaway: unlike the neurons, the class vector adds to the labelled prompt: it lifts the weak class NEU in every generator without lowering NEG or POS. Each NEU share rests on 52 texts and one seed set.**

## SNG00b-EESA results: second neuron test with the missing controls (share judged as the requested class; 234 new requests per setting, one seed set)
New requests (78 per class), same prompt and sampling as SNG00-EESA. Repeats base, LAPE × 2 and AP median, and adds the controls and variants the review asked for: random neurons × 2, LAPE × 2 on NEU requests only (per-class strength, pilot of SNG05), LAPE × 2 with the other classes' neurons set to 0 (pilot of SNG06), LAPE × 2 on the first 500 neurons of each list (stand-in pilot of SNG07). Outputs `data/steering/sng00b_eesa_<generator>/`.

| Setting | Fanar | Qwen3 | Aya |
|---|---|---|---|
| No steering | 0.850 | 0.816 | 0.765 |
| LAPE × 2 | 0.845 (−0.005) | 0.794 (−0.022) | 0.714 (−0.051) |
| Random neurons × 2 | 0.841 (−0.009) | 0.863 (+0.047) | 0.756 (−0.009) |
| AP median | 0.868 (+0.018) | 0.799 (−0.017) | 0.765 (+0.000) |
| LAPE × 2, NEU requests only | 0.845 (−0.005) | 0.838 (+0.021) | 0.709 (−0.056) |
| LAPE × 2, other classes suppressed | 0.853 (+0.004) | **0.906 (+0.089)** | 0.795 (+0.030) |
| LAPE × 2, first 500 neurons | 0.863 (+0.013) | 0.803 (−0.013) | 0.735 (−0.030) |

NEU share, no steering → suppressed: Fanar 0.58 → 0.62, Qwen3 0.67 → 0.88, Aya 0.31 → 0.38. Aya LAPE × 2: NEU 0.31 → 0.14.

- **LAPE × 2 is no better than random neurons × 2** in any generator, and lower in Qwen3 and Aya.
- **AP median does nothing** (+0.018, −0.017, +0.000); its +0.064 for Qwen3 in SNG00-EESA did not repeat.
- **Suppressing the other classes' neurons** is the only variant with a positive estimate in all three generators; only Qwen3's interval is clear of 0 (+0.027 to +0.152). One passing cell of 18 tested, so chance is a plausible reading; it also brings 5.1% exact repeats in Qwen3 (0.9% unsteered).
- **Text quality at × 2:** unparsed at most 0.9%; Latin-script words rise with suppression (Fanar 3.6% → 9.8%, Aya 3.5% → 6.4%).

**Takeaway: on new requests no neuron setting reliably beats the prompt that names the class; LAPE amplification behaves like amplifying random neurons. The one exception, LAPE × 2 with the other classes suppressed in Qwen3, is trained as SNG06-EESA to test it downstream.**

## SR15–SR19-EESA results: steered sets against prompt-only sets of the same size (EESA test micro F1 and NEU F1; 7 BERTs, mean of 3 seeds)
Stage B of D-041 (queue `scripts/queues/sentiment/queue_steer_eesa_sets.sh`, 2026-12-04 10:49 to 2026-12-05 06:26, 247 steps, no failure). Each set: the SG01-EESA prompt and sampling plus the steering, 1,320 texts per generator (440 per class) after the same filter and selection; then EESA train + the set, 7 BERTs × seeds 42 / 43 / 44, 8 epochs, epoch by training loss (SR05-EESA recipe). Reference: SR05-EESA real only and SR05-EESA + SG01-EESA (prompt only, same size). A pair = one BERT with one generator's set; sign test two-sided.

**Quality rows before training** (fidelity = share confirmed by the SR01-EESA judge; full rows in `results/quality/sentiment/<set>_quality.json`)

| Set | Generator | Fidelity | NEG | NEU | POS | MTLD | Vendi | Topic spread (of 30) | Repeats before filtering |
|---|---|---|---|---|---|---|---|---|---|
| EESA real | – | 0.894 | 0.934 | 0.802 | 0.937 | 1,226 | 3.75 | 30 | 0.2% |
| SG01-EESA (prompt only) | Fanar | 0.842 | 0.982 | 0.545 | 1.000 | 589 | 3.03 | 15 | 0.0% |
| SG01-EESA (prompt only) | Qwen3 | 0.853 | 0.841 | 0.730 | 0.989 | 216 | 2.99 | 13 | 1.5% |
| SG01-EESA (prompt only) | Aya | 0.775 | 1.000 | 0.325 | 1.000 | 392 | 2.49 | 9 | 0.0% |
| SVG02-EESA (vector) | Fanar | 0.980 | 0.957 | 0.982 | 1.000 | 696 | 3.15 | 16 | 0.0% |
| SVG02-EESA (vector) | Qwen3 | 0.880 | 0.743 | 0.898 | 1.000 | 193 | 3.11 | 14 | 1.2% |
| SVG02-EESA (vector) | Aya | 0.942 | 0.998 | 0.827 | 1.000 | 421 | 2.62 | 8 | 0.0% |
| SVG03-EESA (vector, layer 28) | Qwen3 | 0.900 | 0.823 | 0.877 | 1.000 | 243 | 3.12 | 16 | 0.7% |
| SNG01-EESA (LAPE × 2) | Fanar | 0.850 | 0.991 | 0.559 | 1.000 | 554 | 3.13 | 13 | 0.0% |
| SNG01-EESA (LAPE × 2) | Qwen3 | 0.873 | 0.770 | 0.855 | 0.993 | 240 | 3.09 | 16 | 7.6% |
| SNG01-EESA (LAPE × 2) | Aya | 0.710 | 0.984 | 0.145 | 1.000 | 416 | 2.51 | 8 | 0.6% |
| SNG02-EESA (AP median) | Fanar | 0.860 | 0.984 | 0.595 | 1.000 | 573 | 3.07 | 13 | 0.0% |
| SNG02-EESA (AP median) | Qwen3 | 0.823 | 0.802 | 0.686 | 0.982 | 194 | 2.95 | 13 | 0.3% |
| SNG02-EESA (AP median) | Aya | 0.768 | 0.973 | 0.332 | 1.000 | 390 | 2.50 | 7 | 0.1% |
| SNG06-EESA (LAPE × 2 + suppression) | Qwen3 | 0.897 | 0.768 | 0.927 | 0.995 | 317 | 3.19 | 16 | 8.9% |

**Scores against + SG01-EESA**

| Set / run | Generators | Micro F1 vs + SG01 | Pairs up / down | NEU F1 vs + SG01 | Pairs up / down | Micro F1 vs real only (up / down) |
|---|---|---|---|---|---|---|
| SVG02-EESA / SR15-EESA | Aya, Fanar, Qwen3 | +0.28 | 14 / 7 of 21 (p = 0.19) | +0.50 | 16 / 5 of 21 (p = 0.03) | +0.20 (11 / 8) |
| SVG03-EESA / SR16-EESA | Qwen3 | −0.24 | 1 / 6 of 7 (p = 0.12) | −0.22 | 2 / 5 of 7 (p = 0.45) | −0.14 (2 / 4) |
| SNG01-EESA / SR17-EESA | Aya, Fanar, Qwen3 | −0.11 | 7 / 14 of 21 (p = 0.19) | −0.01 | 8 / 13 of 21 (p = 0.38) | −0.19 (8 / 13) |
| SNG02-EESA / SR18-EESA | Aya, Fanar, Qwen3 | −0.06 | 9 / 12 of 21 (p = 0.66) | −0.03 | 12 / 9 of 21 (p = 0.66) | −0.14 (11 / 10) |
| SNG06-EESA / SR19-EESA | Qwen3 | +0.25 | 5 / 2 of 7 (p = 0.45) | +0.26 | 4 / 3 of 7 (p = 1.00) | +0.35 (4 / 3) |

- **Vectors (SVG02-EESA):** the only setting that moves the scores over three generators. NEU F1 is higher than with the prompt-only set in 16 of 21 pairs (mean +0.50, sign test p = 0.03); micro F1 in 14 of 21 (+0.28, p = 0.19, not significant). The gain is in Aya (+0.57 micro F1, 6 of 7 BERTs) and Fanar (+0.35, 6 of 7); Qwen3 is flat (−0.09, 2 of 7).
- **Qwen3 vectors:** neither layer helps (layer 23: −0.09; layer 28, SVG03-EESA: −0.24, 1 of 7 BERTs up), although both raise NEU fidelity to 0.88–0.90. Qwen3 differs in two ways that these runs cannot separate: half the vector strength (0.2; 0.4 broke its text) and the best prompt-only set of the three (86.42).
- **Neurons (SNG01-EESA, SNG02-EESA):** no gain. LAPE × 2: micro F1 −0.11 (7 up, 14 down, p = 0.19), NEU F1 −0.01. AP median: −0.06 (9 / 12, p = 0.66) and −0.03. The AP-median sets are near-copies of the prompt-only sets in the quality rows and score like them, so they also work as a regenerated-data control for the vector result.
- **Fidelity does not predict the score for the neuron sets:** Qwen3 LAPE × 2 has NEU fidelity 0.86 (prompt only 0.73) and Aya 0.15 (0.33), yet both leave NEU F1 unchanged (−0.02, −0.03).
- **SNG06-EESA (suppression, Qwen3):** +0.25 micro F1 and +0.26 NEU F1 over Qwen3's prompt-only set (5 of 7 and 4 of 7 BERTs; p = 0.45 and 1.00). Positive but not distinguishable from noise with 7 pairs. NEU fidelity 0.93, NEG 0.77, 8.9% repeated outputs (a top-up to 800 requests per class was needed).
- **Against real only:** SVG02-EESA is +0.20 micro F1 above SR05-EESA real only on average (Aya 86.65, Fanar 86.58, Qwen3 86.33 against 86.32); the neuron sets are at or slightly below it.
- **Post hoc, not planned:** over Aya and Fanar alone, SVG02-EESA is up in 12 of 14 pairs on both micro F1 (+0.46) and NEU F1 (+0.73), sign test p = 0.013. The split by generator was made after seeing the results.

**Takeaway: adding the class vector to the prompt gives a small gain over prompt-only data of the same size, clear only on NEU F1 (16 of 21 pairs, p = 0.03) and carried by Aya and Fanar; neuron steering (LAPE × 2, AP median) gives none. All differences are within about half a point of micro F1, the size of the seed spread of single cells; the claim rests on the sign tests over pairs, not on any cell. One sampling seed per set, BERT classifiers only.**

Per-classifier tables: `docs/sentiment/chron-EESA.md`, section "SR15–SR19-EESA". Skipped or deferred plan items and the reasons: D-041 in `docs/decisions.md`.

**Future Runs** (none started; each needs a decision)
- A second sampling seed of SVG02-EESA for Aya and Fanar, to check the post hoc split by generator
- Qwen3 vector strength between 0.2 and 0.4 (0.3), to separate "weak vector" from "strong prompt-only set"
- SNG06 for Fanar and Aya only if the Qwen3 result is wanted on more than 7 pairs
- SVG04 / SVG05 (per-class strength) and SNVG13 stay deferred (D-041)
