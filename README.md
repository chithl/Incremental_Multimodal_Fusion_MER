# Incremental Multimodal Fusion for Music Emotion Recognition

Code for the manuscript *"Incremental Multimodal Fusion for Music Emotion Recognition: A Controlled
Evaluation of Modality Contributions"*. It runs the 24 configurations E1-E24 of the paper and the
robustness experiments (several fold partitions, nested hyperparameter search, no energy filter) on
the five-cluster MIREX-like dataset.

## Experiments

| Code | Script | Description |
|---|---|---|
| E1 | `mer/e01_handcrafted.py` | Basic handcrafted features + FC / CNN_1D |
| E2 | `mer/e02_handcrafted_melody.py` | Basic handcrafted features + pyin melody + SVM |
| E3 | `mer/e03_vggish.py` | VGGish + FC / CNN_1D / stacked LSTM |
| E4 | `mer/e04_panns.py` | PANNs CNN14 + FC / CNN_1D / LSTM |
| E5 | `mer/e05_mel_cnn.py` | Mel spectrogram + FC / CNN_2D / VGG16 / MobileNetV2 |
| E6 | `mer/e06_glove_lyrics.py` | GloVe lyrics + FC / CNN_1D |
| E7 | `mer/e07_decision_ensemble.py` | Three-branch ensemble, decision level |
| E8 | `mer/e08_feature_fusion.py` | Fusion MLP, feature level, same three representations |
| E9 | `mer/e09_mert.py` | MERT + SVM |
| E10 | `mer/e10_mert_handcrafted.py` | MERT + extended handcrafted features (concatenation) + SVM |
| E11 | `mer/e11_clap.py` | CLAP + SVM / FC |
| E12 | `mer/e12_clap_lora.py` | CLAP + LoRA, MERT frozen |
| E13 | `mer/e13_mert_lora.py` | MERT + LoRA (single 5-fold pass) |
| E14 | `mer/e14_mert_finetune.py` | MERT-95M, top 2 of 12 transformer layers fine-tuned |
| E15 | `mer/e15_supcon.py` | Supervised contrastive encoder trained from scratch (single 5-fold pass) |
| E16 | `mer/e16_mert_clap.py` | MERT + CLAP (late fusion / concatenation) + SVM |
| E17 | `mer/e17_mert_clap_augmented.py` | MERT + CLAP, augmentation before extraction |
| E18 | `mer/e18_three_encoders.py` | Three-encoder ensemble (music2vec + MERT + CLAP) |
| E19 | `mer/e19_ovr_svmsmote.py` | MERT + CLAP, one-vs-rest + SVMSMOTE |
| E20 | `mer/e20_melody_mert_clap.py` | pyin melody + MERT + CLAP |
| E21 | `mer/e21_audio_streams.py` | MERT / CLAP / handcrafted, four SVM streams in one run (RQ1) |
| E22 | `mer/e22_audio_lyrics.py` | MERT + CLAP + Sentence-BERT (early / late / weighted fusion) + SVM |
| E23 | `mer/e23_audio_lyrics_melody.py` | MERT + CLAP + Sentence-BERT ± HPSS+yin melody (RQ2, RQ3); the result key `SVM_MELODIC_BP` keeps a historical name, its features are HPSS+yin |
| E24 | `mer/e24_midi.py` | MERT + CLAP + MIDI + Sentence-BERT |

| Script | Role |
|---|---|
| `01_prepare_data.py` | Arranges the Kaggle download of the dataset into the `Cluster N/<mood>/` layout the code reads |
| `00_check_data.py` | Checks the dataset against its manifest and writes the machine profile (`resource_plan.json`) |
| `10_extract_features.py` | Extracts frozen MERT, CLAP, Sentence-BERT and melody features once for all 903 clips |
| `20_robustness.py` | Robustness experiments on those features: `seeds`, `nested`, `norms` (SVM only, CPU) |
| `99_master_run.py` | Runs everything by group, resumes finished configurations, writes `run_log.csv` |
| `30_analysis.py` | Recomputes every table, paired test (Nadeau-Bengio, 95% CI) and figure of the paper from the result files |
| `97_unit_tests.py` | Unit tests of the evaluation protocol (no data needed) |
| `98_smoke_test.py` | Runs all 24 configurations on synthetic data with small random models (no data, no downloads) |

## Evaluation protocol

- 5-fold stratified cross-validation repeated 5 times (`RepeatedStratifiedKFold(5, 5, random_state=42)`), 25 folds;
  E13 and E15 use one 5-fold pass.
- The scored fold is never used to choose anything. Early stopping and epoch selection of every neural head, and
  the weight α of weighted fusion, use a stratified validation split of 15% taken from the training part of each
  fold (`mer/utils/repro.py`). SVMs use fixed hyperparameters (`C = 5`, `gamma = "scale"`,
  `class_weight = "balanced"`) and are fitted on the whole training part.
- Seeds are fixed for Python, NumPy, TensorFlow and PyTorch before every fold (`42 + fold`); CLAP preprocessing is
  seeded per clip from the waveform content, so the same clip always gives the same embedding.
- Every result file records the protocol, the library versions and the per-fold scores
  (`run_meta` in each `*_results_*.json`).

## Data

The MIREX-like dataset (Panda and Paiva, 2012; lyrics: Malheiro et al., 2013; MIDI: Panda et al., 2013) is
**not redistributed here**. Its authors distribute it on the downloads page of the MIR group of the University of
Coimbra (<https://mir.dei.uc.pt/downloads.html>, "Multi-modal MIREX-like emotion dataset"). The runs of the paper
used the copy on Kaggle (<https://www.kaggle.com/datasets/imsparsh/multimodal-mirex-emotion-dataset>,
CC BY-NC-SA 4.0); download it and arrange it into cluster / mood folders with `01_prepare_data.py`:

```bash
kaggle datasets download imsparsh/multimodal-mirex-emotion-dataset -p downloads/mirex --unzip
uv run python 01_prepare_data.py --src downloads/mirex          # writes mer/data/ (or MER_DATA_DIR)
```

The download keeps the files flat (`dataset/Audio/001.mp3`); `01_prepare_data.py` copies each clip into
`Cluster N/<mood>/` following `dataset/clusters.txt` and `dataset/categories.txt`, as the batch scripts shipped with
the dataset do on Windows. The resulting layout under `mer/data/` (or `MER_DATA_DIR`):

```
mer/data/
├── Audio/Cluster 1..5/<mood>/<id>.mp3     903 clips (170 / 164 / 215 / 191 / 163)
├── Lyrics/Cluster 1..5/<mood>/<id>.txt    764 files (135 / 138 / 192 / 173 / 126)
├── MIDIs/...                              196 files (45 / 45 / 48 / 33 / 25)
├── glove.6B.100d.txt                      E6, https://downloads.cs.stanford.edu/nlp/data/glove.6B.zip
└── vggish_model.ckpt                      E3, E7, E8; downloaded automatically if absent
                                           (https://storage.googleapis.com/audioset/vggish_model.ckpt)
                                           checked against SHA-256 0962b191…fecfdf6 (see vggish_extractor.py)
```

E4 uses the 16 kHz release of PANNs CNN14, checkpoint `Cnn14_16k_mAP=0.438.pth` (https://zenodo.org/record/3987831),
with its own front end (16 kHz, window 512, hop 160, 64 mel bins, 50-8000 Hz). The network definition comes from the
`panns_inference` package (`pip install panns_inference`). The checkpoint is read from `mer/data/` if it is there,
otherwise it is downloaded to `~/panns_data/` (~360 MB) on first use.

`python 00_check_data.py` reports exactly which cluster is missing files.

Pretrained models are loaded from Hugging Face (`m-a-p/MERT-v1-330M`, `m-a-p/MERT-v1-95M`,
`laion/larger_clap_general`, `m-a-p/music2vec-v1`, `sentence-transformers/all-mpnet-base-v2`) unless a local copy is
given with `MERT_LOCAL_PATH`, `CLAP_LOCAL_PATH` or `BERT_LOCAL_PATH` (`FORCE_LOCAL_MODELS=1` forbids downloads).

## Setup

```bash
uv sync                                   # Python 3.12, TensorFlow, PyTorch, transformers, scikit-learn, ...
uv run python 97_unit_tests.py            # ~1 min
uv run python 98_smoke_test.py            # all 24 configurations on synthetic data, ~10 min
uv run python 98_smoke_test.py --determinism E1 E9 E11 E15 E22   # run twice, compare every fold
```

The smoke test touches no real data and replaces the pretrained encoders by small random networks; the only download
is the VGGish checkpoint (~280 MB) used by E3, E7 and E8. Its scores are meaningless and only show that every
configuration runs end to end with the right shapes and protocol.

`98_smoke_test.py --real <data dir>` runs the same 24 configurations on a 120-clip subset of the real data with the
real pretrained models (GPU and Internet needed), to check the real loading paths. On Kaggle,
`kaggle_quick_test.ipynb` runs the unit tests, the smoke test and, optionally, the real-data checks; `kaggle_full_run.ipynb` runs every experiment there, group by group, as explained in `KAGGLE.md`.

Pretrained models are loaded without fallback: if MERT, CLAP, music2vec, Sentence-BERT or the VGGish checkpoint
cannot be loaded, the run stops instead of silently switching to another model.

## Running the experiments

```bash
uv run python 00_check_data.py
uv run python 99_master_run.py --list              # groups and their configurations
uv run python 99_master_run.py --group G1          # or: --only E23 E22
uv run python 30_analysis.py                       # after all groups: tables, tests and figures of the paper
```

Results go to `results/runs/<E>/` (one JSON per configuration with per-fold scores, plus figures);
`99_master_run.py` skips configurations that already have a complete result file. It passes the number of
repetitions of the paper to every configuration (5, or 1 for E13 and E15); a script run directly, such as
`python mer/e23_audio_lyrics_melody.py`, defaults to a single 5-fold pass unless `--n_repeats 5` is given.
The groups are sized for one GPU session of at most 12 hours:

| Group | Contents | Approx. time |
|---|---|---|
| G1 | `10_extract_features.py`, then all SVM configurations on frozen features: E21 E22 E23 E24 E16 E17 E18 E19 E20 E9 E10 E11 E2 | ~8 h GPU |
| G2 | Keras heads on earlier-generation features: E1 E3 E4 E6 E7 E8 | ~9 h GPU |
| G3 | E5 (fold cache: rerun to resume) | ~9 h GPU |
| G4 | E12, E14 | ~8 h GPU |
| G5 | E13 (fold cache) | ~10 h GPU |
| G6 | E15, run twice independently | ~8 h GPU |
| G7 | `20_robustness.py` on the features of G1 | CPU |

`30_analysis.py` writes `results/runs/analysis/`: `tables.md` (every table of the paper and the numbers quoted in
the text, in the order of the paper), `pairs.csv` (every paired comparison with Δ, 95% CI, t, corrected and ordinary
p), `numbers.json` and `figures/` (the three figures with data). The paired test is the corrected resampled t-test of
Nadeau and Bengio (2003): $t = \bar d / \sqrt{(1/J + 1/(K-1))\, s_d^2}$ with $J$ folds, $K = 5$, $J-1$ degrees of
freedom; E13 and E15 (one 5-fold pass) are paired with the first repetition of the other configuration.
With `--data`, it also reads the dataset for the class counts before the quality filter, the MIDI files that cannot
be parsed and the number of lyrics longer than the Sentence-BERT input limit (the tokenizer is downloaded from
Hugging Face unless `BERT_LOCAL_PATH` is set).

## Software environment of the reported runs

The results in the paper were produced on Kaggle GPU notebooks with Python 3.13 and the library versions recorded
in `run_meta.library_versions` of every result file (the same in all of them):

| Library | Version |
|---|---|
| numpy | 2.1.3 |
| scipy | 1.16.3 |
| scikit-learn | 1.6.1 |
| librosa | 0.11.0 |
| tensorflow | 2.21.0 |
| torch | 2.11.0+cu130 |
| transformers | 5.20.2 |

`requirements-paper.txt` pins these versions. `pyproject.toml` and `uv.lock` describe a newer local environment
used for the unit and smoke tests; SVMs with Platt scaling and other numerical routines may differ slightly across
library versions, so reproducing the reported fold-level scores exactly requires the versions above.

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `MER_DATA_DIR` | `mer/data` | dataset directory (read only) |
| `MER_RESULTS_DIR` | `mer/outputs/results` | output directory (set per configuration by `99_master_run.py`) |
| `MER_CHECKPOINT_DIR` | `mer/outputs/checkpoints` | fold and feature caches |
| `MER_DETERMINISTIC` | `1` | `0` disables deterministic TF / cuDNN ops (seeds are kept) |
| `MER_FORCE_HPSS_YIN` | `1` | `0` allows basic-pitch for melody extraction (the paper uses HPSS+yin) |
