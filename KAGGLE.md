# Running the code on Kaggle

The runs reported in the paper were made on Kaggle GPU notebooks. This guide shows how to (1) check quickly that the
code runs on a Kaggle machine, and (2) run every experiment of the paper, group by group, within the 12-hour limit of
a Kaggle session.

## 1. Get the code into Kaggle

Either way works; the notebooks below accept both.

- **Clone from GitHub** (needs *Internet* on in the notebook settings):
  `git clone --depth 1 https://github.com/chithl/Incremental_Multimodal_Fusion_MER /tmp/mer_code`
- **Upload as a Kaggle dataset** (no Internet needed for the code itself): zip the repository without `.venv/`,
  `results/` and `mer/data/`, then on kaggle.com *Datasets → New Dataset*, upload the zip and keep it private, or
  from a terminal:

  ```bash
  kaggle datasets init -p <folder holding the zip>      # edit dataset-metadata.json: title, id
  kaggle datasets create -p <folder holding the zip> --dir-mode zip
  ```

  In the notebook, *Add Input* this dataset. Inputs are read only, so copy the code to `/tmp` before running it
  (the notebooks do this).

## 2. Data

The dataset is not redistributed with the code. In the notebook, *Add Input* the Kaggle dataset
[`imsparsh/multimodal-mirex-emotion-dataset`](https://www.kaggle.com/datasets/imsparsh/multimodal-mirex-emotion-dataset)
(search "multimodal mirex emotion"). Its files are flat
(`dataset/Audio/001.mp3`); `01_prepare_data.py` copies them into the `Cluster N/<mood>/` folders the code reads:

```python
!python 01_prepare_data.py --src /kaggle/input/multimodal-mirex-emotion-dataset --out /tmp/mer_data
!python 00_check_data.py --data /tmp/mer_data --out /kaggle/working/results/runs
```

`--src` may be any folder above `clusters.txt`; the script searches below it. Use `/tmp/mer_data`, not
`/kaggle/working`: `/kaggle/working` is saved as the notebook output and is limited in size.

Extra files, needed only by some configurations:

| File | Used by | How to get it on Kaggle |
|---|---|---|
| `glove.6B.100d.txt` | E6 | `!curl -fL -o /tmp/glove.6B.zip https://downloads.cs.stanford.edu/nlp/data/glove.6B.zip && unzip -o -j /tmp/glove.6B.zip glove.6B.100d.txt -d /tmp/mer_data` (mirror: `https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip`, whose file has one extra last line `<unk> ...`: keep `head -n 400000`; or *Add Input* `danielwillgeorge/glove6b100dtxt`) |
| `vggish_model.ckpt` | E3, E7, E8 | downloaded automatically into the data folder on first use; its SHA-256 is checked, a different file stops the run |
| PANNs CNN14, `Cnn14_16k_mAP=0.438.pth` | E4 | `pip install panns_inference` (network definition); the code downloads the 16 kHz checkpoint to `~/panns_data/` on first use |

MERT, CLAP, music2vec and Sentence-BERT are downloaded from Hugging Face on first use, so *Internet* must be on. To
work offline, add them as Kaggle datasets and set `MERT_LOCAL_PATH`, `CLAP_LOCAL_PATH`, `BERT_LOCAL_PATH` (see
`README.md`).

## 3. Quick test (15-30 minutes; 1.5-2.5 hours with the real-data steps)

Import `kaggle_quick_test.ipynb` into Kaggle (*File → Import Notebook*), set *Accelerator* to GPU T4 and *Internet*
on. Before *Run All*, attach the inputs (*Add Input*):

- the code dataset of section 1 (e.g. `mer-public-code`), if the repository is not cloned;
- the data, [`imsparsh/multimodal-mirex-emotion-dataset`](https://www.kaggle.com/datasets/imsparsh/multimodal-mirex-emotion-dataset),
  if any of steps 5-8 is switched on; without it step 5 stops with `dataset not found`.

Then *Run All*. It:

1. clones the repository, or copies it from an attached dataset;
2. installs only the packages the Kaggle image lacks (never TensorFlow or PyTorch);
3. runs the unit tests of the evaluation protocol (`97_unit_tests.py`);
4. runs the smoke test (`98_smoke_test.py`) on synthetic data with small random models, 7 configurations by
   default or all 24 with `SMOKE = 'all'`;
5. optionally (`RUN_REAL_DATA = True`, dataset input needed) arranges and checks the real data;
6. optionally (`RUN_REAL_E11 = True`) runs E11 (CLAP + SVM / LR / FC) on the real data for one 5-fold pass.
7. optionally (`RUN_REAL_ALL = True`) runs E1-E24 with `98_smoke_test.py --real` on a fixed 120-clip subset of the
   real data (24 clips per cluster, 14 of them with MIDI) with the real pretrained models, 2 folds and 1-2 epochs
   (1-2 hours on a T4, ~5 GB of model downloads; `REAL_CONFIGS` selects a few configurations);
8. optionally (`RUN_REAL_FEATURES = True`) runs `10_extract_features.py` and `20_robustness.py` on the same subset.

Every step prints `PASSED`, or stops with a message that says what is missing. The smoke-test scores are meaningless;
they only show that every configuration runs from loading to the result file.

## 4. Full runs

`99_master_run.py` splits the 24 configurations and the robustness experiments into groups that each fit one Kaggle
GPU session. Run one group per session (or several sessions in parallel from different accounts):

| Group | Contents | Approx. time | Hardware |
|---|---|---|---|
| G1 | feature extraction, then all SVM configurations on frozen features (E21 E22 E23 E24 E16 E17 E18 E19 E20 E9 E10 E11 E2) | ~8 h | GPU |
| G2 | E1 E3 E4 E6 E7 E8 | ~9 h | GPU |
| G3 | E5 | ~9 h | GPU, ≥ 14 GB |
| G4 | E12, E14 | ~8 h | GPU, ≥ 14 GB |
| G5 | E13 | ~10 h | GPU, ≥ 14 GB |
| G6 | E15, twice | ~8 h | GPU, ≥ 14 GB |
| G7 | robustness experiments on the features of G1 | ~1 h | CPU |

G1 alone is enough for the research questions RQ1-RQ3. A Kaggle T4 or P100 has 16 GB, enough for every group.

### With the notebook

`kaggle_full_run.ipynb` does all of this session by session. Import it into Kaggle, attach the inputs (the code if it
is not cloned, the dataset, and the output of earlier sessions to resume or for G7), set `JOBS` (e.g. `['G1']`) and
`TAG` in Cell 1, then *Save Version → Save & Run All (Commit)*. It arranges and checks the data (and GloVe when E6
is in `JOBS`), merges the earlier outputs, runs each configuration of `JOBS` in its own process, stops the running
configuration before the 12-hour limit so that the output is saved, and writes a session log
(`session_<TAG>_<time>.json`) and one log file per configuration to `results/runs/`. The cells below are the
minimal manual version of one session.

### A session

Create a notebook with *Accelerator* GPU T4 (*None* for G7), *Internet* on, inputs: the code (if not cloned) and the
dataset. Then one cell per step:

```python
import os, subprocess, sys
CODE, DATA, OUT = '/tmp/mer_code', '/tmp/mer_data', '/kaggle/working/results/runs'
GROUP = 'G1'

# code and data (see sections 1 and 2)
!git clone --depth 1 https://github.com/chithl/Incremental_Multimodal_Fusion_MER {CODE}
!pip install -q peft pretty_midi panns_inference
!cd {CODE} && python 01_prepare_data.py --src /kaggle/input/multimodal-mirex-emotion-dataset --out {DATA}

os.environ.update(MER_DATA_DIR=DATA, MER_FORCE_HPSS_YIN='1', HF_HOME='/tmp/hf_cache',
                  TF_FORCE_GPU_ALLOW_GROWTH='true')
!cd {CODE} && python 00_check_data.py --out {OUT}
!cd {CODE} && python 99_master_run.py --group {GROUP} --out {OUT}
```

Add the GloVe line of section 2 before the last command when the group contains E6 (G2).

To run in the background, use *Save Version → Save & Run All (Commit)*: the session keeps running when the browser is
closed, and `/kaggle/working` is saved as the output of that version. An interactive session stops when it is idle.

### Resuming and collecting results

- `99_master_run.py` skips every configuration that already has a result file with all folds, and writes one line
  per configuration to `<out>/run_log.csv`.
- To resume a group cut by the 12-hour limit, *Add Input* the output of the previous version, copy its
  `results/runs` folder to `/kaggle/working/results/runs` before calling `99_master_run.py`, and run the same group
  again. E5 and E13 also resume fold by fold from `<out>/_checkpoints/`.
- G7 reads the features written by G1 to `<out>/features/`. Run it after G1, with the output of G1 copied to `<out>`
  as above.
- When every group is done, put all result folders (`E1/` … `E24/`, `E15_run2/`, `robustness/`) under one folder and
  run the analysis, on Kaggle or locally:

  ```bash
  python 30_analysis.py --runs <that folder>          # writes <that folder>/analysis/
  ```

## 5. Reproducing the reported numbers exactly

The paper's runs used the library versions in `requirements-paper.txt` (Python 3.13 on Kaggle). The Kaggle image
changes over time; with other versions, SVMs with Platt scaling and some numerical routines may give slightly
different fold scores. Each result file records the versions it was produced with (`run_meta.library_versions`).
To pin them, install `requirements-paper.txt` in the session before running; PyTorch must stay a CUDA build that
matches the Kaggle GPU driver.

## 6. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `git clone` fails | *Internet* is off, or the repository is not reachable; upload the code as a dataset (section 1) |
| `00_check_data.py` reports a cluster with missing files | the dataset input is incomplete or `01_prepare_data.py` was pointed at the wrong folder; it prints the cluster and the difference |
| TensorFlow error `... does not have a deterministic implementation` | set `MER_DETERMINISTIC=0` (seeds are kept, some GPU kernels become non-deterministic) |
| `OSError` / `HTTPError` while loading MERT, CLAP, music2vec or Sentence-BERT | Hugging Face not reachable; turn *Internet* on or give local copies (section 2). The code stops instead of switching to another model |
| CUDA out of memory in G3-G6 | the GPU has less than 14 GB; use a T4 or P100 |
| the session ends before the group is finished | resume from the output of the version (section 4) |
| `pip install` replaced `torch` or `tensorflow` | restart the session and install only the missing packages, as `kaggle_quick_test.ipynb` does |
