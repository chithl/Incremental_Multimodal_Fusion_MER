"""
Configuration file for Music Emotion Recognition project.
All hyperparameters and paths are centralized here.
Based on: Multi-modal MIREX dataset (903 audio clips, 5 emotion clusters).
"""

import os

# ============================================================
# PATHS
# ============================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Data directory (read only): MER_DATA_DIR, default <repo>/mer/data
DATA_DIR = os.environ.get("MER_DATA_DIR", os.path.join(BASE_DIR, "data"))
AUDIO_DIR = os.path.join(DATA_DIR, "Audio")
LYRICS_DIR = os.path.join(DATA_DIR, "Lyrics")
MIDI_DIR = os.path.join(DATA_DIR, "MIDIs")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
CHECKPOINT_DIR = os.environ.get("MER_CHECKPOINT_DIR", os.path.join(OUTPUT_DIR, "checkpoints"))
# Results / checkpoint directories can be set with MER_RESULTS_DIR / MER_CHECKPOINT_DIR
RESULTS_DIR = os.environ.get("MER_RESULTS_DIR", os.path.join(OUTPUT_DIR, "results"))
GLOVE_PATH = os.path.join(DATA_DIR, "glove.6B.100d.txt")

# ============================================================
# AUDIO PREPROCESSING
# ============================================================
SAMPLE_RATE = 22050           # Hz, the original sample rate of MIREX
TARGET_DURATION = 28          # seconds, normalized audio length
TARGET_LENGTH = SAMPLE_RATE * TARGET_DURATION  # 617,400 samples

# Quality filter criteria
MIN_SAMPLE_RATE = 22050       # removes files with sr below this threshold
RMS_PERCENTILE_THRESHOLD = 5  # removes files with RMS below this percentile

# ============================================================
# AUGMENTATION
# Ref: Rossi et al. (2025), EURASIP J. Audio Speech Music Process.
#      pitch shift ±1-2 semitones, time stretch [0.8, 1.2]
# Ref: Wu (2026), Construction of music emotion recognition and classification model
#      supported by neural networks — Noise Injection, SNR 25 dB Gaussian noise
# ============================================================
PITCH_SHIFT_RANGE = [-2, -1, 1, 2]   # semitones
TIME_STRETCH_RANGE = [0.8, 1.2]       # speed factor
WHITE_NOISE_SNR_DB = 25               # dB

# ============================================================
# EMOTION CLUSTERS (MIREX Valence-Arousal map)
# ============================================================
EMOTION_LABELS = {
    1: "Dynamic",    # Cluster 1
    2: "Happy",      # Cluster 2
    3: "Sad",        # Cluster 3
    4: "Relaxing",   # Cluster 4
    5: "Anxious",    # Cluster 5
}
NUM_CLASSES = len(EMOTION_LABELS)

# Helper for the reports (avoids list index errors)
def get_label_name(idx):
    # idx is 0-indexed (0 to 4)
    return EMOTION_LABELS.get(idx + 1, f"Class_{idx}")

# ============================================================
# MEL SPECTROGRAM (E5)
# Ref: librosa defaults, Ahmed et al. (2022) n_mels=128
# ============================================================
MEL_N_FFT = 2048
MEL_HOP_LENGTH = 512
MEL_N_MELS = 128
MEL_FMIN = 20
MEL_FMAX = 11025  # Nyquist at sr=22050

# ============================================================
# VGGISH (E3)
# Ref: tensorflow/models/research/audioset/vggish/vggish_params.py
# ============================================================
VGGISH_SAMPLE_RATE = 16000
VGGISH_EMBEDDING_DIM = 128
VGGISH_PATCH_DURATION = 0.96  # seconds per patch
VGGISH_NUM_MEL_BINS = 64
VGGISH_MEL_MIN_HZ = 125
VGGISH_MEL_MAX_HZ = 7500

# ============================================================
# CSV FEATURES (E1)
# Ref: Kaggle notebook (mohannadaymansalah), librosa defaults
# ============================================================
MFCC_N_MFCC = 20             # librosa default
MFCC_USE_DELTA = True         # include delta + delta-delta
MFCC_FRAME_LENGTH = 2048
MFCC_HOP_LENGTH = 512

# ============================================================
# LYRICS / TEXT (E6)
# Ref: MoodNet (Bhattacharya, 2018), GloVe 100-d
# ============================================================
GLOVE_EMBEDDING_DIM = 100
MAX_SEQUENCE_LENGTH = 200     # replaced by the actual 95th percentile
TEXT_TRAINABLE_EMBEDDING = False  # GloVe weights frozen

# ============================================================
# TRAINING HYPERPARAMETERS
# ============================================================
OPTIMIZER = "adam"
LEARNING_RATE = 0.001
LOSS_FUNCTION = "categorical_crossentropy"
BATCH_SIZE = 32
EPOCHS = 100
EARLY_STOPPING_PATIENCE = 10
REDUCE_LR_PATIENCE = 5
REDUCE_LR_FACTOR = 0.5
REDUCE_LR_MIN = 1e-6

# ============================================================
# EVALUATION
# Ref: Panda et al. (2012, 2015) use 20 repetitions × 10-fold CV
#      This code uses repeated stratified 5-fold CV
# ============================================================
N_FOLDS = 5
RANDOM_SEED = 42

# ============================================================
# EVALUATION PROTOCOL
# ============================================================
# The scored fold is never used to choose anything.
#   - Neural heads (Keras / PyTorch): early stopping and epoch selection use a
#     stratified VALIDATION split taken from the TRAINING part of each fold
#     (INNER_VAL_FRACTION), seed = RANDOM_SEED + 1000 + fold.
#   - Weighted fusion: alpha is chosen on the same validation split (SVMs fitted on the
#     rest), then applied to the test probabilities of SVMs fitted on the whole training part.
# Seeds are fixed for random / NumPy / TensorFlow / PyTorch (utils/repro.py); CLAP
# preprocessing and augmentation are seeded per clip.
# ============================================================
INNER_VAL_FRACTION = 0.15
# SVM: fixed hyperparameters (C = 5, gamma = "scale"); the nested search is in 20_robustness.py.
SVM_C_DEFAULT = 5.0

# ============================================================
# TRANSFER LEARNING (VGG16, MobileNetV2)
# ============================================================
TRANSFER_INPUT_SHAPE = (224, 224, 3)
TRANSFER_WEIGHTS = "imagenet"
TRANSFER_INCLUDE_TOP = False

# ============================================================
# EXTENDED HANDCRAFTED FEATURES (E10, E21; feature_extraction/handcrafted_extended.py)
# Ref: feature set of Islam et al. (2024), extended for music:
#   - std + delta MFCC for temporal dynamics
#   - n_mels = 64 (mean + std = 128)
# ============================================================
HANDCRAFTED_EXT_N_FFT = 2048
HANDCRAFTED_EXT_HOP_LENGTH = 512
HANDCRAFTED_EXT_MFCC_N_MFCC = 40            # number of MFCC coefficients
HANDCRAFTED_EXT_N_MELS = 64                  # mean(64)+std(64)=128, same mel budget
HANDCRAFTED_EXT_USE_STD = True               # adds std — captures temporal variance
HANDCRAFTED_EXT_USE_DELTA_MFCC = True        # adds delta MFCC — captures temporal dynamics

# ============================================================
# E7: Ensemble
# ============================================================
ENSEMBLE_WEIGHT_BY_PERFORMANCE = False  # False = equal weights (used in the paper).
                                        # True = weight by per-model F1 on the inner validation split.
ENSEMBLE_MODALITIES = ["vggish", "mel", "csv"]  # modalities in the ensemble

# ============================================================
# E4: PANNs (variant of E3)
# Ref: Kong et al. (2020) PANNs CNN14, trained on AudioSet
# Checkpoint: https://zenodo.org/record/3987831
# ============================================================
PANNS_CHECKPOINT = os.path.join(DATA_DIR, "Cnn14_16k_mAP=0.438.pth")
PANNS_SAMPLE_RATE = 16000
PANNS_WINDOW_SIZE = 512     # front end of the 16 kHz CNN14 release (audioset_tagging_cnn README)
PANNS_HOP_SIZE = 160
PANNS_MEL_BINS = 64
PANNS_FMIN = 50
PANNS_FMAX = 8000
PANNS_EMBEDDING_DIM = 2048
PANNS_PATCH_DURATION = 2.0    # seconds per chunk (vs 0.96 s for VGGish)

# ============================================================
# Multi-scale Mel (optional variant of E5, not used in the paper)
# Ref: Multi-resolution spectrogram — fine/medium/coarse temporal detail
# ============================================================
MEL_MULTISCALE = False            # False = single scale (E5)
MEL_MULTISCALE_N_FFTS = [512, 2048, 8192]   # 3 resolutions: fine, standard, coarse

# ============================================================
# E15: Supervised Contrastive Learning
# Ref: Khosla et al. (2020) "Supervised Contrastive Learning"
# ============================================================
SUPCON_TEMP = 0.07            # temperature for SupCon loss
SUPCON_PRETRAIN_EPOCHS = 200         # stage 1: encoder + projection head
SUPCON_FINETUNE_EPOCHS = 50          # stage 2: linear head fine-tuning
SUPCON_PROJECTION_DIM = 128          # dimension of the projection head

# ============================================================
# E8: Feature Fusion (Early Fusion)
# VGGish + Mel + CSV embeddings concatenated before classification
# ============================================================
FUSION_MLP_MODALITIES = ["vggish", "mel", "csv"]
FUSION_MLP_HIDDEN_DIM = 512

# ============================================================
# E9: MERT (Music Understanding with Robustness Training)
# Ref: Li et al. (2023) "MERT: Acoustic Music Understanding Model
#      with Large-Scale Self-supervised Training." ICLR 2024.
# Checkpoint: m-a-p/MERT-v1-330M (HuggingFace, 24 kHz, 768-d)
# ============================================================
MERT_MODEL_ID   = "m-a-p/MERT-v1-330M"
MERT_SAMPLE_RATE = 24000          # MERT native sample rate
MERT_EMBEDDING_DIM = 1024         # hidden size MERT-v1-330M (1024, not 768)
MERT_LAYER = "all"                # mean of all 25 layers — better than the last layer for downstream tasks
MERT_BATCH_SIZE = 8               # inference batch size (GPU memory)
MERT_LEARNING_RATE = 3e-4        # smaller LR — the embeddings already carry rich features
MERT_EPOCHS = 150

# If FORCE_LOCAL_MODELS=1: a local path is mandatory, an error is raised at once if there is none.
# Used in the Kaggle notebook to avoid an unwanted fallback download from HuggingFace.
_FORCE_LOCAL = os.environ.get("FORCE_LOCAL_MODELS", "") == "1"


def _resolve_model_source(candidates, hf_model_id, label):
    """Returns the local path (if found) or the HF model ID."""
    local = next((p for p in candidates if p and os.path.isdir(p)), None)
    if local:
        return local
    if _FORCE_LOCAL:
        raise EnvironmentError(
            f"FORCE_LOCAL_MODELS=1 but no local path found for {label}.\n"
            f"Checked: {[p for p in candidates if p]}\n"
            f"→ Upload a Kaggle dataset or set the corresponding environment variable."
        )
    return hf_model_id


# Auto-detect MERT source: env var → Kaggle dataset paths → HuggingFace ID
_MERT_LOCAL_CANDIDATES = [
    os.environ.get("MERT_LOCAL_PATH", ""),
    "/kaggle/input/mert-v1-330m",
    "/kaggle/input/mert-v1-330m-model",
]
MERT_SOURCE = _resolve_model_source(
    _MERT_LOCAL_CANDIDATES, MERT_MODEL_ID, "MERT"
)

# ============================================================
# CLAP (Contrastive Language-Audio Pretraining)
# Ref: Wu et al. (2023) ICASSP. HuggingFace: laion/larger_clap_general
# ============================================================
CLAP_MODEL_ID    = "laion/larger_clap_general"

# Auto-detect CLAP source: env var → Kaggle dataset paths → HuggingFace ID
_CLAP_LOCAL_CANDIDATES = [
    os.environ.get("CLAP_LOCAL_PATH", ""),
    "/kaggle/input/larger-clap-general",
    "/kaggle/input/clap-larger-general",
    "/kaggle/input/laion-clap-general",
]
CLAP_SOURCE = _resolve_model_source(
    _CLAP_LOCAL_CANDIDATES, CLAP_MODEL_ID, "CLAP"
)

# ============================================================
# SENTENCE-BERT (E22, E23, E24)
# Ref: Reimers & Gurevych (2019) "Sentence-BERT: Sentence Embeddings
#      using Siamese BERT-Networks." EMNLP 2019.
# ============================================================
BERT_MODEL_ID    = "sentence-transformers/all-mpnet-base-v2"   # 768-d

# Auto-detect BERT source: env var → Kaggle dataset paths → HuggingFace ID
_BERT_LOCAL_CANDIDATES = [
    os.environ.get("BERT_LOCAL_PATH", ""),
    "/kaggle/input/all-mpnet-base-v2",
    "/kaggle/input/sentence-bert-mpnet",
    "/kaggle/input/sentence-transformers-mpnet",
]
BERT_SOURCE = _resolve_model_source(
    _BERT_LOCAL_CANDIDATES, BERT_MODEL_ID, "Sentence-BERT"
)

# ============================================================
# E13: MERT fine-tuning with LoRA
# Ref: Hu et al. (2022) LoRA; peft library
# Ablation vs E9: same MERT backbone, fine-tuned with LoRA adapters
# ============================================================
MERT_LORA_R             = 8
MERT_LORA_ALPHA         = 16
MERT_LORA_DROPOUT       = 0.1
MERT_LORA_LR_ADAPTER            = 1e-4
MERT_LORA_LR_HEAD            = 1e-3
MERT_LORA_EPOCHS    = 30
MERT_LORA_BATCH_SIZE      = 4
MERT_LORA_GRAD_ACCUM         = 4      # effective batch = 16


# ============================================================
# CONFIG SNAPSHOT (stored in the result JSON)
# ============================================================
def get_config_snapshot(approach_name: str, n_folds: int = None, n_repeats: int = 1) -> dict:
    """
    Returns a dict of the hyperparameters of a configuration,
    to be attached to the result JSON file.

    n_folds/n_repeats: actual CV protocol of the run. None → the default
    N_FOLDS. Stored in the snapshot so that the JSON tells whether the run was 5-fold or 10-fold
    and how many repetitions it had — not inferred from the number of fold_metrics.
    """
    eff_folds = N_FOLDS if n_folds is None else n_folds
    common = {
        "sample_rate": SAMPLE_RATE,
        "target_duration_sec": TARGET_DURATION,
        "num_classes": NUM_CLASSES,
        "n_folds": eff_folds,
        "n_repeats": n_repeats,
        "n_total_folds": eff_folds * n_repeats,
        "random_seed": RANDOM_SEED,
        "inner_val_fraction": INNER_VAL_FRACTION,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "loss_function": LOSS_FUNCTION,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "reduce_lr_patience": REDUCE_LR_PATIENCE,
        "reduce_lr_factor": REDUCE_LR_FACTOR,
        "augmentation": {
            "pitch_shift_range": PITCH_SHIFT_RANGE,
            "time_stretch_range": TIME_STRETCH_RANGE,
            "white_noise_snr_db": WHITE_NOISE_SNR_DB,
        },
    }

    specific = {
        "E3": {
            "vggish_sample_rate": VGGISH_SAMPLE_RATE,
            "vggish_embedding_dim": VGGISH_EMBEDDING_DIM,
            "vggish_patch_duration_sec": VGGISH_PATCH_DURATION,
            "vggish_num_mel_bins": VGGISH_NUM_MEL_BINS,
            "vggish_mel_min_hz": VGGISH_MEL_MIN_HZ,
            "vggish_mel_max_hz": VGGISH_MEL_MAX_HZ,
        },
        "E5": {
            "mel_n_fft": MEL_N_FFT,
            "mel_hop_length": MEL_HOP_LENGTH,
            "mel_n_mels": MEL_N_MELS,
            "mel_fmin": MEL_FMIN,
            "mel_fmax": MEL_FMAX,
            "transfer_input_shape": list(TRANSFER_INPUT_SHAPE),
            "transfer_weights": TRANSFER_WEIGHTS,
            "transfer_include_top": TRANSFER_INCLUDE_TOP,
        },
        "E1": {
            "mfcc_n_mfcc": MFCC_N_MFCC,
            "mfcc_use_delta": MFCC_USE_DELTA,
            "mfcc_frame_length": MFCC_FRAME_LENGTH,
            "mfcc_hop_length": MFCC_HOP_LENGTH,
        },
        "E6": {
            "glove_embedding_dim": GLOVE_EMBEDDING_DIM,
            "max_sequence_length": MAX_SEQUENCE_LENGTH,
            "text_trainable_embedding": TEXT_TRAINABLE_EMBEDDING,
        },
        "E7": {
            "weight_by_performance": ENSEMBLE_WEIGHT_BY_PERFORMANCE,
            "modalities": ENSEMBLE_MODALITIES,
        },
        "E4": {
            "panns_checkpoint": PANNS_CHECKPOINT,
            "panns_sample_rate": PANNS_SAMPLE_RATE,
            "panns_window_size": PANNS_WINDOW_SIZE,
            "panns_hop_size": PANNS_HOP_SIZE,
            "panns_mel_bins": PANNS_MEL_BINS,
            "panns_fmin": PANNS_FMIN,
            "panns_fmax": PANNS_FMAX,
            "panns_embedding_dim": PANNS_EMBEDDING_DIM,
            "panns_patch_duration_sec": PANNS_PATCH_DURATION,
        },
        "E15": {
            "supcon_temperature": SUPCON_TEMP,
            "pretrain_epochs": SUPCON_PRETRAIN_EPOCHS,
            "finetune_epochs": SUPCON_FINETUNE_EPOCHS,
            "projection_dim": SUPCON_PROJECTION_DIM,
            "mel_n_mels": MEL_N_MELS,
        },
        "E8": {
            "fusion_modalities": FUSION_MLP_MODALITIES,
            "fusion_hidden_dim": FUSION_MLP_HIDDEN_DIM,
        },
        "E9": {
            "mert_model_id": MERT_MODEL_ID,
            "mert_sample_rate": MERT_SAMPLE_RATE,
            "mert_embedding_dim": MERT_EMBEDDING_DIM,
            "mert_layer": MERT_LAYER,
            "mert_batch_size": MERT_BATCH_SIZE,
            "mert_learning_rate": MERT_LEARNING_RATE,
            "mert_epochs": MERT_EPOCHS,
        },
        "E13": {
            "mert_model_id": MERT_MODEL_ID,
            "lora_r": MERT_LORA_R,
            "lora_alpha": MERT_LORA_ALPHA,
            "lora_dropout": MERT_LORA_DROPOUT,
            "lr_lora": MERT_LORA_LR_ADAPTER,
            "lr_head": MERT_LORA_LR_HEAD,
            "epochs_finetune": MERT_LORA_EPOCHS,
            "batch_size_ft": MERT_LORA_BATCH_SIZE,
            "grad_accum": MERT_LORA_GRAD_ACCUM,
        },
    }.get(approach_name, {})

    return {"common": common, approach_name: specific}