"""
VGGish Feature Extraction Module (E3).
Extracts 128-d embeddings from audio with the pretrained VGGish model.

VGGish pipeline (as defined by Google):
  Audio → resample 16 kHz mono → STFT (window 25ms, hop 10ms)
  → 64 mel bins (125–7500 Hz) → log mel spectrogram
  → framing 0.96s patches (96 frames × 64 bands)
  → VGGish CNN → 128-d embedding per patch

For 28 s of audio: ~29 patches → sequence (29, 128)

Ref: tensorflow/models/research/audioset/vggish/
     https://github.com/tensorflow/models/tree/master/research/audioset/vggish

Output for downstream models:
  - LSTM: directly (n_patches, 128) — sequential input
  - FC: average pooling → (128,) — fixed-length vector
  - CNN_2D: reshape (n_patches, 128, 1) — pseudo-image
"""

import numpy as np
import librosa
import logging
from typing import Tuple, Optional

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import (
    SAMPLE_RATE, VGGISH_SAMPLE_RATE, VGGISH_EMBEDDING_DIM,
    VGGISH_PATCH_DURATION, VGGISH_NUM_MEL_BINS,
    VGGISH_MEL_MIN_HZ, VGGISH_MEL_MAX_HZ
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# VGGish internal parameters (from Google's vggish_params.py)
_STFT_WINDOW_LENGTH_SECONDS = 0.025   # 25 ms
_STFT_HOP_LENGTH_SECONDS = 0.010      # 10 ms
_NUM_FRAMES_PER_PATCH = 96            # 96 frames × 10ms = 0.96s
_LOG_OFFSET = 0.01

# Official checkpoint URL from Google
_VGGISH_CHECKPOINT_URL = 'https://storage.googleapis.com/audioset/vggish_model.ckpt'
_VGGISH_CHECKPOINT_FILENAME = 'vggish_model.ckpt'
# SHA-256 of the checkpoint used for the paper (291,108,469 bytes; same file as the one served at the URL above)
_VGGISH_CHECKPOINT_SHA256 = '0962b1914e3e053922d957c45bc84a78c985765641dc6bceeeb3a7d8dfecfdf6'


def _sha256(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _check_vggish_sha256(path: str) -> None:
    """Stops the run if the checkpoint is not the file used for the paper."""
    digest = _sha256(path)
    if digest != _VGGISH_CHECKPOINT_SHA256:
        raise RuntimeError(
            f"VGGish checkpoint {path} has SHA-256 {digest}, expected {_VGGISH_CHECKPOINT_SHA256} "
            f"(the file used for the paper). Delete it to download it again from {_VGGISH_CHECKPOINT_URL}."
        )
    logger.info(f"VGGish checkpoint SHA-256 verified: {digest[:16]}...")

# Mapping between the TF1 slim checkpoint variable names and the Keras Sequential layer indices.
# Ref: vggish_slim.py (tensorflow/models/research/audioset/vggish/)
#   slim.conv2d(net, 64, scope='conv1')                     → layer 0
#   slim.conv2d(net, 128, scope='conv2')                    → layer 2
#   slim.repeat(net, 2, slim.conv2d, 256, scope='conv3')    → layers 4, 5
#   slim.repeat(net, 2, slim.conv2d, 512, scope='conv4')    → layers 7, 8
#   slim.repeat(net, 2, slim.fully_connected, 4096, 'fc1')  → layers 11, 12
#   slim.fully_connected(net, 128, scope='fc2')             → layer 13
_CKPT_TO_KERAS_MAPPING = [
    (0,  'vggish/conv1/weights',        'vggish/conv1/biases'),
    (2,  'vggish/conv2/weights',        'vggish/conv2/biases'),
    (4,  'vggish/conv3/conv3_1/weights', 'vggish/conv3/conv3_1/biases'),
    (5,  'vggish/conv3/conv3_2/weights', 'vggish/conv3/conv3_2/biases'),
    (7,  'vggish/conv4/conv4_1/weights', 'vggish/conv4/conv4_1/biases'),
    (8,  'vggish/conv4/conv4_2/weights', 'vggish/conv4/conv4_2/biases'),
    (11, 'vggish/fc1/fc1_1/weights',    'vggish/fc1/fc1_1/biases'),
    (12, 'vggish/fc1/fc1_2/weights',    'vggish/fc1/fc1_2/biases'),
    (13, 'vggish/fc2/weights',          'vggish/fc2/biases'),
]


def _compute_log_mel_spectrogram(
    y: np.ndarray,
    sr: int = VGGISH_SAMPLE_RATE
) -> np.ndarray:
    """
    Computes the log mel spectrogram as VGGish defines it.

    Args:
        y: audio signal (16 kHz mono)
        sr: sample rate (16000)

    Returns:
        Log mel spectrogram shape (num_frames, 64)
    """
    window_length = int(round(sr * _STFT_WINDOW_LENGTH_SECONDS))
    hop_length = int(round(sr * _STFT_HOP_LENGTH_SECONDS))
    n_fft = 2 ** int(np.ceil(np.log2(window_length)))

    # Mel spectrogram
    mel_spec = librosa.feature.melspectrogram(
        y=y, sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=window_length,
        n_mels=VGGISH_NUM_MEL_BINS,
        fmin=VGGISH_MEL_MIN_HZ,
        fmax=VGGISH_MEL_MAX_HZ
    )
    # mel_spec shape: (n_mels, num_frames)

    # Log transform
    log_mel = np.log(mel_spec.T + _LOG_OFFSET)
    # log_mel shape: (num_frames, n_mels) = (num_frames, 64)

    return log_mel


def _frame_log_mel_to_patches(
    log_mel: np.ndarray
) -> np.ndarray:
    """
    Splits the log mel spectrogram into 0.96 s patches (96 frames × 64 bands).
    Non-overlapping patches, as in VGGish.

    Args:
        log_mel: shape (num_frames, 64)

    Returns:
        Patches shape (n_patches, 96, 64)
    """
    num_frames = log_mel.shape[0]
    n_patches = num_frames // _NUM_FRAMES_PER_PATCH

    if n_patches == 0:
        # Audio too short: pad to get at least 1 patch
        padding = _NUM_FRAMES_PER_PATCH - num_frames
        log_mel = np.pad(log_mel, ((0, padding), (0, 0)), mode='constant')
        n_patches = 1

    patches = []
    for i in range(n_patches):
        start = i * _NUM_FRAMES_PER_PATCH
        end = start + _NUM_FRAMES_PER_PATCH
        patches.append(log_mel[start:end])

    return np.array(patches)


def _build_vggish_model():
    """
    Build VGGish model architecture (Configuration A, 4 conv groups).
    Input: (96, 64, 1) → 4 conv/maxpool groups → FC(4096) → FC(4096) → FC(128)

    Ref: VGGish README — VGG Configuration A with 11 weight layers,
         input changed to 96x64, last conv group dropped, FC output 128-d.

    Returns:
        Keras model outputting 128-d embeddings
    """
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import (
        Conv2D, MaxPooling2D, Flatten, Dense, Input, Reshape
    )

    model = Sequential([
        Input(shape=(96, 64, 1)),

        # Conv group 1
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        MaxPooling2D((2, 2), strides=(2, 2), padding='same'),

        # Conv group 2
        Conv2D(128, (3, 3), activation='relu', padding='same'),
        MaxPooling2D((2, 2), strides=(2, 2), padding='same'),

        # Conv group 3
        Conv2D(256, (3, 3), activation='relu', padding='same'),
        Conv2D(256, (3, 3), activation='relu', padding='same'),
        MaxPooling2D((2, 2), strides=(2, 2), padding='same'),

        # Conv group 4
        Conv2D(512, (3, 3), activation='relu', padding='same'),
        Conv2D(512, (3, 3), activation='relu', padding='same'),
        MaxPooling2D((2, 2), strides=(2, 2), padding='same'),

        # FC layers
        Flatten(),
        Dense(4096, activation='relu'),
        Dense(4096, activation='relu'),
        Dense(VGGISH_EMBEDDING_DIM),  # 128-d, no activation (pre-activation embedding)
    ])

    return model


# ============================================================
# PRETRAINED WEIGHTS LOADING
# ============================================================

def _download_vggish_checkpoint(target_dir: str) -> Optional[str]:
    """
    Downloads vggish_model.ckpt from Google Storage if it is not on disk.

    The original checkpoint file (~280 MB) is in TF1 checkpoint v1 format
    (single file, no separate .index/.data). The single file, found on disk or downloaded,
    is checked against its SHA-256 (`_VGGISH_CHECKPOINT_SHA256`); a different file stops the run.

    Args:
        target_dir: directory where the checkpoint is stored (e.g. data/)

    Returns:
        checkpoint_path if successful or if the file already exists,
        None if the download fails.
    """
    import urllib.request

    os.makedirs(target_dir, exist_ok=True)
    checkpoint_path = os.path.join(target_dir, _VGGISH_CHECKPOINT_FILENAME)

    # Check whether the file already exists (supports both v1 single-file and v2 .index/.data)
    if os.path.exists(checkpoint_path):
        logger.info(f"VGGish checkpoint already exists: {checkpoint_path}")
        _check_vggish_sha256(checkpoint_path)
        return checkpoint_path
    if os.path.exists(checkpoint_path + '.index'):
        logger.warning(f"VGGish checkpoint already exists (v2, SHA-256 not checked): {checkpoint_path}")
        return checkpoint_path

    partial = checkpoint_path + '.part'
    try:
        logger.info(
            f"Downloading the VGGish checkpoint from {_VGGISH_CHECKPOINT_URL} "
            f"(~280 MB)..."
        )
        urllib.request.urlretrieve(_VGGISH_CHECKPOINT_URL, partial)
    except Exception as e:
        logger.error(f"Cannot download the VGGish checkpoint: {e}")
        if os.path.exists(partial):
            os.remove(partial)
        return None
    try:
        _check_vggish_sha256(partial)
    except RuntimeError:
        os.remove(partial)
        raise
    os.replace(partial, checkpoint_path)
    logger.info(f"Downloaded: {checkpoint_path}")
    return checkpoint_path


def _load_pretrained_weights(model, checkpoint_path: str) -> bool:
    """
    Loads the pretrained VGGish weights from the TF1 checkpoint into the Keras Sequential model.

    Uses tf.train.load_checkpoint() to read each tensor by its variable name
    in the checkpoint (slim format), then maps it to the corresponding Keras layer
    through the table _CKPT_TO_KERAS_MAPPING.

    The tensor format is the same in TF1 slim and Keras:
      - Conv2D kernel: [H, W, in_channels, out_channels]
      - Dense kernel:  [in_features, out_features]
      - Bias:          [out_features]
    So no transpose or reshape is needed.

    Args:
        model: Keras Sequential model from _build_vggish_model()
        checkpoint_path: path of the file vggish_model.ckpt

    Returns:
        True if every layer loads, False on error.
    """
    import tensorflow as tf

    try:
        reader = tf.train.load_checkpoint(checkpoint_path)

        loaded_count = 0
        for layer_idx, kernel_name, bias_name in _CKPT_TO_KERAS_MAPPING:
            # Read the tensor from the checkpoint
            kernel = reader.get_tensor(kernel_name)
            bias = reader.get_tensor(bias_name)

            layer = model.layers[layer_idx]

            # Check that the shapes match before assigning
            current_weights = layer.get_weights()
            expected_kernel_shape = current_weights[0].shape
            expected_bias_shape = current_weights[1].shape

            if kernel.shape != expected_kernel_shape:
                logger.error(
                    f"Shape mismatch at layer {layer_idx} ({layer.name}): "
                    f"checkpoint kernel={kernel.shape}, "
                    f"keras kernel={expected_kernel_shape}. "
                    f"Checkpoint variable: {kernel_name}"
                )
                return False

            if bias.shape != expected_bias_shape:
                logger.error(
                    f"Shape mismatch at layer {layer_idx} ({layer.name}): "
                    f"checkpoint bias={bias.shape}, "
                    f"keras bias={expected_bias_shape}. "
                    f"Checkpoint variable: {bias_name}"
                )
                return False

            layer.set_weights([kernel, bias])
            loaded_count += 1
            logger.debug(
                f"Loaded: {kernel_name} → layer {layer_idx} ({layer.name}), "
                f"kernel={kernel.shape}, bias={bias.shape}"
            )

        logger.info(
            f"VGGish pretrained weights loaded from {checkpoint_path} "
            f"({loaded_count}/{len(_CKPT_TO_KERAS_MAPPING)} layers)"
        )
        return True

    except Exception as e:
        logger.error(f"Cannot load the VGGish checkpoint '{checkpoint_path}': {e}")
        return False


# ============================================================
# MODEL LOADING (entry point)
# ============================================================

# Global VGGish model (lazy initialization)
_vggish_model = None
_use_hub = None


def _get_vggish_model():
    """
    Loads the VGGish model: custom architecture + the pretrained checkpoint
    (downloaded once if absent). There is no fallback: if the checkpoint cannot be
    loaded, a RuntimeError stops the run.

    The model is cached globally to avoid reloading it at every call.

    Returns:
        Tuple (model, use_hub):
          - model: Keras model with the pretrained weights
          - use_hub: always False (kept for the interface of the callers)
    """
    global _vggish_model, _use_hub

    if _vggish_model is not None:
        return _vggish_model, _use_hub

    # --- Preference 1: custom model + pretrained checkpoint ---
    from configs.config import DATA_DIR

    model = _build_vggish_model()
    checkpoint_path = _download_vggish_checkpoint(DATA_DIR)

    if checkpoint_path is not None:
        success = _load_pretrained_weights(model, checkpoint_path)
        if success:
            _vggish_model = model
            _use_hub = False
            logger.info(
                "VGGish loaded: Custom architecture + PRETRAINED weights "
                "(same preprocessing pipeline, ablation-compatible)"
            )
            return _vggish_model, _use_hub
        else:
            logger.warning(
                "Loading the checkpoint failed."
            )

    # No fallback (TF Hub model with another preprocessing, or random weights): the run stops,
    # so that a re-run never silently produces VGGish features of another kind.
    raise RuntimeError(
        "Cannot load the pretrained VGGish checkpoint. Check (1) the file vggish_model.ckpt in the "
        "data/ directory, (2) the network connection for the download from Google Storage. "
        "No fallback model is used."
    )


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_vggish_embeddings_single(
    y: np.ndarray,
    sr: int = SAMPLE_RATE
) -> np.ndarray:
    """
    Extracts VGGish embeddings for 1 audio sample.

    Args:
        y: audio signal (22050 Hz, normalized to 28 s)
        sr: original sample rate (resampled to 16 kHz)

    Returns:
        Embeddings of shape (n_patches, 128). For 28 s of audio: ~29 patches.
    """
    import tensorflow as tf

    # Resample from 22050 → 16000 Hz
    if sr != VGGISH_SAMPLE_RATE:
        y_resampled = librosa.resample(
            y, orig_sr=sr, target_sr=VGGISH_SAMPLE_RATE
        )
    else:
        y_resampled = y

    model, use_hub = _get_vggish_model()

    if use_hub:
        # TF Hub VGGish expects float32 waveform
        waveform = tf.constant(y_resampled, dtype=tf.float32)
        embeddings = model(waveform).numpy()
    else:
        # Custom implementation: compute patches manually
        log_mel = _compute_log_mel_spectrogram(y_resampled, VGGISH_SAMPLE_RATE)
        patches = _frame_log_mel_to_patches(log_mel)
        # patches shape: (n_patches, 96, 64)

        # Add channel dimension
        patches_input = patches[..., np.newaxis]  # (n_patches, 96, 64, 1)

        embeddings = model.predict(patches_input, verbose=0)

    return embeddings


def extract_vggish_batch(
    X_audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    target_patches: int = None
) -> np.ndarray:
    """
    Extracts VGGish embeddings for a batch of audio.
    Pads/truncates so that every sample has the same number of patches.

    Args:
        X_audio: array audio (n_samples, target_length)
        sr: sample rate
        target_patches: target number of patches. If None, the median.

    Returns:
        Embeddings shape (n_samples, target_patches, 128)
    """
    all_embeddings = []

    for i in range(len(X_audio)):
        emb = extract_vggish_embeddings_single(X_audio[i], sr)
        all_embeddings.append(emb)

        if (i + 1) % 50 == 0:
            logger.info(f"VGGish extracted: {i + 1}/{len(X_audio)}")

    # Determine target_patches
    patch_counts = [emb.shape[0] for emb in all_embeddings]
    if target_patches is None:
        target_patches = int(np.median(patch_counts))

    logger.info(
        f"Patch counts: min={min(patch_counts)}, max={max(patch_counts)}, "
        f"median={np.median(patch_counts):.0f}, target={target_patches}"
    )

    # Pad/truncate everything to target_patches
    padded_embeddings = np.zeros(
        (len(all_embeddings), target_patches, VGGISH_EMBEDDING_DIM)
    )
    for i, emb in enumerate(all_embeddings):
        n = min(emb.shape[0], target_patches)
        padded_embeddings[i, :n, :] = emb[:n]

    logger.info(f"VGGish batch output shape: {padded_embeddings.shape}")
    return padded_embeddings


# ============================================================
# DOWNSTREAM PREPARATION
# ============================================================

def prepare_for_fc(embeddings: np.ndarray) -> np.ndarray:
    """
    Input for the FC model: average pooling over the time axis.
    (n_samples, n_patches, 128) → (n_samples, 128)
    """
    return np.mean(embeddings, axis=1)


def prepare_for_fc_rich(embeddings: np.ndarray) -> np.ndarray:
    """
    Input for the FC model: mean + std pooling over the time axis.
    (n_samples, n_patches, 128) → (n_samples, 256)

    Like prepare_for_fc of Mel — keeps the temporal variance,
    which helps separate "steady music" from "changing music".
    Used by the E7 ensemble to make the VGGish branch more discriminative.
    """
    mean = np.mean(embeddings, axis=1)  # (n, 128)
    std = np.std(embeddings, axis=1)    # (n, 128)
    return np.concatenate([mean, std], axis=1)  # (n, 256)


def prepare_for_cnn2d(embeddings: np.ndarray) -> np.ndarray:
    """
    Input for CNN_2D: adds the channel dimension.
    (n_samples, n_patches, 128) → (n_samples, n_patches, 128, 1)

    Args:
        embeddings: VGGish embeddings

    Returns:
        Reshaped embeddings with 1 channel
    """
    return embeddings[..., np.newaxis]


def prepare_for_lstm(embeddings: np.ndarray) -> np.ndarray:
    """
    Input for LSTM: unchanged.
    (n_samples, n_patches, 128) — the LSTM takes the sequences directly.

    Args:
        embeddings: VGGish embeddings

    Returns:
        Embeddings unchanged
    """
    return embeddings


if __name__ == "__main__":
    import os
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

    print("Testing VGGish feature extraction...")

    sr = SAMPLE_RATE
    duration = 28
    t = np.linspace(0, duration, sr * duration, endpoint=False)
    y_test = 0.5 * np.sin(2 * np.pi * 440 * t)

    # Test log mel spectrogram
    y_16k = librosa.resample(y_test, orig_sr=sr, target_sr=VGGISH_SAMPLE_RATE)
    log_mel = _compute_log_mel_spectrogram(y_16k, VGGISH_SAMPLE_RATE)
    print(f"Log mel spectrogram: {log_mel.shape}")

    # Test patch framing
    patches = _frame_log_mel_to_patches(log_mel)
    print(f"Patches (0.96s each): {patches.shape}")

    # Test embedding extraction
    embeddings = extract_vggish_embeddings_single(y_test, sr)
    print(f"VGGish embeddings: {embeddings.shape}")

    # Test downstream preparations
    emb_batch = embeddings[np.newaxis, ...]  # fake batch of 1
    print(f"\nDownstream preparations:")
    print(f"  FC input:     {prepare_for_fc(emb_batch).shape}")
    print(f"  CNN_2D input: {prepare_for_cnn2d(emb_batch).shape}")
    print(f"  LSTM input:   {prepare_for_lstm(emb_batch).shape}")

    print("\nVGGish feature extraction module loaded successfully.")