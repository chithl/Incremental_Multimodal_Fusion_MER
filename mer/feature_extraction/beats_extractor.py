"""
Audio Transformer Feature Extraction Module (E18).
Extracts 768-d audio embeddings from music2vec or AST.

Primary: m-a-p/music2vec-v1
  - HuBERT-based self-supervised model for music understanding
  - From the MERT team, trained on a music corpus
  - Input: 16 kHz → 768-d mean-pooled embeddings

No silent fallback: if the model fails to load the run STOPS, so that E18 never silently runs another model
(MIT/ast-finetuned-audioset-10-10-0.4593) while still labelling it music2vec. To run AST, pass --beats_model explicitly.

The config.json of m-a-p/music2vec-v1 has "vocab_size" set to a PATH (an error made when the authors converted the checkpoint).
transformers 4.x ignores it, 5.x checks the type and refuses it. vocab_size is used only by the CTC head (lm_head), which is not
part of Data2VecAudioModel, so _load_config() resets it to the default 32 and the weights/outputs do not change.

Ref: Mert et al., "Music Understanding LLaMA" (music2vec baseline)
     Gong et al. (2021) "AST: Audio Spectrogram Transformer." Interspeech 2021.

NAMING — read before quoting numbers:
  The file name, the `BEATS_*` constants and the result key `SVM_BEATs` are HISTORICAL NAMES.
  The BEATs model (Chen et al. 2022) is never loaded here. What actually runs is
  m-a-p/music2vec-v1. The key names are kept so as not to break
  existing result files; the paper reports this model as **music2vec-v1**.
"""

import numpy as np
import logging
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logger = logging.getLogger(__name__)

_beats_model = None
_beats_extractor = None
_beats_loaded_name = None

BEATS_SR = 16000
BEATS_DIM = 768

BEATS_PRIMARY  = "m-a-p/music2vec-v1"
_DEFAULT_VOCAB_SIZE = 32  # default of Data2VecAudioConfig / Wav2Vec2Config


def _load_config(name):
    """Reads config.json and fixes a vocab_size that is not an integer (see the module docstring).
    Returns None if the config needs no fix (from_pretrained then reads it as usual)."""
    from transformers import PretrainedConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    d, _ = PretrainedConfig.get_config_dict(name)
    v = d.get("vocab_size")
    if v is None or isinstance(v, int):
        return None
    logger.warning(
        f"{name}: config.vocab_size is not an integer ({str(v)[:60]}...) "
        f"⇒ set to {_DEFAULT_VOCAB_SIZE} (used only by the CTC head, no effect on the embeddings)"
    )
    d["vocab_size"] = _DEFAULT_VOCAB_SIZE
    return CONFIG_MAPPING[d["model_type"]].from_dict(d)


def _get_beats(model_name=BEATS_PRIMARY):
    global _beats_model, _beats_extractor, _beats_loaded_name

    if _beats_model is not None and _beats_loaded_name == model_name:
        return _beats_model, _beats_extractor

    import torch
    from transformers import AutoFeatureExtractor, AutoModel

    logger.info(f"Loading audio transformer: {model_name} ...")
    try:
        cfg = _load_config(model_name)
        _beats_extractor = AutoFeatureExtractor.from_pretrained(model_name)
        if cfg is None:
            _beats_model = AutoModel.from_pretrained(model_name)
        else:
            _beats_model = AutoModel.from_pretrained(model_name, config=cfg)
    except Exception as e:
        _beats_model = None
        _beats_extractor = None
        raise RuntimeError(
            f"Cannot load {model_name}: {e}. Not switching to another model "
            "(the results would wrongly carry the name music2vec)."
        ) from e
    _beats_loaded_name = model_name

    _beats_model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _beats_model = _beats_model.to(device)

    total = sum(p.numel() for p in _beats_model.parameters())
    logger.info(f"Model loaded: {_beats_loaded_name} | {total/1e6:.1f}M params on {device}")
    return _beats_model, _beats_extractor


def extract_beats_batch(X_audio, sr=22050, batch_size=8, model_name=BEATS_PRIMARY):
    """
    Extracts music2vec audio embeddings for the whole batch.

    Args:
        X_audio:    (n_samples, T) float32 array or list of 1-D arrays
        sr:         sample rate of X_audio (resampled to BEATS_SR=16kHz)
        batch_size: number of clips per GPU batch (smaller than CLAP because the model is larger)
        model_name: model ID on HuggingFace

    Returns:
        embeddings (n_samples, 768) float32, mean-pooled over time
    """
    import torch
    import librosa

    model, feature_extractor = _get_beats(model_name)
    device = next(model.parameters()).device
    n = len(X_audio)
    embeddings = np.zeros((n, BEATS_DIM), dtype=np.float32)

    need_resample = (sr != BEATS_SR)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch = []
        for i in range(start, end):
            wav = X_audio[i].astype(np.float32)
            if need_resample:
                wav = librosa.resample(wav, orig_sr=sr, target_sr=BEATS_SR)
            batch.append(wav)

        inputs = feature_extractor(
            batch,
            sampling_rate=BEATS_SR,
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(device) for k, v in inputs.items() if hasattr(v, "to")}

        with torch.no_grad():
            outputs = model(**inputs)

        # Mean-pool over time axis.
        # NOTE: inputs["attention_mask"] is at input-frame resolution (wav2vec2
        # downsamples ~320x), so its T differs from last_hidden_state's T.
        # Unconditional mean-pool is safe for clips of similar length (~3-5s).
        hidden = outputs.last_hidden_state  # (B, T, 768)
        emb = hidden.mean(dim=1)            # (B, 768)

        embeddings[start:end] = emb.cpu().float().numpy()

        if end % 100 == 0 or end == n:
            logger.info(f"Audio embeddings extracted: {end}/{n}")

    return embeddings


def release_beats():
    global _beats_model, _beats_extractor, _beats_loaded_name
    import torch
    if _beats_model is not None:
        _beats_model.cpu()
        del _beats_model
        _beats_model = None
    _beats_extractor = None
    _beats_loaded_name = None
    torch.cuda.empty_cache()
    logger.info("Audio transformer model released from GPU/RAM.")
