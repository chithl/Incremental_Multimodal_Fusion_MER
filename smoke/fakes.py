"""
FAKE models for the smoke test: replace MERT, CLAP, music2vec, PANNs and Sentence-BERT
by small randomly initialized networks with the same calling INTERFACE, so that all the real code runs
(resampling, batching, pooling, LoRA, training loops) without downloading any weights.

⛔ Only used in `98_smoke_test.py`. The scores are scientifically meaningless;
the smoke test only checks that the code runs end to end, with the right shapes and protocol.

CLAP uses the **real ClapFeatureExtractor** of transformers (the step with random sampling,
whose determinism must be checked); only the network is replaced.
"""

import zlib
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

FRAME = 320  # ~ hop size of wav2vec2/HuBERT


class _Layer(nn.Module):
    """One fake 'transformer' layer, with all the Linear names that the LoRA of the project targets."""

    def __init__(self, h):
        super().__init__()
        self.q_proj = nn.Linear(h, h)
        self.k_proj = nn.Linear(h, h)
        self.v_proj = nn.Linear(h, h)
        self.query = nn.Linear(h, h)
        self.key = nn.Linear(h, h)
        self.value = nn.Linear(h, h)

    def forward(self, x):
        return x + 0.1 * torch.tanh(self.q_proj(x) + self.v_proj(x) + self.query(x) + self.value(x))


class FakeAudioTransformer(nn.Module):
    """Imitates MERT / music2vec (input_values) and the audio encoder of CLAP (input_features)."""

    def __init__(self, hidden=768, n_layers=4, mel_bins=64):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden)
        self.feature_extractor = nn.Linear(FRAME, hidden)
        self.feature_projection = nn.Linear(hidden, hidden)
        self.mel_in = nn.Linear(mel_bins, hidden)
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList([_Layer(hidden) for _ in range(n_layers)])

    # methods that the project code may call on an HF model
    def gradient_checkpointing_enable(self, *a, **k):
        pass

    def forward(self, input_values=None, input_features=None, is_longer=None,
                attention_mask=None, output_hidden_states=False, **kw):
        if input_values is not None:
            x = input_values.float()
            if x.dim() == 1:
                x = x.unsqueeze(0)
            L = (x.shape[1] // FRAME) * FRAME or FRAME
            x = torch.nn.functional.pad(x, (0, max(0, L - x.shape[1])))[:, :L]
            h = self.feature_extractor(x.reshape(x.shape[0], -1, FRAME))
        else:
            f = input_features.float()               # (B, C, T, F) of CLAP
            if f.dim() == 4:
                f = f.mean(dim=1)
            h = self.mel_in(f)
        h = self.feature_projection(h)
        hs = [h]
        for layer in self.encoder.layers:
            h = layer(h)
            hs.append(h)
        # The real MERTModel under transformers 5.x returns hidden_states=None (its remote code
        # overrides forward and loses @capture_outputs); imitated here so that the
        # smoke test goes through the hook branch of mert_forward_hidden_states.
        return SimpleNamespace(last_hidden_state=h,
                               hidden_states=None if input_values is not None else tuple(hs),
                               pooler_output=h.mean(dim=1))


class _BatchFeature(dict):
    """Like transformers.BatchFeature: accessible both by key and by attribute."""

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e


class FakeWaveProcessor:
    """Replaces a wav2vec2-style AutoProcessor / AutoFeatureExtractor."""

    def __call__(self, audio=None, sampling_rate=None, return_tensors="pt", padding=True, **kw):
        if audio is None:
            audio = kw.get("raw_speech")
        if isinstance(audio, np.ndarray) and audio.ndim == 1:
            audio = [audio]
        n = max(len(a) for a in audio)
        out = np.zeros((len(audio), n), dtype=np.float32)
        for i, a in enumerate(audio):
            out[i, :len(a)] = a
        return _BatchFeature(input_values=torch.from_numpy(out))


class FakeTextModel(nn.Module):
    def __init__(self, hidden=768, vocab=256):
        super().__init__()
        self.emb = nn.Embedding(vocab, hidden)

    def forward(self, input_ids=None, attention_mask=None, **kw):
        h = self.emb(input_ids % self.emb.num_embeddings)
        return SimpleNamespace(pooler_output=h.mean(dim=1))


class FakeClapModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.audio_model = FakeAudioTransformer(hidden=768, n_layers=2)
        self.audio_projection = nn.Linear(768, 512)
        self.text_model = FakeTextModel()
        self.text_projection = nn.Linear(768, 512)


class FakeClapProcessor:
    """REAL ClapFeatureExtractor (fusion, chunk selection with np.random) + fake tokenizer."""

    def __init__(self):
        from transformers import ClapFeatureExtractor
        self.fe = ClapFeatureExtractor()  # default truncation="fusion", as larger_clap_general

    def __call__(self, audio=None, text=None, sampling_rate=48000, return_tensors="pt",
                 padding=True, **kw):
        if text is not None:
            ids = [[(ord(c) % 255) + 1 for c in t[:16].ljust(16)] for t in text]
            t = torch.tensor(ids)
            return {"input_ids": t, "attention_mask": torch.ones_like(t)}
        return self.fe(audio, sampling_rate=sampling_rate, return_tensors=return_tensors)


class FakeSentenceTransformer:
    def __init__(self, name=None, *a, **k):
        self.dim = 768

    def get_sentence_embedding_dimension(self):
        return self.dim

    def encode(self, texts, **kw):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            rng = np.random.default_rng(zlib.crc32(t.encode("utf-8")))
            out[i] = rng.standard_normal(self.dim)
        return out


class FakePANNs:
    """Interface of the PANNs CNN14 network: model(waveform, None) -> {"embedding": (batch, 2048)}."""

    def __call__(self, waveform, mixup_lambda=None):
        a = waveform.detach().cpu().numpy().astype(np.float32)
        rng = np.random.default_rng(int(abs(a.sum()) * 1e3) % (2 ** 32))
        return {"clipwise_output": torch.tensor(rng.random((a.shape[0], 527)), dtype=torch.float32),
                "embedding": torch.tensor(rng.standard_normal((a.shape[0], 2048)), dtype=torch.float32)}


def _from_pretrained_factory(kind):
    def _f(name=None, *a, **k):
        torch.manual_seed(0)  # same name ⇒ same weights, like reloading a checkpoint
        if kind == "model":
            hidden = 1024 if "330M" in str(name) else 768
            return FakeAudioTransformer(hidden=hidden, n_layers=2)
        if kind == "wave_proc":
            return FakeWaveProcessor()
        if kind == "clap_model":
            return FakeClapModel()
        if kind == "clap_proc":
            return FakeClapProcessor()
        raise ValueError(kind)
    return _f


def install():
    """Replaces the model loading points. Call BEFORE importing any mer/e*.py."""
    import transformers
    import sentence_transformers
    transformers.AutoModel.from_pretrained = staticmethod(_from_pretrained_factory("model"))
    transformers.AutoProcessor.from_pretrained = staticmethod(_from_pretrained_factory("wave_proc"))
    transformers.AutoFeatureExtractor.from_pretrained = staticmethod(_from_pretrained_factory("wave_proc"))
    transformers.ClapModel.from_pretrained = staticmethod(_from_pretrained_factory("clap_model"))
    transformers.ClapProcessor.from_pretrained = staticmethod(_from_pretrained_factory("clap_proc"))
    sentence_transformers.SentenceTransformer = FakeSentenceTransformer
    import feature_extraction.panns_extractor as pe
    pe._get_panns_model = lambda: FakePANNs()
    import feature_extraction.beats_extractor as be
    be._load_config = lambda name: None  # the smoke test does not read the real config from HF
