"""
Lyrics Embedding Module (E6).
Orchestrates: loading lyrics files, matching with audio labels,
text preprocessing, per-fold vocabulary building, GloVe embedding matrix.

Lyrics files are matched through normalized hash tables, O(1) per file instead of a nested O(N*M) scan.

Leakage: the vocabulary/max_length/embedding matrix MUST be fitted separately in every
fold (on train_tokens only) through fit_lyrics_vocab() + transform_lyrics_tokens(),
never once on the whole dataset before the fold split.
"""

import os
import re
import numpy as np
import logging
from typing import Tuple, Dict, List, Optional

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import (
    GLOVE_PATH, GLOVE_EMBEDDING_DIM, MAX_SEQUENCE_LENGTH,
    TEXT_TRAINABLE_EMBEDDING
)
from preprocessing.text_preprocessing import (
    load_lyrics, preprocess_single_lyrics,
    build_vocabulary, tokens_to_indices,
    pad_sequences_custom,
    load_glove_embeddings, create_embedding_matrix
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _normalize_name(name: str) -> str:
    """
    Helper that normalizes a file name to speed up hash matching.
    Removes the leading track number, spaces and special characters.
    Example: "01 - Happy Song (Live)" -> "happysonglive"
    """
    name = name.lower()
    # Remove the extension if there is one
    name = os.path.splitext(name)[0]
    # Remove special characters, hyphens and spaces
    name = re.sub(re.compile(r'[^a-z0-9]'), '', name)
    return name


def find_lyrics_for_audio(
    audio_paths: List[str],
    audio_labels: List[int],
    lyrics_dir: str
) -> Tuple[List[str], List[str], List[int]]:
    """
    Matches audio files with lyrics files by file name, in O(1) per file.
    Drops the audio clips that have no lyrics.
    """
    matched_audio = []
    matched_lyrics = []
    matched_labels = []
    not_found = []

    # Two hash indexes for the lyrics
    lyrics_exact_index = {}      # exact matches
    lyrics_normalized_index = {} # matches on the normalized name, as a fallback

    if os.path.exists(lyrics_dir):
        for root, dirs, files in os.walk(lyrics_dir):
            for f in files:
                if f.endswith('.txt'):
                    full_path = os.path.join(root, f)
                    name_no_ext = os.path.splitext(f)[0].lower()
                    
                    # 1. Fill the exact-match table
                    lyrics_exact_index[name_no_ext] = full_path
                    
                    # 2. Fill the normalized table (fallback)
                    norm_key = _normalize_name(name_no_ext)
                    if norm_key:
                        lyrics_normalized_index[norm_key] = full_path

    logger.info(f"Found {len(lyrics_exact_index)} lyrics files in {lyrics_dir}")

    # Match every audio file in O(1)
    for audio_path, label in zip(audio_paths, audio_labels):
        audio_filename = os.path.basename(audio_path)
        audio_name_lower = os.path.splitext(audio_filename)[0].lower()

        # Step 1: exact lookup -> O(1)
        lyrics_path = lyrics_exact_index.get(audio_name_lower)

        # Step 2: fallback lookup in the normalized table -> O(1)
        if lyrics_path is None:
            norm_audio_key = _normalize_name(audio_name_lower)
            lyrics_path = lyrics_normalized_index.get(norm_audio_key)

        # Collect the result
        if lyrics_path is not None:
            matched_audio.append(audio_path)
            matched_lyrics.append(lyrics_path)
            matched_labels.append(label)
        else:
            not_found.append(audio_name_lower)

    logger.info(
        f"Matched: {len(matched_audio)}/{len(audio_paths)} audio-lyrics pairs. "
        f"Lyrics not found: {len(not_found)} files."
    )

    if not_found and len(not_found) <= 10:
        logger.info(f"Files without lyrics: {not_found}")

    return matched_audio, matched_lyrics, matched_labels


def load_and_preprocess_lyrics(
    lyrics_paths: List[str]
) -> Tuple[List[List[str]], List[int]]:
    """Loads and preprocesses every lyrics file."""
    all_tokens = []
    valid_indices = []

    for i, path in enumerate(lyrics_paths):
        text = load_lyrics(path)
        if text is not None and len(text.strip()) > 0:
            tokens = preprocess_single_lyrics(text)
            if len(tokens) > 0:
                all_tokens.append(tokens)
                valid_indices.append(i)
            else:
                logger.warning(f"Empty tokens after preprocessing: {path}")
        else:
            logger.warning(f"Empty or unreadable lyrics: {path}")

    logger.info(f"Lyrics processed: {len(all_tokens)}/{len(lyrics_paths)} valid")
    return all_tokens, valid_indices


def _build_embedding_matrix(word_to_idx: Dict[str, int], glove_path: str) -> np.ndarray:
    """Loads GloVe and builds the embedding matrix of a given vocabulary."""
    vocab_size = len(word_to_idx)
    glove_embeddings = load_glove_embeddings(glove_path)

    if glove_embeddings:
        embedding_matrix = create_embedding_matrix(
            word_to_idx, glove_embeddings, GLOVE_EMBEDDING_DIM
        )
    else:
        logger.warning(
            "GloVe not available. Using random embeddings. "
            "Download GloVe from: https://downloads.cs.stanford.edu/nlp/data/glove.6B.zip"
        )
        embedding_matrix = np.random.uniform(
            -0.25, 0.25, (vocab_size, GLOVE_EMBEDDING_DIM)
        )
        embedding_matrix[0] = 0  # PAD vector = zeros

    return embedding_matrix


def fit_lyrics_vocab(
    train_tokens: List[List[str]],
    glove_path: str = GLOVE_PATH,
    max_length: int = None
) -> Dict:
    """
    Fits the vocabulary + max_length (95th percentile) + embedding matrix ONLY on
    train_tokens (no leakage: never sees the tokens/lengths of the held-out fold).

    Args:
        train_tokens: token lists of the current training fold
        glove_path: path of GloVe
        max_length: if None, the 95th percentile of the train_tokens lengths

    Returns:
        Dict {word_to_idx, idx_to_word, embedding_matrix, vocab_size, max_length}
    """
    word_to_idx, idx_to_word = build_vocabulary(train_tokens)
    vocab_size = len(word_to_idx)

    train_lengths = [len(t) for t in train_tokens]
    fitted_max_length = max_length if max_length is not None else int(np.percentile(train_lengths, 95))

    embedding_matrix = _build_embedding_matrix(word_to_idx, glove_path)

    return {
        "word_to_idx": word_to_idx,
        "idx_to_word": idx_to_word,
        "embedding_matrix": embedding_matrix,
        "vocab_size": vocab_size,
        "max_length": fitted_max_length,
    }


def transform_lyrics_tokens(
    tokens_list: List[List[str]],
    word_to_idx: Dict[str, int],
    max_length: int
) -> np.ndarray:
    """
    Turns tokens → indices (OOV → <UNK>) → pads to the fixed max_length
    (fitted on the training fold). Used for train and val alike, so both share the same feature space.
    """
    all_indices = [tokens_to_indices(tokens, word_to_idx) for tokens in tokens_list]
    return pad_sequences_custom(all_indices, max_length=max_length)


if __name__ == "__main__":
    print("Optimized Lyrics embedding module loaded successfully.")
    print(f"GloVe path: {GLOVE_PATH}")
    print(f"Embedding dim: {GLOVE_EMBEDDING_DIM}")
    print(f"Max sequence length: {MAX_SEQUENCE_LENGTH}")