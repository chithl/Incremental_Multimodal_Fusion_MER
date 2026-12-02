"""
Text Preprocessing Module for Lyrics (E6).
Handles: loading lyrics, removing special chars, tokenization,
         stop-words removal, padding, GloVe embedding matrix.

Ref: MoodNet (Bhattacharya, 2018) uses 100-d word vectors on MIREX.
"""

import os
import re
import numpy as np
import logging
from typing import List, Tuple, Optional, Dict

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import (
    GLOVE_PATH, GLOVE_EMBEDDING_DIM,
    MAX_SEQUENCE_LENGTH, TEXT_TRAINABLE_EMBEDDING
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Basic list of English stop words
# (NLTK is not used, to reduce dependencies)
STOP_WORDS = {
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves',
    'you', 'your', 'yours', 'yourself', 'yourselves', 'he', 'him',
    'his', 'himself', 'she', 'her', 'hers', 'herself', 'it', 'its',
    'itself', 'they', 'them', 'their', 'theirs', 'themselves', 'what',
    'which', 'who', 'whom', 'this', 'that', 'these', 'those', 'am',
    'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has',
    'had', 'having', 'do', 'does', 'did', 'doing', 'a', 'an', 'the',
    'and', 'but', 'if', 'or', 'because', 'as', 'until', 'while', 'of',
    'at', 'by', 'for', 'with', 'about', 'against', 'between', 'through',
    'during', 'before', 'after', 'above', 'below', 'to', 'from', 'up',
    'down', 'in', 'out', 'on', 'off', 'over', 'under', 'again',
    'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why',
    'how', 'all', 'both', 'each', 'few', 'more', 'most', 'other',
    'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so',
    'than', 'too', 'very', 's', 't', 'can', 'will', 'just', 'don',
    'should', 'now', 'd', 'll', 'm', 'o', 're', 've', 'y'
}


def load_lyrics(file_path: str) -> Optional[str]:
    """
    Reads a lyrics file (.txt).

    Args:
        file_path: path of the lyrics file

    Returns:
        Lyrics content as a string, or None on error
    """
    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            text = f.read()
        return text.strip()
    except Exception as e:
        logger.warning(f"Cannot read lyrics: {file_path}. Error: {e}")
        return None


def clean_text(text: str) -> str:
    """
    Cleans the lyrics text:
    1. Lowercase
    2. Remove special characters and digits
    3. Remove extra whitespace

    Args:
        text: raw lyrics string

    Returns:
        Cleaned text string
    """
    # Lowercase
    text = text.lower()

    # Remove content in square brackets (usually annotations: [Chorus], [Verse])
    text = re.sub(r'\[.*?\]', ' ', text)

    # Remove special characters and digits, keep letters and spaces
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)

    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    return text


def remove_stop_words(tokens: List[str]) -> List[str]:
    """
    Removes stop words from a token list.

    Args:
        tokens: list of tokenized words

    Returns:
        List of words without stop words
    """
    return [t for t in tokens if t not in STOP_WORDS and len(t) > 1]


def tokenize(text: str) -> List[str]:
    """
    Splits the text into a list of tokens (words).

    Args:
        text: cleaned text string

    Returns:
        List of tokens
    """
    return text.split()


def preprocess_single_lyrics(text: str) -> List[str]:
    """
    Complete preprocessing pipeline for 1 lyrics file:
    clean → tokenize → remove stop-words.

    Args:
        text: raw lyrics string

    Returns:
        List of processed tokens
    """
    cleaned = clean_text(text)
    tokens = tokenize(cleaned)
    tokens = remove_stop_words(tokens)
    return tokens


def build_vocabulary(
    all_tokens: List[List[str]]
) -> Tuple[Dict[str, int], Dict[int, str]]:
    """
    Builds the vocabulary from all training lyrics.

    Args:
        all_tokens: list of token lists (one list per lyrics)

    Returns:
        Tuple (word_to_idx, idx_to_word)
        Index 0 reserved for padding, index 1 for unknown (<UNK>)
    """
    word_counts = {}
    for tokens in all_tokens:
        for token in tokens:
            word_counts[token] = word_counts.get(token, 0) + 1

    # Sort by decreasing frequency
    sorted_words = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)

    # Index 0 = padding, 1 = <UNK>
    word_to_idx = {"<PAD>": 0, "<UNK>": 1}
    for word, count in sorted_words:
        word_to_idx[word] = len(word_to_idx)

    idx_to_word = {v: k for k, v in word_to_idx.items()}

    logger.info(f"Vocabulary size: {len(word_to_idx)} (including PAD and UNK)")
    return word_to_idx, idx_to_word


def tokens_to_indices(
    tokens: List[str],
    word_to_idx: Dict[str, int]
) -> List[int]:
    """
    Turns a token list into a list of indices.

    Args:
        tokens: list of words
        word_to_idx: mapping word → index

    Returns:
        List of indices
    """
    unk_idx = word_to_idx.get("<UNK>", 1)
    return [word_to_idx.get(t, unk_idx) for t in tokens]


def pad_sequences_custom(
    sequences: List[List[int]],
    max_length: int = None
) -> np.ndarray:
    """
    Pads the sequences to the same length.
    If max_length=None, the 95th percentile of the length distribution is used.

    Args:
        sequences: list of sequences (list of int)
        max_length: maximum length. None = auto-detect

    Returns:
        Numpy array shape (n_samples, max_length)
    """
    lengths = [len(seq) for seq in sequences]

    if max_length is None:
        max_length = int(np.percentile(lengths, 95))
        logger.info(f"Auto max_length (percentile 95): {max_length}")

    padded = np.zeros((len(sequences), max_length), dtype=np.int32)
    for i, seq in enumerate(sequences):
        truncated = seq[:max_length]
        padded[i, :len(truncated)] = truncated

    logger.info(
        f"Padded {len(sequences)} sequences to length {max_length}. "
        f"Mean length: {np.mean(lengths):.1f}, "
        f"min: {min(lengths)}, max: {max(lengths)}"
    )
    return padded


def load_glove_embeddings(
    glove_path: str = GLOVE_PATH
) -> Dict[str, np.ndarray]:
    """
    Loads pretrained GloVe embeddings from a file.

    Args:
        glove_path: path of the file glove.6B.100d.txt

    Returns:
        Dictionary mapping word → embedding vector
    """
    embeddings = {}
    try:
        with open(glove_path, 'r', encoding='utf-8') as f:
            for line in f:
                values = line.split()
                word = values[0]
                vector = np.asarray(values[1:], dtype='float32')
                embeddings[word] = vector
        logger.info(f"Loaded {len(embeddings)} GloVe word vectors")
    except FileNotFoundError:
        logger.error(
            f"GloVe file not found: {glove_path}. "
            f"Download from: https://downloads.cs.stanford.edu/nlp/data/glove.6B.zip"
        )
    return embeddings


def create_embedding_matrix(
    word_to_idx: Dict[str, int],
    glove_embeddings: Dict[str, np.ndarray],
    embedding_dim: int = GLOVE_EMBEDDING_DIM
) -> np.ndarray:
    """
    Builds the embedding matrix from GloVe, aligned with the vocabulary.
    Words missing from GloVe are initialized at random (Xavier init).

    Args:
        word_to_idx: vocabulary mapping
        glove_embeddings: pretrained GloVe vectors
        embedding_dim: embedding dimension (100)

    Returns:
        Numpy array shape (vocab_size, embedding_dim)
    """
    vocab_size = len(word_to_idx)
    embedding_matrix = np.zeros((vocab_size, embedding_dim))

    found = 0
    for word, idx in word_to_idx.items():
        if word in glove_embeddings:
            embedding_matrix[idx] = glove_embeddings[word]
            found += 1
        elif word not in ("<PAD>", "<UNK>"):
            # Xavier initialization for words missing from GloVe
            embedding_matrix[idx] = np.random.uniform(
                -np.sqrt(6.0 / embedding_dim),
                np.sqrt(6.0 / embedding_dim),
                embedding_dim
            )

    coverage = found / (vocab_size - 2) * 100 if vocab_size > 2 else 0
    logger.info(
        f"Embedding matrix: {vocab_size} × {embedding_dim}. "
        f"GloVe coverage: {found}/{vocab_size - 2} ({coverage:.1f}%)"
    )
    return embedding_matrix


if __name__ == "__main__":
    # Test with a sample text
    sample = "I'm feeling [Chorus] so happy today! 123 Let's dance..."
    print(f"Original: {sample}")

    cleaned = clean_text(sample)
    print(f"Cleaned: {cleaned}")

    tokens = tokenize(cleaned)
    print(f"Tokens: {tokens}")

    tokens_filtered = remove_stop_words(tokens)
    print(f"After stop-words removal: {tokens_filtered}")

    print("Text preprocessing module loaded successfully.")
