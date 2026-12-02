"""
Data Loading Utilities.
Shared functions for every configuration: loads the MIREX dataset and preprocesses the audio.
"""

import os
import numpy as np
import logging
import re
from typing import List, Tuple, Optional

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from preprocessing.audio_preprocessing import preprocess_single_audio

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_audio_dataset(
    audio_dir: str
) -> Tuple[List[str], List[int]]:
    """
    Load MIREX audio dataset.

    Expected structure:

    Audio/
        Cluster 1/
            Boisterous/
                *.mp3
            Confident/
                *.mp3
            ...
        Cluster 2/
            ...
        ...

    Returns
    -------
    file_paths : List[str]
    labels     : List[int]   # 1-indexed (Cluster 1..5)
    """

    AUDIO_EXTENSIONS = (".mp3", ".wav", ".flac", ".ogg")

    file_paths = []
    labels = []

    if not os.path.isdir(audio_dir):
        raise FileNotFoundError(f"Audio directory not found: {audio_dir}")

    # Every cluster
    for cluster_dir in sorted(os.listdir(audio_dir)):

        cluster_path = os.path.join(audio_dir, cluster_dir)

        if not os.path.isdir(cluster_path):
            continue

        match = re.match(r"Cluster\s*(\d+)", cluster_dir, re.IGNORECASE)

        if match is None:
            logger.warning(f"Skip unknown folder: {cluster_dir}")
            continue

        cluster_label = int(match.group(1))

        # Scan every subdirectory (Boisterous, Confident, ...)
        # Sort the mood sub-folders in place: os.walk returns them in file-system order, which
        # differs across machines and changes the fold partition. Plain sorted() (case-sensitive)
        # reproduces the clip order of the reported runs.
        for root, dirs, files in os.walk(cluster_path):
            dirs.sort()

            for file in sorted(files):

                if not file.lower().endswith(AUDIO_EXTENSIONS):
                    continue

                file_paths.append(os.path.join(root, file))
                labels.append(cluster_label)

    if len(file_paths) == 0:
        raise RuntimeError(f"No audio files found in {audio_dir}")

    logger.info(
        f"Loaded {len(file_paths)} audio files "
        f"from {len(set(labels))} clusters."
    )

    for c in sorted(set(labels)):
        logger.info(
            f"Cluster {c}: {labels.count(c)} files"
        )

    return file_paths, labels


def load_lyrics_dataset(lyrics_dir: str) -> Tuple[List[str], List[int]]:
    """
    Loads the lyrics dataset with the layout:

    Lyrics/
        Cluster 1/
            Boisterous/
                *.txt
            ...
        Cluster 5/

    Returns
    -------
    file_paths : List[str]
    labels     : List[int]   # 1-indexed
    """

    file_paths = []
    labels = []

    if not os.path.isdir(lyrics_dir):
        raise FileNotFoundError(f"Lyrics directory not found: {lyrics_dir}")

    for cluster_dir in sorted(os.listdir(lyrics_dir)):

        cluster_path = os.path.join(lyrics_dir, cluster_dir)

        if not os.path.isdir(cluster_path):
            continue

        match = re.match(r"Cluster\s*(\d+)", cluster_dir, re.IGNORECASE)

        if match is None:
            logger.warning(f"Skip unknown folder: {cluster_dir}")
            continue

        cluster_label = int(match.group(1))

        # Sort the mood sub-folders in place: os.walk returns them in file-system order, which
        # differs across machines and changes the fold partition. Plain sorted() (case-sensitive)
        # reproduces the clip order of the reported runs.
        for root, dirs, files in os.walk(cluster_path):
            dirs.sort()

            for file in sorted(files):

                if file.lower().endswith(".txt"):

                    file_paths.append(os.path.join(root, file))
                    labels.append(cluster_label)

    logger.info(
        f"Loaded {len(file_paths)} lyrics files from "
        f"{len(set(labels))} clusters."
    )

    return file_paths, labels


def preprocess_audio_dataset(
    file_paths: List[str],
    labels: List[int]
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Preprocesses the whole audio dataset: load, resample, normalize the length.
    Converts labels to 0-indexed if needed.

    Args:
        file_paths: list of audio file paths
        labels: list of the corresponding labels (1-indexed or 0-indexed)

    Returns:
        Tuple (X_audio, y_labels):
          - X_audio: np.ndarray shape (n_valid_samples, target_length)
          - y_labels: np.ndarray shape (n_valid_samples,), 0-indexed
    """
    X_audio = []
    y_labels = []

    for i, (fp, label) in enumerate(zip(file_paths, labels)):
        y = preprocess_single_audio(fp)
        if y is not None:
            X_audio.append(y)
            y_labels.append(label)
        if (i + 1) % 100 == 0:
            logger.info(f"Processed {i + 1}/{len(file_paths)}")

    X_audio = np.array(X_audio)
    y_labels = np.array(y_labels)

    # Convert to 0-indexed if the labels start at 1
    if len(y_labels) > 0 and y_labels.min() == 1:
        y_labels = y_labels - 1
        logger.info("Labels converted from 1-indexed to 0-indexed")

    logger.info(
        f"Audio dataset: {X_audio.shape[0]} valid samples, "
        f"shape={X_audio.shape}, {len(set(y_labels))} classes"
    )
    return X_audio, y_labels


def get_default_augment_fn():
    """
    Returns the default augmentation function shared by the audio configurations.
    E6 (lyrics) does not use augmentation.

    Returns:
        Callable: augment_fn(X_train, y_train) -> (X_augmented, y_augmented)
    """
    from preprocessing.augmentation import augment_train_set

    def augment_fn(X_train, y_train):
        return augment_train_set(
            X_train, y_train,
            class_aware=True,
            techniques=["noise", "pitch", "stretch"]
        )

    return augment_fn


def setup_approach_logging(
    approach_name: str,
    run_dir: str
) -> logging.FileHandler:
    """
    Adds a FileHandler that writes the log of each configuration to its own file.
    The log file sits in the same directory as the plots, to make debugging easier.

    When several configurations run in sequence, call
    teardown_approach_logging() after each configuration so that
    the log of the next one is not written into the file of the previous one.

    Args:
        approach_name: configuration name (e.g. "E3", "E5")
        run_dir: output directory of the current run (created by set_run_dir)

    Returns:
        FileHandler attached to the root logger.
        Keep this reference to pass it to teardown_approach_logging() later.
    """
    os.makedirs(run_dir, exist_ok=True)

    log_path = os.path.join(run_dir, f"{approach_name}.log")

    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s — %(name)s — %(levelname)s — %(message)s")
    )

    # Attached to the root logger to capture the logs of every module
    root_logger = logging.getLogger()
    root_logger.addHandler(file_handler)

    logger.info(f"Log file: {log_path}")
    return file_handler


def teardown_approach_logging(file_handler: logging.FileHandler) -> None:
    """
    Removes the FileHandler from the root logger once the configuration has finished.
    Flushes and closes the file handler so that the log is complete.

    Args:
        file_handler: handler returned by setup_approach_logging()
    """
    if file_handler is not None:
        file_handler.flush()
        file_handler.close()
        logging.getLogger().removeHandler(file_handler)