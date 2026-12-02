"""
E4 Runner: PANNs CNN14 Embeddings (variant of E3).
Same pipeline as E3 but with PANNs CNN14 (2048-d) instead of VGGish (128-d).

PANNs: CNN14 of the 16 kHz release, checkpoint Cnn14_16k_mAP=0.438.pth (https://zenodo.org/record/3987831).
  Needs `pip install panns_inference` (network definition). The checkpoint is read from
  data/Cnn14_16k_mAP=0.438.pth if present, else downloaded to ~/panns_data/ on first use.

Usage:
    python e04_panns.py --data_dir /path/to/mirex/audio
"""

import argparse
from configs.config import AUDIO_DIR, N_FOLDS
from utils.cv_utils import add_cv_args
from e03_vggish import run_e03


def run_e04(audio_dir: str = AUDIO_DIR, n_folds=N_FOLDS, n_repeats=1):
    """PANNs CNN14 variant — calls run_e03 with extractor='panns'."""
    return run_e03(audio_dir, extractor="panns", approach_name="E4",
                         n_folds=n_folds, n_repeats=n_repeats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="E4: PANNs CNN14 MER")
    parser.add_argument("--data_dir", type=str, default=AUDIO_DIR)
    add_cv_args(parser)
    args = parser.parse_args()
    run_e04(args.data_dir, n_folds=args.n_folds, n_repeats=args.n_repeats)
