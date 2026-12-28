"""
TabCNN on GuitarSet, 6-fold leave-one-player-out cross-validation,
with the settings of the amt-tools TabCNN experiment (amt-tools/examples/papers/tabcnn.py).

Run from the project root (amt-guitools/):
    python -u -m amtguitools.experiments.tabcnn_guitarset                       # all 6 folds
    python -u -m amtguitools.experiments.tabcnn_guitarset --folds 0 --epochs 3  # quick dry run

(-u prints right away, which matters when the output goes to a log file.)

Output, in <out>/epochs-<epochs>/ (so a short dry run never mixes with the real run):
    fold-<k>/checkpoint.pt   model + optimizer + epoch, saved every SAVE_EVERY epochs
    fold-<k>/results.json    test metrics of the final model
    results.json             per-fold and average metrics of the folds in this run
"""

import argparse
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from amtguitools.data.adapters.guitarset import write_6fold_player_splits
from amtguitools.data.models.tabcnn.dataset import (
    SILENCE_CLASS,
    TABCNN_dataset,
    slice_cqt_labels,
    sliding_window,
)
from amtguitools.data.schema import load_manifest
from amtguitools.models.tabcnn import TabCNN
from amtguitools.shared.eval import evaluate
from amtguitools.shared.loss import cross_entropy_loss
from amtguitools.shared.train import train

MANIFEST = "data/canon/guitarset/manifest.csv"
SPLITS = "data/splits/guitarset_6fold.json"
CACHE_DIR = "data/features/guitarset"
OUT_DIR = "data/experiments/tabcnn_guitarset"

# Same values as amt-tools
EPOCHS = 2500        # amt-tools calls them "iterations": one random slice of every training track
BATCH_SIZE = 30      # tracks per batch, 200 frames each (NUM_FRAMES in dataset.py)
LEARNING_RATE = 1.0  # Adadelta
SEED = 0             # the same seed at the start of every fold
SAVE_EVERY = 50      # amt-tools: 2500 iterations / 50 checkpoints


def full_tracks(dataset):
    """Every track of the dataset as a whole: a list of (windows, labels) pairs."""
    tracks = []
    for cqt, tabs in zip(dataset.cqts, dataset.tabs):
        cqt_all, labels = slice_cqt_labels(cqt, tabs, 0, cqt.shape[1])
        tracks.append(sliding_window(cqt_all, labels))
    return tracks


def run_fold(fold, split, metas, epochs, run_dir, device):
    """Train a new TabCNN on the fold's training tracks and return its test metrics."""
    fold_dir = os.path.join(run_dir, f"fold-{fold}")
    results_path = os.path.join(fold_dir, "results.json")
    checkpoint_path = os.path.join(fold_dir, "checkpoint.pt")

    if os.path.exists(results_path):
        print(f"fold {fold}: already done, loading its results")
        with open(results_path) as f:
            return json.load(f)
    os.makedirs(fold_dir, exist_ok=True)

    # Same initial weights and batch order in every fold, as in amt-tools
    torch.manual_seed(SEED)

    train_metas = [m for m in metas if m.track_id in split["train"]]
    test_metas = [m for m in metas if m.track_id in split["test"]]
    print(f"fold {fold}: {len(train_metas)} training tracks, "
          f"{len(test_metas)} test tracks (player {split['test_group']})")

    train_set = TABCNN_dataset(train_metas, CACHE_DIR, seed=SEED)
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    test_tracks = full_tracks(TABCNN_dataset(test_metas, CACHE_DIR))

    # A new model and optimizer for every fold: nothing learned on one fold's test player
    # may carry over to another fold
    model = TabCNN().to(device)
    optimizer = torch.optim.Adadelta(model.parameters(), lr=LEARNING_RATE)

    done = 0
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        done = checkpoint["epoch"]
        print(f"fold {fold}: resuming after epoch {done}")

    # Train SAVE_EVERY epochs at a time, saving after each block
    # (train() prints the loss of each epoch, counting from 0 in every block)
    while done < epochs:
        n = min(SAVE_EVERY, epochs - done)
        train(model, cross_entropy_loss, n, train_loader, optimizer, device)
        done += n
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": done},
                   checkpoint_path)

        # The test score is printed to watch progress only: there is no validation set,
        # so the final model is reported, never the checkpoint with the best test score
        scores = evaluate(model, test_tracks, device, SILENCE_CLASS)
        print(f"fold {fold}, epoch {done}/{epochs}: test {scores}")

    results = evaluate(model, test_tracks, device, SILENCE_CLASS)
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    return results


def main():
    parser = argparse.ArgumentParser(description="TabCNN on GuitarSet, 6-fold cross-validation")
    parser.add_argument("--folds", type=int, nargs="+", default=list(range(6)),
                        help="folds to run (default: all 6)")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--out", default=OUT_DIR)
    args = parser.parse_args()

    if not os.path.exists(SPLITS):
        write_6fold_player_splits(MANIFEST, SPLITS)
    with open(SPLITS) as f:
        splits = json.load(f)["folds"]

    metas = load_manifest(MANIFEST)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = os.path.join(args.out, f"epochs-{args.epochs}")
    print(f"device: {device}, output: {run_dir}")

    fold_results = {}
    for fold in args.folds:
        fold_results[fold] = run_fold(fold, splits[str(fold)], metas, args.epochs, run_dir, device)
        print(f"fold {fold} result: {fold_results[fold]}")

    # Average over folds (each fold counts the same, as in amt-tools)
    average = {key: float(np.mean([r[key] for r in fold_results.values()]))
               for key in next(iter(fold_results.values()))}
    print(f"average over folds {args.folds}: {average}")

    with open(os.path.join(run_dir, "results.json"), "w") as f:
        json.dump({"folds": fold_results, "average": average}, f, indent=2)


if __name__ == "__main__":
    main()
