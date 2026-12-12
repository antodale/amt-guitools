import numpy as np
import torch


def tablature_metrics(pred, ref, silence):
    """
    Precision, recall and F1 of one track, counting only played notes (not silence).

    pred, ref : (T, strings) arrays with one class per frame and string
    silence   : the class that means "string not played"
    """
    played_pred = pred != silence
    played_ref = ref != silence
    correct = (played_ref & (pred == ref)).sum()  # right string, right fret

    # Nothing played (or nothing to find) counts as 0, as in amt-tools
    precision = correct / played_pred.sum() if played_pred.any() else 0.0
    recall = correct / played_ref.sum() if played_ref.any() else 0.0
    f1 = 2 * precision * recall / (precision + recall) if correct else 0.0

    return {"precision": float(precision), "recall": float(recall), "f1": float(f1)}


def evaluate(model, tracks, device, silence):
    """
    Average metrics over whole tracks (each track counts the same, as in amt-tools).

    tracks : list of (windows, labels) NumPy pairs, one per track, without a batch axis,
             e.g. windows (T, 1, 192, 9) and labels (T, 6) for TabCNN
    The model must take (1, T, ...) and return scores (1, T, strings, classes).
    """
    model.eval()  # dropout off; train() switches it back on at the next epoch
    results = []

    with torch.no_grad():  # no backward pass, so don't keep what it would need
        for windows, labels in tracks:
            x = torch.from_numpy(windows).unsqueeze(0).to(device)  # add the batch axis
            pred = model(x).argmax(dim=-1)[0].cpu().numpy()       # (T, strings): best class
            results.append(tablature_metrics(pred, labels, silence))

    return {key: float(np.mean([r[key] for r in results])) for key in results[0]}
