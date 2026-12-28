import numpy as np
import torch

from amtguitools.data.schema import STANDARD_TUNING


def precision_recall_f1(correct, n_predicted, n_reference):
    """Precision, recall and F1 from three counts. Nothing predicted (or nothing to find) counts as 0."""
    precision = correct / n_predicted if n_predicted else 0.0
    recall = correct / n_reference if n_reference else 0.0
    f1 = 2 * precision * recall / (precision + recall) if correct else 0.0
    return float(precision), float(recall), float(f1)


def tablature_to_multipitch(tab, silence, tuning=STANDARD_TUNING):
    """
    Which pitches sound in each frame, whatever string plays them.

    tab     : (T, strings) array of classes, where class f (below silence) is fret f
    Returns : (T, pitches) boolean array; column 0 is the lowest open string (MIDI 40 in
              standard tuning). The same pitch played on two strings counts once.
    """
    tuning = np.asarray(tuning)
    lowest = tuning.min()
    n_pitches = tuning.max() + silence - lowest  # up to the highest fret (silence - 1) of the highest string

    frames, strings = np.nonzero(tab != silence)  # every played (frame, string) cell
    pitches = tuning[strings] + tab[frames, strings]  # MIDI pitch = open string + fret

    multipitch = np.zeros((len(tab), n_pitches), dtype=bool)
    multipitch[frames, pitches - lowest] = True
    return multipitch


def tablature_metrics(pred, ref, silence, tuning=STANDARD_TUNING):
    """
    Metrics of one track, counting only played notes (not silence):
        tab_* : right string and right fret
        mp_*  : right pitch, on any string (multipitch)
        tdr   : of the right pitches, the fraction that is also on the right string

    pred, ref : (T, strings) arrays with one class per frame and string
    silence   : the class that means "string not played"
    tuning    : MIDI pitch of each open string, in the same order as the columns
    """
    # Tablature
    played_pred = (pred != silence)     ## mask to ignore silences
    played_ref = (ref != silence)
    correct_tab = (played_ref & (pred == ref)).sum()  # right string, right fret (the right pitch on the wrong string counts as wrong)
    tab_p, tab_r, tab_f1 = precision_recall_f1(correct_tab, played_pred.sum(), played_ref.sum())

    # Multipitch: the same counts on pitches, with the strings forgotten
    mp_pred = tablature_to_multipitch(pred, silence, tuning)
    mp_ref = tablature_to_multipitch(ref, silence, tuning)
    correct_mp = (mp_pred & mp_ref).sum()
    mp_p, mp_r, mp_f1 = precision_recall_f1(correct_mp, mp_pred.sum(), mp_ref.sum())

    # Tablature disambiguation rate
    tdr = correct_tab / correct_mp if correct_mp else 0.0

    return {
        "tab_precision": tab_p, "tab_recall": tab_r, "tab_f1": tab_f1,
        "mp_precision": mp_p, "mp_recall": mp_r, "mp_f1": mp_f1,
        "tdr": float(tdr),
    }


def evaluate(model, tracks, device, silence, tuning=STANDARD_TUNING):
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
            results.append(tablature_metrics(pred, labels, silence, tuning))

    return {key: float(np.mean([r[key] for r in results])) for key in results[0]}
