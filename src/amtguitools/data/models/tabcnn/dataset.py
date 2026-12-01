# get a window of 200 items of cqt
#   pick a random start between 0 and T-200
#   slice from start to start + 200
# get the correspective window of the labels (?)
# build 9 frame windows
#   
import numpy as np
from amtguitools.data import framing, features
from amtguitools.data.schema import load_notes
from torch.utils.data import Dataset 

seed = 42
rng = np.random.default_rng(seed)

NUM_FRAMES = 200
WINDOW_SIZE = 9
SILENCE_CLASS = framing.TABCNN_N_FRETS + 1


def slice_cqt_labels(meta, num_frames = NUM_FRAMES ):
    cqt = features.compute_cqt(meta.audio_path)
    len_cqt = (cqt.shape[1])
    notes = load_notes(meta.notes_path)
    
    if len_cqt>=num_frames: 
        start = rng.integers(0, len_cqt-num_frames+1)
        tabs = framing.notes_to_tabs(notes, len_cqt)
    else:
        raise Exception("Track is not long enough. Every track must be at least num_frames * Hopsize long")
    cqt_slice = cqt[:,start:start+num_frames]
    tabs_slice = tabs[:,start:start+num_frames]
    labels = np.where(tabs_slice == -1, SILENCE_CLASS, tabs_slice)

    return cqt_slice, labels

def sliding_window(cqt_slices, labels, window_size=WINDOW_SIZE):
    """
    Build one (1, 192, window_size) window centred on each frame of the slice.
    Returns windows (N, 1, 192, window_size) and labels (N, 6), so windows[t] and labels[t] match.
    """
    pad = window_size // 2
    padded = np.pad(cqt_slices, ((0, 0), (pad, pad)))   # zeros = silence
    n_frames = cqt_slices.shape[1]

    windows = []
    for t in range(n_frames):
        windows.append(padded[:, t:t + window_size])
    windows = np.stack(windows)

    return windows[:, np.newaxis], labels.T

class TABCNN_dataset(Dataset):
    def __init__(self, meta, num_frames = 200, window_size = 9):
        self.meta = meta
        self.num_frames = num_frames
        self.window_size = window_size
    

    def __len__(self):
        return self.meta.shape()[0]
    
    def __getitem__(self, track_id):
        cqt_slice, labels = slice_cqt_labels(self.meta, self.num_frames)
        window, labels = sliding_window(cqt_slice, labels, self.window_size) 
        return window, labels

