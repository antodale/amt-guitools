"""
Quick check that framing.py and features.py run on one real track.

Run from the project root:
    .venv/bin/python -m amtguitools.data._test
"""

from amtguitools.data.features import compute_cqt
from amtguitools.data.framing import notes_to_multipitch, notes_to_tabs
from amtguitools.data.schema import load_manifest, load_notes

MANIFEST = "data/canon/guitarset/manifest.csv"

metas = load_manifest(MANIFEST)[:10]
# print(meta)

for meta in metas: 
    notes = load_notes(meta.notes_path)

    # features: the CQT gives the number of frames T
    cqt = compute_cqt(meta.audio_path)
    T = cqt.shape[1]
    print("cqt:", cqt.shape)                  # expected (192, T)

    # framing: targets with the same T
    tablature = notes_to_tabs(notes, T)
    multi_pitch = notes_to_multipitch(notes, T)
    print("tablature:", tablature.shape)      # expected (6, T)
    print("multi_pitch:", multi_pitch.shape)  # expected (44, T)

    assert cqt.shape == (192, T)
    assert tablature.shape == (6, T)
    assert multi_pitch.shape == (44, T)
    assert (tablature >= 0).any(), "tablature is all silent"
    assert multi_pitch.any(), "multi_pitch is all zeros"
    print("OK")
