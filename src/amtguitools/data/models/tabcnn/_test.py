import os, time
from amtguitools.data.features import load_or_compute
from amtguitools.data.schema import load_manifest

CACHE_DIR = "data/features/guitarset"
metas = load_manifest("data/canon/guitarset/manifest.csv")

for run in (1, 2):
    start = time.time()
    for meta in metas:
        cqt = load_or_compute(meta.audio_path, CACHE_DIR)
        assert cqt.shape[0] == 192, meta.track_id
    print(f"run {run}: {time.time() - start:.1f}s")

files = os.listdir(os.path.join(CACHE_DIR, "cqt_22050_512_192"))
assert len(files) == len(metas), f"{len(files)} files for {len(metas)} tracks"
print("OK")