import amtguitools.models.tabcnn
from amtguitools.shared import *
from amtguitools.data.schema import load_manifest
from amtguitools.data.models.tabcnn.dataset import TABCNN_dataset

CACHE_DIR = "data/features/guitarset"
MANIFEST = "data/canon/guitarset/manifest.csv"

metas = load_manifest(MANIFEST)[:10]
train_data = TABCNN_dataset(metas, CACHE_DIR)


# getting the splits
# create the dataloader
# create the model
# prepare the data for the specific model: compute the cqt
# call the model 
# create the optimizer (that effectively changes the weights)