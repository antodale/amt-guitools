from amtguitools.shared.loss import cross_entropy_loss
from amtguitools.data.schema import load_manifest
from amtguitools.data.models.tabcnn.dataset import TABCNN_dataset
from amtguitools.models.tabcnn import TabCNN
from torch.utils.data import DataLoader
import torch.optim
from amtguitools.shared.train import train


CACHE_DIR = "data/features/guitarset"
MANIFEST = "data/canon/guitarset/manifest.csv"

metas = load_manifest(MANIFEST)[:10]
train_set = TABCNN_dataset(metas, CACHE_DIR)
model = TabCNN()
train_data = DataLoader(train_set, batch_size=30, shuffle=True)

windows, labels = next(iter(train_data))
print(windows.shape, labels.shape)

if torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

model.to(device)

optimizer = torch.optim.Adadelta(model.parameters(), lr = 1.0) # lr as in amt-tools

train(model, cross_entropy_loss, n_epochs = 200, train_data=train_data, optimizer = optimizer, device = device)




