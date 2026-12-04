import torch.nn as nn

N_STRINGS = 6
N_CLASSES = 21      # frets 0..19 + silence
N_BINS = 192
WINDOW_SIZE = 9


class TabCNN(nn.Module):
    """
    TabCNN (Wiggins & Kim, 2019), as implemented in amt-tools.

    Input  : (B, T, 1, 192, 9) windows, one per frame
    Output : (B, T, 6, 21) raw scores (no softmax, F.cross_entropy applies it)
    """

    def __init__(self):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
        )

        # each 3x3 conv removes 2 rows and 2 columns, the pooling halves them
        conv_size = 64 * ((N_BINS - 6) // 2) * ((WINDOW_SIZE - 6) // 2)   # 5952

        self.dense = nn.Sequential(
            nn.Flatten(),
            nn.Linear(conv_size, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, N_STRINGS * N_CLASSES),
        )

    def forward(self, x):
        B, T = x.shape[:2]
        x = x.reshape(B * T, 1, N_BINS, WINDOW_SIZE)
        x = self.dense(self.conv(x))
        return x.reshape(B, T, N_STRINGS, N_CLASSES)


