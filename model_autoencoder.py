import torch
import torch.nn as nn


class Autoencoder(nn.Module):
    """
    CNN Autoencoder for 2D brain MRI compression.

    Input:  (B, 1, 128, 128), float32, values in [0, 1]
    Latent: (B, 128, 8, 8)
    Output: (B, 1, 128, 128), values in [0, 1]
    """

    def __init__(self):
        super().__init__()

        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 128, kernel_size=2, stride=2),
            nn.ReLU(),

            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),
            nn.ReLU(),

            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),
            nn.ReLU(),

            nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2),
            nn.ReLU(),

            nn.Conv2d(16, 1, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid()
        )

    def encode(self, x):
        """Compress an MRI image into a latent representation."""
        return self.encoder(x)

    def decode(self, z):
        """Reconstruct an MRI image from its latent representation."""
        return self.decoder(z)

    def forward(self, x):
        """Complete compression and reconstruction process."""
        z = self.encode(x)
        return self.decode(z)


# Reconstruction loss
criterion = nn.MSELoss()
