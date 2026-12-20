
import io
import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================================================
# 1. Parametres de l'architecture
# =========================================================

IMAGE_SIZE = 128
INPUT_CHANNELS = 1
LATENT_CHANNELS = 16
GROUP_CHANNELS = 8
STE_SCALE = 2**16


# =========================================================
# 2. Conversion exacte float32 <-> bits
# =========================================================

def float_to_bits(x):
    if x.dtype != torch.float32:
        raise TypeError("L'entree doit etre en float32.")

    return (
        x.contiguous()
        .view(torch.int32)
        .to(torch.int64)
        & 0xFFFFFFFF
    )


def bits_to_float(x):
    bits = (x & 0xFFFFFFFF).to(torch.int32)
    return bits.contiguous().view(torch.float32)


# =========================================================
# 3. Straight-Through Estimator
# =========================================================

def ste_quantize(x):
    # Quantification au passage avant avec gradient identite
    quantized = torch.round(x * STE_SCALE) / STE_SCALE
    return x + (quantized - x).detach()


# =========================================================
# 4. IntegerPredictor
# =========================================================

class IntegerPredictor(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Conv2d(8, 32, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv2d(32, 8, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, A):
        # Calcul CNN en float32
        prediction = self.network(A)

        # Sortie quantifiee avec STE
        return ste_quantize(prediction)


# =========================================================
# 5. PredictiveIntegerCoupling
# =========================================================

class PredictiveIntegerCoupling(nn.Module):

    def __init__(self):
        super().__init__()
        self.predictor = IntegerPredictor()

    def forward(self, A, B):
        # Chemin d'entrainement
        prediction = self.predictor(A)
        return prediction, B

    @torch.no_grad()
    def encode(self, A, B):
        # Prediction identique a celle utilisee au decodage
        prediction = self.predictor(A)

        prediction_bits = float_to_bits(prediction)
        B_bits = float_to_bits(B)

        # Residuel reversible par XOR
        residual = torch.bitwise_xor(
            B_bits,
            prediction_bits
        )

        return A.contiguous(), residual

    @torch.no_grad()
    def decode(self, A_encoded, residual):
        prediction = self.predictor(A_encoded)

        prediction_bits = float_to_bits(prediction)

        B_bits = torch.bitwise_xor(
            residual,
            prediction_bits
        )

        B_reconstructed = bits_to_float(B_bits)

        return A_encoded, B_reconstructed


# =========================================================
# 6. Architecture complete
# =========================================================

class LosslessINNAutoencoder(nn.Module):

    def __init__(self):
        super().__init__()

        self.pixel_unshuffle = nn.PixelUnshuffle(2)
        self.pixel_shuffle = nn.PixelShuffle(2)

        self.coupling = PredictiveIntegerCoupling()

    def _validate_input(self, x):
        if x.ndim != 4:
            raise ValueError("Format attendu : (B, 1, 128, 128).")

        if x.shape[1:] != (1, 128, 128):
            raise ValueError("Dimensions attendues : (B, 1, 128, 128).")

        if x.dtype != torch.float32:
            raise TypeError("Les images doivent etre en float32.")

    def _split(self, x):
        self._validate_input(x)

        # Deux transformations PixelUnshuffle
        x = self.pixel_unshuffle(x)
        x = self.pixel_unshuffle(x)

        # Separation en deux groupes de 8 canaux
        A, B = torch.chunk(x, 2, dim=1)

        return A, B

    def forward(self, x):
        # Interface utilisee pendant l'entrainement
        A, B = self._split(x)

        prediction, target = self.coupling(A, B)

        return prediction, target

    @torch.no_grad()
    def encode(self, x):
        # Encodage sans perte
        self._validate_input(x)

        A, B = self._split(x)

        A_encoded, residual = self.coupling.encode(A, B)

        return A_encoded, residual

    @torch.no_grad()
    def decode(self, A_encoded, residual):
        # Decodage exact
        A, B = self.coupling.decode(A_encoded, residual)

        x = torch.cat((A, B), dim=1)

        # Inversion des deux PixelUnshuffle
        x = self.pixel_shuffle(x)
        x = self.pixel_shuffle(x)

        return x

    def prediction_loss(self, x):
        prediction, target = self.forward(x)
        return F.mse_loss(prediction, target)


# =========================================================
# 7. Tests de l'architecture
# =========================================================

def run_architecture_tests(model, sample):

    device = next(model.parameters()).device
    sample = sample.to(device=device, dtype=torch.float32)

    print("Dimensions :", tuple(sample.shape))
    print("Type :", sample.dtype)

    # -----------------------------------------
    # Test 1 : dimensions de la prediction
    # -----------------------------------------

    model.train()

    prediction, target = model(sample)

    print("\nPrediction :", tuple(prediction.shape))
    print("Target :", tuple(target.shape))

    # -----------------------------------------
    # Test 2 : retropropagation et mise a jour
    # -----------------------------------------

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-4
    )

    optimizer.zero_grad(set_to_none=True)

    loss = F.mse_loss(prediction, target)
    loss.backward()

    gradients = [
        p.grad for p in model.parameters()
        if p.grad is not None
    ]

    gradients_non_null = any(
        torch.count_nonzero(g).item() > 0
        for g in gradients
    )

    weights_before = [
        p.detach().clone()
        for p in model.parameters()
    ]

    optimizer.step()

    weights_changed = any(
        not torch.equal(before, after.detach())
        for before, after in zip(
            weights_before, model.parameters()
        )
    )

    print("\nLoss :", loss.item())
    print("Gradients non nuls :", gradients_non_null)
    print("Poids modifies :", weights_changed)

    # -----------------------------------------
    # Test 3 : reconstruction exacte
    # -----------------------------------------

    model.eval()

    A_encoded, residual = model.encode(sample)
    reconstructed = model.decode(A_encoded, residual)

    exact = torch.equal(
        float_to_bits(sample),
        float_to_bits(reconstructed)
    )

    print("\nReconstruction exacte :", exact)

    # -----------------------------------------
    # Test 4 : sauvegarde et rechargement
    # -----------------------------------------

    buffer = io.BytesIO()

    torch.save(model.state_dict(), buffer)
    buffer.seek(0)

    reloaded_model = LosslessINNAutoencoder().to(device)

    state = torch.load(
        buffer,
        map_location=device,
        weights_only=True
    )

    reloaded_model.load_state_dict(state)
    reloaded_model.eval()

    A_encoded_2, residual_2 = reloaded_model.encode(sample)
    reconstructed_2 = reloaded_model.decode(
        A_encoded_2,
        residual_2
    )

    exact_after_reload = torch.equal(
        float_to_bits(sample),
        float_to_bits(reconstructed_2)
    )

    print("Exact apres rechargement :", exact_after_reload)

    # -----------------------------------------
    # Bilan
    # -----------------------------------------

    return {
        "gradients_non_null": gradients_non_null,
        "weights_changed": weights_changed,
        "exact_reconstruction": exact,
        "exact_after_reload": exact_after_reload
    }
