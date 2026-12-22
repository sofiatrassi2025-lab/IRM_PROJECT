"""Décompression et reconstruction INN depuis l'archive créée par inn_compression.py."""
import io, json, zipfile
import numpy as np
import torch


def decompress_loader(model, archive_path, device, *, output_dtype=None):
    """Retourne une liste de tenseurs reconstruits, un tenseur par batch.

    Le même modèle/checkpoint qu'à la compression est indispensable, car decode()
    recalcule la prédiction du réseau.
    """
    model.eval(); reconstructed_batches = []
    with zipfile.ZipFile(archive_path, "r") as zf:
        manifest = json.loads(zf.read("manifest.json"))
        if manifest.get("format") != "IRM-INN-ZIP-v1":
            raise ValueError("Format d'archive INN inconnu")
        for entry in manifest["batches"]:
            arrays = {}
            for name in ("A_encoded", "residual"):
                meta = entry["arrays"][name]
                arrays[name] = np.load(io.BytesIO(zf.read(meta["member"])), allow_pickle=False)
            A = torch.from_numpy(arrays["A_encoded"].copy()).to(device)
            R = torch.from_numpy(arrays["residual"].copy()).to(device)
            with torch.no_grad():
                restored = model.decode(A, R.to(torch.int64))
            if output_dtype is not None:
                restored = restored.to(output_dtype)
            reconstructed_batches.append(restored)
    return reconstructed_batches


def verify_batches(original_batches, reconstructed_batches):
    if len(original_batches) != len(reconstructed_batches):
        raise AssertionError("Nombre de batches différent")
    images = different = 0
    for original, restored in zip(original_batches, reconstructed_batches):
        original = original.detach().cpu(); restored = restored.detach().cpu()
        if original.shape != restored.shape:
            raise AssertionError(f"Dimensions différentes : {original.shape} / {restored.shape}")
        images += original.shape[0]
        different += torch.count_nonzero(original != restored).item()
    print("Images vérifiées :", images)
    print("Valeurs différentes :", different)
    print("Reconstruction strictement identique :", different == 0)
    return different == 0
