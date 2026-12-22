"""Compression INN lossless pour les tenseurs du projet IRM.

Le modèle et le DataLoader sont fournis par le notebook/projet :
    from inn_compression import compress_loader
    compress_loader(model_new, test_loader, device, 'inn_dataset.zip')

Le ZIP contient A_encoded et residual en fichiers NPY par batch, avec un
manifest JSON (formes, types et nombre d'images). Le résidu est conservé
sans conversion destructive : on ne le réduit en int32 que si c'est exact.
"""
from __future__ import annotations
import io, json, zipfile
from pathlib import Path
import numpy as np
import torch


def _to_numpy(t):
    return t.detach().cpu().contiguous().numpy()


def compress_loader(model, loader, device, output_path, *, compresslevel=9):
    model.eval()
    manifest = {"format": "IRM-INN-ZIP-v1", "batches": [], "images": 0}
    total_original = 0
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=compresslevel, allowZip64=True) as zf:
        for batch_idx, batch in enumerate(loader):
            x = batch.to(device)
            with torch.no_grad():
                A_encoded, residual = model.encode(x)
            # Le notebook a vérifié residual int64 -> int32 -> int64 sans perte.
            # On applique cette réduction seulement si elle est effectivement exacte.
            residual_to_store = residual.to(torch.int32)
            if not torch.equal(residual, residual_to_store.to(residual.dtype)):
                residual_to_store = residual
            arrays = {"A_encoded": _to_numpy(A_encoded),
                      "residual": _to_numpy(residual_to_store)}
            entry = {"batch": batch_idx, "images": int(x.shape[0]),
                     "input_shape": list(x.shape), "input_dtype": str(x.detach().cpu().numpy().dtype),
                     "arrays": {}}
            for name, arr in arrays.items():
                bio = io.BytesIO(); np.save(bio, arr, allow_pickle=False)
                member = f"batch_{batch_idx:06d}/{name}.npy"
                zf.writestr(member, bio.getvalue())
                entry["arrays"][name] = {"member": member, "shape": list(arr.shape), "dtype": str(arr.dtype)}
            manifest["batches"].append(entry)
            manifest["images"] += int(x.shape[0])
            total_original += x.numel() * x.element_size()
            if (batch_idx + 1) % 100 == 0:
                print(f"{batch_idx + 1} batches compressés")
        manifest["original_tensor_bytes"] = total_original
        zf.writestr("manifest.json", json.dumps(manifest, indent=2))
    compressed = Path(output_path).stat().st_size
    print("Images :", manifest["images"])
    print("Taille originale des tenseurs :", total_original, "octets")
    print("Archive ZIP :", compressed, "octets")
    print("Facteur :", round(total_original / compressed, 4) if compressed else 0)
    print("Réduction :", round((1-compressed/total_original)*100, 2) if total_original else 0, "%")
    return manifest


if __name__ == "__main__":
    print("Ce module s'utilise depuis le notebook avec model_new, test_loader et device.")
