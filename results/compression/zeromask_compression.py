"""Compression ZeroMaskCNN conforme aux cellules de compression du notebook.

Le modèle prédit les zéros de B. On stocke A, le XOR entre masque réel et
masque prédit (packbits), puis les valeurs float32 de B réellement non nulles.
Chaque batch possède un petit en-tête JSON dans l'archive afin de rendre
possible la décompression indépendante.
"""
import io, json, struct, zlib, zipfile
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F


def _encode_batch(images, zero_model, device):
    x = images.to(device)
    transformed = F.pixel_unshuffle(F.pixel_unshuffle(x, 2), 2)
    A, B = torch.chunk(transformed, 2, dim=1)
    predicted_mask = zero_model(A) >= 0
    true_mask = B.contiguous().view(torch.int32) == 0
    A_np = A.detach().cpu().contiguous().numpy().astype(np.float32, copy=False)
    B_np = B.detach().cpu().contiguous().numpy().astype(np.float32, copy=False)
    pred_np = predicted_mask.detach().cpu().numpy().astype(bool, copy=False)
    true_np = true_mask.detach().cpu().numpy().astype(bool, copy=False)
    correction = true_np ^ pred_np
    nonzero_values = B_np[~true_np]  # masque réel : version corrigée du notebook
    packed_correction = np.packbits(correction.reshape(-1))
    payload = A_np.tobytes() + packed_correction.tobytes() + nonzero_values.tobytes()
    header = {"input_shape": list(x.shape), "A_shape": list(A_np.shape),
              "B_shape": list(B_np.shape), "A_dtype": "float32",
              "values_dtype": "float32", "mask_shape": list(true_np.shape),
              "mask_bits": int(true_np.size), "A_bytes": int(A_np.nbytes),
              "correction_bytes": int(packed_correction.nbytes),
              "nonzero_count": int(nonzero_values.size),
              "original_tensor_bytes": int(x.numel() * x.element_size())}
    return header, payload


def compress_loader(zero_model, loader, device, output_path, *, level=9):
    zero_model.eval(); total_original = total_compressed = total_images = 0
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_STORED,
                         allowZip64=True) as zf:
        manifest = {"format": "IRM-ZEROMASK-ZLIB-v1", "batches": []}
        with torch.no_grad():
            for idx, images in enumerate(loader):
                header, payload = _encode_batch(images, zero_model, device)
                compressed = zlib.compress(payload, level=level)
                stem = f"batch_{idx:06d}"
                zf.writestr(stem + ".zlib", compressed)
                header["member"] = stem + ".zlib"
                header["compressed_bytes"] = len(compressed)
                manifest["batches"].append(header)
                total_original += header["original_tensor_bytes"]
                total_compressed += len(compressed)
                total_images += images.shape[0]
                if (idx + 1) % 100 == 0:
                    print(f"{idx+1} batches compressés")
        manifest["images"] = int(total_images)
        manifest["original_tensor_bytes"] = int(total_original)
        zf.writestr("manifest.json", json.dumps(manifest, indent=2))
    archive_size = Path(output_path).stat().st_size
    print("Images :", total_images)
    print("Taille originale des tenseurs :", total_original, "octets")
    print("Données zlib :", total_compressed, "octets")
    print("Archive complète :", archive_size, "octets")
    print("Gain sur données :", round((1-total_compressed/total_original)*100, 2), "%")
    return manifest


def compress_batch(images, zero_model, device, level=9):
    """Version en mémoire, utile pour reproduire le test d'un seul batch."""
    zero_model.eval()
    with torch.no_grad():
        header, payload = _encode_batch(images, zero_model, device)
    return header, zlib.compress(payload, level=level)
