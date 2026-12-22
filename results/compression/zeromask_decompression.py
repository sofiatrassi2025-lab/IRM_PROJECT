"""Décompression exacte du format ZeroMaskCNN produit par zeromask_compression.py."""
import json, zlib, zipfile
import numpy as np
import torch
import torch.nn.functional as F


def _decode_payload(header, payload, device):
    a0 = 0; a1 = header["A_bytes"]
    c0 = a1; c1 = c0 + header["correction_bytes"]
    A = np.frombuffer(payload[a0:a1], dtype=np.float32).reshape(header["A_shape"]).copy()
    correction = np.unpackbits(np.frombuffer(payload[c0:c1], dtype=np.uint8))
    correction = correction[:header["mask_bits"]].reshape(header["mask_shape"]).astype(bool)
    # Le CNN doit être recalculé sur A, donc cette fonction complète reçoit zero_model.
    return A, correction


def decompress_loader(zero_model, archive_path, device):
    zero_model.eval(); outputs = []
    with zipfile.ZipFile(archive_path, "r") as zf:
        manifest = json.loads(zf.read("manifest.json"))
        if manifest.get("format") != "IRM-ZEROMASK-ZLIB-v1":
            raise ValueError("Format d'archive ZeroMask inconnu")
        for h in manifest["batches"]:
            payload = zlib.decompress(zf.read(h["member"]))
            A_np, correction = _decode_payload(h, payload, device)
            A = torch.from_numpy(A_np).to(device)
            with torch.no_grad():
                predicted = (zero_model(A) >= 0).detach().cpu().numpy().astype(bool)
            recovered_mask = predicted ^ correction
            values_offset = h["A_bytes"] + h["correction_bytes"]
            values = np.frombuffer(payload[values_offset:], dtype=np.float32)
            if values.size != h["nonzero_count"]:
                raise ValueError("Nombre de valeurs B non nulles incohérent")
            B = np.zeros(h["B_shape"], dtype=np.float32)
            B[~recovered_mask] = values
            combined = torch.from_numpy(np.concatenate([A_np, B], axis=1)).to(device)
            restored = F.pixel_shuffle(F.pixel_shuffle(combined, 2), 2)
            outputs.append(restored)
    return outputs


def verify_batches(original_batches, reconstructed_batches):
    if len(original_batches) != len(reconstructed_batches):
        raise AssertionError("Nombre de batches différent")
    total_images = total_different_values = 0
    for original, restored in zip(original_batches, reconstructed_batches):
        a = original.detach().cpu().contiguous().numpy()
        b = restored.detach().cpu().contiguous().numpy()
        if a.shape != b.shape:
            raise AssertionError(f"Dimensions différentes : {a.shape} / {b.shape}")
        # Comparaison des motifs binaires float32, comme dans le notebook.
        different = np.count_nonzero(a.view(np.uint32) != b.view(np.uint32))
        total_different_values += int(different)
        total_images += a.shape[0]
    print("Images vérifiées :", total_images)
    print("Valeurs différentes bit à bit :", total_different_values)
    print("Reconstruction sans perte :", total_different_values == 0)
    return total_different_values == 0
