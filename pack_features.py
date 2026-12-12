import shutil
from pathlib import Path
import numpy as np

TARGET_CLASSES = [
    "notehead_black",
    "notehead_half",
    "clef_g",
    "clef_f",
    "rest_quarter",
    "rest_8th",
    "rest_whole",
]

src_dir = Path("data/features_1d_2d")
tmp_dir = Path("data/features_colab_tmp")
tmp_dir.mkdir(parents=True, exist_ok=True)

for split in ["train", "val", "test"]:
    X_1d = np.load(src_dir / f"X_1d_{split}.npy").astype(np.float32)
    X_2d = np.load(src_dir / f"X_2d_{split}.npy")
    y = np.load(src_dir / f"y_{split}.npy").astype(np.int64)

    # Convertir X_2d a uint8 (0..255) para reducir 4x el tamaño y consumo de RAM
    if X_2d.dtype != np.uint8:
        X_2d = np.clip(np.round(X_2d * 255.0), 0, 255).astype(np.uint8)

    np.save(tmp_dir / f"X_1d_{split}.npy", X_1d)
    np.save(tmp_dir / f"X_2d_{split}.npy", X_2d)
    np.save(tmp_dir / f"y_{split}.npy", y)

    counts = {TARGET_CLASSES[i]: int(np.sum(y == i)) for i in range(len(TARGET_CLASSES))}
    print(f"[{split:5s}] Total: {len(y):6d} | Clases: {counts}")

zip_path = shutil.make_archive("data/features_colab", "zip", tmp_dir)
shutil.rmtree(tmp_dir)
print(f"\nZIP liviano listo para subir a Colab: {zip_path}")