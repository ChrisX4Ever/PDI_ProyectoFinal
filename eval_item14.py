import copy
import json
import random
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, TensorDataset

from classical import binarize_score, crop_staves, detect_staves, imread_unicode
from prepare_ds2 import (
    CLASS_MAP,
    TARGET_CLASSES,
    extract_1d_features,
    extract_2d_patch,
)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
FEAT_DIR = DATA_DIR / "features_1d_2d"
OUT_DIR = BASE_DIR / "outputs" / "item14"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NUM_CLASSES = len(TARGET_CLASSES)


class MLP1D(nn.Module):
    def __init__(self, in_features: int = 12, num_classes: int = 7):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.20),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class CNN2D(nn.Module):
    def __init__(self, num_classes: int = 7):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.30),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def find_ckpt(filename: str) -> Path:
    matches = sorted(DATA_DIR.rglob(filename)) or sorted(BASE_DIR.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"No se encontró {filename} dentro de {BASE_DIR}")
    return matches[0]


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "n_errors": int(np.sum(y_true != y_pred)),
        "n_total": int(len(y_true)),
    }


def predict_mlp(model: nn.Module, X_raw: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    X_clean = np.nan_to_num(X_raw, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    X_norm = (X_clean - mean) / std
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X_norm), 512):
            xb = torch.from_numpy(X_norm[i : i + 512])
            preds.append(model(xb).argmax(dim=1).numpy())
    return np.concatenate(preds)


def predict_cnn(model: nn.Module, X_2d: np.ndarray) -> np.ndarray:
    model.eval()
    preds = []
    scale = 255.0 if X_2d.dtype == np.uint8 or X_2d.max() > 1.5 else 1.0
    with torch.no_grad():
        for i in range(0, len(X_2d), 256):
            xb = torch.from_numpy(X_2d[i : i + 256].astype(np.float32) / scale).unsqueeze(1)
            preds.append(model(xb).argmax(dim=1).numpy())
    return np.concatenate(preds)


def train_mlp_ablation_5_features():
    """Experimento 1: Entrena MLP 1D usando solo los 5 descriptores geométricos (sin Hu)."""
    print("\n[Experimento 1] Entrenando MLP 1D con solo 5 descriptores geométricos (sin Momentos de Hu)...")
    X_tr = np.nan_to_num(np.load(FEAT_DIR / "X_1d_train.npy")[:, :5], nan=0.0, posinf=0.0, neginf=0.0)
    X_va = np.nan_to_num(np.load(FEAT_DIR / "X_1d_val.npy")[:, :5], nan=0.0, posinf=0.0, neginf=0.0)
    X_te = np.nan_to_num(np.load(FEAT_DIR / "X_1d_test.npy")[:, :5], nan=0.0, posinf=0.0, neginf=0.0)
    y_tr = np.load(FEAT_DIR / "y_train.npy").astype(np.int64)
    y_va = np.load(FEAT_DIR / "y_val.npy").astype(np.int64)
    y_te = np.load(FEAT_DIR / "y_test.npy").astype(np.int64)

    mean = X_tr.mean(axis=0)
    std = np.where(X_tr.std(axis=0) < 1e-8, 1.0, X_tr.std(axis=0))

    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(((X_tr - mean) / std).astype(np.float32)), torch.from_numpy(y_tr)),
        batch_size=256,
        shuffle=True,
    )
    va_X = torch.from_numpy(((X_va - mean) / std).astype(np.float32))
    va_y = torch.from_numpy(y_va)

    counts = np.maximum(np.bincount(y_tr, minlength=NUM_CLASSES).astype(np.float64), 1.0)
    w = (counts.sum() / (NUM_CLASSES * counts)) ** 0.5
    w = torch.tensor(w / w.mean(), dtype=torch.float32)

    model = MLP1D(in_features=5, num_classes=NUM_CLASSES)
    criterion = nn.CrossEntropyLoss(weight=w)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    best_loss, best_state, wait = float("inf"), copy.deepcopy(model.state_dict()), 0
    for epoch in range(1, 36):
        model.train()
        for xb, yb in tr_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(criterion(model(va_X), va_y).item())
        scheduler.step(val_loss)

        if val_loss < best_loss - 1e-4:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= 6:
                print(f"  Early stopping en época {epoch} (val_loss={best_loss:.4f})")
                break

    model.load_state_dict(best_state)
    y_pred = predict_mlp(model, X_te, mean, std)
    return compute_metrics(y_te, y_pred)


def extract_raw_test_set(max_pages: int = 240, seed: int = 42):
    """
    Extrae el mismo conjunto test (24 páginas) SIN remoción morfológica del pentagrama
    para evaluar directamente el impacto del preprocesamiento clásico (Experimento 2).
    """
    print("\n[Experimento 2] Extrayendo conjunto test SIN remoción de pentagrama (raw)...")
    ds_dir = DATA_DIR / "ds2_dense"
    json_path = ds_dir / "deepscores_train.json"
    images_dir = ds_dir / "images"

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    ann_sets = data.get("annotation_sets", ["deepscores"])
    ds_idx = ann_sets.index("deepscores") if "deepscores" in ann_sets else 0

    raw_cats = data["categories"]
    id_to_name = (
        {str(k): v["name"] for k, v in raw_cats.items()}
        if isinstance(raw_cats, dict)
        else {str(c["id"]): c["name"] for c in raw_cats}
    )
    class_to_id = {name: i for i, name in enumerate(TARGET_CLASSES)}

    raw_anns = data.get("annotations") or data.get("anns")
    anns_iter = raw_anns.values() if isinstance(raw_anns, dict) else raw_anns
    anns_by_img = defaultdict(list)

    for ann in anns_iter:
        cid = ann.get("cat_id", ann.get("category_id"))
        if isinstance(cid, list):
            cid = cid[ds_idx]
        if cid is None:
            continue
        mapped = CLASS_MAP.get(id_to_name.get(str(cid)))
        if mapped is not None:
            anns_by_img[str(ann["img_id"])].append((class_to_id[mapped], ann["a_bbox"]))

    valid_images = [img for img in data["images"] if str(img["id"]) in anns_by_img]
    rng = random.Random(seed)
    rng.shuffle(valid_images)
    selected = valid_images[:max_pages]

    n_train = int(0.70 * len(selected))
    n_val = int(0.20 * len(selected))
    test_pages = selected[n_train + n_val :]

    X_1d_raw, X_2d_raw, y_raw = [], [], []
    for img_info in test_pages:
        img_file = images_dir / img_info["filename"]
        if not img_file.exists():
            continue
        img_bgr = imread_unicode(img_file)
        binary = binarize_score(img_bgr)
        staves = detect_staves(binary)
        if not staves:
            continue

        # Sin remove_staff_lines: se conservan las líneas horizontales
        staff_crops = crop_staves(binary, staves)
        page_boxes = anns_by_img[str(img_info["id"])]

        for sc in staff_crops:
            y_off, y_bot = sc["y_offset"], sc["y_bottom"]
            crop_bin = sc["image"]
            for cls_id, (x1, y1, x2, y2) in page_boxes:
                cy = 0.5 * (y1 + y2)
                if y_off <= cy <= y_bot:
                    bbox = (
                        int(round(x1)),
                        int(round(y1 - y_off)),
                        int(round(x2)),
                        int(round(y2 - y_off)),
                    )
                    if (bbox[2] - bbox[0]) >= 4 and (bbox[3] - bbox[1]) >= 4:
                        X_1d_raw.append(extract_1d_features(crop_bin, bbox, sc["local_lines"], sc["d_line"]))
                        X_2d_raw.append(extract_2d_patch(crop_bin, bbox, size=64))
                        y_raw.append(cls_id)

    return np.stack(X_1d_raw), np.stack(X_2d_raw), np.array(y_raw, dtype=np.int64)


def save_qualitative_grid(
    X_2d: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str,
    save_path: Path,
    max_per_row: int = 5,
):
    """Guarda fila superior con aciertos representativos y fila inferior con errores reales."""
    correct_idx = np.where(y_true == y_pred)[0]
    error_idx = np.where(y_true != y_pred)[0]

    # Seleccionar aciertos variados de distintas clases
    chosen_ok = []
    for c in range(NUM_CLASSES):
        c_idx = correct_idx[y_true[correct_idx] == c]
        if len(c_idx) > 0:
            chosen_ok.append(int(c_idx[0]))
        if len(chosen_ok) == max_per_row:
            break

    chosen_err = [int(i) for i in error_idx[:max_per_row]]
    ncols = max(len(chosen_ok), len(chosen_err), 1)
    nrows = 2 if chosen_err else 1

    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 2.8 * nrows))
    if nrows == 1:
        axes = np.expand_dims(axes, axis=0)
    if ncols == 1:
        axes = np.expand_dims(axes, axis=1)

    for col in range(ncols):
        ax = axes[0, col]
        ax.axis("off")
        if col < len(chosen_ok):
            idx = chosen_ok[col]
            ax.imshow(1.0 - (X_2d[idx] / (255.0 if X_2d.max() > 1.5 else 1.0)), cmap="gray", vmin=0, vmax=1)
            ax.set_title(f"OK: {TARGET_CLASSES[y_true[idx]]}", color="darkgreen", fontsize=8.5)

    if nrows == 2:
        for col in range(ncols):
            ax = axes[1, col]
            ax.axis("off")
            if col < len(chosen_err):
                idx = chosen_err[col]
                ax.imshow(1.0 - (X_2d[idx] / (255.0 if X_2d.max() > 1.5 else 1.0)), cmap="gray", vmin=0, vmax=1)
                ax.set_title(
                    f"Real: {TARGET_CLASSES[y_true[idx]]}\nPred: {TARGET_CLASSES[y_pred[idx]]}",
                    color="crimson",
                    fontsize=8,
                )

    fig.suptitle(title, fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def main():
    # Cargar modelos entrenados
    mlp_ckpt = torch.load(find_ckpt("mlp_1d_best.pt"), map_location="cpu", weights_only=False)
    mlp_model = MLP1D(mlp_ckpt["in_features"], mlp_ckpt["num_classes"])
    mlp_model.load_state_dict(mlp_ckpt["model_state_dict"])

    cnn_ckpt = torch.load(find_ckpt("cnn_2d_best.pt"), map_location="cpu", weights_only=False)
    cnn_model = CNN2D(cnn_ckpt["num_classes"])
    cnn_model.load_state_dict(cnn_ckpt["model_state_dict"])

    # Evaluación base (CON remoción morfológica)
    X_1d_test = np.load(FEAT_DIR / "X_1d_test.npy")
    X_2d_test = np.load(FEAT_DIR / "X_2d_test.npy")
    y_test = np.load(FEAT_DIR / "y_test.npy").astype(np.int64)

    pred_mlp_clean = predict_mlp(mlp_model, X_1d_test, mlp_ckpt["scaler_mean"], mlp_ckpt["scaler_std"])
    pred_cnn_clean = predict_cnn(cnn_model, X_2d_test)

    # Experimento 1: Ablación de descriptores en MLP 1D
    metrics_mlp_5feat = train_mlp_ablation_5_features()

    # Experimento 2: Test SIN remoción morfológica del pentagrama
    X_1d_raw, X_2d_raw, y_raw = extract_raw_test_set(max_pages=240, seed=42)
    pred_mlp_raw = predict_mlp(mlp_model, X_1d_raw, mlp_ckpt["scaler_mean"], mlp_ckpt["scaler_std"])
    pred_cnn_raw = predict_cnn(cnn_model, X_2d_raw)

    results = {
        "exp1_ablacion_descriptores_mlp": {
            "mlp_5_geometricos": metrics_mlp_5feat,
            "mlp_12_geom_mas_hu": compute_metrics(y_test, pred_mlp_clean),
        },
        "exp2_efecto_preprocesamiento_morfologico": {
            "mlp_1d_con_remocion": compute_metrics(y_test, pred_mlp_clean),
            "mlp_1d_sin_remocion": compute_metrics(y_raw, pred_mlp_raw),
            "cnn_2d_con_remocion": compute_metrics(y_test, pred_cnn_clean),
            "cnn_2d_sin_remocion": compute_metrics(y_raw, pred_cnn_raw),
        },
    }

    # Galerías para Análisis Cualitativo
    save_qualitative_grid(
        X_2d_test,
        y_test,
        pred_mlp_clean,
        "Análisis Cualitativo: Aciertos y Errores de MLP 1D (Test con remoción de pentagrama)",
        OUT_DIR / "cualitativo_mlp_clean.png",
    )
    save_qualitative_grid(
        X_2d_raw,
        y_raw,
        pred_cnn_raw,
        "Análisis Cualitativo: Efecto de omitir la remoción del pentagrama en CNN 2D",
        OUT_DIR / "cualitativo_cnn_sin_remocion.png",
    )

    out_json = OUT_DIR / "item14_experimentos.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n================ RESULTADOS ÍTEM 1.4 ================")
    print(json.dumps(results, indent=2))
    print(f"\nArchivos guardados en: {OUT_DIR}")


if __name__ == "__main__":
    main()