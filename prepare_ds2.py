import json
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from classical import (
    binarize_score,
    crop_staves,
    detect_staves,
    imread_unicode,
    imwrite_unicode,
    remove_staff_lines,
)

# Mapeo de categorías DeepScoresV2 -> 7 clases consolidadas
CLASS_MAP = {
    "noteheadBlackOnLine": "notehead_black",
    "noteheadBlackInSpace": "notehead_black",
    "noteheadHalfOnLine": "notehead_half",
    "noteheadHalfInSpace": "notehead_half",
    "clefG": "clef_g",
    "clefF": "clef_f",
    "restQuarter": "rest_quarter",
    "rest8th": "rest_8th",
    "restWhole": "rest_whole",
}

TARGET_CLASSES = [
    "notehead_black",
    "notehead_half",
    "clef_g",
    "clef_f",
    "rest_quarter",
    "rest_8th",
    "rest_whole",
]


def extract_2d_patch(staff_binary: np.ndarray, bbox: tuple, size: int = 64) -> np.ndarray:
    """Extrae ROI cuadrado con padding (tinta=255) y lo normaliza a [0, 1]."""
    x1, y1, x2, y2 = bbox
    h, w = staff_binary.shape
    pad = 4
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2, y2 = min(w, x2 + pad), min(h, y2 + pad)

    roi = staff_binary[y1:y2, x1:x2]
    rh, rw = roi.shape
    side = max(rh, rw, 1)

    square = np.zeros((side, side), dtype=np.uint8)
    y_off = (side - rh) // 2
    x_off = (side - rw) // 2
    square[y_off : y_off + rh, x_off : x_off + rw] = roi

    patch = cv2.resize(square, (size, size), interpolation=cv2.INTER_AREA)
    return patch.astype(np.float32) / 255.0


def extract_1d_features(
    staff_binary: np.ndarray,
    bbox: tuple,
    local_lines: list,
    d_line: float,
) -> np.ndarray:
    """Extrae vector 1D de 12 características geométricas, de posición y momentos de Hu."""
    x1, y1, x2, y2 = bbox
    h, w = staff_binary.shape
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, max(x1 + 1, x2)), min(h, max(y1 + 1, y2))

    roi = staff_binary[y1:y2, x1:x2]
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)

    yc = 0.5 * (y1 + y2)
    rel_y = (local_lines[2] - yc) / max(d_line, 1e-6)
    dist_nearest = min(abs(yc - yl) for yl in local_lines) / max(d_line, 1e-6)
    aspect_ratio = bw / float(bh)
    norm_area = (bw * bh) / max(d_line**2, 1e-6)
    ink_density = float(np.mean(roi > 0))

    moments = cv2.moments(roi)
    hu = cv2.HuMoments(moments).flatten()
    hu_log = [
        -np.sign(val) * np.log10(abs(val)) if abs(val) > 1e-12 else 0.0
        for val in hu
    ]

    return np.array(
        [rel_y, dist_nearest, aspect_ratio, norm_area, ink_density] + hu_log,
        dtype=np.float32,
    )


def build_datasets(
    max_pages: int = 240,
    use_clean_image: bool = True,
    seed: int = 42,
):
    base_dir = Path(__file__).resolve().parent
    ds_dir = base_dir / "data" / "ds2_dense"
    json_path = ds_dir / "deepscores_train.json"
    images_dir = ds_dir / "images"

    out_yolo = base_dir / "data" / ("yolo_omr_clean" if use_clean_image else "yolo_omr_raw")
    out_feat = base_dir / "data" / "features_1d_2d"
    out_feat.mkdir(parents=True, exist_ok=True)

    print("Cargando anotaciones de DeepScoresV2...")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    ann_sets = data.get("annotation_sets", ["deepscores"])
    ds_idx = ann_sets.index("deepscores") if "deepscores" in ann_sets else 0

    raw_cats = data["categories"]
    if isinstance(raw_cats, dict):
        id_to_name = {str(k): v["name"] for k, v in raw_cats.items()}
    else:
        id_to_name = {str(c["id"]): c["name"] for c in raw_cats}

    class_to_id = {name: i for i, name in enumerate(TARGET_CLASSES)}

    # Agrupar anotaciones por img_id
    raw_anns = data.get("annotations") or data.get("anns")
    anns_iter = raw_anns.values() if isinstance(raw_anns, dict) else raw_anns
    anns_by_img = defaultdict(list)

    for ann in anns_iter:
        cid = ann.get("cat_id", ann.get("category_id"))
        if isinstance(cid, list):
            cid = cid[ds_idx]
        if cid is None:
            continue
        orig_name = id_to_name.get(str(cid))
        mapped_name = CLASS_MAP.get(orig_name)
        if mapped_name is not None:
            img_id = str(ann["img_id"])
            anns_by_img[img_id].append((class_to_id[mapped_name], ann["a_bbox"]))

    # Seleccionar subconjunto reproducible de páginas y dividir 70/20/10
    valid_images = [
        img for img in data["images"] if str(img["id"]) in anns_by_img
    ]
    rng = random.Random(seed)
    rng.shuffle(valid_images)
    selected = valid_images[:max_pages]

    n_total = len(selected)
    n_train = int(0.70 * n_total)
    n_val = int(0.20 * n_total)

    splits = {
        "train": selected[:n_train],
        "val": selected[n_train : n_train + n_val],
        "test": selected[n_train + n_val :],
    }

    for split_name, img_list in splits.items():
        img_out_dir = out_yolo / split_name / "images"
        lbl_out_dir = out_yolo / split_name / "labels"
        img_out_dir.mkdir(parents=True, exist_ok=True)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)

        X_1d_list, X_2d_list, y_list = [], [], []
        tile_count = 0

        for img_info in img_list:
            img_file = images_dir / img_info["filename"]
            if not img_file.exists():
                continue

            img_bgr = imread_unicode(img_file)
            binary = binarize_score(img_bgr)
            staves = detect_staves(binary)
            if not staves:
                continue

            clean_bin = remove_staff_lines(binary, staves) if use_clean_image else binary
            # Imagen con fondo blanco y tinta negra para YOLO
            yolo_canvas = cv2.cvtColor(255 - clean_bin, cv2.COLOR_GRAY2BGR)

            staff_crops_bin = crop_staves(clean_bin, staves)
            staff_crops_bgr = crop_staves(yolo_canvas, staves)
            page_boxes = anns_by_img[str(img_info["id"])]

            for sc_bin, sc_bgr in zip(staff_crops_bin, staff_crops_bgr):
                y_off = sc_bin["y_offset"]
                y_bot = sc_bin["y_bottom"]
                crop_bin = sc_bin["image"]
                crop_bgr = sc_bgr["image"]
                ch, cw = crop_bin.shape

                # 1) Extraer muestras 1D y 2D por símbolo dentro del pentagrama
                for cls_id, (x1, y1, x2, y2) in page_boxes:
                    cx = 0.5 * (x1 + x2)
                    cy = 0.5 * (y1 + y2)
                    if y_off <= cy <= y_bot:
                        local_bbox = (
                            int(round(x1)),
                            int(round(y1 - y_off)),
                            int(round(x2)),
                            int(round(y2 - y_off)),
                        )
                        if (local_bbox[2] - local_bbox[0]) >= 4 and (local_bbox[3] - local_bbox[1]) >= 4:
                            feat_1d = extract_1d_features(
                                crop_bin, local_bbox, sc_bin["local_lines"], sc_bin["d_line"]
                            )
                            patch_2d = extract_2d_patch(crop_bin, local_bbox, size=64)
                            X_1d_list.append(feat_1d)
                            X_2d_list.append(patch_2d)
                            y_list.append(cls_id)

                # 2) Generar ventanas horizontales (tiles) para YOLOv8
                tile_w = max(ch * 2, 640)
                step = int(tile_w * 0.85)
                for x_start in range(0, cw, step):
                    x_end = min(cw, x_start + tile_w)
                    if x_end - x_start < 150:
                        continue

                    tile = crop_bgr[:, x_start:x_end]
                    th, tw = tile.shape[:2]
                    yolo_lines = []

                    for cls_id, (x1, y1, x2, y2) in page_boxes:
                        cx = 0.5 * (x1 + x2)
                        cy = 0.5 * (y1 + y2)
                        if x_start <= cx <= x_end and y_off <= cy <= y_bot:
                            nx1 = max(0.0, x1 - x_start)
                            ny1 = max(0.0, y1 - y_off)
                            nx2 = min(float(tw), x2 - x_start)
                            ny2 = min(float(th), y2 - y_off)
                            bw = (nx2 - nx1) / tw
                            bh = (ny2 - ny1) / th
                            ncx = (nx1 + nx2) / (2.0 * tw)
                            ncy = (ny1 + ny2) / (2.0 * th)
                            if bw > 0.005 and bh > 0.005:
                                yolo_lines.append(
                                    f"{cls_id} {ncx:.6f} {ncy:.6f} {bw:.6f} {bh:.6f}"
                                )

                    if yolo_lines:
                        stem = f"{Path(img_info['filename']).stem}_s{sc_bin['staff_idx']}_x{x_start}"
                        imwrite_unicode(img_out_dir / f"{stem}.png", tile)
                        (lbl_out_dir / f"{stem}.txt").write_text("\n".join(yolo_lines), encoding="utf-8")
                        tile_count += 1

        if use_clean_image and X_1d_list:
            np.save(out_feat / f"X_1d_{split_name}.npy", np.stack(X_1d_list))
            np.save(out_feat / f"X_2d_{split_name}.npy", np.stack(X_2d_list))
            np.save(out_feat / f"y_{split_name}.npy", np.array(y_list, dtype=np.int64))

        print(f"[{split_name:5s}] Páginas: {len(img_list):3d} | Tiles YOLO: {tile_count:4d} | Símbolos 1D/2D: {len(y_list):5d}")

    # Crear archivo YAML de configuración para Ultralytics YOLOv8
    yaml_content = (
        f"path: {out_yolo.as_posix()}\n"
        f"train: train/images\n"
        f"val: val/images\n"
        f"test: test/images\n\n"
        f"names:\n"
        + "\n".join(f"  {i}: {name}" for i, name in enumerate(TARGET_CLASSES))
        + "\n"
    )
    yaml_path = base_dir / ("dataset_omr_clean.yaml" if use_clean_image else "dataset_omr_raw.yaml")
    yaml_path.write_text(yaml_content, encoding="utf-8")
    print(f"\nConfiguración YOLO guardada en: {yaml_path}")


if __name__ == "__main__":
    # 1) Dataset principal (con pentagrama eliminado morfológicamente)
    build_datasets(max_pages=240, use_clean_image=True, seed=42)
    # 2) Descomenta la siguiente línea cuando quieras generar el dataset sin remoción
    #    para el experimento comparativo del Ítem 1.4:
    # build_datasets(max_pages=240, use_clean_image=False, seed=42)