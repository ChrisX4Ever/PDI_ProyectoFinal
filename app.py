from pathlib import Path
import cv2
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from ultralytics import YOLO

from classical import binarize_score, crop_staves, detect_staves, remove_staff_lines
from prepare_ds2 import extract_1d_features, extract_2d_patch

st.set_page_config(page_title="OMR Simple - PDI UdeC", layout="wide")
st.title("Detector de Partituras Musicales Simples (OMR)")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

# --- Arquitecturas idénticas a las entrenadas en Colab ---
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


# --- Búsqueda y carga en caché de modelos ---
def find_file(filename: str, fallback: Path) -> str:
    candidates = sorted(DATA_DIR.rglob(filename)) or sorted(BASE_DIR.rglob(filename))
    return str(candidates[0]) if candidates else str(fallback)


@st.cache_resource
def load_yolo_model(weights_str: str) -> YOLO:
    return YOLO(weights_str)


@st.cache_resource
def load_mlp_1d(ckpt_str: str):
    ckpt = torch.load(ckpt_str, map_location="cpu", weights_only=False)
    model = MLP1D(ckpt["in_features"], ckpt["num_classes"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt["class_names"], ckpt["scaler_mean"], ckpt["scaler_std"]


@st.cache_resource
def load_cnn_2d(ckpt_str: str):
    ckpt = torch.load(ckpt_str, map_location="cpu", weights_only=False)
    model = CNN2D(ckpt["num_classes"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt["class_names"], int(ckpt.get("patch_size", 64))


# --- Estimación de altura musical a partir de rel_y y la clave activa ---
NOTE_NAMES = ["Do", "Re", "Mi", "Fa", "Sol", "La", "Si"]


def estimate_pitch(rel_y: float, clef: str) -> str:
    """
    Convierte rel_y (en unidades de d_line respecto a la 3ra línea) a nombre de nota.
    Cada paso diatónico (línea <-> espacio) equivale a 0.5 * d_line.
    """
    steps = int(round(rel_y * 2.0))
    if clef == "clef_g":
        # 3ra línea en clave de Sol = Si4 (índice absoluto: 4*7 + 6 = 34)
        base_idx = 4 * 7 + 6
    elif clef == "clef_f":
        # 3ra línea en clave de Fa = Re3 (índice absoluto: 3*7 + 1 = 22)
        base_idx = 3 * 7 + 1
    else:
        return "N/A"

    note_idx = base_idx + steps
    octave = note_idx // 7
    name = NOTE_NAMES[note_idx % 7]
    return f"{name}{octave}"


# --- Detección YOLOv8 por ventanas con NMS ---
def compute_iou(box_a, box_b) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0
    area_a = max(1, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(1, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    return inter / float(area_a + area_b - inter)


def detect_on_staff_tiled(model: YOLO, staff_clean_binary: np.ndarray, conf: float = 0.35, iou_merge: float = 0.45):
    staff_bgr = cv2.cvtColor(255 - staff_clean_binary, cv2.COLOR_GRAY2BGR)
    ch, cw = staff_bgr.shape[:2]
    tile_w = max(ch * 2, 640)
    step = int(tile_w * 0.85)
    raw_dets = []

    for x_start in range(0, cw, step):
        x_end = min(cw, x_start + tile_w)
        if x_end - x_start < 150 and x_start > 0:
            continue

        tile = staff_bgr[:, x_start:x_end]
        res = model.predict(tile, imgsz=640, conf=conf, verbose=False)[0]

        for box in res.boxes:
            bx1, by1, bx2, by2 = box.xyxy[0].cpu().numpy()
            cls_id = int(box.cls[0].item())
            score = float(box.conf[0].item())
            raw_dets.append({
                "bbox": (
                    int(round(bx1 + x_start)),
                    int(round(by1)),
                    int(round(bx2 + x_start)),
                    int(round(by2)),
                ),
                "cls_id": cls_id,
                "label": model.names[cls_id],
                "conf": score,
            })

    raw_dets.sort(key=lambda d: d["conf"], reverse=True)
    kept = []
    for det in raw_dets:
        if all(compute_iou(det["bbox"], k["bbox"]) < iou_merge for k in kept):
            kept.append(det)

    kept.sort(key=lambda d: d["bbox"][0])
    return kept


# --- Barra lateral ---
yolo_path = st.sidebar.text_input("Pesos YOLOv8 (best.pt)", find_file("best.pt", DATA_DIR / "yolov8s_clean/weights/best.pt"))
mlp_path = st.sidebar.text_input("Pesos MLP 1D (mlp_1d_best.pt)", find_file("mlp_1d_best.pt", DATA_DIR / "resultados_1d_2d/mlp_1d_best.pt"))
cnn_path = st.sidebar.text_input("Pesos CNN 2D (cnn_2d_best.pt)", find_file("cnn_2d_best.pt", DATA_DIR / "resultados_1d_2d/cnn_2d_best.pt"))

width_ratio = st.sidebar.slider("Umbral de detección de pentagrama", 0.25, 0.70, 0.45, 0.05)
conf_thresh = st.sidebar.slider("Confianza mínima YOLOv8", 0.15, 0.85, 0.35, 0.05)
default_clef = st.sidebar.selectbox("Clave por defecto (si no se detecta)", ["clef_g", "clef_f"])

w_yolo, w_mlp, w_cnn = Path(yolo_path), Path(mlp_path), Path(cnn_path)
st.sidebar.markdown(
    f"- YOLOv8: {'✅' if w_yolo.exists() else '❌'}\n"
    f"- MLP 1D: {'✅' if w_mlp.exists() else '❌'}\n"
    f"- CNN 2D: {'✅' if w_cnn.exists() else '❌'}"
)

# --- Panel desplegable de métricas de entrenamiento ---
with st.expander("Ver gráficas de entrenamiento y matrices de confusión (Colab)"):
    tab_yolo, tab_1d, tab_2d = st.tabs(["YOLOv8", "MLP 1D", "CNN 2D"])
    if w_yolo.exists():
        y_dir = w_yolo.parent.parent
        c1, c2 = tab_yolo.columns(2)
        if (y_dir / "results.png").exists():
            c1.image(str(y_dir / "results.png"), caption="Curvas YOLOv8")
        cm_y = y_dir / "confusion_matrix_normalized.png"
        if cm_y.exists():
            c2.image(str(cm_y), caption="Matriz de confusión YOLOv8")
    if w_mlp.exists():
        m_dir = w_mlp.parent
        c1, c2 = tab_1d.columns(2)
        if (m_dir / "curvas_mlp_1d.png").exists():
            c1.image(str(m_dir / "curvas_mlp_1d.png"), caption="Curvas MLP 1D")
        if (m_dir / "cm_mlp_1d.png").exists():
            c2.image(str(m_dir / "cm_mlp_1d.png"), caption="Matriz de confusión MLP 1D")
    if w_cnn.exists():
        c_dir = w_cnn.parent
        c1, c2 = tab_2d.columns(2)
        if (c_dir / "curvas_cnn_2d.png").exists():
            c1.image(str(c_dir / "curvas_cnn_2d.png"), caption="Curvas CNN 2D")
        if (c_dir / "cm_cnn_2d.png").exists():
            c2.image(str(c_dir / "cm_cnn_2d.png"), caption="Matriz de confusión CNN 2D")

# --- Carga y procesamiento de partitura ---
uploaded = st.file_uploader("Cargar imagen de partitura (.png / .jpg)", type=["png", "jpg", "jpeg"])

if uploaded is not None:
    file_bytes = np.frombuffer(uploaded.read(), np.uint8)
    img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    binary = binarize_score(img_bgr)
    staves = detect_staves(binary, width_ratio=width_ratio)
    clean = remove_staff_lines(binary, staves)
    crops = crop_staves(clean, staves)

    st.success(f"Pentagramas detectados: {len(staves)}")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("1. Original")
        st.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    with c2:
        vis = img_bgr.copy()
        for s in staves:
            for y in s["lines"]:
                cv2.line(vis, (0, y), (vis.shape[1], y), (0, 0, 255), 2)
        st.subheader("2. Pentagramas detectados")
        st.image(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    with c3:
        st.subheader("3. Sin pentagrama (Morfología)")
        st.image(255 - clean)

    if crops:
        st.divider()
        idx = st.selectbox("Seleccionar pentagrama para análisis:", range(len(crops)))
        crop_data = crops[idx]

        if w_yolo.exists():
            yolo_model = load_yolo_model(str(w_yolo))
            dets = detect_on_staff_tiled(yolo_model, crop_data["image"], conf=conf_thresh)

            mlp_pack = load_mlp_1d(str(w_mlp)) if w_mlp.exists() else None
            cnn_pack = load_cnn_2d(str(w_cnn)) if w_cnn.exists() else None

            vis_det = cv2.cvtColor(255 - crop_data["image"], cv2.COLOR_GRAY2BGR)
            active_clef = default_clef
            table_rows = []
            sequence_notes = []

            for d in dets:
                x1, y1, x2, y2 = d["bbox"]
                vec_1d = extract_1d_features(
                    crop_data["image"], d["bbox"], crop_data["local_lines"], crop_data["d_line"]
                )
                vec_1d = np.nan_to_num(vec_1d, nan=0.0, posinf=0.0, neginf=0.0)

                pred_1d, conf_1d = "-", 0.0
                if mlp_pack is not None:
                    mlp_m, names_1d, mean_1d, std_1d = mlp_pack
                    x_s = (vec_1d - mean_1d) / std_1d
                    with torch.no_grad():
                        probs = torch.softmax(mlp_m(torch.from_numpy(x_s).unsqueeze(0)), dim=1)[0]
                    top_i = int(probs.argmax().item())
                    pred_1d, conf_1d = names_1d[top_i], float(probs[top_i].item())

                pred_2d, conf_2d = "-", 0.0
                if cnn_pack is not None:
                    cnn_m, names_2d, p_size = cnn_pack
                    patch = extract_2d_patch(crop_data["image"], d["bbox"], size=p_size)
                    x_t = torch.from_numpy(patch).unsqueeze(0).unsqueeze(0)
                    with torch.no_grad():
                        probs = torch.softmax(cnn_m(x_t), dim=1)[0]
                    top_i = int(probs.argmax().item())
                    pred_2d, conf_2d = names_2d[top_i], float(probs[top_i].item())

                # Clase final de referencia (CNN 2D si está disponible; si no, YOLO)
                final_cls = pred_2d if pred_2d != "-" else d["label"]
                if final_cls in ("clef_g", "clef_f"):
                    active_clef = final_cls
                    pitch = "-"
                elif final_cls in ("notehead_black", "notehead_half"):
                    pitch = estimate_pitch(float(vec_1d[0]), active_clef)
                    sequence_notes.append(f"{pitch} ({'Negra' if final_cls == 'notehead_black' else 'Blanca'})")
                else:
                    pitch = "-"

                tag = f"{pitch}" if pitch != "-" else final_cls
                cv2.rectangle(vis_det, (x1, y1), (x2, y2), (0, 165, 0), 2)
                cv2.putText(
                    vis_det, tag, (x1, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 0, 0), 1,
                )

                table_rows.append({
                    "YOLO": f"{d['label']} ({d['conf']:.2f})",
                    "MLP 1D": f"{pred_1d} ({conf_1d:.2f})" if pred_1d != "-" else "-",
                    "CNN 2D": f"{pred_2d} ({conf_2d:.2f})" if pred_2d != "-" else "-",
                    "Nota estimada": pitch,
                    "rel_y": round(float(vec_1d[0]), 2),
                })

            st.subheader(f"Análisis del pentagrama #{idx} ({len(dets)} símbolos | Clave activa: {active_clef})")
            st.image(cv2.cvtColor(vis_det, cv2.COLOR_BGR2RGB))
            if sequence_notes:
                st.markdown("**Secuencia de notas leídas:** " + " → ".join(sequence_notes))
            st.dataframe(table_rows)
        else:
            st.info("Coloca `best.pt` en `proyecto_omr/data` para ejecutar las detecciones.")