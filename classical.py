import cv2
import numpy as np
from pathlib import Path


def imread_unicode(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"No se pudo leer la imagen: {path}")
    return img


def imwrite_unicode(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise IOError(f"No se pudo guardar la imagen: {path}")
    buf.tofile(str(path))


def binarize_score(img_bgr: np.ndarray) -> np.ndarray:
    """Convierte a escala de grises y binariza (tinta = 255, fondo = 0)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    # Otsu funciona muy bien en partituras impresas limpias como DeepScoresV2;
    # para fotos con sombras se puede alternar con cv2.adaptiveThreshold.
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return binary


def detect_staves(binary: np.ndarray, width_ratio: float = 0.45):
    """
    Detecta líneas de pentagrama mediante proyección horizontal y las agrupa
    en pentagramas de 5 líneas.
    Retorna una lista de diccionarios: {'lines': [y1..y5], 'd_line': float, 'thickness': int}
    """
    h, w = binary.shape
    proj = np.sum(binary > 0, axis=1)

    # Filas candidatas: tienen tinta en al menos width_ratio del ancho de la página
    candidate_rows = np.where(proj > w * width_ratio)[0]
    if len(candidate_rows) == 0:
        return []

    # Agrupar filas contiguas en centros de línea y medir su grosor
    line_centers = []
    thicknesses = []
    start = candidate_rows[0]
    prev = candidate_rows[0]

    for r in candidate_rows[1:]:
        if r == prev + 1:
            prev = r
        else:
            line_centers.append(int(round((start + prev) / 2.0)))
            thicknesses.append(prev - start + 1)
            start = r
            prev = r
    line_centers.append(int(round((start + prev) / 2.0)))
    thicknesses.append(prev - start + 1)

    if len(line_centers) < 5:
        return []

    # Estimar el espaciado interlineal típico (d_line) con los saltos pequeños
    diffs = np.diff(line_centers)
    # Filtramos saltos grandes (separación entre pentagramas distintos)
    small_diffs = diffs[diffs < np.percentile(diffs, 60) * 1.5]
    if len(small_diffs) == 0:
        return []
    d_line_global = float(np.median(small_diffs))
    median_thick = int(np.median(thicknesses))

    # Agrupar líneas consecutivas separadas por ~d_line en pentagramas de 5 líneas
    staves = []
    current_group = [line_centers[0]]

    for y in line_centers[1:]:
        if abs((y - current_group[-1]) - d_line_global) <= max(4.0, 0.35 * d_line_global):
            current_group.append(y)
        else:
            if len(current_group) == 5:
                staves.append({
                    "lines": current_group,
                    "d_line": float(np.median(np.diff(current_group))),
                    "thickness": median_thick,
                })
            current_group = [y]

    if len(current_group) == 5:
        staves.append({
            "lines": current_group,
            "d_line": float(np.median(np.diff(current_group))),
            "thickness": median_thick,
        })

    return staves


def remove_staff_lines(binary: np.ndarray, staves: list) -> np.ndarray:
    """
    Elimina las líneas horizontales del pentagrama usando apertura morfológica
    horizontal restringida a las bandas detectadas + cierre vertical para reparar
    cabezas de nota y plicas.
    """
    if not staves:
        return binary.copy()

    d_line = staves[0]["d_line"]
    thick = max(1, staves[0]["thickness"])

    # 1. Máscara restringida a las bandas de las líneas del pentagrama
    band_mask = np.zeros_like(binary)
    margin = thick + 1
    for st in staves:
        for y in st["lines"]:
            y1 = max(0, y - margin)
            y2 = min(binary.shape[0], y + margin + 1)
            band_mask[y1:y2, :] = 255

    # 2. Apertura horizontal para aislar solo segmentos largos horizontales
    h_kernel_len = max(15, int(round(d_line * 2.5)))
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (h_kernel_len, 1))
    detected_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horiz_kernel)
    lines_to_remove = cv2.bitwise_and(detected_lines, band_mask)

    # 3. Sustracción y reconstrucción vertical para no partir cabezas/plicas
    no_lines = cv2.subtract(binary, lines_to_remove)
    vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, thick + 2))
    repaired = cv2.morphologyEx(no_lines, cv2.MORPH_CLOSE, vert_kernel)

    # Mantener solo píxeles que existían en la binarización original (evita engrosar)
    clean = cv2.bitwise_and(repaired, binary)
    return clean


def crop_staves(img: np.ndarray, staves: list, pad_factor: float = 3.5):
    """
    Recorta cada pentagrama individual con margen superior/inferior para incluir
    líneas adicionales, plicas y articulaciones.
    """
    h = img.shape[0]
    crops = []
    for idx, st in enumerate(staves):
        d = st["d_line"]
        y_top = max(0, int(st["lines"][0] - pad_factor * d))
        y_bot = min(h, int(st["lines"][-1] + pad_factor * d))
        local_lines = [y - y_top for y in st["lines"]]
        crops.append({
            "staff_idx": idx,
            "y_offset": y_top,
            "y_bottom": y_bot,
            "local_lines": local_lines,
            "d_line": d,
            "image": img[y_top:y_bot, :],
        })
    return crops


if __name__ == "__main__":
    img_path = Path("data/ds2_dense/images/lg-7019088-aug-lilyjazz--page-2.png")
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"No se pudo leer {img_path}")

    binary = binarize_score(img)
    staves = detect_staves(binary)
    clean = remove_staff_lines(binary, staves)
    crops = crop_staves(clean, staves)

    print(f"Pentagramas detectados: {len(staves)}")
    # Guardar visualizaciones intermedias para el informe (Ítem 1.2)
    vis_staves = img.copy()
    for st in staves:
        for y in st["lines"]:
            cv2.line(vis_staves, (0, y), (vis_staves.shape[1], y), (0, 0, 255), 1)

    Path("outputs").mkdir(exist_ok=True)
    cv2.imwrite("outputs/01_binarizada.png", 255 - binary)
    cv2.imwrite("outputs/02_pentagramas_detectados.png", vis_staves)
    cv2.imwrite("outputs/03_sin_pentagrama.png", 255 - clean)
    if crops:
        cv2.imwrite("outputs/04_recorte_pentagrama_0.png", 255 - crops[0]["image"])