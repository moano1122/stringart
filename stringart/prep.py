"""Preprocesado de la fotografia: recorte, curvas tonales y mapa de pesos."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import Config, Ellipse, Prep
from .geometry import circle_mask

Face = tuple[int, int, int, int]


@dataclass(slots=True)
class PrepResult:
    target: np.ndarray                    # (S, S) uint8, 255 = blanco
    weights: np.ndarray                   # (S, S) float32
    original: np.ndarray                  # recorte en gris antes de curvas
    face: Face | None = None
    ellipses: list[Ellipse] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Deteccion de cara / rasgos (Haar, incluido con opencv)
# ---------------------------------------------------------------------------


def _cascade(name: str) -> cv2.CascadeClassifier | None:
    try:
        path = Path(cv2.data.haarcascades) / name
    except AttributeError:  # pragma: no cover - depende del build de opencv
        return None
    if not path.exists():
        return None
    clf = cv2.CascadeClassifier(str(path))
    return None if clf.empty() else clf


FACE_CASCADES = (
    "haarcascade_frontalface_alt2.xml",
    "haarcascade_frontalface_alt.xml",
    "haarcascade_frontalface_default.xml",
)


def detect_face(gray: np.ndarray, near: tuple[float, float] | None = None) -> Face | None:
    """Cara frontal detectada, como (x, y, w, h).

    Sin `near` devuelve la mayor. Con `near` (punto relativo 0..1) devuelve la
    mas cercana a ese punto, que es lo que hace falta en fotos de grupo: ahi la
    cara mas grande suele ser la de quien esta mas cerca de la camara, no la de
    la persona del retrato.

    Prueba varias cascadas: un retrato contrastado despista a la de por defecto.
    """
    h, w = gray.shape
    small = max(30, h // 12)
    for name in FACE_CASCADES:
        clf = _cascade(name)
        if clf is None:
            continue
        for scale, neighbors in ((1.1, 5), (1.05, 3)):
            faces = clf.detectMultiScale(gray, scaleFactor=scale, minNeighbors=neighbors,
                                         minSize=(small, small))
            if not len(faces):
                continue
            if near is None:
                best = max(faces, key=lambda f: f[2] * f[3])
            else:
                target = np.array([near[0] * w, near[1] * h])
                best = min(faces, key=lambda f: float(
                    np.hypot(*(np.array([f[0] + f[2] / 2, f[1] + f[3] / 2]) - target))))
            return tuple(int(v) for v in best)  # type: ignore[return-value]
    return None


def detect_eyes(gray: np.ndarray, face: Face) -> list[Face]:
    clf = _cascade("haarcascade_eye.xml")
    if clf is None:
        return []
    x, y, w, h = face
    roi = gray[y:y + int(h * 0.62), x:x + w]
    eyes = clf.detectMultiScale(roi, scaleFactor=1.08, minNeighbors=6,
                                minSize=(max(12, w // 12),) * 2)
    eyes = sorted(eyes, key=lambda e: e[2] * e[3], reverse=True)[:2]
    return [(int(x + ex), int(y + ey), int(ew), int(eh)) for ex, ey, ew, eh in eyes]


# ---------------------------------------------------------------------------
# Recorte
# ---------------------------------------------------------------------------


def _square_crop(img: np.ndarray, cx: float, cy: float, side: float) -> np.ndarray:
    """Recorte cuadrado centrado en (cx, cy) rellenando con blanco si se sale."""
    side = max(8.0, side)
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    s = int(round(side))
    pad = max(0, -x0, -y0, x0 + s - img.shape[1], y0 + s - img.shape[0])
    if pad:
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
        x0, y0 = x0 + pad, y0 + pad
    return img[y0:y0 + s, x0:x0 + s]


def crop_square(gray: np.ndarray, p: Prep, notes: list[str]) -> tuple[np.ndarray, Face | None]:
    h, w = gray.shape
    if p.face_box is not None:
        face = tuple(int(v) for v in p.face_box)      # type: ignore[assignment]
        notes.append(f"cara fijada a mano en {face}")
    else:
        face = (detect_face(gray, p.face_near)
                if p.crop == "face" or p.auto_face_weights else None)

    if p.center_xy is not None:
        cx, cy = p.center_xy[0] * w, p.center_xy[1] * h
        side = min(h, w) / p.crop_scale
        notes.append(f"recorte manual en ({p.center_xy[0]:.2f}, {p.center_xy[1]:.2f})")
    elif p.crop == "face" and face is not None:
        fx, fy, fw, fh = face
        cx, cy = fx + fw / 2, fy + fh * 0.55          # centro ligeramente bajo la mitad
        side = max(fw, fh) / p.face_ratio
        notes.append(f"cara detectada en {face}, lado de recorte {side:.0f}px")
    else:
        if p.crop == "face":
            notes.append("AVISO: no se detecto cara, se usa recorte centrado")
        cx, cy = w / 2, h / 2
        side = min(h, w) / p.crop_scale

    cropped = _square_crop(gray, cx, cy, side)
    if face is not None:
        # reposicionar la cara en coordenadas del recorte
        x0, y0 = cx - side / 2, cy - side / 2
        face = (int(face[0] - x0), int(face[1] - y0), face[2], face[3])
    return cropped, face


# ---------------------------------------------------------------------------
# Curvas tonales
# ---------------------------------------------------------------------------


def tone_curve(gray: np.ndarray, p: Prep) -> np.ndarray:
    out = gray
    if p.clahe_clip > 0:
        clahe = cv2.createCLAHE(clipLimit=p.clahe_clip, tileGridSize=(p.clahe_tile, p.clahe_tile))
        out = clahe.apply(out)
    if p.unsharp > 0:
        blur = cv2.GaussianBlur(out, (0, 0), p.unsharp_sigma)
        out = cv2.addWeighted(out, 1 + p.unsharp, blur, -p.unsharp, 0)

    if p.auto_levels:
        # cada foto llega con una exposicion distinta; sin esto la misma curva
        # deja unas lavadas y otras empastadas, y no se pueden comparar
        inside = out[circle_mask(out.shape[0])] if out.shape[0] == out.shape[1] else out
        lo, hi = np.percentile(inside, [p.auto_levels_low, p.auto_levels_high])
        if hi - lo > 5:
            out = np.clip((out.astype(np.float32) - lo) * (255.0 / (hi - lo)),
                          0, 255).astype(np.uint8)

    f = out.astype(np.float32) / 255.0
    f = np.clip((f - p.black_point / 255.0) / ((p.white_point - p.black_point) / 255.0), 0, 1)
    if p.gamma != 1.0:
        f = np.power(f, p.gamma)
    if p.sigmoid_k > 0:
        k, c = p.sigmoid_k, p.sigmoid_center
        s = lambda t: 1.0 / (1.0 + np.exp(-k * (t - c)))  # noqa: E731
        lo, hi = s(0.0), s(1.0)
        f = (s(f) - lo) / (hi - lo)
    if p.invert:
        f = 1.0 - f
    # niveles de salida: el hilo negro sobre blanco no alcanza el negro puro,
    # comprimir aqui evita pedirle al solver una oscuridad imposible
    f = (p.output_black + f * (p.output_white - p.output_black)) / 255.0
    return np.clip(f * 255.0 + 0.5, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Limpieza de fondo
# ---------------------------------------------------------------------------


def _oval_from_face(face: Face | None, size: int) -> tuple[float, float, float, float]:
    """Ovalo por defecto: cabeza y hombros dentro, esquinas fuera.

    La caja de Haar suele incluir ya el pelo, asi que ampliarla mucho deja el
    ovalo cubriendo todo el aro y la limpieza no hace nada.
    """
    if face is None:
        return 0.5, 0.52, 0.34, 0.42
    fx, fy, fw, fh = face
    return ((fx + fw / 2) / size, (fy + fh * 0.58) / size,
            fw * 0.58 / size, fh * 0.72 / size)


def _grabcut_mask(gray: np.ndarray, face: Face | None, iters: int = 5) -> np.ndarray | None:
    """Segmentacion del sujeto con GrabCut, sembrada con la caja de la cara."""
    size = gray.shape[0]
    if face is None:
        return None
    fx, fy, fw, fh = face
    x0 = int(max(0, fx - 0.60 * fw))
    y0 = int(max(0, fy - 0.55 * fh))
    x1 = int(min(size - 1, fx + fw + 0.60 * fw))
    y1 = size - 1                                   # hasta abajo: incluye hombros
    if x1 - x0 < 20 or y1 - y0 < 20:
        return None
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    mask = np.zeros(gray.shape, np.uint8)
    try:
        cv2.grabCut(bgr, mask, (x0, y0, x1 - x0, y1 - y0),
                    np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64),
                    iters, cv2.GC_INIT_WITH_RECT)
    except cv2.error:  # pragma: no cover - depende del contenido de la foto
        return None
    fg = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.float32)
    share = float(fg[circle_mask(size)].mean())
    if not 0.12 < share < 0.92:                     # segmentacion inservible
        return None
    return fg


def subject_mask(gray: np.ndarray, face: Face | None, p: Prep,
                 mm_per_px: float) -> tuple[np.ndarray, str]:
    """Mascara suave del sujeto (1) frente al fondo (0).

    Devuelve tambien el metodo realmente usado: grabcut puede fallar y caer al
    ovalo, y eso tiene que verse en el informe.
    """
    size = gray.shape[0]
    feather = max(1.0, p.background_feather_mm / mm_per_px)

    if p.background_mode == "grabcut":
        fg = _grabcut_mask(gray, face)
        if fg is not None:
            return np.clip(cv2.GaussianBlur(fg, (0, 0), feather / 2.0), 0.0, 1.0), "grabcut"

    if p.background_mode == "vignette":
        # intacto hasta `2*feather` del borde y blanco puro justo en el aro:
        # ademas de limpiar el fondo, apaga el anillo oscuro del perimetro
        c = (size - 1) / 2.0
        yy, xx = np.mgrid[0:size, 0:size]
        r = np.hypot(xx - c, yy - c)
        ramp = np.clip((size / 2.0 - r) / (2.0 * feather), 0.0, 1.0)
        return ramp.astype(np.float32), "vignette"

    cx, cy, rx, ry = p.background_oval or _oval_from_face(face, size)
    layer = np.zeros((size, size), np.uint8)
    cv2.ellipse(layer, (int(cx * size), int(cy * size)),
                (max(1, int(rx * size)), max(1, int(ry * size))), 0, 0, 360, 255, -1)
    oval = np.clip(cv2.GaussianBlur(layer.astype(np.float32) / 255.0, (0, 0), feather), 0, 1)
    return oval, "oval"


def fade_background(img: np.ndarray, subject: np.ndarray, fade: float) -> np.ndarray:
    """Lleva el fondo hacia el blanco del papel sin tocar al sujeto."""
    alpha = 1.0 - fade * (1.0 - subject)
    out = img.astype(np.float32) * alpha + 255.0 * (1.0 - alpha)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Mapa de pesos
# ---------------------------------------------------------------------------


def _auto_ellipses(face: Face | None, gray: np.ndarray, p: Prep) -> list[Ellipse]:
    """Elipses sobre ojos/cejas y boca deducidas de la cara detectada."""
    if face is None:
        return []
    size = gray.shape[0]
    fx, fy, fw, fh = face
    rel = lambda v: v / size  # noqa: E731
    out: list[Ellipse] = []
    if p.face_weight > 1.0:
        # sin esto el pelo, que ocupa mucha mas area, se lleva casi todo el hilo
        out.append(Ellipse(cx=rel(fx + fw / 2), cy=rel(fy + fh / 2),
                           rx=rel(fw * 0.52), ry=rel(fh * 0.56),
                           weight=p.face_weight, label="rostro"))
    eyes = detect_eyes(gray, face)
    if len(eyes) == 2:
        for ex, ey, ew, eh in eyes:
            out.append(Ellipse(cx=rel(ex + ew / 2), cy=rel(ey + eh / 2 - eh * 0.10),
                               rx=rel(ew * 0.80), ry=rel(eh * 0.85),
                               weight=p.eye_weight, label="ojo"))
    else:  # banda ocular generica: tercio superior-medio de la cara
        out.append(Ellipse(cx=rel(fx + fw / 2), cy=rel(fy + fh * 0.40),
                           rx=rel(fw * 0.46), ry=rel(fh * 0.16),
                           weight=p.eye_weight, label="banda ocular"))
    out.append(Ellipse(cx=rel(fx + fw / 2), cy=rel(fy + fh * 0.78),
                       rx=rel(fw * 0.34), ry=rel(fh * 0.13),
                       weight=p.mouth_weight, label="boca"))
    return [e for e in out if 0 <= e.cx <= 1 and 0 <= e.cy <= 1]


def weight_map(size: int, ellipses: list[Ellipse], background_weight: float,
               luma: np.ndarray, rim_falloff_px: float = 0.0) -> np.ndarray:
    """1.0 de base, elipses configurables por encima y fondo blanco atenuado.

    `luma` es la imagen ANTES de las curvas tonales: tras una curva en S dura la
    piel se va por encima de 200 y se confundiria con el fondo de papel.
    """
    w = np.ones((size, size), np.float32)
    # de menor a mayor peso: las elipses pequenas de los rasgos mandan sobre la del rostro
    for e in sorted(ellipses, key=lambda el: el.weight):
        layer = np.zeros((size, size), np.uint8)
        cv2.ellipse(
            layer,
            (int(e.cx * size), int(e.cy * size)),
            (max(1, int(e.rx * size)), max(1, int(e.ry * size))),
            e.angle_deg, 0, 360, 255, -1,
        )
        soft = cv2.GaussianBlur(layer, (0, 0), max(1.0, 0.02 * size)).astype(np.float32) / 255.0
        w = np.maximum(w, 1.0 + (e.weight - 1.0) * soft)

    # el fondo real es el papel blanco, no la piel iluminada: umbral alto
    bg = np.clip((luma.astype(np.float32) - 235.0) / 20.0, 0.0, 1.0)
    bg = cv2.GaussianBlur(bg, (0, 0), max(1.0, 0.01 * size))
    w *= 1.0 + (background_weight - 1.0) * bg

    if rim_falloff_px > 0:
        c = (size - 1) / 2.0
        yy, xx = np.mgrid[0:size, 0:size]
        r = np.hypot(xx - c, yy - c)
        w *= np.clip((size / 2.0 - r) / rim_falloff_px, 0.0, 1.0).astype(np.float32)

    w[~circle_mask(size)] = 0.0
    return w.astype(np.float32)


# ---------------------------------------------------------------------------
# API principal
# ---------------------------------------------------------------------------


def check_ready(img: np.ndarray, min_size: int = 1000) -> list[str]:
    """Validaciones para `--skip-prep`: cuadrada, resolucion y fondo blanco fuera del circulo."""
    problems = []
    if img.ndim != 2:
        problems.append("la imagen no es escala de grises")
        return problems
    h, w = img.shape
    if h != w:
        problems.append(f"no es cuadrada ({w}x{h})")
    if min(h, w) < min_size:
        problems.append(f"resolucion insuficiente ({min(h, w)}px < {min_size}px)")
    if h == w:
        outside = img[~circle_mask(h)]
        if outside.size and int(outside.min()) != 255:
            bad = int(np.count_nonzero(outside != 255))
            problems.append(f"{bad} px fuera del circulo no son blancos (min={int(outside.min())})")
    return problems


def load_gray(image_path: Path) -> tuple[np.ndarray, list[str]]:
    """Carga una foto real y la deja en gris, de pie y sin canal alfa.

    Se usa PIL en vez de `cv2.imread` porque las fotos de movil llevan la
    orientacion en el EXIF: OpenCV la ignora y la cara sale tumbada.
    """
    from PIL import Image, ImageOps

    notes: list[str] = []
    try:
        img = Image.open(image_path)
    except (OSError, ValueError) as exc:
        raise FileNotFoundError(f"no se pudo leer la imagen: {image_path} ({exc})") from exc

    before = img.size
    img = ImageOps.exif_transpose(img)
    if img.size != before:
        notes.append(f"rotada segun EXIF: {before[0]}x{before[1]} -> {img.size[0]}x{img.size[1]}")

    if img.mode in ("RGBA", "LA", "P"):          # transparencia sobre papel blanco
        img = img.convert("RGBA")
        white = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(white, img)
    gray = np.array(img.convert("L"))
    if gray.ndim != 2 or gray.size == 0:
        raise ValueError(f"imagen no utilizable: {image_path}")
    return gray, notes


def run_prep(image_path: Path, cfg: Config, skip: bool = False) -> PrepResult:
    gray, load_notes = load_gray(Path(image_path))

    size = cfg.geometry.work_px
    notes: list[str] = list(load_notes)

    if skip:
        problems = check_ready(gray)
        if problems:
            raise ValueError("la imagen no cumple los requisitos de --skip-prep: " + "; ".join(problems))
        target = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
        original = target.copy()
        face = detect_face(target, cfg.prep.face_near) if cfg.prep.auto_face_weights else None
        notes.append("prep omitido (--skip-prep): imagen usada tal cual")
    else:
        cropped, face = crop_square(gray, cfg.prep, notes)
        interp = cv2.INTER_AREA if cropped.shape[0] > size else cv2.INTER_CUBIC
        original = cv2.resize(cropped, (size, size), interpolation=interp)
        if face is not None:
            k = size / cropped.shape[0]
            face = tuple(int(round(v * k)) for v in face)  # type: ignore[assignment]
        target = tone_curve(original, cfg.prep)

    if cfg.prep.background_mode != "none" and cfg.prep.background_fade > 0:
        subject, used = subject_mask(original, face, cfg.prep, cfg.geometry.mm_per_px)
        target = fade_background(target, subject, cfg.prep.background_fade)
        fallback = "" if used == cfg.prep.background_mode else             f" (grabcut no segmento bien, se uso '{used}')"
        notes.append(f"fondo aclarado con '{used}'{fallback}: fade "
                     f"{cfg.prep.background_fade:.0%}, sujeto {subject.mean():.0%} del cuadro")

    mask = circle_mask(size)
    target = target.copy()
    target[~mask] = 255

    ellipses = list(cfg.prep.ellipses)
    if cfg.prep.auto_face_weights and not ellipses:
        auto = _auto_ellipses(face, target, cfg.prep)
        ellipses += auto
        notes.append(f"{len(auto)} elipses automaticas de pesos" if auto
                     else "AVISO: sin cara detectada, mapa de pesos sin refuerzo facial")

    weights = weight_map(size, ellipses, cfg.prep.background_weight, original,
                         cfg.prep.rim_falloff_mm / cfg.geometry.mm_per_px)
    return PrepResult(target=target, weights=weights, original=original,
                      face=face, ellipses=ellipses, notes=notes)
