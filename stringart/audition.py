"""Audicion de fotos: puntua candidatas y simula cada una para poder elegir.

El string art no dibuja rasgos, reproduce **sombreado**: solo puede poner mas o
menos hilo por unidad de area. Una cara bien iluminada de lado se reproduce muy
bien; una cara plana y quemada de luz se convierte en una mancha blanca con dos
puntos oscuros, por muy nitida que sea la foto original.

Cada criterio se mide y se convierte en una nota de 0 a 1 con umbrales
explicitos, para que la eleccion no dependa del ojo de nadie.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import Config
from .geometry import circle_mask
from .prep import PrepResult

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# (peso, etiqueta) de cada criterio en la nota final
CRITERIA = {
    "modelado": (0.35, "sombreado aprovechable en el rostro"),
    "nitidez": (0.25, "detalle real en ojos y boca"),
    "encuadre": (0.20, "la cara llena el aro"),
    "separacion": (0.12, "el rostro se despega del fondo"),
    "negros": (0.08, "sin masas de negro puro que se coman el hilo"),
}


def _ramp(value: float, zero: float, one: float) -> float:
    """Nota lineal entre dos umbrales, saturada en [0, 1]."""
    return float(np.clip((value - zero) / (one - zero), 0.0, 1.0))


def _plateau(value: float, lo: float, hi: float, margin: float) -> float:
    """Nota 1 dentro de [lo, hi] y caida lineal hasta 0 a `margin` de distancia."""
    if lo <= value <= hi:
        return 1.0
    gap = lo - value if value < lo else value - hi
    return float(np.clip(1.0 - gap / margin, 0.0, 1.0))


@dataclass(slots=True)
class PhotoScore:
    name: str
    face_fill: float          # diametro de la cara / diametro del aro
    flat_pct: float           # fraccion del rostro quemada o en negro pleno
    sharpness: float          # desviacion del laplaciano en el rostro
    separation: float         # |media rostro - media resto|
    black_pct: float          # fraccion del disco por debajo de 20
    marks: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    face_found: bool = True

    @property
    def score(self) -> float:
        return 100.0 * sum(w * self.marks.get(k, 0.0) for k, (w, _) in CRITERIA.items())


def diagnose(name: str, prep: PrepResult, work_px: int) -> PhotoScore:
    """Mide una candidata sobre el recorte ya encuadrado, antes de las curvas."""
    luma = prep.original.astype(np.float32)
    mask = circle_mask(work_px)

    if prep.face is not None:
        fx, fy, fw, fh = prep.face
        face_mask = np.zeros((work_px, work_px), np.uint8)
        cv2.ellipse(face_mask, (fx + fw // 2, fy + fh // 2),
                    (max(1, int(fw * 0.42)), max(1, int(fh * 0.48))), 0, 0, 360, 255, -1)
        face = face_mask.astype(bool) & mask
        fill = max(fw, fh) / work_px
    else:  # sin cara detectada: se mide el tercio central del aro
        face = np.zeros((work_px, work_px), bool)
        q = work_px // 3
        face[q:2 * q, q:2 * q] = True
        face &= mask
        fill = 0.0

    rest = mask & ~face
    values = luma[face]
    flat = float(np.mean((values > 235) | (values < 20)))
    sharp = float(cv2.Laplacian(luma, cv2.CV_32F)[face].std())
    sep = float(abs(values.mean() - luma[rest].mean())) if rest.any() else 0.0
    black = float(np.mean(luma[mask] < 20))

    score = PhotoScore(name=name, face_fill=fill, flat_pct=flat, sharpness=sharp,
                       separation=sep, black_pct=black, face_found=prep.face is not None)
    score.marks = {
        "modelado": _ramp(0.45 - flat, 0.0, 0.35),      # 1 si <10% plano, 0 si >45%
        "nitidez": _ramp(sharp, 4.0, 16.0),
        "encuadre": _plateau(fill, 0.55, 0.75, 0.25) if prep.face else 0.0,
        "separacion": _ramp(sep, 10.0, 50.0),
        "negros": _ramp(0.30 - black, 0.0, 0.20),       # 1 si <10% negro, 0 si >30%
    }

    if not prep.face:
        score.notes.append("no se detecto cara: encuadra a mano con prep.center_xy")
    if flat > 0.30:
        score.notes.append(f"{flat:.0%} del rostro esta quemado o en negro pleno, "
                           "sin sombreado que el hilo pueda reproducir")
    if sharp < 8:
        score.notes.append("poco detalle en el rostro: usa el original sin comprimir")
    if fill and fill < 0.5:
        score.notes.append("la cara queda pequena dentro del aro")
    if black > 0.25:
        score.notes.append(f"{black:.0%} de negro pleno: se llevara mucho hilo")
    return score


def load_overrides(path: Path | None) -> dict[str, dict]:
    """Ajustes por foto: {nombre de fichero: {"prep.face_near": [...], ...}}."""
    if path is None:
        return {}
    import yaml

    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict) or any(not isinstance(v, dict) for v in data.values()):
        raise ValueError("el fichero de overrides debe ser {fichero: {clave: valor}}")
    return data


def collect_images(source: Path) -> list[Path]:
    if source.is_dir():
        return sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    return [source]


def contact_sheet(rows: list[tuple[PhotoScore, np.ndarray, np.ndarray, np.ndarray]],
                  path: Path, sigma_3m: float) -> None:
    """Una fila por candidata: original recortado | objetivo | simulacion a 3 m."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(rows), 3, figsize=(11.5, 4.2 * len(rows)),
                             squeeze=False, layout="constrained")
    for r, (score, original, target, sim) in enumerate(rows):
        view = cv2.GaussianBlur(sim.astype(np.float32), (0, 0), max(sigma_3m, 1e-3))
        for c, (img, title) in enumerate((
            (original, f"{score.name}\nnota {score.score:.0f}/100"),
            (target, "objetivo"),
            (np.clip(view + 0.5, 0, 255).astype(np.uint8), "simulacion a 3 m"),
        )):
            axes[r][c].imshow(img, cmap="gray", vmin=0, vmax=255)
            axes[r][c].set_title(title, fontsize=10)
            axes[r][c].axis("off")
    fig.savefig(path, dpi=110, facecolor="white")
    plt.close(fig)


def ranking_sheet(rows: list[tuple[PhotoScore, np.ndarray, np.ndarray, np.ndarray]],
                  path: Path, sigma_3m: float) -> None:
    """Rejilla solo con las simulaciones, de mejor a peor: la vista para elegir."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ordered = sorted(rows, key=lambda r: -r[0].score)
    cols = min(4, max(1, int(np.ceil(np.sqrt(len(ordered))))))
    rows_n = int(np.ceil(len(ordered) / cols))
    fig, axes = plt.subplots(rows_n, cols, figsize=(3.4 * cols, 3.8 * rows_n),
                             squeeze=False, layout="constrained")
    for ax in axes.ravel():
        ax.axis("off")
    for n, (score, _, _, sim) in enumerate(ordered):
        ax = axes[n // cols][n % cols]
        view = cv2.GaussianBlur(sim.astype(np.float32), (0, 0), max(sigma_3m, 1e-3))
        ax.imshow(np.clip(view + 0.5, 0, 255).astype(np.uint8), cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{n + 1}. {score.name}\nnota {score.score:.0f}/100", fontsize=9)
    fig.suptitle("Candidatas simuladas, vistas a 3 m (mejor primero)", fontsize=12)
    fig.savefig(path, dpi=110, facecolor="white")
    plt.close(fig)


def write_audition(scores: list[PhotoScore], cfg: Config, path: Path, lines: dict[str, int]) -> None:
    ranked = sorted(scores, key=lambda s: -s.score)
    out = [
        "# Audicion de fotos",
        "",
        "El string art reproduce sombreado, no rasgos. Una cara iluminada de lado sale",
        "bien; una cara plana y quemada de luz se convierte en una mancha blanca.",
        "",
        "| foto | nota | cara/aro | rostro plano | nitidez | separacion | negro pleno | lineas |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in ranked:
        fill = f"{s.face_fill:.0%}" if s.face_found else "-"
        out.append(f"| {s.name} | **{s.score:.0f}** | {fill} | {s.flat_pct:.0%} "
                   f"| {s.sharpness:.1f} | {s.separation:.0f} | {s.black_pct:.0%} "
                   f"| {lines.get(s.name, 0)} |")
    out += ["", "Objetivos: cara/aro 55-75 %, rostro plano < 15 %, nitidez > 12,",
            "separacion > 40, negro pleno < 15 %.", "", "## Detalle", ""]
    for s in ranked:
        out.append(f"### {s.name} - {s.score:.0f}/100")
        for key, (weight, label) in CRITERIA.items():
            out.append(f"- {label}: {s.marks.get(key, 0):.2f} (peso {weight:.0%})")
        for note in s.notes:
            out.append(f"- AVISO: {note}")
        out.append("")
    out += [
        "## Como mejorar la eleccion",
        "",
        "1. Usa el **original** sin retocar: nada de blanco y negro previo ni filtros.",
        "   Las curvas las aplica `prep`, y necesita los medios tonos intactos.",
        "2. Busca **luz lateral**: la sombra del pomulo, la nariz y la mandibula es",
        "   justo lo que el hilo puede dibujar. La luz frontal de movil los borra.",
        "3. Que la cara ocupe entre el 55 y el 75 % del aro, mirando a camara.",
        "4. Fondo liso y de tono distinto al de la piel; sin manos ni objetos junto",
        "   a la cara compitiendo por el hilo.",
        "5. Foco en los ojos y resolucion alta (>1500 px de lado).",
        "6. Evita sonrisas con mucho diente: a esta escala se convierten en una",
        "   mancha clara con un borde oscuro.",
    ]
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
