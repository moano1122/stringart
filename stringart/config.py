"""Configuracion tipada del proyecto (pydantic v2). Todo parametrizable por YAML."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Base(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class Ellipse(Base):
    """Elipse del mapa de pesos, en coordenadas relativas 0..1 de la imagen de trabajo."""

    cx: float = Field(ge=0.0, le=1.0)
    cy: float = Field(ge=0.0, le=1.0)
    rx: float = Field(gt=0.0, le=1.0)
    ry: float = Field(gt=0.0, le=1.0)
    angle_deg: float = 0.0
    weight: float = Field(gt=0.0, le=8.0)
    label: str = ""


class Geometry(Base):
    ring_inner_mm: float = Field(350.0, gt=0)      # circulo de clavos
    ring_outer_mm: float = Field(400.0, gt=0)      # borde fisico del aro (informativo / PDF)
    nails: int = Field(221, ge=8, le=2000)
    nail_diameter_mm: float = Field(1.5, ge=0.0, le=10.0)   # para el hilo que rodea cada clavo
    start_angle_deg: float = 0.0                   # 0 = clavo 0 a las 12 en punto
    clockwise: bool = True
    work_px: int = Field(1000, ge=200, le=4000)    # resolucion de trabajo del solver
    min_gap: int = Field(15, ge=1)                 # separacion minima entre clavos de una cuerda

    @model_validator(mode="after")
    def _check(self) -> "Geometry":
        if self.min_gap > self.nails // 2:
            raise ValueError("min_gap demasiado grande: no quedaria ninguna cuerda")
        if self.ring_outer_mm < self.ring_inner_mm:
            raise ValueError("ring_outer_mm debe ser >= ring_inner_mm")
        return self

    @property
    def radius_mm(self) -> float:
        return self.ring_inner_mm / 2.0

    @property
    def mm_per_px(self) -> float:
        return self.ring_inner_mm / self.work_px

    @property
    def radius_px(self) -> float:
        return self.work_px / 2.0

    @property
    def center_px(self) -> float:
        return (self.work_px - 1) / 2.0


class Thread(Base):
    diameter_mm: float = Field(0.15, gt=0)
    line_darkness: float = Field(40.0, gt=0, le=255)  # oscuridad depositada por pasada (0..255)
    opacity: float = Field(1.0, gt=0, le=1.0)         # opacidad optica del hilo (1 = opaco)


class Prep(Base):
    crop: Literal["face", "center", "none"] = "center"
    face_ratio: float = Field(0.60, gt=0.1, le=1.0)
    center_xy: tuple[float, float] | None = None     # centro manual relativo 0..1
    face_near: tuple[float, float] | None = None     # en fotos de grupo: elige la cara
                                                     # mas cercana a este punto (0..1)
    face_box: tuple[int, int, int, int] | None = None  # (x, y, w, h) en pixeles de la foto
                                                       # original, cuando Haar falla
    crop_scale: float = Field(1.0, gt=0.1, le=4.0)   # zoom manual cuando crop != face
    clahe_clip: float = Field(2.0, ge=0.0)
    clahe_tile: int = Field(8, ge=1)
    auto_levels: bool = True          # normaliza la exposicion antes de la curva
    auto_levels_low: float = Field(2.0, ge=0.0, le=20.0)    # percentil que va a negro
    auto_levels_high: float = Field(98.0, ge=80.0, le=100.0)  # percentil que va a blanco
    black_point: int = Field(0, ge=0, le=254)
    white_point: int = Field(255, ge=1, le=255)
    gamma: float = Field(1.0, gt=0.05, le=5.0)
    output_black: int = Field(0, ge=0, le=200)    # el hilo no llega al negro puro
    output_white: int = Field(255, ge=55, le=255)
    rim_falloff_mm: float = Field(0.0, ge=0.0, le=60.0)  # atenua el peso junto al aro
    sigmoid_k: float = Field(0.0, ge=0.0, le=20.0)   # 0 = sigmoide desactivada
    sigmoid_center: float = Field(0.5, gt=0.0, lt=1.0)
    unsharp: float = Field(0.0, ge=0.0, le=3.0)
    unsharp_sigma: float = Field(2.0, gt=0.0)
    invert: bool = False
    # limpieza de fondo: aclara lo que no es el sujeto para que no gaste hilo
    background_mode: Literal["none", "vignette", "oval", "grabcut"] = "none"
    background_fade: float = Field(1.0, ge=0.0, le=1.0)      # 1 = fondo blanco del todo
    background_feather_mm: float = Field(12.0, ge=0.0, le=120.0)
    background_oval: tuple[float, float, float, float] | None = None  # cx, cy, rx, ry (0..1)
    background_weight: float = Field(0.6, gt=0.0, le=4.0)
    auto_face_weights: bool = True
    face_weight: float = Field(1.0, gt=0.0, le=8.0)   # todo el rostro frente al pelo/fondo
    eye_weight: float = Field(1.8, gt=0.0, le=8.0)
    mouth_weight: float = Field(1.5, gt=0.0, le=8.0)
    ellipses: list[Ellipse] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self) -> "Prep":
        if self.white_point <= self.black_point:
            raise ValueError("white_point debe ser > black_point")
        if self.output_white <= self.output_black:
            raise ValueError("output_white debe ser > output_black")
        return self


class Solver(Base):
    model: Literal["optical", "linear"] = "optical"
    max_lines: int = Field(4000, ge=1, le=100_000)
    min_gain: float = Field(0.02, ge=0.0, le=1.0)   # fraccion de la ganancia media inicial
    gain_window: int = Field(100, ge=10)
    len_pow: float = Field(0.5, ge=0.0, le=2.0)
    repeat_penalty: float = Field(0.35, ge=0.0, lt=1.0)
    max_reuse: int = Field(2, ge=1, le=10)
    overshoot: float = Field(20.0, ge=0.0)
    start_nail: int = Field(0, ge=0)
    checkpoint_every: int = Field(250, ge=0)
    seed: int = 0
    refine: bool = False
    refine_passes: int = Field(1, ge=1, le=10)
    refine_top_k: int = Field(3, ge=1, le=20)


class Render(Base):
    dpi: int = Field(300, ge=72, le=1200)
    view_distances_m: list[float] = Field(default_factory=lambda: [1.0, 3.0])
    view_px: int = Field(1200, ge=200, le=4000)
    paper_texture: float = Field(0.0, ge=0.0, le=1.0)
    animate: bool = False
    animation_every: int = Field(50, ge=1)
    animation_fps: int = Field(20, ge=1, le=60)


class Validation(Base):
    max_per_nail: int = Field(80, ge=1)
    min_ssim: float = Field(0.0, ge=0.0, le=1.0)
    thread_margin: float = Field(0.10, ge=0.0, le=1.0)
    baseline: bool = True


class Exporting(Base):
    block_size: int = Field(100, ge=10)
    tts: Literal["none", "pyttsx3", "gtts"] = "none"
    tts_lang: str = "es"
    tts_pause_s: float = Field(0.6, ge=0.0, le=10.0)
    tts_rate: int = Field(170, ge=60, le=400)
    tts_voice: str | None = None
    nail_label_every: int = Field(10, ge=1)


class Config(Base):
    geometry: Geometry = Field(default_factory=Geometry)
    thread: Thread = Field(default_factory=Thread)
    prep: Prep = Field(default_factory=Prep)
    solver: Solver = Field(default_factory=Solver)
    render: Render = Field(default_factory=Render)
    validation: Validation = Field(default_factory=Validation)
    export: Exporting = Field(default_factory=Exporting)

    @model_validator(mode="after")
    def _check(self) -> "Config":
        if self.solver.start_nail >= self.geometry.nails:
            raise ValueError("start_nail fuera de rango")
        return self

    # ---- serializacion / trazabilidad -------------------------------------
    def canonical(self) -> str:
        return json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))

    @property
    def hash(self) -> str:
        return hashlib.sha256(self.canonical().encode()).hexdigest()[:16]

    @property
    def geometry_hash(self) -> str:
        """Hash de lo que afecta a la cache de cuerdas (geometria + grosor de hilo)."""
        payload = {
            "geometry": self.geometry.model_dump(mode="json"),
            "diameter_mm": self.thread.diameter_mm,
            "version": 3,
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path | None) -> "Config":
        if path is None:
            return cls()
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls.model_validate(data)

    def override(self, dotted: dict[str, Any]) -> "Config":
        """Devuelve una copia con overrides tipo {"solver.max_lines": 3000}."""
        data = self.model_dump(mode="json")
        for key, value in dotted.items():
            if value is None:
                continue
            node: Any = data
            *parents, leaf = key.split(".")
            for part in parents:
                node = node[part]
            if leaf not in node:
                raise KeyError(f"parametro desconocido: {key}")
            node[leaf] = value
        return Config.model_validate(data)


def parse_overrides(items: list[str] | None) -> dict[str, Any]:
    """Convierte ['solver.max_lines=3000', ...] en un dict con valores YAML."""
    out: dict[str, Any] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"override invalido (esperado clave=valor): {item}")
        key, raw = item.split("=", 1)
        out[key.strip()] = yaml.safe_load(raw)
    return out
