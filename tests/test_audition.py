"""Audicion de candidatas: las medidas y la nota deben reflejar la foto."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from stringart.audition import collect_images, diagnose, write_audition
from stringart.config import Config
from stringart.prep import PrepResult

SIZE = 300
FACE = (60, 60, 180, 180)


def _prep(fill: float, flat: float, noise: float) -> PrepResult:
    """Recorte sintetico con una 'cara' de tono medio y ruido controlado."""
    rng = np.random.default_rng(0)
    luma = np.full((SIZE, SIZE), 60, np.float32)          # fondo oscuro
    fx, fy, fw, fh = FACE
    face = np.zeros((SIZE, SIZE), np.uint8)
    cv2.ellipse(face, (fx + fw // 2, fy + fh // 2), (int(fw * .42), int(fh * .48)),
                0, 0, 360, 255, -1)
    m = face.astype(bool)
    luma[m] = 150.0
    # borde suave: el salto del ovalo no debe contarse como detalle del rostro
    luma = cv2.GaussianBlur(luma, (0, 0), 4.0)
    luma[m] += noise * rng.standard_normal(int(m.sum())).astype(np.float32)
    burned = m & (rng.random((SIZE, SIZE)) < flat)
    luma[burned] = 255
    img = np.clip(luma, 0, 255).astype(np.uint8)
    side = int(round(max(fw, fh) / max(fill, 1e-6)))
    box = (fx, fy, int(fw * SIZE / side), int(fh * SIZE / side))
    return PrepResult(target=img, weights=np.ones((SIZE, SIZE), np.float32),
                      original=img, face=box if fill else None)


def test_una_cara_modelada_puntua_mas_que_una_quemada() -> None:
    bueno = diagnose("bueno", _prep(fill=0.65, flat=0.02, noise=22), SIZE)
    quemado = diagnose("quemado", _prep(fill=0.65, flat=0.55, noise=22), SIZE)
    assert bueno.score > quemado.score
    assert bueno.marks["modelado"] > quemado.marks["modelado"]
    assert quemado.flat_pct > 0.4
    assert any("quemado" in n for n in quemado.notes)


def test_una_foto_plana_pierde_nitidez() -> None:
    # sin pixeles quemados, para que la unica diferencia sea el detalle real
    nitido = diagnose("nitido", _prep(fill=0.65, flat=0.0, noise=30), SIZE)
    plano = diagnose("plano", _prep(fill=0.65, flat=0.0, noise=1.0), SIZE)
    assert nitido.sharpness > plano.sharpness
    assert nitido.marks["nitidez"] > plano.marks["nitidez"]
    assert any("detalle" in n for n in plano.notes)


def test_sin_cara_detectada_el_encuadre_no_puntua() -> None:
    s = diagnose("sin cara", _prep(fill=0.0, flat=0.02, noise=20), SIZE)
    assert not s.face_found
    assert s.marks["encuadre"] == 0.0
    assert any("cara" in n for n in s.notes)


def test_la_nota_esta_acotada_entre_0_y_100() -> None:
    for fill, flat, noise in ((0.65, 0.0, 40), (0.2, 0.9, 0.1)):
        s = diagnose("x", _prep(fill, flat, noise), SIZE)
        assert 0.0 <= s.score <= 100.0


def test_collect_images_filtra_por_extension(tmp_path) -> None:
    (tmp_path / "a.jpg").write_bytes(b"x")
    (tmp_path / "b.PNG").write_bytes(b"x")
    (tmp_path / "notas.txt").write_text("x")
    assert [p.name for p in collect_images(tmp_path)] == ["a.jpg", "b.PNG"]
    assert collect_images(tmp_path / "a.jpg") == [tmp_path / "a.jpg"]


def test_el_informe_de_audicion_ordena_por_nota(tmp_path) -> None:
    bueno = diagnose("bueno.jpg", _prep(0.65, 0.02, 25), SIZE)
    malo = diagnose("malo.jpg", _prep(0.30, 0.60, 1.0), SIZE)
    write_audition([malo, bueno], Config(), tmp_path / "a.md",
                   {"bueno.jpg": 2000, "malo.jpg": 1500})
    text = (tmp_path / "a.md").read_text(encoding="utf-8")
    assert text.index("bueno.jpg") < text.index("malo.jpg")
    assert "Como mejorar la eleccion" in text


def test_la_rejilla_de_ranking_se_genera_con_varias_candidatas(tmp_path) -> None:
    from stringart.audition import ranking_sheet

    rows = []
    for k, (fill, flat) in enumerate([(0.65, 0.02), (0.40, 0.50), (0.70, 0.20)]):
        prep = _prep(fill, flat, noise=20)
        rows.append((diagnose(f"f{k}.jpg", prep, SIZE), prep.original,
                     prep.target, prep.original))
    ranking_sheet(rows, tmp_path / "r.png", sigma_3m=1.0)
    assert (tmp_path / "r.png").stat().st_size > 5000


def test_los_overrides_por_foto_se_leen_y_se_validan(tmp_path) -> None:
    from stringart.audition import load_overrides

    assert load_overrides(None) == {}
    good = tmp_path / "ok.yaml"
    good.write_text("foto.jpg:\n  prep.face_near: [0.87, 0.4]\n", encoding="utf-8")
    assert load_overrides(good) == {"foto.jpg": {"prep.face_near": [0.87, 0.4]}}

    bad = tmp_path / "mal.yaml"
    bad.write_text("foto.jpg: 3\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_overrides(bad)
