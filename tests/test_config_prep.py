"""Configuracion tipada y preprocesado."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from pydantic import ValidationError

from stringart.config import Config, parse_overrides
from stringart.geometry import circle_mask
from stringart.prep import run_prep, tone_curve, weight_map


def test_hash_estable_y_sensible_a_los_cambios() -> None:
    a, b = Config(), Config()
    assert a.hash == b.hash
    assert a.override({"solver.max_lines": 123}).hash != a.hash
    # la cache de cuerdas solo depende de geometria y grosor de hilo
    assert a.override({"solver.max_lines": 123}).geometry_hash == a.geometry_hash
    assert a.override({"geometry.min_gap": 20}).geometry_hash != a.geometry_hash


def test_overrides_por_ruta_con_puntos() -> None:
    cfg = Config().override(parse_overrides(["solver.max_lines=3000", "thread.opacity=0.8"]))
    assert cfg.solver.max_lines == 3000
    assert cfg.thread.opacity == pytest.approx(0.8)
    with pytest.raises(KeyError):
        Config().override({"solver.no_existe": 1})
    with pytest.raises(ValueError):
        parse_overrides(["sin_igual"])


def test_rechaza_configuraciones_imposibles() -> None:
    with pytest.raises(ValidationError):
        Config().override({"prep.white_point": 10, "prep.black_point": 200})
    with pytest.raises(ValidationError):
        Config().override({"geometry.ring_outer_mm": 100})
    with pytest.raises(ValidationError):
        Config().override({"solver.start_nail": 9999})
    with pytest.raises(ValidationError):
        Config().override({"solver.model": "magico"})


def test_guardar_y_cargar_yaml(tmp_path) -> None:
    cfg = Config().override({"geometry.nails": 180, "prep.sigmoid_k": 4.0})
    cfg.save(tmp_path / "c.yaml")
    assert Config.load(tmp_path / "c.yaml").hash == cfg.hash


def test_la_curva_tonal_es_monotona() -> None:
    ramp = np.arange(256, dtype=np.uint8).reshape(1, 256)
    p = Config().override({"prep.clahe_clip": 0.0, "prep.sigmoid_k": 6.0,
                           "prep.gamma": 0.8, "prep.output_black": 25}).prep
    out = tone_curve(ramp, p).astype(int).ravel()
    assert (np.diff(out) >= 0).all()
    assert out[0] >= 25 and out[-1] == 255


def test_el_mapa_de_pesos_atenua_fondo_y_borde() -> None:
    size = 200
    luma = np.full((size, size), 128, np.uint8)
    luma[:, 150:] = 255                                    # fondo de papel
    w = weight_map(size, [], background_weight=0.5, luma=luma, rim_falloff_px=20)
    assert w[100, 100] == pytest.approx(1.0, abs=0.02)     # sujeto
    assert w[100, 180] < 0.7                               # fondo blanco
    assert w[100, 199] < 0.05                              # junto al aro, atenuado
    assert w[0, 0] == 0.0                                  # fuera del aro
    assert w[~circle_mask(size)].max() == 0.0


def test_prep_produce_objetivo_enmascarado_y_pesos(tmp_path) -> None:
    size = 400
    img = np.random.default_rng(0).integers(0, 255, (size, size), dtype=np.uint8)
    src = tmp_path / "in.png"
    cv2.imwrite(str(src), img)
    cfg = Config().override({"geometry.work_px": 300, "prep.auto_face_weights": False})
    result = run_prep(src, cfg)

    assert result.target.shape == (300, 300)
    assert result.weights.shape == (300, 300)
    mask = circle_mask(300)
    assert (result.target[~mask] == 255).all()             # blanco fuera del aro
    assert (result.weights[~mask] == 0).all()


def test_skip_prep_rechaza_una_imagen_que_no_cumple(tmp_path) -> None:
    src = tmp_path / "small.png"
    cv2.imwrite(str(src), np.full((400, 400), 128, np.uint8))
    with pytest.raises(ValueError, match="skip-prep"):
        run_prep(src, Config(), skip=True)


def test_skip_prep_acepta_una_imagen_valida(tmp_path) -> None:
    size = 1000
    img = np.full((size, size), 255, np.uint8)
    img[circle_mask(size)] = 90
    src = tmp_path / "ok.png"
    cv2.imwrite(str(src), img)
    cfg = Config().override({"prep.auto_face_weights": False})
    result = run_prep(src, cfg, skip=True)
    assert result.target.shape == (cfg.geometry.work_px,) * 2
    assert any("skip-prep" in n for n in result.notes)


def test_la_limpieza_de_fondo_aclara_las_esquinas_y_respeta_el_sujeto() -> None:
    from stringart.prep import fade_background, subject_mask

    size = 300
    gray = np.full((size, size), 100, np.uint8)
    p = Config().override({"prep.background_mode": "vignette",
                           "prep.background_feather_mm": 15.0}).prep
    subject, used = subject_mask(gray, None, p, mm_per_px=350 / size)
    assert used == "vignette"
    assert subject[size // 2, size // 2] == pytest.approx(1.0)   # centro intacto
    assert subject[size // 2, size - 3] < 0.2                    # borde aclarado

    faded = fade_background(gray, subject, fade=1.0)
    assert faded[size // 2, size // 2] == 100
    assert faded[size // 2, size - 3] > 230


def test_el_ovalo_de_fondo_se_puede_fijar_a_mano() -> None:
    from stringart.prep import subject_mask

    size = 300
    p = Config().override({"prep.background_mode": "oval",
                           "prep.background_oval": [0.3, 0.3, 0.15, 0.15],
                           "prep.background_feather_mm": 5.0}).prep
    subject, used = subject_mask(np.zeros((size, size), np.uint8), None, p, 350 / size)
    assert used == "oval"
    assert subject[90, 90] > 0.9          # dentro del ovalo pedido
    assert subject[240, 240] < 0.1        # lejos de el


def test_sin_limpieza_el_objetivo_no_cambia(tmp_path) -> None:
    img = np.random.default_rng(1).integers(0, 255, (600, 600), dtype=np.uint8)
    src = tmp_path / "x.png"
    cv2.imwrite(str(src), img)
    base = Config().override({"geometry.work_px": 300, "prep.auto_face_weights": False})
    limpio = base.override({"prep.background_mode": "oval", "prep.background_fade": 0.0})
    assert np.array_equal(run_prep(src, base).target, run_prep(src, limpio).target)


def test_la_carga_respeta_la_orientacion_exif(tmp_path) -> None:
    from PIL import Image

    from stringart.prep import load_gray

    img = Image.new("L", (120, 60), 40)
    img.paste(220, (0, 0, 30, 20))                      # marca en la esquina
    src = tmp_path / "exif.jpg"
    exif = img.getexif()
    exif[274] = 6                                       # Orientation: girar 90 grados
    img.save(src, exif=exif)

    gray, notes = load_gray(src)
    assert gray.shape == (120, 60)                      # llega de pie, no tumbada
    assert any("EXIF" in n for n in notes)


def test_la_carga_aplana_transparencia_sobre_blanco(tmp_path) -> None:
    from PIL import Image

    from stringart.prep import load_gray

    img = Image.new("RGBA", (40, 40), (0, 0, 0, 0))     # todo transparente
    src = tmp_path / "alpha.png"
    img.save(src)
    gray, _ = load_gray(src)
    assert gray.shape == (40, 40)
    assert (gray == 255).all()


def test_la_carga_avisa_de_ficheros_ilegibles(tmp_path) -> None:
    from stringart.prep import load_gray

    bad = tmp_path / "roto.jpg"
    bad.write_bytes(b"esto no es una imagen")
    with pytest.raises(FileNotFoundError):
        load_gray(bad)


def _dos_caras(tmp_path):
    """Foto sintetica con dos ovalos claros sobre fondo oscuro."""
    img = np.full((600, 900), 40, np.uint8)
    for cx, r in ((250, 120), (700, 70)):                # una grande y una pequena
        cv2.ellipse(img, (cx, 300), (r, int(r * 1.25)), 0, 0, 360, 200, -1)
    src = tmp_path / "dos.png"
    cv2.imwrite(str(src), img)
    return src


def test_face_box_fija_la_cara_cuando_la_deteccion_falla(tmp_path) -> None:
    src = _dos_caras(tmp_path)
    cfg = Config().override({"geometry.work_px": 300, "prep.crop": "face",
                             "prep.face_box": [640, 220, 140, 170]})
    result = run_prep(src, cfg)
    assert result.face is not None
    assert any("fijada a mano" in n for n in result.notes)
    # el recorte se centra en la caja pedida, no en el ovalo grande
    assert any("640" in n for n in result.notes)


def test_face_near_elige_la_cara_indicada() -> None:
    from stringart.prep import detect_face

    gray = np.full((600, 900), 40, np.uint8)
    for cx, r in ((250, 120), (700, 70)):
        cv2.ellipse(gray, (cx, 300), (r, int(r * 1.25)), 0, 0, 360, 200, -1)
    grande = detect_face(gray)
    if grande is None:                                   # las cascadas no ven ovalos
        pytest.skip("la cascada no detecta caras sinteticas")
    cerca = detect_face(gray, near=(0.78, 0.5))
    assert cerca is not None
    assert cerca[0] > grande[0]                          # se fue a la de la derecha


def test_auto_levels_normaliza_la_exposicion() -> None:
    from stringart.prep import tone_curve

    apagada = np.linspace(90, 150, 256, dtype=np.float32).reshape(16, 16).astype(np.uint8)
    p_on = Config().override({"prep.clahe_clip": 0.0, "prep.sigmoid_k": 0.0}).prep
    p_off = Config().override({"prep.clahe_clip": 0.0, "prep.sigmoid_k": 0.0,
                               "prep.auto_levels": False}).prep
    con = tone_curve(apagada, p_on)
    sin = tone_curve(apagada, p_off)
    spread = lambda a: int(a.max()) - int(a.min())
    assert spread(con) > spread(sin) * 2                  # usa todo el rango
    assert con.min() < 20 and con.max() > 235
