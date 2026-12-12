"""Exportacion: secuencia reproducible, longitudes correctas y PDF de montaje."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from stringart.config import Config
from stringart.export import build_steps, write_pdf, write_sequence
from stringart.geometry import nail_positions_mm


@pytest.fixture()
def setup():
    cfg = Config().override({"geometry.nails": 60, "geometry.work_px": 300,
                             "geometry.min_gap": 6})
    path = [0, 20, 45, 10, 33, 55, 12]
    return cfg, path, build_steps(cfg, path)


def test_los_pasos_llevan_longitud_y_acumulado(setup) -> None:
    cfg, path, steps = setup
    pos = nail_positions_mm(cfg.geometry)
    assert len(steps) == len(path) - 1
    for k, step in enumerate(steps):
        assert (step.frm, step.to) == (path[k], path[k + 1])
        wrap = np.pi * cfg.geometry.nail_diameter_mm / 2.0
        assert step.length_mm == pytest.approx(
            float(np.hypot(*(pos[step.frm] - pos[step.to]))) + wrap, abs=0.1)
        assert step.length_mm <= cfg.geometry.ring_inner_mm + wrap + 0.1
    total = sum(s.length_mm for s in steps) / 1000.0
    assert steps[-1].cumulative_m == pytest.approx(total, abs=0.01)


def test_la_secuencia_es_reproducible(setup, tmp_path) -> None:
    cfg, path, steps = setup
    digests = []
    for _ in range(2):
        write_sequence(cfg, path, steps, tmp_path, image_hash="abc123")
        digests.append({f: hashlib.sha256((tmp_path / f).read_bytes()).hexdigest()
                        for f in ("sequence.txt", "sequence.csv", "sequence.json")})
    assert digests[0] == digests[1]


def test_los_ficheros_de_secuencia_tienen_el_contenido_esperado(setup, tmp_path) -> None:
    cfg, path, steps = setup
    write_sequence(cfg, path, steps, tmp_path, image_hash="abc123")

    assert (tmp_path / "sequence.txt").read_text(encoding="utf-8").split() == \
        [str(n) for n in path]

    with (tmp_path / "sequence.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == len(steps)
    assert rows[0]["desde"] == str(path[0]) and rows[0]["hasta"] == str(path[1])
    assert float(rows[-1]["acumulado_m"]) == pytest.approx(steps[-1].cumulative_m)

    data = json.loads((tmp_path / "sequence.json").read_text(encoding="utf-8"))
    assert data["path"] == path
    assert data["n_lines"] == len(steps)
    assert data["config_hash"] == cfg.hash          # trazabilidad
    assert data["image_hash"] == "abc123"


def test_el_pdf_incluye_portada_plantilla_y_secuencia(setup, tmp_path) -> None:
    cfg, path, steps = setup
    render = tmp_path / "render.png"
    import cv2

    cv2.imwrite(str(render), np.full((80, 80), 200, np.uint8))
    pdf = write_pdf(cfg, "test", path, steps, tmp_path, render,
                    [("Lineas", str(len(steps)))])
    blob = pdf.read_bytes()
    assert pdf.exists() and len(blob) > 5000
    assert blob.startswith(b"%PDF")
    # portada + como montarlo + 2 hojas de plantilla + al menos una de secuencia
    assert blob.count(b"/Type /Page") >= 5 or blob.count(b"/Type/Page") >= 5


def test_el_audio_desactivado_no_genera_nada(setup, tmp_path) -> None:
    from stringart.export import write_audio

    cfg, _, steps = setup
    assert write_audio(cfg, steps, tmp_path) == []
    assert not (tmp_path / "audio").exists()


def test_si_el_pdf_esta_bloqueado_se_escribe_con_otro_nombre_y_se_avisa(tmp_path, monkeypatch) -> None:
    from stringart import export as ex

    preferred = tmp_path / "instructions.pdf"
    preferred.write_bytes(b"viejo")
    real_open = Path.open

    def locked_open(self, mode="r", *args, **kwargs):
        if self == preferred and "a" in mode:
            raise PermissionError(13, "en uso por otro programa")
        return real_open(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", locked_open)
    notes: list[str] = []
    target = ex.writable_target(preferred, notes.append)
    assert target != preferred and target.parent == tmp_path
    assert target.name.startswith("instructions_") and target.suffix == ".pdf"
    assert notes and "no coincide" in notes[0]


def test_si_el_pdf_no_esta_bloqueado_se_usa_el_nombre_normal(tmp_path) -> None:
    from stringart import export as ex

    notes: list[str] = []
    preferred = tmp_path / "instructions.pdf"
    assert ex.writable_target(preferred, notes.append) == preferred
    assert notes == []
