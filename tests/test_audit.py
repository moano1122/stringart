"""`stringart audit`: pasa sobre un trabajo integro y falla ante cualquier alteracion."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from stringart.audit import run_audit, steps_in_pdf
from stringart.cli import app
from stringart.config import Config


@pytest.fixture(scope="module")
def built(tmp_path_factory) -> dict:
    root = tmp_path_factory.mktemp("audit")
    size = 420
    img = np.full((size, size), 200, np.uint8)
    cv2.circle(img, (size // 2 - 40, size // 2), 80, 45, -1)
    photo = root / "foto.png"
    cv2.imwrite(str(photo), img)
    cfg_path = root / "cfg.yaml"
    Config().override({"geometry.nails": 60, "geometry.work_px": 300, "geometry.min_gap": 6,
                       "solver.checkpoint_every": 0, "solver.max_lines": 250,
                       "solver.min_gain": 0.0, "prep.auto_face_weights": False,
                       "render.dpi": 72, "validation.baseline": False}).save(cfg_path)
    res = CliRunner().invoke(app, ["all", "-c", str(cfg_path), "-i", str(photo),
                                   "-j", "j", "-o", str(root / "out")])
    assert res.exit_code == 0, res.output
    return {"dir": root / "out" / "j", "photo": photo}


def _copy(built: dict, tmp_path: Path) -> Path:
    dst = tmp_path / "j"
    shutil.copytree(built["dir"], dst)
    return dst


def _names(audit) -> dict[str, bool]:
    return {c.name: c.ok for c in audit.checks}


def test_un_trabajo_integro_pasa_la_auditoria(built) -> None:
    audit = run_audit(built["dir"], image=built["photo"])
    assert audit.ok, [c for c in audit.checks if not c.ok]
    assert audit.lines == len(json.loads((built["dir"] / "solve.json").read_text())["path"]) - 1
    assert any("pixel a pixel" in c.name and c.ok for c in audit.checks)
    assert any("hash de la foto" in c.name and c.ok for c in audit.checks)


def test_un_clavo_cambiado_en_sequence_txt_hace_fallar_la_auditoria(built, tmp_path) -> None:
    d = _copy(built, tmp_path)
    path = [int(t) for t in (d / "sequence.txt").read_text(encoding="utf-8").split()]
    path[len(path) // 2] = (path[len(path) // 2] + 7) % 60          # un solo clavo distinto
    (d / "sequence.txt").write_text("\n".join(map(str, path)) + "\n", encoding="utf-8")

    audit = run_audit(d)
    assert not audit.ok
    names = _names(audit)
    assert names["sequence.txt es la secuencia resuelta (solve.json)"] is False
    assert names["sequence.json coincide"] is False
    assert any("pixel a pixel" in k and not v for k, v in names.items())


def test_un_render_ajeno_hace_fallar_la_auditoria(built, tmp_path) -> None:
    d = _copy(built, tmp_path)
    cfg = Config.load(d / "config.yaml")
    png = d / f"render_{cfg.render.dpi}dpi.png"
    img = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE)
    img[img.shape[0] // 2, img.shape[1] // 2] ^= 1                  # un unico pixel
    cv2.imwrite(str(png), img)
    audit = run_audit(d)
    assert not audit.ok
    assert any("pixel a pixel" in k and not v for k, v in _names(audit).items())


def test_una_foto_distinta_hace_fallar_el_hash(built, tmp_path) -> None:
    otra = tmp_path / "otra.png"
    cv2.imwrite(str(otra), np.zeros((50, 50), np.uint8))
    audit = run_audit(built["dir"], image=otra)
    names = _names(audit)
    assert names["hash de la foto original"] is False
    assert not audit.ok


def test_un_pdf_con_pasos_de_menos_se_detecta(built, tmp_path) -> None:
    pytest.importorskip("pypdfium2")
    d = built["dir"]
    path = [int(t) for t in (d / "sequence.txt").read_text(encoding="utf-8").split()]
    full = steps_in_pdf(d / "instructions.pdf", path)
    assert full == len(path) - 1
    # el mismo PDF ya no cubre una secuencia mas larga
    assert steps_in_pdf(d / "instructions.pdf", path + [path[-2]]) < len(path)


def test_el_comando_audit_sale_con_codigo_1_si_hay_discrepancias(built, tmp_path) -> None:
    d = _copy(built, tmp_path)
    (d / "sequence.csv").write_text("paso,desde,hasta,longitud_mm,acumulado_m\n", encoding="utf-8")
    res = CliRunner().invoke(app, ["audit", "-j", "j", "-o", str(tmp_path)])
    assert res.exit_code == 1
    assert "DISCREPANCIAS" in res.output


def test_el_comando_audit_sale_con_codigo_0_si_todo_cuadra(built) -> None:
    res = CliRunner().invoke(app, ["audit", "-j", "j", "-o", str(built["dir"].parent),
                                   "-i", str(built["photo"])])
    assert res.exit_code == 0, res.output
    assert "coherente" in res.output
