"""Mini-app: el recorrido completo por HTTP y los casos que no deben pasar."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request

import cv2
import numpy as np
import pytest

from stringart.webapp import APP_MARKER, make_server

RING = {"diameter": 150, "nails": 60, "thread": 0.12}      # pequeno: rapido en los tests


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    out = tmp_path_factory.mktemp("app_out")
    srv, url = make_server(out, port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield {"url": url.rstrip("/"), "out": out, "app": srv.app}
    srv.shutdown()
    srv.server_close()


def call(server, method: str, path: str, body=None, headers=None, raw=False):
    data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
    req = urllib.request.Request(server["url"] + path, data=data, method=method,
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            payload = r.read()
            return r.status, (payload if raw else json.loads(payload or b"{}"))
    except urllib.error.HTTPError as e:
        payload = e.read()
        return e.code, (payload if raw else json.loads(payload or b"{}"))


def _photo() -> bytes:
    img = np.full((400, 300), 235, np.uint8)
    cv2.circle(img, (150, 170), 90, 70, -1)
    cv2.ellipse(img, (150, 330), (120, 60), 0, 0, 360, 110, -1)
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes()


@pytest.fixture(scope="module")
def solved(server):
    status, up = call(server, "POST", "/api/upload", _photo(), {"X-Filename": "prueba.png"})
    assert status == 200 and up["width"] == 300
    status, job = call(server, "POST", "/api/solve",
                       {"image_id": up["image_id"], **RING, "crop": "center", "recommended": 200})
    assert status == 200, job
    for _ in range(600):
        status, st = call(server, "GET", f"/api/status?job={job['job']}")
        if st["state"] != "running":
            break
        time.sleep(0.2)
    assert st["state"] == "done", st
    return {"image_id": up["image_id"], "job": job["job"], "status": st}


def test_la_pagina_y_las_recomendaciones(server) -> None:
    status, html = call(server, "GET", "/", raw=True)
    assert status == 200 and b"String art" in html and b"/api/suggest" in html
    status, s = call(server, "GET", "/api/suggest?d=350")
    assert status == 200 and s["nails"] == 220 and s["thread_mm"] == 0.15 and s["lines"] == 1750
    status, s = call(server, "GET", "/api/suggest?d=350&nails=180&thread=0.2")
    assert s["nails"] == 180 and s["thread_mm"] == 0.2 and s["recommended"]["nails"] == 220
    status, err = call(server, "GET", "/api/suggest?d=5")
    assert status == 400 and "diametro" in err["error"]


def test_subir_algo_que_no_es_una_imagen(server) -> None:
    status, err = call(server, "POST", "/api/upload", b"esto no es una foto", {"X-Filename": "x.jpg"})
    assert status == 400 and "imagen" in err["error"]


def test_prep_devuelve_el_objetivo(server, solved) -> None:
    status, r = call(server, "POST", "/api/prep", {"image_id": solved["image_id"], **RING, "crop": "center"})
    assert status == 200 and r["target"].startswith("data:image/png;base64,")
    assert 0 <= r["score"] <= 100
    assert any("foto pequena" in w for w in r["warnings"])     # la de prueba tiene 300x400 px


def test_el_calculo_deja_margen_por_encima_de_la_recomendada(solved) -> None:
    st = solved["status"]
    assert st["total"] >= 700                             # max(1.6 x 200, 200 + 500)
    assert 0 < st["n_lines"] <= st["total"]
    assert len(st["meters"]) == st["n_lines"] + 1
    assert st["meters"] == sorted(st["meters"])           # hilo acumulado: no decrece


def test_la_vista_previa_suma_y_resta_lineas_sin_derivar(server, solved) -> None:
    job, n = solved["job"], solved["status"]["n_lines"]

    def png(lines: int, view: str = "0") -> np.ndarray:
        status, raw = call(server, "GET", f"/api/preview?job={job}&lines={lines}&view={view}", raw=True)
        assert status == 200
        return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)

    half = png(n // 2)
    full = png(n)
    assert full.mean() < half.mean()                      # mas lineas, mas oscuro
    again = png(n // 2)                                   # vuelve atras restando
    assert np.abs(again.astype(int) - half.astype(int)).max() <= 1
    assert png(n, "3").shape == full.shape
    status, _ = call(server, "GET", f"/api/preview?job={job}&lines=10&view=target", raw=True)
    assert status == 200


def test_exportar_deja_una_pieza_auditada_y_bordable(server, solved) -> None:
    n = solved["status"]["n_lines"] - 20
    status, r = call(server, "POST", "/api/export", {"job": solved["job"], "lines": n, "name": "prueba-1"})
    assert status == 200, r
    assert r["audit_ok"], [c for c in r["checks"] if not c["ok"]]
    folder = server["out"] / "prueba-1"
    for f in ("config.yaml", "solve.json", "sequence.txt", "sequence.csv", "sequence.json",
              "instructions.pdf", "guia.html", "render_3m.png", APP_MARKER):
        assert (folder / f).exists(), f
    path = [int(t) for t in (folder / "sequence.txt").read_text().split()]
    assert len(path) == n + 1                             # el prefijo elegido, ni una linea mas

    status, pdf = call(server, "GET", r["pdf"], raw=True)
    assert status == 200 and pdf.startswith(b"%PDF")
    status, html = call(server, "GET", r["guide"], raw=True)
    assert status == 200 and b"application/json" in html

    status, _ = call(server, "POST", "/jobs/prueba-1/progress", {"step": 3, "nail": path[3]}, raw=True)
    assert status == 204
    assert json.loads((folder / "progreso.json").read_text())["step"] == 3
    status, _ = call(server, "POST", "/jobs/prueba-1/progress", {"step": 3, "nail": path[3] + 1}, raw=True)
    assert status == 409                                  # un clavo que no toca: rechazado

    status, again = call(server, "POST", "/api/export", {"job": solved["job"], "lines": n, "name": "prueba-1"})
    assert status == 200                                  # reexportar en su propia carpeta: si


def test_no_sobrescribe_carpetas_que_no_creo_la_app(server, solved) -> None:
    ajena = server["out"] / "mi-pieza-de-verdad"
    ajena.mkdir()
    (ajena / "sequence.txt").write_text("0\n5\n")
    status, err = call(server, "POST", "/api/export", {"job": solved["job"], "lines": 50, "name": ajena.name})
    assert status == 409 and "no la creo la app" in err["error"]
    assert (ajena / "sequence.txt").read_text() == "0\n5\n"


@pytest.mark.parametrize("name", ["../fuera", "a/b", "", " ", "x" * 60, "con espacio"])
def test_nombres_de_exportacion_peligrosos(server, solved, name) -> None:
    status, err = call(server, "POST", "/api/export", {"job": solved["job"], "lines": 50, "name": name})
    assert status == 400


@pytest.mark.parametrize("path", ["/jobs/prueba-1/../config.yaml", "/jobs/..%2F..%2Fsecreto/x",
                                  "/jobs/prueba-1/%2E%2E/%2E%2E/pyproject.toml", "/jobs/nada/x.pdf"])
def test_no_se_puede_leer_fuera_de_las_piezas(server, path) -> None:
    status, _ = call(server, "GET", path, raw=True)
    assert status == 404


def test_errores_claros_con_ids_desconocidos(server) -> None:
    assert call(server, "GET", "/api/status?job=nope")[0] == 404
    assert call(server, "POST", "/api/prep", {"image_id": "nope", **RING})[0] == 404
    assert call(server, "POST", "/api/prep", {"image_id": "x", **RING, "crop": "raro"})[0] == 400
    assert call(server, "GET", "/no-existe", raw=True)[0] == 404


def test_la_densidad_recomendada_se_mide_con_los_metros_reales() -> None:
    from stringart.webapp import recommended_prefix

    # lineas de 0,2 m: 0,85 capas en un disco de 350 mm con hilo de 0,15 mm = 545 m -> 2726 lineas
    meters = [0.2 * k for k in range(4001)]
    rec = recommended_prefix(meters, 350, 0.15)
    assert abs(rec - 2726) <= 10 and rec % 10 == 0
    # si el solver paro antes de llegar, se recomienda todo lo calculado
    assert recommended_prefix(meters[:1001], 350, 0.15) == 1000


def test_el_estado_trae_la_recomendada_de_esta_foto(solved) -> None:
    st = solved["status"]
    assert 10 <= st["recommended"] <= st["n_lines"]
