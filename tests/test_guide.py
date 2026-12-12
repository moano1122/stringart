"""guia.html: lleva la secuencia auditada, se puede volver a leer y audit la vigila."""

from __future__ import annotations

import json
import shutil

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from stringart.audit import run_audit
from stringart.cli import app
from stringart.config import Config
from stringart.export import build_steps
from stringart.guide import GUIDE_NAME, guide_payload, read_guide_payload, write_guide


@pytest.fixture()
def piece(tmp_path):
    cfg = Config().override({"geometry.nails": 60, "geometry.work_px": 300,
                             "geometry.min_gap": 6, "export.block_size": 10})
    path = [0, 20, 45, 10, 33, 55, 12, 40, 8, 25, 50, 3, 30]
    return cfg, path, build_steps(cfg, path)


def test_la_guia_embebe_la_secuencia_y_se_puede_releer(piece, tmp_path) -> None:
    cfg, path, steps = piece
    out = write_guide(cfg, "test", path, steps, tmp_path, image_hash="abc123")
    assert out.name == GUIDE_NAME and out.stat().st_size > 5000
    data = read_guide_payload(out)
    assert data["path"] == path
    assert data["config_hash"] == cfg.hash and data["image_hash"] == "abc123"
    assert data["block"] == 10 and data["nails"] == 60
    assert len(data["meters"]) == len(path)                     # un acumulado por paso
    assert data["meters"][0] == 0.0
    assert data["meters"][-1] == pytest.approx(steps[-1].cumulative_m)
    assert data["path_sha"] == guide_payload(cfg, "test", path, steps, "abc123")["path_sha"]


def test_la_guia_no_carga_nada_de_fuera_y_tiene_los_mandos(piece, tmp_path) -> None:
    cfg, path, steps = piece
    html = write_guide(cfg, "test", path, steps, tmp_path, "h").read_text(encoding="utf-8")
    assert "http://" not in html and "https://" not in html   # funciona sin conexion
    for word in ("siguiente", "atrás", "pausa", "continuar", "repite", "SpeechRecognition",
                 "speechSynthesis", "localStorage", "wakeLock"):
        assert word in html
    assert "__DATA__" not in html and "__JOB__" not in html


def test_el_titulo_lleva_el_nombre_del_trabajo(piece, tmp_path) -> None:
    cfg, path, steps = piece
    html = write_guide(cfg, "regalo", path, steps, tmp_path, "h").read_text(encoding="utf-8")
    assert "<title>Guía de bordado · regalo</title>" in html


@pytest.fixture(scope="module")
def built(tmp_path_factory) -> dict:
    root = tmp_path_factory.mktemp("guide")
    size = 420
    img = np.full((size, size), 200, np.uint8)
    cv2.circle(img, (size // 2 + 30, size // 2), 80, 45, -1)
    photo = root / "foto.png"
    cv2.imwrite(str(photo), img)
    cfg_path = root / "cfg.yaml"
    Config().override({"geometry.nails": 60, "geometry.work_px": 300, "geometry.min_gap": 6,
                       "solver.checkpoint_every": 0, "solver.max_lines": 200,
                       "solver.min_gain": 0.0, "prep.auto_face_weights": False,
                       "render.dpi": 72, "validation.baseline": False}).save(cfg_path)
    res = CliRunner().invoke(app, ["all", "-c", str(cfg_path), "-i", str(photo),
                                   "-j", "g", "-o", str(root / "out")])
    assert res.exit_code == 0, res.output
    return {"dir": root / "out" / "g"}


def test_export_genera_la_guia_con_la_secuencia_exportada(built) -> None:
    d = built["dir"]
    assert (d / GUIDE_NAME).exists()
    path = [int(t) for t in (d / "sequence.txt").read_text(encoding="utf-8").split()]
    assert read_guide_payload(d / GUIDE_NAME)["path"] == path


def test_audit_comprueba_la_guia_y_falla_si_se_altera(built, tmp_path) -> None:
    d = built["dir"]
    names = {c.name: c for c in run_audit(d).checks}
    assert names["guia.html lleva la misma secuencia y configuracion"].ok

    copia = tmp_path / "g"
    shutil.copytree(d, copia)
    html = (copia / GUIDE_NAME).read_text(encoding="utf-8")
    data = read_guide_payload(copia / GUIDE_NAME)
    data["path"][3] = (data["path"][3] + 1) % 60
    start = html.index('<script id="data" type="application/json">')
    end = html.index("</script>", start)
    tampered = html[:start] + '<script id="data" type="application/json">' + json.dumps(data) + html[end:]
    (copia / GUIDE_NAME).write_text(tampered, encoding="utf-8")

    audit = run_audit(copia)
    assert not audit.ok
    assert not {c.name: c for c in audit.checks}["guia.html lleva la misma secuencia y configuracion"].ok


# ---------------------------------------------------------------------------
# Logica de voz, sin microfono: se extrae del propio HTML y se ejercita en Python
# ---------------------------------------------------------------------------

import re as _re

from stringart.guide import TEMPLATE


def _command_table() -> list[tuple[str, "_re.Pattern[str]"]]:
    """Lee la tabla CMDS del JavaScript: ['nombre', /regex/] por linea, en orden."""
    block = TEMPLATE[TEMPLATE.index("const CMDS = ["):TEMPLATE.index("];", TEMPLATE.index("const CMDS = ["))]
    rows = _re.findall(r"\['(\w+)',\s*/(.+?)/\]", block)
    assert len(rows) == 9
    return [(name, _re.compile(pattern)) for name, pattern in rows]


def _parse(text: str) -> str | None:
    t = text.lower()
    for name, pattern in _command_table():
        if pattern.search(t):
            return name
    return None


@pytest.mark.parametrize("heard, expected", [
    ("siguiente", "next"), ("siguientes", "next"), ("si siguiente", "next"), ("el siguiente.", "next"),
    ("próximo", "next"), ("listo", "next"), ("dale", "next"), ("ya", "next"),
    ("sigue", "resume"), ("continúa", "resume"), ("continuar", "resume"), ("seguimos", "resume"),
    ("atrás", "back"), ("atras", "back"), ("vuelve", "back"), ("me equivoqué, vuelve", "back"),
    ("para", "pause"), ("pausa", "pause"), ("espera", "pause"),
    ("repite", "repeat"), ("cuál era", "repeat"),
    ("más lento", "slower"), ("mas lento", "slower"), ("despacio", "slower"),
    ("más rápido", "faster"), ("acelera", "faster"), ("rápido", "faster"),
    ("modo automático", "auto"), ("automatico", "auto"), ("modo manual", "manual"),
    ("avance solo, cada ocho segundos", None), ("avance a mano", None),
    ("ochenta y dos", None), ("ciento trece", None), ("retrocedo", None), ("adelante", None),
    ("puedes descansar", None), ("parar", None), ("paradero", None), ("bloque tres terminado", None),
])
def test_la_tabla_de_mandos_reconoce_lo_que_devuelve_un_reconocedor(heard, expected) -> None:
    assert _parse(heard) == expected


def test_sigue_es_continuar_y_no_siguiente() -> None:
    """El orden de la tabla importa: 'sigue' comparte raiz con 'siguiente'."""
    assert _parse("sigue") == "resume"
    assert _parse("siguiente") == "next"


def test_la_guia_nunca_pronuncia_una_orden_de_avanzar_o_retroceder() -> None:
    """Lo que dice la voz vuelve por el microfono: no puede darse ordenes a si misma.

    'pausa' y 'continuar' son idempotentes (pausar en pausa no hace nada); avanzar
    o retroceder no lo son, y un bucle ahi seria catastrofico.
    """
    js = TEMPLATE[TEMPLATE.index("<script>"):]
    spoken = _re.findall(r"(?:speak|announce)\(\s*'([^']*)'", js)
    spoken += _re.findall(r"'([^']*)'\s*\+\s*palabras", js)
    assert len(spoken) >= 6, spoken
    for phrase in spoken:
        cmd = _parse(phrase)
        # avanzar/retroceder no son idempotentes; cambiar de modo dispararia su propia locucion en bucle
        assert cmd not in ("next", "back", "auto", "manual"), f"la guia pronuncia una orden: {phrase!r} -> {cmd}"


def test_los_numeros_en_palabras_no_contienen_ordenes() -> None:
    """Ningun numero de clavo 0..999 leido en voz alta es una orden."""
    # se emula palabras(n) del JS con los mismos listados
    u = ['cero','uno','dos','tres','cuatro','cinco','seis','siete','ocho','nueve','diez','once','doce','trece',
         'catorce','quince','dieciséis','diecisiete','dieciocho','diecinueve','veinte','veintiuno','veintidós',
         'veintitrés','veinticuatro','veinticinco','veintiséis','veintisiete','veintiocho','veintinueve']
    t = ['','','','treinta','cuarenta','cincuenta','sesenta','setenta','ochenta','noventa']
    h = ['','ciento','doscientos','trescientos','cuatrocientos','quinientos','seiscientos','setecientos',
         'ochocientos','novecientos']

    def w(x: int) -> str:
        if x < 30:
            return u[x]
        if x < 100:
            return t[x // 10] + (' y ' + u[x % 10] if x % 10 else '')
        if x == 100:
            return 'cien'
        return h[x // 100] + (' ' + w(x % 100) if x % 100 else '')

    for n in range(0, 1000):
        assert _parse(w(n)) is None, (n, w(n))


# ---------------------------------------------------------------------------
# Servir la guia desde localhost (permiso del microfono persistente)
# ---------------------------------------------------------------------------


def test_serve_guide_sirve_la_guia_por_http(piece, tmp_path) -> None:
    import threading
    import urllib.error
    import urllib.request

    from stringart.guide import serve_guide

    cfg, path, steps = piece
    write_guide(cfg, "srv", path, steps, tmp_path, "h")
    server, url = serve_guide(tmp_path, port=0)          # puerto libre
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        assert url.startswith("http://127.0.0.1:") and url.endswith("/guia.html")
        with urllib.request.urlopen(url, timeout=5) as resp:
            body = resp.read().decode("utf-8")
            assert resp.status == 200
        assert '<script id="data" type="application/json">' in body
        assert json.loads(body[body.index('type="application/json">') + len('type="application/json">'):
                               body.index("</script>", body.index('type="application/json">'))])["path"] == path
        # solo sirve la carpeta del trabajo, nada por encima
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(url.replace("guia.html", "../cfg.yaml"), timeout=5)
    finally:
        server.shutdown()
        server.server_close()


def test_el_comando_guide_existe_y_exige_la_guia(tmp_path) -> None:
    res = CliRunner().invoke(app, ["guide", "--help"])
    assert res.exit_code == 0 and "localhost" in res.output
    res = CliRunner().invoke(app, ["guide", "-j", "nada", "-o", str(tmp_path), "--no-open"])
    assert res.exit_code != 0
    assert "guia.html" in res.output


def test_open_guide_prefiere_edge_o_chrome_y_si_no_el_navegador_por_defecto(tmp_path, monkeypatch) -> None:
    import subprocess
    import webbrowser

    from stringart import guide as gd

    launched: list[list[str]] = []
    monkeypatch.setattr(subprocess, "Popen", lambda args, **kw: launched.append(list(args)))
    fake = tmp_path / "Microsoft" / "Edge" / "Application"
    fake.mkdir(parents=True)
    (fake / "msedge.exe").write_bytes(b"")
    monkeypatch.setenv("ProgramFiles(x86)", str(tmp_path))
    monkeypatch.setenv("ProgramFiles", str(tmp_path / "nada"))
    monkeypatch.setenv("LocalAppData", str(tmp_path / "nada"))
    assert gd.open_guide("http://127.0.0.1:1/guia.html") == "Edge"
    assert launched and launched[0][1] == "http://127.0.0.1:1/guia.html"

    opened: list[str] = []
    monkeypatch.setattr(webbrowser, "open", lambda url: opened.append(url))
    monkeypatch.setenv("ProgramFiles(x86)", str(tmp_path / "nada"))
    assert gd.open_guide("http://127.0.0.1:1/guia.html") == "navegador por defecto"
    assert opened == ["http://127.0.0.1:1/guia.html"]


def test_la_guia_no_usa_dialogos_nativos_y_reiniciar_es_un_boton_con_confirmacion(piece, tmp_path) -> None:
    """confirm()/alert() los suprime Chromium sin avisar; la confirmacion va en la pagina."""
    cfg, path, steps = piece
    html = write_guide(cfg, "test", path, steps, tmp_path, "h").read_text(encoding="utf-8")
    js = html[html.index("<script>"):]
    assert "confirm(" not in js and "alert(" not in js and "prompt(" not in js
    assert '<button id="reset"' in html
    assert 'id="bno"' in html and "askReset" in js
    assert "sí, volver al paso 0" in js


# ---------------------------------------------------------------------------
# Progreso en fichero: progreso.json en la carpeta del trabajo
# ---------------------------------------------------------------------------


def test_write_progress_valida_contra_la_secuencia_y_escribe_atomico(tmp_path) -> None:
    from stringart.guide import PROGRESS_NAME, read_progress, write_progress

    (tmp_path / "sequence.txt").write_text("0\n20\n45\n10\n", encoding="utf-8")
    data = write_progress(tmp_path, 2, 45)
    assert data["step"] == 2 and data["nail"] == 45 and data["total"] == 3 and data["updated"]
    assert read_progress(tmp_path)["step"] == 2
    assert not (tmp_path / (PROGRESS_NAME + ".tmp")).exists()
    with pytest.raises(ValueError, match="fuera"):
        write_progress(tmp_path, 9, 0)
    with pytest.raises(ValueError, match="no el"):
        write_progress(tmp_path, 2, 10)                 # el paso 2 es el clavo 45
    assert read_progress(tmp_path)["step"] == 2         # los rechazos no tocan el fichero


def test_el_servidor_guarda_el_progreso_y_rechaza_lo_incoherente(piece, tmp_path) -> None:
    import threading
    import urllib.error
    import urllib.request

    from stringart.guide import PROGRESS_NAME, read_progress, serve_guide

    cfg, path, steps = piece
    write_guide(cfg, "srv", path, steps, tmp_path, "h")
    (tmp_path / "sequence.txt").write_text("\n".join(map(str, path)) + "\n", encoding="utf-8")
    server, url = serve_guide(tmp_path, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = url.rsplit("/", 1)[0]

    def post(where: str, body: bytes):
        req = urllib.request.Request(base + where, data=body, method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return r.status
        except urllib.error.HTTPError as e:
            return e.code

    try:
        assert post("/progress", json.dumps({"step": 3, "nail": path[3]}).encode()) == 204
        assert read_progress(tmp_path) == {**read_progress(tmp_path), "step": 3, "nail": path[3]}
        assert post("/progress", json.dumps({"step": 3, "nail": path[3] + 1}).encode()) == 409
        assert post("/progress", b"no es json") == 400
        assert post("/otra", json.dumps({"step": 1, "nail": path[1]}).encode()) == 405
        assert read_progress(tmp_path)["step"] == 3      # nada de lo rechazado se guardo
        with urllib.request.urlopen(base + "/" + PROGRESS_NAME, timeout=5) as r:
            assert json.loads(r.read())["step"] == 3
            assert r.headers.get("Cache-Control") == "no-store"
    finally:
        server.shutdown()
        server.server_close()


def test_la_guia_empuja_y_lee_el_progreso_del_servidor(piece, tmp_path) -> None:
    cfg, path, steps = piece
    js = write_guide(cfg, "t", path, steps, tmp_path, "h").read_text(encoding="utf-8")
    for needle in ("fetch('progress'", "keepalive: true", "fetch('progreso.json'", "ready = true"):
        assert needle in js, needle


# ---------------------------------------------------------------------------
# Meta (--stop-at): la pieza se da por definida en un paso; el resto es opcional
# ---------------------------------------------------------------------------


def test_la_meta_va_en_el_payload_y_se_valida(piece, tmp_path) -> None:
    cfg, path, steps = piece
    n = len(path) - 1
    assert guide_payload(cfg, "t", path, steps, "h")["goal"] is None
    assert guide_payload(cfg, "t", path, steps, "h", goal=5)["goal"] == 5
    for bad in (0, n + 1, -3):
        with pytest.raises(ValueError, match="stop_at"):
            guide_payload(cfg, "t", path, steps, "h", goal=bad)
    html = write_guide(cfg, "t", path, steps, tmp_path, "h", goal=5).read_text(encoding="utf-8")
    assert read_guide_payload(tmp_path / GUIDE_NAME)["goal"] == 5
    for needle in ("Objetivo alcanzado", "opcionales", "D.goal"):
        assert needle in html


def test_export_con_stop_at_escribe_la_meta_y_rechaza_valores_fuera_de_rango(built, tmp_path) -> None:
    import shutil

    d = tmp_path / "g"
    shutil.copytree(built["dir"], d)
    cfg_path = tmp_path / "cfg.yaml"
    Config.load(d / "config.yaml").save(cfg_path)
    n = len(json.loads((d / "solve.json").read_text(encoding="utf-8"))["path"]) - 1

    res = CliRunner().invoke(app, ["export", "-c", str(cfg_path), "-j", "g", "-o", str(tmp_path),
                                   "--stop-at", str(n - 1)])
    assert res.exit_code == 0, res.output
    assert read_guide_payload(d / GUIDE_NAME)["goal"] == n - 1
    assert "opcionales" in res.output

    res = CliRunner().invoke(app, ["export", "-c", str(cfg_path), "-j", "g", "-o", str(tmp_path),
                                   "--stop-at", str(n + 50)])
    assert res.exit_code != 0
    assert read_guide_payload(d / GUIDE_NAME)["goal"] == n - 1     # el fallo no toca la guia


def test_la_meta_no_se_pronuncia_como_orden() -> None:
    """El aviso de meta se lee en voz alta: tampoco puede contener 'siguiente' ni 'atras'."""
    js = TEMPLATE[TEMPLATE.index("<script>"):]
    start = js.index("'Objetivo alcanzado, paso '")
    spoken = js[start:js.index("), 1400);", start)]
    assert _parse(spoken.replace("' + palabras(k) + '", " doscientos ")) not in ("next", "back")



# ---------------------------------------------------------------------------
# Modo automatico
# ---------------------------------------------------------------------------


def test_la_guia_tiene_el_modo_automatico_y_sus_mandos(piece, tmp_path) -> None:
    cfg, path, steps = piece
    html = write_guide(cfg, "t", path, steps, tmp_path, "h").read_text(encoding="utf-8")
    for needle in ('id="mode"', 'id="interval"', 'id="countdown"', 'id="minus"', 'id="plus"',
                   "$('interval').oninput", "if (wanted === mode) return;", "setInterval(tick, 200)",
                   "function startAuto", "function stopAuto", "stringart-guia-intervalo"):
        assert needle in html, needle
    js = html[html.index("<script>"):]
    # en auto, "atras" deja el reloj parado y "siguiente" tras "para" solo reanuda
    assert "if (auto && paused) togglePause(false);" in js
    assert "back(); if (auto && !paused) togglePause(true, true);" in js


def test_las_locuciones_del_modo_automatico_tampoco_son_ordenes() -> None:
    for phrase in ("avance solo, cada ocho segundos", "avance a mano", "cada diez segundos", "reloj parado"):
        assert _parse(phrase) not in ("next", "back", "pause", "auto", "manual"), phrase
