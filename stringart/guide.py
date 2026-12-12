"""Guia de bordado en pantalla: `guia.html`, manos libres, voz y teclas.

Un unico fichero HTML con la secuencia embebida. No carga nada de fuera: la
voz sintetizada es la del navegador (funciona sin conexion) y el reconocimiento
de voz es el del navegador (Chrome/Edge, necesita conexion). Si el microfono
falla, siempre quedan las teclas y los botones en pantalla.

La secuencia embebida se toma del mismo `path` que `sequence.txt`, y `audit`
comprueba que siguen coincidiendo.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .config import Config
from .export import Step

GUIDE_NAME = "guia.html"


def guide_payload(cfg: Config, job: str, path: list[int], steps: list[Step],
                  image_hash: str, goal: int | None = None) -> dict:
    n = len(path) - 1
    if goal is not None and not 1 <= goal <= n:
        raise ValueError(f"stop_at debe estar entre 1 y {n}")
    return {
        "job": job,
        "config_hash": cfg.hash,
        "image_hash": image_hash,
        "nails": cfg.geometry.nails,
        "block": cfg.export.block_size,
        "goal": goal,                      # paso en el que la pieza se da por definida; el resto, opcional
        "path": list(path),
        "meters": [0.0] + [s.cumulative_m for s in steps],
        "total_m": steps[-1].cumulative_m if steps else 0.0,
        "path_sha": hashlib.sha256(" ".join(map(str, path)).encode()).hexdigest()[:16],
    }


def read_guide_payload(html: Path) -> dict:
    """Recupera el JSON embebido en una guia (para auditarla)."""
    text = html.read_text(encoding="utf-8")
    start = text.index('<script id="data" type="application/json">') + len(
        '<script id="data" type="application/json">')
    end = text.index("</script>", start)
    return json.loads(text[start:end])


PROGRESS_NAME = "progreso.json"


def write_progress(job_dir: Path, step: int, nail: int) -> dict:
    """Guarda el paso actual en la carpeta del trabajo, validado contra sequence.txt."""
    from datetime import datetime

    seq = job_dir / "sequence.txt"
    if seq.exists():
        path = [int(t) for t in seq.read_text(encoding="utf-8").split()]
        if not 0 <= step < len(path):
            raise ValueError(f"paso {step} fuera de la secuencia (0..{len(path) - 1})")
        if path[step] != nail:
            raise ValueError(f"el paso {step} es el clavo {path[step]}, no el {nail}")
        total = len(path) - 1
    else:
        total = None
    data = {"step": step, "nail": nail, "total": total,
            "updated": datetime.now().isoformat(timespec="seconds")}
    tmp = job_dir / (PROGRESS_NAME + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(job_dir / PROGRESS_NAME)              # escritura atomica: nunca un fichero a medias
    return data


def read_progress(job_dir: Path) -> dict | None:
    f = job_dir / PROGRESS_NAME
    if not f.exists():
        return None
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return None


def serve_guide(job_dir: Path, port: int = 8765, host: str = "127.0.0.1"):
    """Sirve la carpeta del trabajo en http://host:port y devuelve (servidor, url).

    Hace falta porque Chrome y Edge no recuerdan el permiso del microfono en
    paginas abiertas desde el disco (`file://`): cada reinicio del reconocedor
    -- y se reinicia solo tras unos segundos de silencio -- vuelve a pedirlo o
    lo deniega. En `localhost` el permiso se concede una vez y se queda.
    """
    from functools import partial
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

    class Quiet(SimpleHTTPRequestHandler):
        def log_message(self, *args):  # sin ruido en consola
            pass

        def do_POST(self):
            # la guia manda {step, nail} en cada paso: queda en progreso.json, en la
            # carpeta del trabajo, independiente del navegador y visible a simple vista
            if self.path.rstrip("/") != "/progress":
                self.send_error(405)
                return
            try:
                size = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(size) or b"{}")
                step, nail = int(body["step"]), int(body["nail"])
            except (ValueError, KeyError, TypeError):
                self.send_error(400, "se esperaba {step, nail}")
                return
            try:
                write_progress(Path(self.directory), step, nail)
            except ValueError as exc:
                self.send_error(409, str(exc))
                return
            self.send_response(204)
            self.end_headers()

        def end_headers(self):
            if self.path.endswith(PROGRESS_NAME):
                self.send_header("Cache-Control", "no-store")
            super().end_headers()

    handler = partial(Quiet, directory=str(job_dir))
    server = ThreadingHTTPServer((host, port), handler)
    url = f"http://{host}:{server.server_address[1]}/{GUIDE_NAME}"
    return server, url


SPEECH_BROWSERS = (
    ("Edge", ["msedge.exe"], ["ProgramFiles(x86)/Microsoft/Edge/Application",
                             "ProgramFiles/Microsoft/Edge/Application"]),
    ("Chrome", ["chrome.exe"], ["ProgramFiles/Google/Chrome/Application",
                               "ProgramFiles(x86)/Google/Chrome/Application",
                               "LocalAppData/Google/Chrome/Application"]),
)


def find_speech_browser() -> tuple[str, Path] | None:
    """Edge o Chrome instalados: son los unicos con reconocimiento de voz en la web."""
    import os

    for name, exes, folders in SPEECH_BROWSERS:
        for folder in folders:
            var, _, rest = folder.partition("/")
            base = os.environ.get(var) or os.environ.get(var.upper())
            if not base:
                continue
            for exe in exes:
                candidate = Path(base) / rest / exe
                if candidate.exists():
                    return name, candidate
    return None


def open_guide(url: str) -> str:
    """Abre la guia en Edge/Chrome si estan; si no, en el navegador por defecto."""
    import subprocess
    import webbrowser

    found = find_speech_browser()
    if found is not None:
        name, exe = found
        try:
            subprocess.Popen([str(exe), url], close_fds=True)
            return name
        except OSError:
            pass
    webbrowser.open(url)
    return "navegador por defecto"


def write_guide(cfg: Config, job: str, path: list[int], steps: list[Step], out_dir: Path,
                image_hash: str, goal: int | None = None) -> Path:
    payload = guide_payload(cfg, job, path, steps, image_hash, goal)
    html = TEMPLATE.replace("__DATA__", json.dumps(payload, ensure_ascii=False))
    html = html.replace("__JOB__", job)
    target = out_dir / GUIDE_NAME
    target.write_text(html, encoding="utf-8")
    return target


TEMPLATE = r"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1">
<title>Guía de bordado · __JOB__</title>
<style>
  :root { --bg:#0f1115; --fg:#f4f4f2; --dim:#8a8f98; --acc:#ffd166; --ok:#7bd88f; --warn:#ff7b72; }
  * { box-sizing:border-box; }
  html,body { height:100%; margin:0; background:var(--bg); color:var(--fg);
              font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
  body { display:flex; flex-direction:column; user-select:none; -webkit-user-select:none; }
  header { display:flex; justify-content:space-between; align-items:center; padding:10px 16px;
           font-size:clamp(14px,2.2vw,20px); color:var(--dim); }
  header b { color:var(--fg); }
  #bar { height:6px; background:#22262e; }
  #fill { height:100%; width:0; background:var(--acc); transition:width .2s; }
  main { flex:1; display:grid; grid-template-columns: 1fr 3fr 1fr; align-items:center;
         text-align:center; padding:0 2vw; }
  .side { color:var(--dim); font-size:clamp(28px,7vw,90px); line-height:1; }
  .side small { display:block; font-size:clamp(12px,1.6vw,18px); margin-bottom:.4em;
                letter-spacing:.08em; text-transform:uppercase; }
  #cur { font-size:clamp(120px,32vw,420px); font-weight:800; line-height:.95; color:var(--fg);
         font-variant-numeric: tabular-nums; }
  #hint { color:var(--acc); font-size:clamp(16px,2.6vw,28px); min-height:1.4em; margin-top:.3em; }
  footer { display:flex; gap:10px; padding:12px 16px 18px; }
  button { flex:1; font-size:clamp(18px,3vw,28px); padding:16px 8px; border:0; border-radius:14px;
           background:#22262e; color:var(--fg); cursor:pointer; }
  button.primary { background:var(--acc); color:#111; font-weight:700; flex:2; }
  button:active { transform:scale(.98); }
  #mic { width:auto; flex:0 0 auto; padding:16px 18px; }
  #mic.on { background:#1f4d2b; color:var(--ok); }
  #mic.off { background:#4d1f1f; color:var(--warn); }
  #banner { position:fixed; inset:0; display:none; align-items:center; justify-content:center;
            background:rgba(15,17,21,.94); text-align:center; padding:6vw; }
  #banner.show { display:flex; }
  #banner h1 { font-size:clamp(28px,6vw,64px); margin:0 0 .4em; color:var(--acc); }
  #banner p { font-size:clamp(16px,2.6vw,26px); color:var(--dim); margin:0 0 1.2em; }
  #banner button { flex:0 0 auto; padding:16px 40px; margin:0 8px; }
  button.mini { flex:0 0 auto; font-size:inherit; padding:4px 10px; border-radius:8px; color:var(--dim); }
  button.mini.on { background:#1f4d2b; color:var(--ok); }
  input, button { user-select:auto; -webkit-user-select:auto; }
  #ctrl { display:flex; align-items:center; justify-content:center; gap:18px; padding:6px 16px 0;
          font-size:clamp(16px,2.4vw,24px); color:var(--dim); }
  #ctrl .ritmo { display:flex; align-items:center; gap:10px; }
  button.ctrl { flex:0 0 auto; font-size:inherit; padding:10px 18px; border-radius:12px; min-width:2.6em; }
  button.ctrl.on { background:#1f4d2b; color:var(--ok); }
  #ctrl input[type=number] { width:3.2em; font-size:inherit; padding:8px 6px; text-align:center; }
  #countdown { color:var(--acc); min-width:9em; }
  #paused #cur { color:var(--dim); }
  #paused #hint { color:var(--warn); }
  .tiny { font-size:clamp(11px,1.4vw,14px); color:var(--dim); }
  #heard { color:var(--dim); font-size:clamp(13px,1.8vw,20px); min-height:1.3em; margin-top:.5em; }
  #heard.hit { color:var(--ok); }
  #heard.warn { color:var(--warn); }
  input[type=number] { width:6em; font-size:1em; background:#22262e; color:var(--fg); border:0;
                       border-radius:8px; padding:4px 8px; }
</style>
</head>
<body>
<header>
  <span>paso <b id="step">0</b> / <b id="total">0</b> · bloque <b id="blk">0</b></span>
  <span><b id="pct">0 %</b> · <b id="m">0</b> m de <span id="mt">0</span></span>
  <span class="tiny">ir al paso <input id="goto" type="number" min="0"> · <button id="reset" class="mini">reiniciar</button></span>
  <span id="status" class="tiny">micro: apagado</span>
</header>
<div id="bar"><div id="fill"></div></div>

<main>
  <div class="side"><small>anterior</small><span id="prev">–</span></div>
  <div><div id="cur">0</div><div id="hint"></div><div id="heard"></div></div>
  <div class="side"><small>siguiente</small><span id="next">–</span></div>
</main>

<div id="ctrl">
  <button id="mode" class="ctrl">modo: manual</button>
  <span class="ritmo">
    <button id="minus" class="ctrl">−</button>
    cada <input id="interval" type="number" min="2" max="60" step="1" inputmode="numeric"> s
    <button id="plus" class="ctrl">+</button>
  </span>
  <span id="countdown"></span>
</div>

<footer>
  <button id="back">◀ atrás</button>
  <button id="mic" class="off" title="micrófono">🎤</button>
  <button id="pause">pausa</button>
  <button id="fwd" class="primary">siguiente ▶</button>
</footer>

<div id="banner">
  <div>
    <h1 id="btitle"></h1>
    <p id="btext"></p>
    <button id="bok" class="primary">continuar</button>
    <button id="bno" hidden>cancelar</button>
  </div>
</div>

<script id="data" type="application/json">__DATA__</script>
<script>
(() => {
  const D = JSON.parse(document.getElementById('data').textContent);
  const N = D.path.length - 1;
  const KEY = 'stringart-guia-' + D.config_hash;
  const $ = id => document.getElementById(id);
  let k = 0, paused = false, listening = false, lastCmd = 0, rec = null, started = false;

  // ---- numeros en palabras (para que cualquier voz los lea en castellano) ----
  const U = ['cero','uno','dos','tres','cuatro','cinco','seis','siete','ocho','nueve','diez','once','doce','trece',
             'catorce','quince','dieciséis','diecisiete','dieciocho','diecinueve','veinte','veintiuno','veintidós',
             'veintitrés','veinticuatro','veinticinco','veintiséis','veintisiete','veintiocho','veintinueve'];
  const T = ['','','','treinta','cuarenta','cincuenta','sesenta','setenta','ochenta','noventa'];
  const H = ['','ciento','doscientos','trescientos','cuatrocientos','quinientos','seiscientos','setecientos',
             'ochocientos','novecientos'];
  function palabras(n) {
    if (n < 30) return U[n];
    if (n < 100) return T[Math.floor(n/10)] + (n % 10 ? ' y ' + U[n % 10] : '');
    if (n === 100) return 'cien';
    if (n < 1000) return H[Math.floor(n/100)] + (n % 100 ? ' ' + palabras(n % 100) : '');
    return (n < 2000 ? 'mil' : palabras(Math.floor(n/1000)) + ' mil') + (n % 1000 ? ' ' + palabras(n % 1000) : '');
  }

  // ---- voz sintetizada ----
  let voice = null;
  function pickVoice() {
    const vs = speechSynthesis.getVoices();
    voice = vs.find(v => /^es[-_]/i.test(v.lang) && /google|neural|online|sabina|helena|elvira|alvaro|laura|paulina/i.test(v.name))
         || vs.find(v => /^es[-_]/i.test(v.lang)) || null;
  }
  if ('speechSynthesis' in window) { pickVoice(); speechSynthesis.onvoiceschanged = pickVoice; }
  // Chrome pierde el 'onend' si recolecta la locucion, se queda en pausa tras un
  // cancel() y a veces no arranca la locucion siguiente si se encadena de golpe:
  // se guarda la referencia, se reanuda y se difiere el speak() unos milisegundos.
  window.__utterances = [];
  function speak(text, rate = 1.0) {
    if (!('speechSynthesis' in window)) return;
    const u = new SpeechSynthesisUtterance(text);
    u.lang = (voice && voice.lang) || 'es-ES'; u.rate = rate; if (voice) u.voice = voice;
    window.__utterances = [u];
    if (speechSynthesis.speaking || speechSynthesis.pending) speechSynthesis.cancel();
    setTimeout(() => { try { speechSynthesis.resume(); speechSynthesis.speak(u); } catch (e) {} }, 60);
  }

  // ---- estado y pantalla ----
  // El progreso se guarda en dos sitios: en el navegador (localStorage) y, si la
  // guia se sirve con `stringart guide`, en progreso.json dentro de la carpeta del
  // trabajo, que no depende del navegador ni del puerto. `ready` evita que el
  // primer render pise el fichero del servidor antes de haberlo leido.
  let ready = false, savedAt = null;
  const served = location.protocol.startsWith('http');
  function pushProgress() {
    if (!ready || !served) return;
    try {
      fetch('progress', { method: 'POST', keepalive: true, headers: { 'Content-Type': 'application/json' },
                          body: JSON.stringify({ step: k, nail: D.path[k] }) })
        .then(r => { if (r.ok) { savedAt = new Date(); status(listening ? 'escuchando' : 'apagado'); } })
        .catch(() => {});
    } catch (e) {}
  }
  async function pullProgress() {
    if (!served) return null;
    try {
      const r = await fetch('progreso.json', { cache: 'no-store' });
      if (!r.ok) return null;
      const p = await r.json();
      if (Number.isInteger(p.step) && p.step >= 0 && p.step <= N && D.path[p.step] === p.nail) return p;
    } catch (e) {}
    return null;
  }
  function save() { try { localStorage.setItem(KEY, String(k)); } catch (e) {} pushProgress(); }
  function load() { try { const v = parseInt(localStorage.getItem(KEY)); if (v >= 0 && v <= N) k = v; } catch (e) {} }
  const GOAL = D.goal || N;                           // meta: la pieza se da por definida aqui
  function render() {
    $('step').textContent = k;
    $('total').textContent = D.goal ? GOAL + ' (+' + (N - GOAL) + ' opcionales)' : N;
    $('blk').textContent = k === 0 ? 0 : Math.ceil(k / D.block);
    $('pct').textContent = Math.min(100, Math.round(100 * k / GOAL)) + ' %';
    $('m').textContent = D.meters[k].toFixed(1); $('mt').textContent = D.meters[GOAL].toFixed(0);
    $('fill').style.width = Math.min(100, 100 * k / GOAL) + '%';
    $('cur').textContent = D.path[k];
    $('prev').textContent = k > 0 ? D.path[k - 1] : '–';
    $('next').textContent = k < N ? D.path[k + 1] : '–';
    $('hint').textContent = paused ? 'PAUSA — di "continuar" o pulsa pausa'
                          : k === 0 ? 'ata el hilo en este clavo y di "siguiente"'
                          : k === N ? '¡terminado! remata en este clavo'
                          : k === GOAL && D.goal ? 'objetivo alcanzado: puedes rematar aquí'
                          : k > GOAL ? 'opcional (paso ' + k + ' de ' + N + ')' : '';
    document.body.id = paused ? 'paused' : '';
    $('goto').value = k;
    save();
  }
  function announce(prefix) {
    const n = D.path[k];
    speak((prefix ? prefix + '. ' : '') + palabras(n));
  }
  function banner(title, text, say) {
    $('btitle').textContent = title; $('btext').textContent = text;
    $('banner').classList.add('show'); speak(say, 0.95);
  }
  function closeBanner() {
    $('banner').classList.remove('show');
    $('bok').textContent = 'continuar'; $('bok').onclick = closeBanner; $('bno').hidden = true;
    if (mode === 'auto' && !paused) startAuto();      // el aviso detuvo el reloj; se reanuda al cerrarlo
  }

  function next() {
    if (paused || k >= N) { if (k >= N) announce('terminado'); return; }
    k += 1; render();
    if (D.goal && k === GOAL && k !== N) {
      announce();
      setTimeout(() => banner('Objetivo alcanzado',
        'Paso ' + k + ' · ' + D.meters[k].toFixed(1) + ' m. La pieza ya está definida: puedes rematar en este clavo. '
        + 'Los ' + (N - GOAL) + ' pasos restantes solo añaden densidad.',
        'Objetivo alcanzado, paso ' + palabras(k) + '. Puedes rematar en este clavo. Lo demás es opcional.'), 1400);
    } else if (k % D.block === 0 || k === N) {
      const b = Math.ceil(k / D.block);
      announce();
      setTimeout(() => banner(k === N ? '¡Pieza terminada!' : 'Bloque ' + b + ' terminado',
        'Paso ' + k + ' de ' + N + ' · ' + D.meters[k].toFixed(1) + ' m bordados. Buen momento para parar.',
        (k === N ? 'Pieza terminada. ' : 'Bloque ' + palabras(b) + ' terminado, paso ' + palabras(k) + '. ')
        + 'Puedes descansar.'), 1400);
    } else {
      announce();
    }
  }
  function back() {
    if (k <= 0) { speak('estás en el inicio'); return; }
    k -= 1; render(); announce('retrocedo');
  }
  function togglePause(force, silent) {
    paused = force === undefined ? !paused : force;
    render();
    if (paused) stopAuto(); else startAuto();
    if (!silent) speak(paused ? 'en pausa' : 'adelante. ' + palabras(D.path[k]));
  }

  // ---- modo automatico: avanza solo cada `interval` segundos ----
  // "para" detiene el reloj (si te quedas atras), "siguiente"/"ya" lo reanuda o
  // avanza ya si vas sobrado, "atras" retrocede y deja el reloj parado para que
  // corrijas con calma. "mas lento"/"mas rapido" ajustan el ritmo de 2 en 2 s.
  const MODE_KEY = 'stringart-guia-modo', INT_KEY = 'stringart-guia-intervalo';
  let mode = 'manual', interval = 8, timer = null, nextAt = 0;
  try { mode = localStorage.getItem(MODE_KEY) === 'auto' ? 'auto' : 'manual';
        const v = parseFloat(localStorage.getItem(INT_KEY)); if (v >= 2 && v <= 60) interval = v; } catch (e) {}
  function bannerShown() { return $('banner').classList.contains('show'); }
  function renderMode() {
    $('mode').textContent = 'modo: ' + (mode === 'auto' ? 'auto' : 'manual');
    $('mode').className = 'ctrl' + (mode === 'auto' ? ' on' : '');
    if (document.activeElement !== $('interval')) $('interval').value = interval;   // no pisar lo que se esta tecleando
    if (mode !== 'auto') $('countdown').textContent = '';
    try { localStorage.setItem(MODE_KEY, mode); localStorage.setItem(INT_KEY, String(interval)); } catch (e) {}
  }
  function stopAuto() { if (timer) { clearInterval(timer); timer = null; } $('countdown').textContent = mode === 'auto' ? (paused ? 'reloj parado' : '') : ''; }
  function resetClock() { nextAt = Date.now() + interval * 1000; }
  function tick() {
    if (mode !== 'auto' || paused) { stopAuto(); return; }
    if (bannerShown()) { resetClock(); $('countdown').textContent = 'reloj parado'; return; }
    const left = Math.max(0, (nextAt - Date.now()) / 1000);
    $('countdown').textContent = 'siguiente en ' + Math.ceil(left) + ' s';
    if (left <= 0) {
      if (k >= N) { stopAuto(); return; }
      next(); resetClock();
    }
  }
  function startAuto() {
    stopAuto();
    if (mode !== 'auto' || paused || bannerShown()) return;
    resetClock(); timer = setInterval(tick, 200); tick();
  }
  function setMode(m) {
    const wanted = m === 'auto' ? 'auto' : 'manual';
    if (wanted === mode) return;                      // idempotente: la orden de voz puede llegar repetida
    mode = wanted; renderMode();
    // las locuciones no dicen "automatico" ni "manual": el microfono las oiria y son ordenes
    if (mode === 'auto') { speak('avance solo, cada ' + palabras(Math.round(interval)) + ' segundos'); startAuto(); }
    else { stopAuto(); speak('avance a mano'); }
  }
  function setInterval_(s) {
    interval = Math.min(60, Math.max(2, Math.round(s))); renderMode();
    speak('cada ' + palabras(interval) + ' segundos');
    if (mode === 'auto' && !paused) startAuto();
  }

  // ---- reconocimiento de voz ----
  // Se reconoce por raices ("siguien" vale para "siguiente", "siguientes", "si siguiente"),
  // se miran todas las alternativas del reconocedor y se actua UNA vez por enunciado
  // (indice de resultado), no por tiempo: asi ni se duplica ni se descartan ordenes seguidas.
  // El orden importa: "sigue" (continuar) se comprueba antes que "siguien" (siguiente).
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  const CMDS = [
    ['resume', /contin[uú]|\bsigue\b|\bseguimos\b|\bvamos\b|reanud/],
    ['next',   /siguien|pr[oó]xim|\blisto\b|\bdale\b|\bya\b|\bok\b|\bvale\b|\botro\b/],
    ['back',   /atr[aá]s|vuelv|anterior|corrig|\berror\b/],
    ['pause',  /\bpara\b|\bpausa\b|\balto\b|\bespera\b|\bstop\b/],
    ['repeat', /repit|repet|\bcu[aá]l\b/],
    ['slower', /m[aá]s lento|despacio|\blento\b/],
    ['faster', /m[aá]s r[aá]pido|acelera|\br[aá]pido\b/],
    ['auto',   /autom[aá]tic/],
    ['manual', /\bmanual\b/],
  ];
  function parse(text) {
    const t = text.toLowerCase();
    for (const [cmd, re] of CMDS) if (re.test(t)) return cmd;
    return null;
  }
  // Chrome no cierra un enunciado hasta que hay silencio, y la voz de la guia lo
  // rellena: "ya", el numero leido y el siguiente "ya" caen en el mismo indice.
  // Por eso se cuenta cuantas ordenes lleva el enunciado y se actua cada vez que
  // aumenta, ejecutando la ultima que aparece.
  let acted = new Map();                              // indice de resultado -> ordenes ya atendidas
  function lastCommand(text) {
    const t = text.toLowerCase();
    let count = 0, last = null, lastPos = -1;
    for (const [cmd, re] of CMDS) {
      const g = new RegExp(re.source, 'g'); let m;
      while ((m = g.exec(t)) !== null) {
        count += 1; if (m.index >= lastPos) { lastPos = m.index; last = cmd; }
        if (m[0].length === 0) g.lastIndex += 1;
      }
    }
    return { cmd: last, count };
  }
  const NUMBERS = /^(?:[\d\s.,]|cero|uno|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|once|doce|trece|catorce|quince|dieci\S*|veint\S*|treinta|cuarenta|cincuenta|sesenta|setenta|ochenta|noventa|ciento?|\bmil\b|\by\b|\s)+$/i;
  function heard(text, cmd) {
    $('heard').textContent = 'oí: «' + text.trim() + '»' + (cmd ? '  →  ' + cmd : '');
    $('heard').className = cmd ? 'hit' : '';
  }
  function run(cmd) {
    const auto = mode === 'auto';
    if (cmd === 'resume') { if (paused) togglePause(false); else if (bannerShown()) closeBanner(); }
    else if (cmd === 'next') {
      if (bannerShown()) closeBanner();
      if (auto && paused) togglePause(false);          // en auto, "siguiente" tras "para" reanuda el reloj
      else { next(); if (auto) resetClock(); }         // ...y si vas sobrado, avanza ya y reinicia el reloj
    }
    else if (cmd === 'back') { back(); if (auto && !paused) togglePause(true, true); }
    else if (cmd === 'pause') { if (!paused) togglePause(true); }
    else if (cmd === 'repeat') announce();
    else if (cmd === 'slower') setInterval_(interval + 2);
    else if (cmd === 'faster') setInterval_(interval - 2);
    else if (cmd === 'auto' || cmd === 'manual') setMode(cmd);
  }
  function onResults(e) {
    for (let i = e.resultIndex; i < e.results.length; i++) {
      const r = e.results[i];
      let best = { cmd: null, count: 0 }, text = r[0].transcript;
      for (let j = 0; j < r.length; j++) {              // la alternativa con mas ordenes manda
        const d = lastCommand(r[j].transcript);
        if (d.count > best.count) { best = d; text = r[j].transcript; }
      }
      const done = acted.get(i) || 0;
      if (best.cmd && best.count > done) {
        acted.set(i, best.count);
        const now = Date.now(); if (now - lastCmd < 250) continue; lastCmd = now;
        heard(text, best.cmd); run(best.cmd);
      } else if (!best.cmd) {
        const echo = NUMBERS.test(text.trim());         // la guia oyendose a si misma
        heard(text + (r.isFinal ? '' : ' …') + (echo ? '  (eco de la voz)' : ''), null);
      }
    }
  }
  let recRunning = false, sessions = 0, lastErr = '';
  function status(text) {
    const hhmm = d => d.getHours().toString().padStart(2, '0') + ':' + d.getMinutes().toString().padStart(2, '0');
    $('status').textContent = 'micro: ' + text + ' · sesiones ' + sessions
      + (lastErr ? ' · último error ' + lastErr : '')
      + (savedAt ? ' · guardado ' + hhmm(savedAt) : (served ? '' : ' · sin guardado en fichero (abre con stringart guide)'));
  }
  function startMic() {
    if (!SR) { $('mic').textContent = 'sin voz'; $('mic').title = 'este navegador no reconoce voz: usa las teclas'; $('heard').textContent = 'este navegador no reconoce voz: usa las teclas o los botones'; return; }
    if (!rec) {
      rec = new SR();
      const nav = (navigator.language || '').toLowerCase();
      rec.lang = nav.startsWith('es') ? navigator.language : 'es-ES';
      rec.continuous = true; rec.interimResults = true; rec.maxAlternatives = 3;
      rec.onresult = onResults;
      rec.onstart = () => { recRunning = true; sessions += 1; acted = new Map(); $('mic').className = 'on';
        $('mic').title = 'escuchando (' + rec.lang + ')'; status('escuchando'); };
      rec.onend = () => { recRunning = false; $('mic').className = 'off'; if (listening) status('reiniciando…');
        if (listening) setTimeout(() => { if (listening && !recRunning) { try { rec.start(); } catch (e) { status('no arranca: ' + e.name); } } }, 120); };
      rec.onerror = e => {
        lastErr = e.error; status('error ' + e.error);
        if (e.error === 'not-allowed' || e.error === 'service-not-allowed') {
          listening = false; $('mic').className = 'off'; $('mic').title = 'micrófono denegado';
          $('heard').className = 'warn';
          $('heard').textContent = location.protocol === 'file:'
            ? 'Chrome no recuerda el permiso del micrófono en ficheros locales y lo deniega al reiniciar. Abre la guía con:  stringart guide -j ' + D.job
            : 'micrófono denegado: permítelo en el candado de la barra de direcciones, o usa las teclas';
        } else if (e.error === 'network') {
          $('heard').className = 'warn';
          $('heard').textContent = 'sin conexión: el reconocimiento de voz necesita internet; las teclas siguen funcionando';
        } else if (e.error === 'audio-capture') {
          $('heard').className = 'warn';
          $('heard').textContent = 'no se encuentra el micrófono: comprueba que está conectado y elegido en el navegador';
        }
      };
    }
    listening = true;
    if (!recRunning) { try { rec.start(); } catch (e) {} }
  }
  function stopMic() { listening = false; if (rec) { try { rec.stop(); } catch (e) {} } $('mic').className = 'off'; }

  // ---- arranque (la voz del navegador exige un gesto del usuario) ----
  function start() {
    if (started) return; started = true;
    if (navigator.wakeLock) navigator.wakeLock.request('screen').catch(() => {});
    startMic();
    announce(k === 0 ? 'ata el hilo en el clavo' : 'retomamos en el paso ' + palabras(k) + ', clavo');
  }
  $('fwd').onclick = () => { start(); if ($('banner').classList.contains('show')) closeBanner(); next(); };
  $('back').onclick = () => { start(); back(); };
  $('pause').onclick = () => { start(); togglePause(); };
  $('mic').onclick = () => { started = true; listening ? stopMic() : startMic(); };
  $('bok').onclick = closeBanner;
  // sin dialogos nativos (confirm/alert): Chromium los suprime sin avisar en
  // varias situaciones y con las manos ocupadas son un estorbo
  function reset() { k = 0; paused = false; closeBanner(); render(); announce('desde el principio. ata el hilo en el clavo'); }
  function askReset() {
    $('btitle').textContent = '¿Volver al paso 0?';
    $('btext').textContent = 'Estás en el paso ' + k + ' de ' + N + '. Esto borra el progreso guardado.';
    $('bok').textContent = 'sí, volver al paso 0'; $('bno').hidden = false;
    $('bok').onclick = reset;
    $('banner').classList.add('show');
  }
  $('bno').onclick = () => closeBanner();
  $('reset').onclick = e => { e.preventDefault(); askReset(); };
  $('goto').onchange = e => { const v = parseInt(e.target.value); if (v >= 0 && v <= N) { k = v; render(); announce('paso ' + palabras(k) + ', clavo'); } };
  document.addEventListener('keydown', e => {
    if (e.target.tagName === 'INPUT') return;
    // se acepta e.key y e.code: mandos de presentacion y pedales envian a veces solo el code
    const is = (...names) => names.includes(e.key) || names.includes(e.code);
    if (is(' ', 'Space', 'Spacebar', 'Enter', 'ArrowRight', 'PageDown', 'NumpadEnter')) { e.preventDefault(); start(); if ($('banner').classList.contains('show')) closeBanner(); next(); }
    else if (is('ArrowLeft', 'Backspace', 'PageUp')) { e.preventDefault(); start(); back(); }
    else if (is('p', 'P', 'KeyP', 'Escape')) { start(); togglePause(); }
    else if (is('r', 'R', 'KeyR')) { start(); announce(); }
    else if (is('a', 'A', 'KeyA')) { start(); setMode(mode === 'auto' ? 'manual' : 'auto'); }
    else if (is('+', 'NumpadAdd', 'Equal')) { setInterval_(interval + 1); }
    else if (is('-', 'NumpadSubtract', 'Minus')) { setInterval_(interval - 1); }
  });

  // gancho de pruebas: permite simular resultados del reconocedor sin microfono
  window.__guia = { parse, lastCommand, onResults, reset, askReset, next, back, setMode, setInterval_, run,
                    state: () => ({ k, paused, mode, interval, running: !!timer, acted: [...acted.entries()] }) };

  $('mode').onclick = () => { start(); setMode(mode === 'auto' ? 'manual' : 'auto'); };
  $('minus').onclick = () => { start(); setInterval_(interval - 1); };
  $('plus').onclick = () => { start(); setInterval_(interval + 1); };
  // al teclear se aplica en el acto (sin Intro) y sin locucion por cada digito
  $('interval').oninput = e => { const v = parseFloat(e.target.value); if (v >= 2 && v <= 60) { interval = Math.round(v); renderMode(); if (mode === 'auto' && !paused) startAuto(); } };
  $('interval').onchange = e => { const v = parseFloat(e.target.value); if (!(v >= 2 && v <= 60)) renderMode(); else setInterval_(v); };
  renderMode();
  load(); render();                                   // primero lo local (sin empujar al servidor)
  pullProgress().then(p => {
    if (p && p.step !== k) { k = p.step; render(); }  // el fichero del servidor manda
    ready = true; pushProgress();
    if (mode === 'auto') { paused = true; render(); } // en auto se arranca en pausa: nadie quiere que corra solo al abrir
    const when = p && p.updated ? ' Guardado el ' + new Date(p.updated).toLocaleString() + '.' : '';
    if (k === 0) banner('Guía de bordado · __JOB__', N + ' pasos · ' + D.total_m.toFixed(0) + ' m · avisa cada ' + D.block + ' pasos. ' +
      'Voz: "siguiente", "ya", "atrás", "para", "continuar", "repite". Teclas: espacio, ←, P, R.', '');
    else banner('Seguimos donde lo dejaste', 'Paso ' + k + ' de ' + N + ', clavo ' + D.path[k] + '.' + when, '');
  });
})();
</script>
</body>
</html>
"""
