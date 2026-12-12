# stringart

Convierte una foto en la secuencia de hilo que hay que bordar sobre un aro de
clavos, y **simula el resultado físicamente** antes de clavar el primer clavo:
grosor real del hilo, oscurecimiento por capas y cómo se ve a 1 y a 3 metros.

Incluye una **mini‑app en el navegador** para hacerlo todo sin tocar la línea
de comandos, un PDF de montaje con la **plantilla del aro a escala 1:1**, y una
**guía manos libres** que canta cada clavo en voz alta mientras bordas.

---

## Instalación

Necesitas Python 3.10 o superior.

```bash
git clone <url-del-repositorio> stringart
cd stringart
python -m venv .venv
# Windows:  .venv\Scripts\activate      macOS / Linux:  source .venv/bin/activate
pip install -e ".[dev]"
```

## Uso rápido: la mini‑app

```bash
stringart app
```

Se abre en el navegador (`http://127.0.0.1:8770`). Todo ocurre en tu equipo:
la foto no sale de él.

1. **Tu aro.** Escribe el diámetro del círculo de clavos. La app propone el
   número de clavos, el grosor del hilo y la densidad; todo se puede editar
   («restablecer los recomendados» vuelve a la propuesta).
2. **Foto.** Arrástrala o usa la de ejemplo. Verás el *objetivo*: la foto
   recortada al aro y preparada para hilo, con una **nota de aptitud** de 0 a
   100 y avisos si es pequeña, plana o está quemada.
3. **Calcular.** Unos segundos. Se calcula una sola vez y con margen.
4. **Densidad.** Mueve el deslizador y la vista previa cambia al instante:
   cobertura, metros de hilo a comprar y horas de bordado. Juzga en la pestaña
   **«Visto a 3 m»**: es como se verá colgada.
5. **Exportar.** Escribe en `output/<nombre>/` el PDF de montaje, la guía y la
   secuencia, y pasa una **auditoría** que comprueba que lo exportado reproduce
   exactamente la simulación.

¿Por qué el deslizador no recalcula nada? El algoritmo es voraz: cada línea se
elige sin mirar las siguientes, así que **las primeras N líneas de la secuencia
son exactamente la pieza de N líneas**. Se calcula una vez la secuencia larga y
la densidad es solo dónde cortarla. Por la misma razón, si mientras bordas te
parece que ya está bien, puedes parar en cualquier paso: tienes una pieza
completa.

## Valores recomendados

```bash
stringart suggest -d 350
```

| diámetro | clavos | hilo | líneas | hilo a comprar | horas (6 s/línea) |
|---|---|---|---|---|---|
| 250 mm | 157 | 0,10 mm | ~1 900 | ~460 m | 3,2 |
| 350 mm | 220 | 0,15 mm | ~1 750 | ~590 m | 2,9 |
| 500 mm | 314 | 0,20 mm | ~1 900 | ~920 m | 3,2 |
| 600 mm | 377 | 0,25 mm | ~1 800 | ~1 050 m | 3,0 |

Las reglas están calibradas con una pieza real de 350 mm bordada a mano:

- **Clavos:** uno cada ~5 mm de perímetro (entre 100 y 400).
- **Hilo:** más grueso en aros más grandes (diámetro / 2300, al grosor
  comercial más cercano). Así la densidad visual y las horas se mantienen al
  escalar.
- **Densidad:** se expresa como **cobertura**, las capas de hilo de media sobre
  el disco (área de hilo / área del disco). La recomendada es **0,85**: en la
  pieza de referencia, 0,82 se veía ligera y 0,96 ya cargada. Antes de calcular
  la app estima las líneas suponiendo una longitud media de cuerda; **después de
  calcular la mide con los metros reales** de tu secuencia, porque cada foto hace
  que el solver prefiera cuerdas más largas o más cortas.

## Elegir la foto

El string art no dibuja rasgos: reproduce **sombreado**. Solo puede poner más o
menos hilo por zona.

- **El original**, sin filtros ni blanco y negro previo, y no una captura o una
  foto reenviada por mensajería (pierden resolución).
- **Luz lateral**: la sombra del pómulo, la nariz y la mandíbula es justo lo que
  el hilo puede dibujar. La luz frontal de móvil la aplana.
- **Contraste en los rasgos**: cejas, ojos y pelo más oscuros que la piel. Una
  cara clara con pelo claro sobre fondo blanco sale floja (le pasa a la foto de
  ejemplo, que además tiene solo 512 px).
- **Cara grande** y de frente, entre el 55 y el 75 % del aro.

Para comparar varias candidatas de golpe:

```bash
stringart preview -i carpeta_con_fotos -j audicion
```

Genera `output/audicion/audicion_ranking.png` (todas simuladas a 3 m, de mejor
a peor) y `audicion.md` con las medidas. En fotos de grupo, la cara se elige con
`prep.face_near` o `prep.face_box` mediante un fichero `--overrides`
(ver `stringart preview --help`).

## Qué se exporta

```
output/<nombre>/
  instructions.pdf     portada, instrucciones, plantilla 1:1 y secuencia con casillas
  guia.html            guía manos libres (voz, teclas, progreso guardado)
  sequence.txt|csv|json  la secuencia (un clavo por línea / con longitudes / con hashes)
  render_<dpi>dpi.png  simulación a resolución real
  render_1m.png, render_3m.png  cómo se ve a 1 y 3 m
  config.yaml, solve.json  todo lo necesario para reproducir y auditar la pieza
```

**La plantilla 1:1** se reparte en hojas A3 que se solapan: 2 hojas para un aro
de 350 mm, 6 para uno de 500–600 mm. Cada hoja lleva líneas rojas de unión con
cruces de registro y un esquema de qué hoja es. Imprime al 100 % y **mide la
regla de 100 mm impresa antes de taladrar**.

## Bordar: la guía manos libres

```bash
stringart guide -j <nombre>
```

(o el enlace «guía manos libres» de la app). Muestra en grande el clavo actual,
el anterior y el siguiente, y lee cada número en voz alta. Mejor en **Edge o
Chrome**; el comando los busca y los abre directamente.

| dices | tecla | efecto |
|---|---|---|
| «siguiente», «ya», «listo», «dale» | espacio, Enter, → | avanza y dice el clavo |
| «atrás» | ←, retroceso | un paso atrás para rectificar |
| «para» / «continuar» | P | pausa (en pausa ignora «siguiente») |
| «repite» | R | repite el clavo actual |
| «modo automático» / «modo manual» | A | avanza solo cada N segundos |
| «más lento» / «más rápido» | + / − | ajusta el ritmo del modo automático |

- **El progreso se guarda** a cada paso en el navegador y en
  `output/<nombre>/progreso.json`: puedes cerrar el portátil y seguir otro día.
- Avisa cada 100 pasos por si quieres descansar. `stringart export --stop-at N`
  fija una meta y marca el resto como opcional.
- La voz que lee los números funciona sin conexión; el reconocimiento de voz del
  navegador necesita internet. Si falla, las teclas y botones siempre funcionan.
- Ábrela con el comando, no con doble clic: en `file://` el navegador no recuerda
  el permiso del micrófono.

**Antes de imprimir nada**, comprueba que todo cuadra:

```bash
stringart audit -j <nombre>
```

Re‑renderiza la pieza desde `sequence.txt` y la compara píxel a píxel con la
simulación, y verifica que el PDF y la guía contienen exactamente la misma
secuencia. Sale con error si algo no coincide.

## Línea de comandos

| comando | qué hace |
|---|---|
| `app` | la mini‑app en el navegador |
| `suggest -d 350` | clavos, hilo y densidad recomendados |
| `all -c configs/aro35.yaml -i foto.jpg -j nombre` | todo el proceso sin la app |
| `prep`, `solve`, `render`, `validate`, `export` | los pasos por separado |
| `preview -i carpeta` | puntúa y simula varias fotos candidatas |
| `audit -j nombre` | comprueba los ficheros antes de bordar |
| `guide -j nombre` | la guía manos libres |
| `sweep` | barrido de parámetros con tabla de métricas |

Cualquier parámetro se cambia con `-s clave=valor`, por ejemplo
`-s geometry.nails=300 -s prep.background_mode=vignette`. Los parámetros están
documentados en `configs/aro35.yaml` y en `stringart/config.py`.

## Cómo funciona

- **El hilo como banda física.** Cada cuerda se rasteriza con su anchura real
  integrando la cobertura de cada píxel: la tinta total es exactamente
  `longitud × grosor` a cualquier ángulo y resolución.
- **Oscurecimiento multiplicativo.** Un hilo sobre otro no suma oscuridad,
  multiplica la luz que deja pasar: `I = 255 · Π(1 − cobertura)`. Sin esto el
  modelo inventa un negro que el hilo no puede dar.
- **Solver óptico.** El solver usa ese mismo modelo: en cada paso elige, entre
  las cuerdas que salen del clavo actual, la que más reduce el error ponderado
  frente al objetivo, y **se detiene solo** cuando ninguna mejora. No hay ningún
  parámetro de «oscuridad» que calibrar. (El modelo lineal clásico sigue
  disponible con `solver.model=linear`.)
- **Pesos.** La cara detectada pesa el doble, y ojos y boca más aún: si no, el
  pelo, que ocupa mucha más área, se lleva casi todo el hilo.
- **Distancia de visión.** Las vistas a 1 y 3 m desenfocan a la agudeza del ojo
  (1 minuto de arco). Es lo que se ve en la pared, y la validación que cuenta.

### Lo que aprendimos midiendo

- **Ninguna métrica decide la densidad.** SSIM y MSE premian el lienzo vacío
  porque penalizan la textura de hilo, que es inherente al medio. La densidad se
  elige mirando la vista a 3 m; por eso existe el deslizador.
- **De cerca siempre parece cargado.** El hilo proyecta sombra y la cámara del
  móvil sube el contraste. Juzga la pieza a 3 m y con luz de frente.
- **`solver.refine` mejora el número y empeora el retrato**: baja el error pero
  polariza la imagen y borra rasgos. Está desactivado por defecto.
- **Lo primero que se borda son las masas** (pelo, fondo, contorno); los rasgos
  aparecen en la segunda mitad. No te asustes a mitad de camino.

## Desarrollo

```bash
pytest
```

189 tests: geometría y tinta del rasterizado, solver en imágenes
sintéticas, recomendaciones, plantilla para cualquier diámetro, exportación
reproducible, auditoría (incluidos casos que deben fallar), la lógica de voz de
la guía y la mini‑app de punta a punta por HTTP.

| módulo | qué hace |
|---|---|
| `suggest.py` | valores recomendados a partir del diámetro |
| `prep.py` | carga (EXIF, transparencia), recorte, curvas, limpieza de fondo, pesos |
| `geometry.py` | clavos, cuerdas, rasterizado con grosor físico, caché |
| `solver.py` | solver voraz (modelos óptico y lineal) y pasada de mejora |
| `render.py` | simulación física y vistas a distancia |
| `export.py` | secuencia, PDF con plantilla 1:1 en mosaico, audio |
| `guide.py` | guía manos libres y su servidor local |
| `audit.py`, `validate.py` | comprobaciones antes de bordar |
| `audition.py` | nota de aptitud de fotos candidatas |
| `webapp.py`, `webapp.html` | la mini‑app |
| `cli.py` | la línea de comandos |

La foto de ejemplo de la app es la astronauta Eileen Collins (NASA, dominio
público), incluida en scikit‑image.
