# tAIlor

tAIlor convierte la descripción de una prenda en lenguaje natural (*«una camiseta holgada de
manga larga con escote en pico»*) en un patrón de costura en PDF, a tamaño real y en folios A4.
Un modelo de lenguaje, sin entrenar, elige la prenda y rellena sus parámetros a partir de la
especificación de [GarmentCode](https://github.com/maria-korosteleva/GarmentCode). Antes de
dibujar el patrón, las comprobaciones de la propia librería verifican esos valores, y si algo
falla el error vuelve a la etapa que lo causó.

## Cómo funciona

| Fase | Qué hace | Dónde está |
|---|---|---|
| 1 · Extracción de la prenda | El modelo elige las piezas (parte de arriba, de abajo y cinturilla) entre las de la especificación de GarmentCode, o responde que no se puede hacer. | `src/detectar_prenda.py` |
| 2 · Validación de la prenda | Las comprobaciones de GarmentCode dicen si esa combinación de piezas se puede construir. | `src/pipeline.py`, `src/motor_pygarment.py` |
| 3 · Preparación de la plantilla | Se genera por código la plantilla de parámetros de esa prenda: nombres, descripciones, rangos y valores por defecto. | `src/generar_esquema.py`, `src/catalogo.py` |
| 4 · Extracción de los parámetros | El modelo rellena la plantilla a partir de la descripción. | `src/extraer_parametros.py` |
| 5 · Validación del diseño | Se aplican los valores y se pasan cuatro comprobaciones: la plantilla, el árbol completo de parámetros, las comprobaciones de GarmentCode y la autointersección del patrón. | `src/validar_diseno.py`, `src/motor_pygarment.py` |
| 6 · Generación del patrón | PyGarment, la librería de GarmentCode, dibuja el patrón. | `src/motor_pygarment.py` |
| 7 · Paginación en A4 | El patrón se reparte en folios A4 con piquetes numerados, portada e instrucciones. | `src/paginar.py`, `src/colocar_patron.py`, `src/piezas_patron.py`, `src/piquetes.py` |

**Corrección.** Si una validación falla por culpa del modelo, el error vuelve a la fase 1 (la
combinación de piezas es imposible) o a la fase 4 (un parámetro está fuera de rango o el patrón
no se puede construir). Hay un único reintento por pasada (`src/correccion.py`,
`src/clasificar_errores.py`). Nada llega a PyGarment sin validar y ningún valor se recorta en
silencio al rango.

En el código, las fases aparecen con nombres cortos: E1 (fase 1), E2 (fase 3), E3 (fase 4),
V (fase 5) y C (corrección).

## Instalación

Probada en Windows 11 con PowerShell. Hacen falta Git y **Python 3.11** (numpy 1.26, que pide
PyGarment, no tiene versiones precompiladas para Python 3.13 ni 3.14).

```powershell
# 1. Clonar con el submódulo de GarmentCode (fijado en el commit d449629)
git clone --recurse-submodules <url-del-repositorio> tailor
cd tailor

# 2. Entorno virtual con Python 3.11
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1

# 3. Dependencias con versión exacta
python -m pip install -r requirements.txt
# o el entorno completo con el que se hicieron las evaluaciones:
# python -m pip install -r requirements.lock.txt

# 4. Comprobar la instalación (sin clave de API ni red)
python -m pytest tests/ -q
python src/pipeline.py --simulado "una camiseta holgada de manga larga con escote en pico"
```

Los tests tardan unos 5 minutos y ninguno llama a un modelo.

**PyGarment no se instala desde PyPI**, porque el paquete publicado no importa. Se usa el
repositorio de GarmentCode como submódulo en `external/GarmentCode`, y solo su parte 2D: las
dependencias de la simulación 3D no hacen falta.

**Claves de API**, solo para llamar a modelos reales: copia `.env.example` a `.env` en la raíz
y rellena la clave. `.env` no se sube a git.

```
ANTHROPIC_API_KEY=...   # Claude (por defecto, claude-sonnet-5-5)
OPENAI_API_KEY=...      # solo para gpt-6-luna y gpt-6.2-sol
```

Sin `.env` funcionan los tests, el modo `--simulado` y el modo simulado de la interfaz.

**Ollama (opcional)**, solo para repetir la comparación con modelos locales: instala Ollama,
descarga el modelo (`ollama pull qwen3.5:4b`) y tenlo en marcha en `http://localhost:11434`
(otra dirección se indica con la variable `OLLAMA_URL`).

## Generar un patrón

Todas las órdenes se ejecutan desde la raíz del repositorio con el `.venv` activo.

```powershell
python src/pipeline.py "una falda de vuelo hasta la rodilla"
```

El patrón se escribe en `data/salida/<prenda>__<fecha>/`: el PDF de GarmentCode en una sola
hoja, el PDF en folios A4 y los ficheros de la especificación.

| Opción | Qué hace |
|---|---|
| `--simulado` | Modelo falso con respuesta fija: sin red y sin coste. |
| `--prenda <tipo>` | Fija la prenda del catálogo (`camiseta`, `pantalon`, `falda_vuelo`, …) y se salta la fase 1. |
| `--cuerpo <fichero.yaml>` | Medidas de una persona. Sin esta opción, el cuerpo medio de GarmentCode (`mean_all.yaml`). |
| `--modelo <id>` | `claude-sonnet-5-5` (por defecto), `claude-haiku-5-5`, `gpt-6-luna`, `gpt-6.2-sol` u `ollama/<modelo>`. |
| `--una` | Prenda y parámetros en una sola llamada al modelo, para comparar con las dos etapas. |
| `--siete` | Plantilla reducida de la primera versión (7 campos de la camiseta, 5 del pantalón). |

Las pasadas reales se apuntan en `data/registro_experimentos.jsonl`; las simuladas, en
`data/registro_simulado.jsonl`.

## Interfaz web

```powershell
python interfaz/servidor.py
```

Después, abre `http://127.0.0.1:8000`. Solo escucha en el propio ordenador. Tiene un modo
simulado y, si hay clave en `.env`, un modo real. En el panel «Para quién» se guardan las
medidas de una persona (en `data/cuerpos/`, fuera de git). Las pasadas de la interfaz se
apuntan aparte, en `data/registro_interfaz.jsonl`, también fuera de git.

## Recalcular los resultados de la memoria

Las métricas se calculan desde el registro de evidencia (`data/registro_experimentos.jsonl`),
que guarda cada pasada real de las evaluaciones. Ninguna de estas órdenes llama al modelo. Los
intervalos de confianza son *bootstrap* por casos, con 10 000 remuestreos y semilla 0, así que
la misma orden da siempre las mismas cifras.

**Evaluación final con Sonnet** (detección de la prenda en 44 casos; camiseta y pantalón de
punta a punta):

```powershell
python src/metricas.py --final 20261123T1901-e1-prendas 20261123T1905-e1e3-camiseta 20261123T1912-e1e3-pantalon
python scripts/latencia_coste.py 20261123T1901-e1-prendas 20261123T1905-e1e3-camiseta 20261123T1912-e1e3-pantalon
```

**Plantilla curada frente a automática** (diferencia curada menos automática, emparejada por
caso):

```powershell
# camiseta
python src/metricas.py --comparar 20261123T2024-v0c-completa-auto 20261123T2021-v0c-completa
# pantalón
python src/metricas.py --comparar 20261123T2029-v0c-completa-pantalon-auto 20261123T2028-v0c-completa-pantalon
```

**Comparación de modelos** (Sonnet, Haiku, GPT-6 Luna y Sol y Qwen 3.5 local, con el
criterio de suficiencia y el contraste de dos etapas frente a una llamada):

```powershell
python scripts/comparar_modelos.py --csv modelos_resumen.csv
python scripts/tabla_correcciones.py
```

Otras órdenes útiles:

```powershell
python src/metricas.py --ejecucion <id>            # una ejecución
python src/metricas.py --correccion <id>           # a la primera frente a tras corregir
python src/metricas_prenda.py --ejecucion <id>     # detección de la prenda
```

`--gt <ruta>` puntúa la detección con otra versión del conjunto de referencia (la anterior
está en `data/entrada/anteriores/`).

Repetir una evaluación con el modelo real no da exactamente las mismas cifras, porque el
modelo no es determinista. Se hace con `src/evaluar.py`, que con `--simular` estima el coste
sin gastar:

```powershell
python src/evaluar.py --simular --conjunto prendas --e1     # estimación, sin coste
python src/evaluar.py --real    --conjunto prendas --e1     # llama al modelo (cuesta dinero)
```

## Estructura

```
src/                  el sistema: pipeline, fases, validación, corrección, métricas y A4
interfaz/             interfaz web local (FastAPI); estatico/ con la página, fuentes e imágenes
prompts/              prompts versionados que usa el sistema
data/catalogo/        catálogo de prendas, piezas y descripciones curadas de los parámetros
data/entrada/         conjuntos de referencia; anteriores/ con la versión previa de detección
data/registro_experimentos.jsonl   registro de evidencia: las pasadas reales de evaluación
data/salida/          patrones generados (fuera de git)
scripts/              análisis de solo lectura sobre el registro (modelos, coste, correcciones)
tests/                tests con pytest; ninguno llama a un modelo ni necesita red
external/GarmentCode/ submódulo de GarmentCode, en el commit d449629
```

## Licencias de terceros

- **GarmentCode / PyGarment** (`external/GarmentCode`): licencia MIT, © 2024 Maria
  Korosteleva. Incluye las DLL de Cairo para Windows con su propia licencia
  (`pygarment/pattern/cairo_dlls/`).
- **Fuentes de la interfaz** (Cormorant Garamond y Figtree): SIL Open Font License 1.1, con su
  texto en `interfaz/estatico/fuentes/`.

Korosteleva, M. y Sorkine-Hornung, O. (2023). GarmentCode: Programming parametric sewing
patterns. *ACM Transactions on Graphics, 42*(6), artículo 197. https://doi.org/10.1145/3618351

## Uso de IA en el desarrollo

El código se desarrolló con asistencia de Claude Code (Anthropic). La declaración de uso de IA
está en la memoria del TFM. Los modelos de lenguaje que forman parte del sistema (Claude Sonnet
y Haiku, GPT-6 Luna y Sol, Qwen 3.5) son el objeto de estudio, no una ayuda para escribirlo.

## Referencia

Código del Trabajo Fin de Máster: Benjamins Patón, I. (2026). *tAIlor: Traducción agéntica de
descripciones en lenguaje natural a parámetros de generación de patrones de costura* [Trabajo
Fin de Máster, Máster Universitario en Inteligencia Artificial]. Universidad Internacional de
La Rioja.
