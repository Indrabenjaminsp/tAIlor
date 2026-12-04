"""Encapsulación de la llamada a PyGarment desde `src/`.

PyGarment no es una dependencia instalable: es un clon en `external/GarmentCode`
(su paquete de PyPI esta roto). El quickstart oficial se ejecuta desde la raíz de ese clon, lo que
sugería que había que cambiar el directorio de trabajo para usarlo.

**Hipótesis que este módulo comprueba:** el requisito real NO es el directorio de
trabajo, sino `sys.path`. Motivos, leídos en el código del submódulo:

  - `assets/` no tiene `__init__.py`: es un paquete de espacio de nombres
    (PEP 420). `from assets.garment_programs...` solo resuelve si la raíz del
    clon está en `sys.path`. Ejecutar desde ese directorio funciona porque
    Python mete el cwd en `sys.path` — por eso *parecía* un problema de cwd.
  - Las rutas `'./assets/...'` y `'./system.json'` están en `test_garmentcode.py`,
    el script de ejemplo, NO en la librería. `BodyParameters(f)` y `Properties(f)`
    aceptan cualquier ruta, absoluta incluida.
  - `VisPattern.serialize(path, ...)` compone las salidas con
    `os.path.join(log_dir, ...)`, así que una ruta absoluta da salidas absolutas.
  - La única ruta relativa de la librería que podríamos tocar es
    `assets/garment_programs/shapes.py:48` (`SIGGRAPH_logo`). Está fuera del
    subconjunto de parámetros que el sistema usa.
  - Las DLL de Cairo en Windows (`pygarment/pattern/wrappers.py:14`) se resuelven
    con `__file__`, no con el cwd. No dependen de esto.

Si la hipótesis es correcta, este módulo NO necesita `contextlib.chdir` ni un
subproceso: basta con `sys.path` y rutas absolutas. Eso evita ensuciar el proceso
(importante dentro de una app Streamlit de larga duración) y evita el problema de
que `chdir` sea global al proceso y no seguro entre hilos.

Ejecutar este fichero directamente lanza la comprobación:

    python src/motor_pygarment.py
"""

import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

# Raíces del proyecto, siempre derivadas de la ubicación de ESTE fichero,
# nunca del directorio de trabajo.
RAIZ_REPO = Path(__file__).resolve().parent.parent
RAIZ_CLON = RAIZ_REPO / "external" / "GarmentCode"

if not RAIZ_CLON.is_dir():
    raise RuntimeError(
        f"No se encuentra el submodulo en {RAIZ_CLON}. "
        "Ejecuta: git submodule update --init --recursive"
    )

# El unico requisito real: la raiz del clon en sys.path.
if str(RAIZ_CLON) not in sys.path:
    sys.path.insert(0, str(RAIZ_CLON))

import yaml  # noqa: E402

from assets.bodies.body_params import BodyParameters  # noqa: E402
from assets.garment_programs.meta_garment import (  # noqa: E402
    IncorrectElementConfiguration, MetaGarment, TotalLengthError,
)

# Rutas absolutas a los ficheros del submodulo que usamos como base.
CAMISETA_YAML = RAIZ_CLON / "assets" / "design_params" / "t-shirt.yaml"
CUERPO_NEUTRO_YAML = RAIZ_CLON / "assets" / "bodies" / "mean_all.yaml"


# Comprobaciones de configuracion de la propia libreria (meta_garment.py:100-123).
# `assembly()` no las ejecuta: solo las llama el generador del dataset
# (pattern_sampler.py:241), asi que hay que llamarlas aqui.
COMPROBACIONES = ("assert_non_empty", "assert_skirt_waistband",
                  "assert_total_length")

# Sus errores heredan de BaseException, no de Exception: un `except Exception`
# no los ve. Se capturan por nombre (no BaseException a secas, que tambien
# atraparia un Ctrl+C).
ERRORES_GARMENTCODE = (TotalLengthError, IncorrectElementConfiguration)


@dataclass
class ResultadoPatron:
    """Lo que devuelve `generar_patron`: patron y verificaciones de GarmentCode.

    `carpeta` es None si una comprobacion de configuracion fallo (no se genera
    el PDF) o si se pidio no guardarlo (`salida=None`): lo que distingue los dos
    casos es `configuracion_prenda`. Con autointerseccion SI se genera, para
    poder ver donde se cruza; quien llama decide que hacer con ese patron.
    """
    carpeta: Path = None
    configuracion_prenda: list = field(default_factory=list)
    autointerseccion: bool = None


def comprobar_configuracion(prenda: MetaGarment) -> list:
    """Errores de las comprobaciones de GarmentCode. Lista vacia = sin errores."""
    errores = []
    for nombre in COMPROBACIONES:
        try:
            getattr(prenda, nombre)()
        except ERRORES_GARMENTCODE as e:
            mensaje = f"{nombre}: {type(e).__name__}"
            errores.append(f"{mensaje}: {e}" if str(e) else mensaje)
    if falda_fruncida_suelta(prenda):
        errores.append(ERROR_FALDA_FRUNCIDA_SUELTA)
    return errores


# La combinacion #69 del barrido de prendas: PyGarment la genera, pero el filtro del
# dataset de los autores la descarta porque la falda se resbala
# (pattern_sampler.py:163-170). Se trata como imposible, con la forma de los
# errores de la libreria, para que vuelva a E1 como las otras seis. Solo por
# las piezas: el filtro mira ademas el frunce (> 1, defecto 1.3).
ERROR_FALDA_FRUNCIDA_SUELTA = (
    "assert_falda_sujeta: IncorrectElementConfiguration: falda fruncida "
    "(Skirt2) sin parte de arriba ni cinturilla: se resbala")


def falda_fruncida_suelta(prenda: MetaGarment) -> bool:
    return (prenda.lower_name == "Skirt2" and not prenda.upper_name
            and not prenda.belt_name)


# Las comprobaciones que solo miran las piezas (meta_garment.py:110-123 y la
# #69): se pueden hacer justo despues de E1, antes de pagar E3.
COMPROBACIONES_PIEZAS = ("assert_non_empty", "assert_skirt_waistband",
                         "assert_falda_sujeta")


def comprobar_piezas(design: dict, cuerpo_yaml: Path) -> list:
    """Errores de la combinacion de piezas de `design`, con el formato de
    `comprobar_configuracion`. Lista vacia = combinacion posible."""
    prenda = MetaGarment("piezas", BodyParameters(str(cuerpo_yaml)), design)
    return [e for e in comprobar_configuracion(prenda)
            if e.split(":")[0] in COMPROBACIONES_PIEZAS]


def generar_patron(design: dict, cuerpo_yaml: Path, salida: Path,
                   nombre: str = "camiseta") -> ResultadoPatron:
    """Comprueba y genera un patron 2D imprimible.

    `design` es el diccionario de parametros de diseno (el contenido de la clave
    `design:` de un YAML de PyGarment). `cuerpo_yaml` y `salida` son rutas
    absolutas. No se toca el directorio de trabajo en ningun momento.

    Con `salida=None` se ensambla el patron y se ejecutan las mismas
    comprobaciones, pero no se escribe nada en disco (lo usa `evaluar.py`,
    que no guarda el PDF de cada pasada).
    """
    body = BodyParameters(str(cuerpo_yaml))
    prenda = MetaGarment(nombre, body, design)

    errores = comprobar_configuracion(prenda)
    if errores:
        return ResultadoPatron(configuracion_prenda=errores)

    patron = prenda.assembly()
    autointerseccion = bool(prenda.is_self_intersecting())
    if salida is None:
        return ResultadoPatron(configuracion_prenda=[],
                               autointerseccion=autointerseccion)

    salida.mkdir(parents=True, exist_ok=True)

    carpeta = patron.serialize(
        salida,
        tag="_" + datetime.now().strftime("%y%m%d-%H-%M-%S"),
        to_subfolder=True,
        with_3d=False,      # pila 3D excluida: solo se usa la 2D
        with_text=False,
        view_ids=False,
        with_printable=True,
    )
    body.save(carpeta)
    return ResultadoPatron(carpeta=Path(carpeta), configuracion_prenda=[],
                           autointerseccion=autointerseccion)


def _comprobacion() -> int:
    """Comprueba que se puede generar un patron SIN cambiar el directorio de trabajo."""
    cwd = Path.cwd().resolve()
    print("--- Contexto de la ejecucion ---")
    print(f"directorio de trabajo : {cwd}")
    print(f"raiz del clon         : {RAIZ_CLON}")
    print(f"cwd == raiz del clon? : {cwd == RAIZ_CLON}")
    if cwd == RAIZ_CLON:
        print("ERROR: la prueba no vale si se ejecuta desde la raiz del clon.")
        return 1
    print()

    with open(CAMISETA_YAML, "r") as f:
        design = yaml.safe_load(f)["design"]

    salida = RAIZ_REPO / "data" / "salida"
    resultado = generar_patron(design, CUERPO_NEUTRO_YAML, salida)
    carpeta = resultado.carpeta

    print("--- Resultado ---")
    print(f"comprobaciones GarmentCode: {resultado.configuracion_prenda or 'sin errores'}")
    print(f"autointerseccion          : {resultado.autointerseccion}")
    print(f"carpeta generada: {carpeta}")
    for fichero in sorted(carpeta.iterdir()):
        print(f"  {fichero.name:45s} {fichero.stat().st_size:>8d} B")
    print()
    print("OK: PyGarment genera el patron sin tocar el directorio de trabajo.")
    return 0


if __name__ == "__main__":
    sys.exit(_comprobacion())
