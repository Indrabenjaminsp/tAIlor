"""Capa de servicio de la interfaz: descripcion -> patron, sin web.

La interfaz no cambia el sistema: solo llama a `generar_desde_texto` de
`src/pipeline.py` con `prenda=None` (las dos etapas) y lee lo que
devuelve. Cada llamada es una peticion nueva e independiente.

Las pasadas de la interfaz, simuladas o reales, van a
`data/registro_interfaz.jsonl` (ignorado por git), nunca a
`data/registro_experimentos.jsonl`, que es la evidencia del TFM.

Dos modos: simulado (cliente simulado, sin red ni coste) y real (sin
cliente, el sistema lee la clave de `.env` y llama al modelo). Incluye la
clasificacion de los resultados que no se pueden coser (`clasificar_resultado`).
"""

import json
import os
from datetime import date
import re
import sys
from pathlib import Path

RAIZ_REPO = Path(__file__).resolve().parent.parent
if str(RAIZ_REPO / "src") not in sys.path:
    sys.path.insert(0, str(RAIZ_REPO / "src"))

from generar_esquema import CAMISETA  # noqa: E402
from modelo_simulado import (  # noqa: E402
    RESPUESTA_E1, ClienteSimulado, respuesta_simulada,
)
from dotenv import load_dotenv  # noqa: E402
from pipeline import generar_desde_texto  # noqa: E402
import cuerpos  # noqa: E402
import paginar  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import textos  # noqa: E402

REGISTRO_INTERFAZ = RAIZ_REPO / "data" / "registro_interfaz.jsonl"
SALIDA = RAIZ_REPO / "data" / "salida"

MODOS = ("simulado", "real")
ENV = RAIZ_REPO / ".env"


def clave_disponible() -> bool:
    """Si el modo real puede llamar al modelo: hay clave en `.env` (o en el
    entorno). La clave no sale nunca de este proceso."""
    load_dotenv(ENV)
    return bool(os.environ.get("ANTHROPIC_API_KEY", "").strip())


def cliente_simulado() -> ClienteSimulado:
    """Las mismas dos respuestas fijas que `pipeline.py --simulado`: E1 dice
    camiseta y E3 devuelve la camiseta de siempre. No lee la descripcion."""
    return ClienteSimulado([RESPUESTA_E1, respuesta_simulada(CAMISETA)])


def ficheros_del_patron(carpeta_relativa: str) -> dict:
    """Rutas de los ficheros que usa la interfaz dentro de la carpeta del
    patron (relativa a la raiz del repo, como la guarda el registro)."""
    carpeta = RAIZ_REPO / carpeta_relativa
    nombre = carpeta.name
    return {
        "carpeta": carpeta,
        "piezas_svg": carpeta / f"{nombre}_pattern.svg",
        "hoja_svg": carpeta / f"{nombre}_print_pattern.svg",
        "hoja_pdf": carpeta / f"{nombre}_print_pattern.pdf",
        "especificacion": carpeta / f"{nombre}_specification.json",
        "a4_pdf": carpeta / f"{nombre}_a4.pdf",
        "a4_mapa": carpeta / f"{nombre}_a4_mapa.svg",
    }


def generar(descripcion: str, modo: str = "simulado", *,
            ruta_registro: Path = None, cuerpo: str = None) -> dict:
    """Una pasada del sistema desde la interfaz.

    `ruta_registro=None` es `REGISTRO_INTERFAZ` (se lee al llamar, para que
    los tests puedan desviarlo). `cuerpo` es el fichero de una
    persona de `data/cuerpos/`; `None`, el cuerpo medio. Si no existe,
    `FileNotFoundError` antes de llamar al sistema.

    Devuelve `{"estado", "caso", "modo", "registro", "ficheros", "tarjeta"}`;
    el estado y el caso, de `clasificar_resultado`.
    """
    if modo not in MODOS:
        raise ValueError(f"Modo no disponible: {modo!r}")
    if ruta_registro is None:
        ruta_registro = REGISTRO_INTERFAZ
    ruta_cuerpo = cuerpos.ruta(cuerpo) if cuerpo else None

    if modo == "simulado":
        r = generar_desde_texto(descripcion, cliente=cliente_simulado(),
                                ruta_registro=ruta_registro, prenda=None,
                                cuerpo=ruta_cuerpo)
    else:
        # Real: sin cliente, cada etapa crea el suyo con la clave de .env.
        # Gasta llamadas: el coste queda en el registro de la interfaz.
        r = generar_desde_texto(descripcion, ruta_registro=ruta_registro,
                                prenda=None, cuerpo=ruta_cuerpo)

    estado, caso = clasificar_resultado(r)
    ok = estado == "ok"
    ficheros = ficheros_del_patron(r["patron"]) if ok else None
    datos_tarjeta = tarjeta(r, ficheros) if ok else None
    if ok:
        # el PDF en folios A4 con portada e instrucciones
        a4 = paginar.generar_a4(
            ficheros["carpeta"], datos_tarjeta["prenda"] or "Tu patrón",
            nombre_cuerpo(cuerpo) or "", date.today().strftime("%d/%m/%Y"))
        datos_tarjeta["hojas_a4"] = a4["hojas"]
    return {
        "estado": estado,
        "caso": caso,
        "modo": modo,
        "registro": r,
        "ficheros": ficheros,
        "tarjeta": datos_tarjeta,
        "cuerpo": nombre_cuerpo(cuerpo),
    }


def nombre_cuerpo(fichero: str = None) -> str:
    """El nombre de la persona para la tarjeta; None, el cuerpo medio."""
    if not fichero:
        return None
    try:
        return cuerpos.leer(fichero)["nombre"]
    except (FileNotFoundError, KeyError):
        return None


# --- De la senal del registro al estado de la pantalla -----------

# Fila 6: paradas del sistema que no son culpa de la descripcion
PARADAS = {"negativa", "corte_max_tokens", "arbol", "pygarment",
           "garmentcode", "desconocido"}


def clasificar_resultado(r: dict) -> tuple:
    """`(estado, caso)` de una pasada: estado "ok", "no_se_puede" o "error";
    caso, la clave de `textos.MENSAJES` (None si ok). Funcion pura.

    Sigue la tabla de estados de la interfaz. Las filas 5 y 6 se distinguen
    por el tipo de la ultima correccion: una negativa o un corte tambien
    dejan `valido` en falso, y no son "no te he entendido".
    """
    correcciones = r.get("correcciones") or []
    verificaciones = r.get("verificaciones") or {}
    ultima = correcciones[-1]["tipo"] if correcciones else None

    # 1. La descripcion no es una prenda que se pueda hacer
    if any(c.get("tipo") == "prenda_vacia" for c in correcciones):
        return "no_se_puede", "no_soportada"
    # 2. El patron se cruza consigo mismo: no se ensena
    #    El sistema ya reintento si le quedaba reintento: se dice solo si fue asi
    if r.get("patron_generado") and verificaciones.get("autointerseccion"):
        reintentado = any(c.get("tipo") == "autointerseccion"
                          and c.get("reintento") for c in correcciones)
        return "no_se_puede", ("autointerseccion" if reintentado
                               else "autointerseccion_sin_reintento")
    # 3. Piezas que no se pueden combinar
    if (r.get("error") or "").startswith("Combinacion de piezas imposible"):
        return "no_se_puede", "combinacion"
    # 4. Red, saturacion o clave
    if ultima == "api":
        return "error", "api"
    # 6. Otras paradas del sistema (antes que la 5: ver arriba)
    if not r.get("valido") or not r.get("patron_generado"):
        if ultima in PARADAS:
            return "error", "parada"
    # 5. Sin prenda o respuesta que no valida tras el reintento
    if not r.get("prenda_detectada") or not r.get("valido"):
        return "no_se_puede", "no_entendida"
    # 7. Caso feliz
    if r.get("patron_generado") and r.get("patron"):
        return "ok", None
    return "error", "parada"


# --- Lo que ensena la tarjeta de respuesta ---------------------------

_ATRIBUTO = r'\s{}="([^"]+)"'


def medidas_svg(ruta: Path) -> dict:
    """Ancho y alto en cm y el viewBox de un SVG de PyGarment (que escribe
    `width="...cm"`, `height="...cm"` y un viewBox en las mismas unidades)."""
    cabecera = ruta.read_text(encoding="utf-8")[:4000]
    raiz = re.search(r"<svg\b[^>]*>", cabecera).group(0)
    ancho = re.search(_ATRIBUTO.format("width"), raiz).group(1)
    alto = re.search(_ATRIBUTO.format("height"), raiz).group(1)
    caja = [float(v) for v in
            re.search(_ATRIBUTO.format("viewBox"), raiz).group(1).split()]
    if not (ancho.endswith("cm") and alto.endswith("cm")) or len(caja) != 4:
        raise ValueError(f"SVG sin medidas en cm: {ruta.name}")
    return {"ancho_cm": float(ancho[:-2]), "alto_cm": float(alto[:-2]),
            "viewbox": caja}


def paneles(ruta_especificacion: Path) -> list:
    """Nombres de los paneles del patron (`pattern.panels` del JSON)."""
    datos = json.loads(ruta_especificacion.read_text(encoding="utf-8"))
    return list(datos["pattern"]["panels"])


def tarjeta(r: dict, ficheros: dict) -> dict:
    """Nombre de la prenda, chips, piezas y medidas de la hoja."""
    lista = paneles(ficheros["especificacion"])
    return {
        "prenda": textos.nombre_prenda(r.get("prenda_detectada")),
        "detalles": textos.detalles(r.get("prenda_detectada"),
                                    r.get("parametros")),
        "numero_piezas": len(lista),
        "nombres_piezas": textos.nombres_piezas(lista),
        "hoja": medidas_svg(ficheros["hoja_svg"]),
    }
