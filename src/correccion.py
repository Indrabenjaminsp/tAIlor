"""Bucle de correccion (C) con un reintento.

    descripcion --E3--> parametros --verificar--> ok
                         ^                |
                         |   fallo del modelo en E3 (una sola vez)
                         +----------------+

Tras cada intento, el fallo (si lo hay) se clasifica con `clasificar_errores`:

  - del modelo y de E3, y queda el reintento -> se le devuelve el error
    (conversacion continuada, `extraer_parametros.reintentar`) y se vuelve a
    verificar;
  - cualquier otro caso (no imputable, E1 todavia sin etapa, o reintento ya
    gastado) -> se para y la pasada queda con su error, sin recorte silencioso.

**Un solo reintento por pasada en total**, no uno por tipo de
error: si se corrige un rango y despues el patron se autointersecta, se para.

`verificar(linea)` es lo que se comprueba despues de E3 (el arbol, PyGarment
y sus comprobaciones). Devuelve la `Clasificacion` del primer fallo o None, y
puede anotar sus resultados en la linea. Se recibe como funcion para poder
probar el bucle sin PyGarment; el pipeline le pasa la suya.

Cada fallo visto queda en `correcciones` de la linea, con si se reintento o
no: de ahi saldran "a la primera" y "tras corregir".
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clasificar_errores import E3, clasificar_extraccion  # noqa: E402
from generar_esquema import esquema_de_version  # noqa: E402
from extraer_parametros import primer_intento, reintentar  # noqa: E402
import registro as reg  # noqa: E402

REINTENTOS = 1      # un solo reintento por pasada


def extraer_con_correccion(descripcion: str, *, cliente=None, verificar=None,
                           reintentos: int = REINTENTOS,
                           **opciones) -> dict:
    """E3 + verificacion, con un reintento si el fallo es del modelo en E3.

    Devuelve la linea de registro sin guardar (la guarda quien llama, como
    con `extraer(guardar=False)`). `opciones` son las de `primer_intento`.
    `reintentos`: los que quedan en la pasada; 0 si E1 ya gasto el unico
    (un reintento por pasada en total).
    """
    linea, error = primer_intento(descripcion, cliente=cliente, **opciones)
    linea["correcciones"] = []
    restantes = reintentos

    while True:
        fallo = _fallo(linea, error, verificar)
        if fallo is None:
            return linea

        reintento = fallo.imputable_modelo and fallo.etapa == E3 and restantes > 0
        reg.registrar_correccion(
            linea, tipo=fallo.tipo, etapa=fallo.etapa,
            imputable=fallo.imputable_modelo, mensaje=fallo.mensaje,
            reintento=reintento)
        if not reintento:
            return linea

        restantes -= 1
        reg.reiniciar_resultado(linea)
        error = reintentar(linea, fallo.mensaje, cliente=cliente)


def _fallo(linea, error, verificar):
    """Clasificacion del fallo del ultimo intento, o None si todo esta bien."""
    if not linea["valido"]:
        return clasificar_extraccion(
            error=error, stop_reason=linea["intentos"][-1]["stop_reason"],
            esquema=esquema_de_version(linea["esquema"]))
    if verificar is None:
        return None
    return verificar(linea)
