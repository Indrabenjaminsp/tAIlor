"""Clasificador de errores: de quien es cada fallo y a que etapa vuelve.

Es la pieza que decide la ruta de la correccion (C): ante un fallo,
si se devuelve el error a la etapa del modelo que lo causo (un
reintento) o si se para sin volver a llamar. Funcion pura: no llama al modelo, no
lee ni escribe ficheros. La usa el bucle de correccion.

Regla: solo se reintenta lo **imputable al modelo**. Reintentar un
fallo propio (o de la libreria) es pedirle al modelo que arregle algo que no
ha tocado: gasta dinero y tapa el fallo.

Tabla de rutas, una funcion por punto del pipeline donde aparece el fallo:

  extraccion (llamada a E3 o a E1)
    ValidationError de Pydantic (rango, opcion, tipo,
      campo de mas, JSON mal formado)                -> modelo, E3 (o E1)
    respuesta sin salida estructurada                -> modelo, E3
    stop_reason 'refusal' (el modelo se niega)       -> no imputable, parar
    stop_reason 'max_tokens' (respuesta cortada)     -> no imputable, parar
    error de la API (red, saturacion, clave)         -> no imputable, parar
  arbol (los 122 parametros, antes de PyGarment)     -> no imputable, parar
  comprobaciones de GarmentCode
    TotalLengthError (la prenda pasa del suelo)      -> modelo, E3
    IncorrectElementConfiguration (prenda imposible) -> modelo, E1
      salvo la prenda vacia (assert_non_empty)       -> no representable, parar
  excepcion inesperada de PyGarment                  -> no imputable, parar
  autointerseccion del patron                        -> modelo, E3

Por que el arbol nunca es del modelo: Pydantic ya valido los campos del
modelo con los mismos rangos de `t-shirt.yaml` (test de consistencia en
`test_validar_diseno.py`). Si aun asi el arbol falla, el esquema y la
especificacion no coinciden, o el submodulo cambio: es un fallo nuestro.

La prenda vacia: E1 deja las tres piezas a null cuando la
descripcion no es una prenda que se pueda hacer (asi lo pide su prompt). No es
un fallo que corregir sino la respuesta correcta: si se le devolviera, se
inventaria una prenda. Se para con un mensaje claro.

Los errores de combinacion que vuelven a E1 llevan una explicacion en
castellano (`EXPLICACIONES_E1`): el nombre de la comprobacion de la libreria
no le dice al modelo que tiene que cambiar.
"""

from dataclasses import dataclass
from typing import Optional

import sys
from pathlib import Path

import anthropic
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generar_esquema import ParametrosCamiseta  # noqa: E402
from proveedores import ERRORES_API  # noqa: E402

E1 = "e1"
E3 = "e3"

# Motivos de parada que no se arreglan ensenandole el error al modelo.
STOP_NO_IMPUTABLES = {
    "refusal": "negativa",
    "max_tokens": "corte_max_tokens",
}

# Error de GarmentCode -> etapa que lo causo. El nombre es el que escribe
# `motor_pygarment.comprobar_configuracion` ("<comprobacion>: <Error>: ...").
ERRORES_GARMENTCODE = {
    "TotalLengthError": E3,               # los largos los decide E3
    "IncorrectElementConfiguration": E1,  # que prenda se eligio
}

# La prenda vacia: la descripcion no es representable.
PRENDA_VACIA = "assert_non_empty"
MENSAJE_PRENDA_VACIA = (
    "La descripcion no corresponde a ninguna prenda que se pueda hacer con "
    "las piezas de GarmentCode (ni parte de arriba ni parte de abajo).")

# Lo que lee el modelo en el reintento de E1, por comprobacion. Leido
# de meta_garment.py:118-123 y de la #69 (motor_pygarment).
# la cinturilla va primero y la parte de arriba solo para una
# prenda entera. Con "necesita cinturilla o parte de arriba", "una falda de
# vuelo sin cinturilla" acabo en un vestido (20261103, llamada real): pedir una
# falda y obtener un vestido no vale.
EXPLICACIONES_E1 = {
    "assert_skirt_waistband": (
        "una falda de vuelo, de vuelo asimetrica o de paneles (SkirtCircle, "
        "AsymmSkirtCircle, SkirtManyPanels) pesa demasiado para sujetarse "
        "sola: necesita cinturilla (solo si la persona pidio un vestido o un "
        "mono vale tambien una parte de arriba)"),
    "assert_falda_sujeta": (
        "una falda fruncida en la cintura (Skirt2) sin nada que la sujete se "
        "resbala: necesita cinturilla (solo si la persona pidio un vestido o "
        "un mono vale tambien una parte de arriba)"),
}


@dataclass(frozen=True)
class Clasificacion:
    """Veredicto sobre un fallo.

    `etapa` es la etapa a la que vuelve el error (E3, E1) o None si se para.
    `mensaje` es el error concreto: lo que se le ensenaria al modelo en el
    reintento o, si se para, el motivo para el registro.
    """
    imputable_modelo: bool
    etapa: Optional[str]
    tipo: str
    mensaje: str


def _del_modelo(etapa, tipo, mensaje):
    return Clasificacion(True, etapa, tipo, mensaje)


def _parar(tipo, mensaje):
    return Clasificacion(False, None, tipo, mensaje)


def clasificar_extraccion(*, error: BaseException = None,
                          stop_reason: str = None,
                          esquema=ParametrosCamiseta,
                          etapa: str = E3) -> Clasificacion:
    """Fallo en la llamada de extraccion (E3, o E1 con `etapa=E1`).

    `error` es la excepcion de la llamada o de la validacion, si la hubo.
    `esquema` es el esquema Pydantic que se valido (de el salen los rangos
    del mensaje).
    `stop_reason` se mira primero: una respuesta cortada por `max_tokens`
    tambien llega como JSON mal formado, y no debe reintentarse.
    """
    if stop_reason in STOP_NO_IMPUTABLES:
        return _parar(STOP_NO_IMPUTABLES[stop_reason],
                      f"stop_reason={stop_reason}")
    if isinstance(error, ValidationError):
        return _del_modelo(etapa, "validacion",
                           _mensaje_validacion(error, esquema))
    if isinstance(error, ERRORES_API):
        return _parar("api", f"{type(error).__name__}: {error}")
    if error is None:
        return _del_modelo(etapa, "sin_salida",
                           "La respuesta no trae salida estructurada.")
    # Cualquier otra excepcion no es una salida del modelo: no se reintenta.
    return _parar("desconocido", f"{type(error).__name__}: {error}")


def _mensaje_validacion(error: ValidationError, esquema) -> str:
    """Un mensaje por error, en castellano: campo, valor que dio y que falla.

    En castellano porque es lo que lee el modelo en el reintento, como el
    resto de su contexto. Un tipo de error no previsto cae en
    el mensaje en ingles de Pydantic, que sigue siendo concreto.
    """
    return "; ".join(_mensaje_un_error(e, esquema) for e in error.errors())


def _mensaje_un_error(e: dict, esquema) -> str:
    campo = ".".join(str(p) for p in e["loc"]) or "(respuesta)"
    tipo, valor = e["type"], e.get("input")

    if tipo in ("less_than_equal", "greater_than_equal",
                "less_than", "greater_than"):
        minimo, maximo = _rango(esquema, campo)
        return f"{campo}={valor!r} fuera del rango [{minimo}, {maximo}]"
    if tipo == "literal_error":
        return (f"{campo}={valor!r} no es una de las opciones: "
                f"{e['ctx']['expected']}")
    if tipo.startswith("bool_"):
        return f"{campo}={valor!r}: tiene que ser true, false o null"
    if tipo.startswith(("float_", "int_")):
        return f"{campo}={valor!r}: tiene que ser un numero o null"
    if tipo == "extra_forbidden":
        return f"{campo}: este parametro no existe; quitalo"
    if tipo == "json_invalid":
        return "la respuesta no es un JSON valido"
    return f"{campo}={valor!r}: {e['msg']}"


def _rango(esquema, campo: str):
    """Minimo y maximo del campo, leidos del propio esquema Pydantic.

    Un campo anidado (`parametros.holgura`, ficha de una sola llamada)
    se busca dentro de su submodelo; en las fichas planas no hay puntos.
    """
    *padres, campo = campo.split(".")
    for padre in padres:
        esquema = esquema.model_fields[padre].annotation
    minimo = maximo = None
    for restriccion in esquema.model_fields[campo].metadata:
        minimo = getattr(restriccion, "ge", minimo)
        maximo = getattr(restriccion, "le", maximo)
    return minimo, maximo


def clasificar_arbol(errores: list) -> Clasificacion:
    """El arbol de 122 parametros no pasa la especificacion: fallo nuestro."""
    return _parar("arbol", "; ".join(errores))


def clasificar_garmentcode(errores: list) -> Clasificacion:
    """Fallo en las comprobaciones de GarmentCode (`configuracion_prenda`).

    Si hay errores de varias etapas, gana E1: cambiar de prenda invalida los
    parametros, asi que no tiene sentido corregirlos antes. Si alguno no es
    de los conocidos, se para: ante la duda, no se reintenta. La prenda
    vacia se para siempre (no representable). Lo que vuelve a E1 lleva
    la explicacion en castellano de cada comprobacion.
    """
    if not errores:
        raise ValueError("clasificar_garmentcode: lista de errores vacia.")
    if any(e.split(":")[0] == PRENDA_VACIA for e in errores):
        return _parar("prenda_vacia", MENSAJE_PRENDA_VACIA)
    etapas = {_etapa_garmentcode(e) for e in errores}
    mensaje = "; ".join(errores)
    if None in etapas:
        return _parar("garmentcode", mensaje)
    if E1 in etapas:
        return _del_modelo(E1, "garmentcode", "; ".join(
            _explicacion_e1(e) for e in errores
            if _etapa_garmentcode(e) == E1))
    return _del_modelo(E3, "garmentcode", mensaje)


def _explicacion_e1(error: str) -> str:
    """La explicacion de un error de combinacion, con su comprobacion entre
    parentesis; si no hay explicacion escrita, el error tal cual."""
    nombre = error.split(":")[0]
    if nombre not in EXPLICACIONES_E1:
        return error
    return f"{EXPLICACIONES_E1[nombre]} ({nombre})"


def _etapa_garmentcode(error: str):
    for nombre, etapa in ERRORES_GARMENTCODE.items():
        if nombre in error:
            return etapa
    return None


def clasificar_excepcion_pygarment(error: BaseException) -> Clasificacion:
    """PyGarment lanzo algo que no es una de sus comprobaciones: no es del modelo."""
    return _parar("pygarment", f"{type(error).__name__}: {error}")


def clasificar_autointerseccion() -> Clasificacion:
    """El patron se cruza consigo mismo.

    Solo los parametros del modelo cambian respecto a `t-shirt.yaml`, cuyos
    valores por defecto generan bien: la combinacion es del modelo.
    """
    return _del_modelo(
        E3, "autointerseccion",
        "El patron generado se autointersecta: la combinacion de valores "
        "no es cosible (p. ej. largo de manga y holgura).")
