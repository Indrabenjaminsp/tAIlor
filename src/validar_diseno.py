"""Validacion a posteriori del arbol de diseno completo, antes de PyGarment.

La ficha de la camiseta (`generar_esquema.py`) valida **lo que dice el LLM**
(7 campos). Este modulo valida **lo que se le va a entregar a PyGarment**: el arbol entero de 122
parametros, comprobado contra la especificacion del propio `t-shirt.yaml` de
GarmentCode.

Son dos redes distintas y se necesitan las dos:

  - La primera no ve los 115 parametros que el LLM no toca. Si un dia un bug
    nuestro escribe en la clave equivocada, o el submodulo cambia de commit y
    un rango se mueve, la primera red no se entera.
  - Esta segunda no depende de que hayamos modelado bien el esquema: lee la
    verdad del fichero de la libreria y compara.

Que comprueba, para cada uno de los 122 parametros:

  - que **la clave existe** y no sobra ninguna (la estructura es la misma);
  - que el **tipo** del valor es el declarado (`float`, `int`, `bool`,
    `select`, `select_null`);
  - que el valor esta **dentro del rango** (numericos) o **entre las opciones**
    permitidas (`select` / `select_null`).

No llama al LLM ni a PyGarment: es codigo determinista y testeable.
"""

from pathlib import Path

import yaml

RAIZ_REPO = Path(__file__).resolve().parent.parent
ESPEC_YAML = (RAIZ_REPO / "external" / "GarmentCode" / "assets"
              / "design_params" / "t-shirt.yaml")


def cargar_espec(ruta: Path = ESPEC_YAML) -> dict:
    """Lee la especificacion de parametros de GarmentCode (rangos y tipos)."""
    with open(ruta, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)["design"]


def _es_hoja(nodo) -> bool:
    """Un parametro concreto, no una seccion: tiene valor ('v') y tipo."""
    return isinstance(nodo, dict) and "v" in nodo and "type" in nodo


def validar_arbol(design: dict, espec: dict = None) -> list:
    """Devuelve la lista de errores del arbol. Lista vacia = arbol valido.

    Se devuelven **todos** los errores, no solo el primero: si algo va mal
    interesa ver el alcance completo, no ir arreglandolos de uno en uno.
    """
    if espec is None:
        espec = cargar_espec()
    errores = []
    _recorrer(design, espec, [], errores)
    return errores


def _recorrer(nodo, espec, ruta: list, errores: list) -> None:
    r = ".".join(ruta) or "(raiz)"

    if _es_hoja(espec):
        if not _es_hoja(nodo):
            errores.append(f"{r}: se esperaba un parametro con claves 'v' y 'type'")
            return
        _validar_valor(nodo["v"], espec, r, errores)
        return

    if not isinstance(nodo, dict):
        errores.append(f"{r}: se esperaba una seccion (diccionario)")
        return

    for clave in espec:
        if clave not in nodo:
            errores.append(f"{r}.{clave}: falta este parametro")
        else:
            _recorrer(nodo[clave], espec[clave], ruta + [clave], errores)

    for clave in nodo:
        if clave not in espec:
            errores.append(f"{r}.{clave}: parametro desconocido, no existe en la "
                           "especificacion de GarmentCode")


def _validar_valor(valor, espec: dict, r: str, errores: list) -> None:
    tipo = espec["type"]
    rango = espec["range"]

    if tipo == "select_null":
        if valor is not None and valor not in rango:
            errores.append(f"{r}: {valor!r} no esta entre las opciones {rango}")

    elif tipo == "select":
        if valor not in rango:
            errores.append(f"{r}: {valor!r} no esta entre las opciones {rango}")

    elif tipo == "bool":
        # bool antes que int: en Python, True es instancia de int.
        if not isinstance(valor, bool):
            errores.append(f"{r}: se esperaba un booleano, llego {type(valor).__name__}")

    elif tipo in ("int", "float"):
        if isinstance(valor, bool) or not isinstance(valor, (int, float)):
            errores.append(f"{r}: se esperaba un numero, llego {type(valor).__name__}")
            return
        if tipo == "int" and not isinstance(valor, int):
            errores.append(f"{r}: se esperaba un entero, llego {valor!r}")
            return
        minimo, maximo = rango
        if not (minimo <= valor <= maximo):
            errores.append(f"{r}: {valor} fuera del rango [{minimo}, {maximo}]")

    else:
        errores.append(f"{r}: tipo '{tipo}' desconocido en la especificacion")
