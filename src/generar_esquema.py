"""Generador de esquemas, etapa E2.

Construye por codigo la ficha que rellena el modelo (un modelo Pydantic) a
partir del catalogo, en lugar de escribirla a mano para cada prenda:

  - campos, nombres y descripciones: nivel curado (`catalogo.campos_curados`);
  - tipo, rango y opciones: la especificacion de GarmentCode (`default.yaml`);
  - nombre y descripcion de la ficha entera: `data/catalogo/curado.yaml`.

Mismas reglas que el esquema escrito a mano: todos los campos son
opcionales (`None` = no se menciona, se queda el defecto), los numericos con
su rango como `ge`/`le` (un valor fuera es un fallo de validacion, nunca un
recorte), y ningun campo extra.

Criterio: para la camiseta, el esquema JSON que recibe la API
es identico al del esquema escrito a mano (`ParametrosCamiseta`, ya
retirado; su foto esta en tests/datos/esquema_camiseta_v2.json). Lo fija
tests/test_generar_esquema.py.

Ademas del esquema, lo que el pipeline necesita de una prenda:
donde se escribe cada campo (`rutas`), la prenda fijada (`meta`), el diseno
base (`diseno_base`: default.yaml + `meta` + las diferencias declaradas en
curado.yaml) y como inyectar la respuesta del modelo (`aplicar`).

Dos fichas por prenda curada:

  - **curada** (`esquema_curado`): solo los campos elegidos a mano;
  - **completa** (`esquema_completo`): todos los campos vivos de la prenda;
    los curados con su nombre y su descripcion, el resto con nombre sacado
    de la ruta (`collar.component.style` -> `collar_component_style`) y la
    descripcion automatica, con el defecto del diseno base de la prenda.

Limitacion: en un campo `select_null` (p. ej. `collar.component.style`),
`null` significa "no se menciona" y no "ninguno". Con la camiseta da igual
porque el defecto de esos campos ya es null.

Prendas sin curar: sin campos curados ni ficha curada; solo la
completa, con todos los campos automaticos (`tiene_curada`).

Combinaciones sin nombre: lo que elija E1 puede no ser ninguno
de los tipos del catalogo (un vestido de vuelo con cinturilla). `prenda_de_meta`
devuelve el tipo del catalogo si la combinacion es la suya y, si no, una prenda
automatica `auto:<arriba>+<abajo>+<cinturilla>` ("-" si falta la pieza): ficha
completa automatica, defectos de default.yaml y version `auto-v2:<piezas>`.

Nombres unificados (2026-11-19): el nombre y la descripcion curados van
con el PARAMETRO, no con la prenda. Si el top, el vestido, el mono o una
combinacion sin nombre tienen un parametro curado en la camiseta o el pantalon
(`pants.length`, `sleeve.length`...), su ficha completa lo lleva con ese
nombre y esa descripcion (`largo_pantalon`), con el defecto de su propio
diseno base. Las fichas que cambiaron subieron de version (`-v2-completa`,
`auto-v2:`); las anteriores (`anterior` en curado.yaml, `auto-v1:`) se siguen
resolviendo con los nombres automaticos, para leer las pasadas ya registradas.

Niveles de la ficha completa (2026-11-22): 1, todo automatico; 2, lo
curado en la camiseta y el pantalon; 3, ademas, los largos y vuelos
de falda curados por parametro (`parametros` en curado.yaml) y las
descripciones que dependen de las piezas (`variantes`: el escote del cuerpo
entallado). Cada version de ficha tiene su nivel; las anteriores se siguen
leyendo (`anteriores` en curado.yaml; `auto-v1:`, `auto-v2:`). La camiseta y
el pantalon son iguales en los tres niveles (test).
"""

from copy import deepcopy
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, create_model

from catalogo import (
    PARTES, _hojas, _texto, campos_curados, cargar_curado, cargar_piezas,
    descripcion_automatica, especificacion, parametros,
)

# La camiseta, la primera prenda del pipeline.
CAMISETA = "camiseta"


def _anotacion_y_limites(p) -> tuple:
    """Tipo Python del campo y sus limites, a partir del tipo de GarmentCode."""
    if p.tipo == "float":
        # float() explicito: un rango [0.3, 2] de la especificacion tiene que
        # salir como 2.0 en el JSON, igual que en el esquema escrito a mano.
        return Optional[float], dict(ge=float(p.rango[0]), le=float(p.rango[1]))
    if p.tipo == "int":
        return Optional[int], dict(ge=int(p.rango[0]), le=int(p.rango[1]))
    if p.tipo == "bool":
        return Optional[bool], {}
    if p.tipo in ("select", "select_null"):
        # El null de select_null ya lo cubre Optional
        opciones = tuple(o for o in p.rango if o is not None)
        return Optional[Literal[opciones]], {}
    raise ValueError(f"{p.ruta}: tipo de GarmentCode desconocido {p.tipo!r}")


def _modelo(clase: str, descripcion: str, lista: list) -> type[BaseModel]:
    campos = {}
    for p in lista:
        anotacion, limites = _anotacion_y_limites(p)
        campos[p.nombre] = (anotacion, Field(default=None,
                                             description=p.descripcion,
                                             **limites))
    return create_model(
        clase,
        __config__=ConfigDict(extra="forbid"),
        __doc__=descripcion,
        **campos,
    )


@lru_cache(maxsize=None)
def esquema_curado(prenda: str) -> type[BaseModel]:
    """La ficha curada de una prenda evaluada a fondo, como modelo Pydantic."""
    _exigir_curada(prenda)
    entrada = _entrada(prenda)
    return _modelo(entrada["clase"], entrada["descripcion"],
                   campos_curados(prenda))


def nombre_automatico(ruta: str) -> str:
    """Nombre del campo que ve el modelo para un parametro sin curar."""
    return ruta.replace(".", "_").replace("-", "_")


NIVEL = 3   # nivel de las fichas actuales
NIVELES = (1, 2, 3)
# Nivel 0: la ficha de la camiseta o el pantalon SIN CURAR, tambien
# en sus propios campos (nombre y descripcion automaticos). No es una version
# anterior: solo existe para medir cuanto aporta curar (`automatica` en
# curado.yaml, `evaluar.py --ficha automatica`). El sistema no la usa nunca
# por defecto.
SIN_CURAR = 0


def _nivel(nivel) -> int:
    # Un bool aqui seria la API de antes de los niveles (True = actual) y valdria
    # 1 o 0 como entero: se rechaza en lugar de malinterpretarlo.
    if isinstance(nivel, bool) or nivel not in (SIN_CURAR,) + NIVELES:
        raise ValueError(f"nivel de ficha desconocido: {nivel!r}")
    return nivel


def tiene_automatica(prenda: str) -> bool:
    """Si la prenda tiene ficha sin curar (nivel 0): la camiseta y el
    pantalon."""
    return "automatica" in _entrada(prenda).get("completa", {})


@dataclass(frozen=True)
class CampoCurado:
    ruta: str
    nombre: str
    descripcion: str


@lru_cache(maxsize=None)
def curados_por_ruta(nivel: int = NIVEL) -> dict:
    """{ruta: campo curado} del nivel dado: desde el 2, los de las prendas
    curadas; desde el 3, tambien los curados por parametro
    (`parametros` de curado.yaml). Un parametro solo puede curarse de
    una forma, y un nombre solo puede ir con una ruta."""
    _nivel(nivel)
    campos = {}
    if nivel >= 2:
        for prenda in prendas():
            if not tiene_curada(prenda):
                continue
            for c in campos_curados(prenda):
                otro = campos.get(c.ruta)
                if otro and (otro.nombre, otro.descripcion) != (
                        c.nombre, c.descripcion):
                    raise ValueError(f"{c.ruta}: curado de dos formas distintas")
                campos[c.ruta] = c
    if nivel >= 3:
        hojas = {r for r, _ in _hojas(especificacion())}
        for c in cargar_curado().get("parametros", []):
            if c["ruta"] not in hojas:
                raise ValueError(f"{c['ruta']}: no es un parametro de "
                                 "GarmentCode")
            if c["ruta"] in campos:
                raise ValueError(f"{c['ruta']}: curado dos veces")
            campos[c["ruta"]] = CampoCurado(c["ruta"], c["nombre"],
                                            c["descripcion"])
    nombres = [c.nombre for c in campos.values()]
    if len(set(nombres)) != len(nombres):
        raise ValueError("dos parametros curados con el mismo nombre")
    return campos


def _variante(ruta: str, piezas: dict, nivel: int):
    """Descripcion que sustituye a la curada para estas piezas, o
    None."""
    if nivel < 3:
        return None
    for v in cargar_curado().get("variantes", []):
        if v["ruta"] == ruta and all(piezas.get(parte) == pieza
                                     for parte, pieza in v["cuando"].items()):
            return v["descripcion"]
    return None


def campos_completos(prenda: str, nivel: int = NIVEL) -> list:
    """Todos los campos vivos de la prenda: primero los curados de la propia
    prenda, en su orden; despues el resto, en el orden de default.yaml. Del
    resto, los curados en otra prenda o por parametro llevan su nombre y su
    descripcion, o la variante de sus piezas si la hay; los
    demas, nombre y descripcion automaticos. `nivel` elige la version de la
    ficha (1: todo el resto automatico, sin nombres curados). Nivel 0:
    ademas, los curados de la propia prenda con nombre y
    descripcion automaticos, en el mismo orden y con el mismo defecto.
    """
    _nivel(nivel)
    if nivel == SIN_CURAR and not tiene_automatica(prenda):
        raise ValueError(f"{prenda}: no tiene ficha sin curar (nivel 0)")
    curados = campos_curados(prenda) if tiene_curada(prenda) else []
    ya = {c.ruta for c in curados}
    otros = curados_por_ruta(nivel)
    piezas = meta(prenda)
    base = diseno_base(prenda)
    if nivel == SIN_CURAR:
        curados = [_sin_curar(c, base) for c in curados]
    resto = []
    for p in parametros(**piezas):
        if p.ruta in ya:
            continue
        # El defecto es el del diseno base de la prenda
        defecto = _nodo(base, p.ruta.split("."))["v"]
        if p.ruta in otros:
            # La descripcion curada no dice el defecto (en su prenda, el
            # texto ya explica lo normal); aqui puede ser otro (el largo del
            # pantalon con cinturilla entallada es 0.3, corto): se anade.
            texto = (_variante(p.ruta, piezas, nivel)
                     or otros[p.ruta].descripcion)
            resto.append(replace(
                p, nombre=otros[p.ruta].nombre, defecto=defecto,
                descripcion=(f"{texto} En esta prenda, "
                             f"por defecto {_texto(defecto)}.")))
            continue
        resto.append(replace(
            p, nombre=nombre_automatico(p.ruta), defecto=defecto,
            descripcion=descripcion_automatica(p.ruta, p.tipo, p.rango,
                                               defecto)))
    campos = curados + resto
    nombres = [c.nombre for c in campos]
    if len(set(nombres)) != len(nombres):
        raise ValueError(f"{prenda}: nombres de campo repetidos")
    return campos


def _sin_curar(campo, base: dict):
    """Un campo curado con el nombre y la descripcion del nivel automatico,
    y el defecto del diseno base de la prenda (el que recibe su
    patron; en la camiseta, `sleeve.sleeveless` es false)."""
    defecto = _nodo(base, campo.ruta.split("."))["v"]
    return replace(
        campo, nombre=nombre_automatico(campo.ruta), defecto=defecto,
        descripcion=descripcion_automatica(campo.ruta, campo.tipo,
                                           campo.rango, defecto))


def esquema_completo(prenda: str, nivel: int = NIVEL) -> type[BaseModel]:
    """La ficha completa: todos los campos vivos de la prenda, en el
    nivel dado (con la descripcion de la ficha de ese nivel). Siempre la
    misma clase para la misma ficha (la cache va por argumentos posicionales,
    para que `f(p)` y `f(p, NIVEL)` no creen dos clases)."""
    return _esquema_completo(prenda, _nivel(nivel))


def _version_de_nivel(prenda: str, nivel: int) -> dict:
    """{esquema, descripcion} de la ficha completa de ese nivel: la actual o,
    si la prenda la tiene, una de `anteriores`. Si no hay ninguna anterior de
    ese nivel, la ficha no cambio: la actual."""
    completa = _entrada(prenda)["completa"]
    if nivel == SIN_CURAR:
        return completa["automatica"]
    if nivel != NIVEL:
        # La anterior de nivel mas alto que no pase del pedido
        previas = [a for a in completa.get("anteriores", [])
                   if a["nivel"] <= nivel]
        if previas:
            return max(previas, key=lambda a: a["nivel"])
    return completa


@lru_cache(maxsize=None)
def _esquema_completo(prenda: str, nivel: int) -> type[BaseModel]:
    entrada = _entrada(prenda)
    return _modelo(entrada["clase"],
                   _version_de_nivel(prenda, nivel)["descripcion"],
                   campos_completos(prenda, nivel))


def _entrada(prenda: str) -> dict:
    if prenda.startswith(AUTO):
        return _entrada_auto(prenda)
    return cargar_curado()["prendas"][prenda]


# Combinaciones sin nombre en el catalogo
AUTO = "auto:"
# Prefijo de version de las combinaciones sin nombre, por nivel de ficha
AUTO_VERSIONES = {1: "auto-v1:",    # todo automatico (se sigue leyendo)
                  2: "auto-v2:",    # nombres curados (se sigue leyendo)
                  3: "auto-v3:"}    # largos, vuelos y escote entallado
AUTO_VERSION = AUTO_VERSIONES[NIVEL]
AUTO_VERSION_ANTERIOR = AUTO_VERSIONES[1]
_SIN_PIEZA = "-"
_QUE = {"upper": "parte de arriba", "bottom": "parte de abajo",
        "wb": "cinturilla"}


def prenda_de_meta(meta_elegida: dict) -> str:
    """La prenda de una combinacion de piezas (la que elige E1): el tipo del
    catalogo que la tenga o, si ninguno, la prenda automatica."""
    for prenda in prendas():
        if meta(prenda) == meta_elegida:
            return prenda
    return AUTO + "+".join(meta_elegida[p] or _SIN_PIEZA for p in PARTES)


@lru_cache(maxsize=None)
def _entrada_auto(prenda: str) -> dict:
    piezas = prenda[len(AUTO):].split("+")
    if len(piezas) != len(PARTES):
        raise ValueError(f"Prenda automatica mal formada: {prenda!r}")
    elegida = {}
    for parte, pieza in zip(PARTES, piezas):
        pieza = None if pieza == _SIN_PIEZA else pieza
        rango = especificacion()["meta"][parte]["range"]
        if pieza not in rango:
            raise ValueError(f"{prenda}: {pieza!r} no es una opcion de "
                             f"meta.{parte}")
        elegida[parte] = pieza
    lineas = []
    for parte in PARTES:
        pieza = elegida[parte]
        que = (f"{pieza} ({cargar_piezas()[parte][pieza]})" if pieza
               else "ninguna")
        lineas.append(f"- {_QUE[parte]}: {que}")
    inicio = ("Lo que el LLM puede decidir sobre una prenda formada por "
              "estas piezas de GarmentCode:\n" + "\n".join(lineas) + "\n\n"
              "Rellena solo lo que la descripcion menciona o implica "
              "claramente; deja a null todo lo demas (se queda el valor por "
              "defecto). ")
    final = ("Los numericos no son centimetros: casi todos son "
             "multiplicadores sobre medidas corporales.")
    vivos = {p.ruta for p in parametros(**elegida)}
    fichas = {}
    for nivel in NIVELES:
        frase = (FRASE_CURADOS[nivel] if vivos & set(curados_por_ruta(nivel))
                 else FRASE_CURADOS[1])
        fichas[nivel] = {"esquema": AUTO_VERSIONES[nivel] + prenda[len(AUTO):],
                         "nivel": nivel,
                         "descripcion": inicio + frase + " " + final}
    completa = dict(fichas[NIVEL])
    completa["anteriores"] = [fichas[n] for n in NIVELES if n != NIVEL]
    return {"meta": elegida, "clase": "ParametrosPrenda", "completa": completa}


# Frase de las fichas con campos curados en otra prenda
CAMPOS_COMPARTIDOS = (
    "Los campos que comparte con la camiseta o el pantalon llevan una "
    "explicacion detallada con referencias al cuerpo; el resto, solo su tipo, "
    "su rango y su valor por defecto.")
# Frase de las fichas de nivel 3: los curados ya no salen solo de la
# camiseta y el pantalon; la misma que las fichas con nombre de curado.yaml
CAMPOS_CURADOS = (
    "Los campos con nombre en espanol llevan una explicacion detallada con "
    "referencias al cuerpo; el resto, solo su tipo, su rango y su valor por "
    "defecto.")
FRASE_CURADOS = {1: "Cada campo lleva su tipo, su rango y su valor por "
                    "defecto.",
                 2: CAMPOS_COMPARTIDOS, 3: CAMPOS_CURADOS}


def tiene_curada(prenda: str) -> bool:
    """Si la prenda tiene ficha curada (camiseta, pantalon) o solo la
    completa automatica."""
    return "campos" in _entrada(prenda)


def _exigir_curada(prenda: str):
    if not tiene_curada(prenda):
        raise ValueError(f"{prenda}: prenda sin curar, solo tiene la ficha "
                         f"completa (P4.7)")


def esquema_version(prenda: str, completa: bool = False,
                    automatica: bool = False) -> str:
    """Version del esquema que ve el modelo; queda en cada linea del registro.
    `automatica`: la ficha completa sin curar (nivel 0)."""
    if automatica:
        if not (completa and tiene_automatica(prenda)):
            raise ValueError(f"{prenda}: la ficha sin curar solo existe como "
                             "ficha completa de la camiseta y el pantalon")
        return _entrada(prenda)["completa"]["automatica"]["esquema"]
    if not completa:
        _exigir_curada(prenda)
    entrada = _entrada(prenda)
    return entrada["completa"]["esquema"] if completa else entrada["esquema"]


def es_automatica(version: str) -> bool:
    """Si una version de ficha es una sin curar (nivel 0)."""
    return _ficha(version)[2] == SIN_CURAR


def meta(prenda: str) -> dict:
    """La prenda fijada (`meta` de GarmentCode). No la escribe el modelo."""
    return dict(_entrada(prenda)["meta"])


def rutas(prenda: str, completa: bool = False, nivel: int = NIVEL) -> dict:
    """{nombre del campo: ruta en el arbol de GarmentCode, como tupla}."""
    if not completa:
        _exigir_curada(prenda)
    campos = (campos_completos(prenda, nivel) if completa
              else campos_curados(prenda))
    return {p.nombre: tuple(p.ruta.split(".")) for p in campos}


def _nodo(design: dict, ruta) -> dict:
    for clave in ruta:
        design = design[clave]
    return design


def diseno_base(prenda: str) -> dict:
    """Arbol completo de partida: default.yaml + `meta` + diferencias."""
    design = deepcopy(especificacion())
    for parte, clase in meta(prenda).items():
        design["meta"][parte]["v"] = clase
    for ruta, valor in _entrada(prenda).get("defectos", {}).items():
        _nodo(design, ruta.split("."))["v"] = valor
    return design


def aplicar(params: BaseModel, design_base: dict,
            prenda: str = CAMISETA) -> dict:
    """Inyecta la respuesta del modelo en una copia del arbol de diseno.

    Los campos a None conservan el valor de `design_base`. La prenda se fija
    siempre (blindaje): el modelo no puede cambiarla. No modifica
    `design_base`.
    """
    design = deepcopy(design_base)
    for parte, clase in meta(prenda).items():
        design["meta"][parte]["v"] = clase
    # Vale para la ficha curada y para la completa: se escriben los campos que
    # tenga el modelo (los nombres de la completa incluyen los curados). Se
    # aceptan los nombres de antes y de despues de curarlos (pasadas registradas
    # con la ficha anterior, de cualquier nivel); no chocan: los automaticos
    # salen de la ruta y un nombre curado solo va con una ruta.
    campos = type(params).model_fields
    nombres = {}
    for nivel in NIVELES:
        nombres.update(rutas(prenda, completa=True, nivel=nivel))
    if tiene_automatica(prenda):
        # La ficha sin curar: nombres sacados de la ruta, que no
        # chocan con ningun curado
        nombres.update(rutas(prenda, completa=True, nivel=SIN_CURAR))
    for campo, ruta in nombres.items():
        valor = getattr(params, campo) if campo in campos else None
        if valor is not None:
            _nodo(design, ruta)["v"] = valor
    return design


def prendas() -> list:
    """Las prendas del catalogo (curado.yaml): las curadas (camiseta,
    pantalon) y las que solo tienen la ficha automatica."""
    return list(cargar_curado()["prendas"])


def _ficha(version: str) -> tuple:
    """(prenda, completa, nivel) de una version de ficha: la que queda en
    cada linea del registro (`esquema`). Las versiones anteriores llevan su
    nivel (`anteriores` en curado.yaml, prefijos `auto-v1:` y `auto-v2:`)."""
    for nivel, prefijo in AUTO_VERSIONES.items():
        if version.startswith(prefijo):
            prenda = AUTO + version[len(prefijo):]
            _entrada_auto(prenda)           # error si las piezas no existen
            return prenda, True, nivel
    for prenda in prendas():
        for completa in (False, True):
            if not completa and not tiene_curada(prenda):
                continue
            if esquema_version(prenda, completa) == version:
                return prenda, completa, NIVEL
        completa_ = _entrada(prenda)["completa"]
        for otra in completa_.get("anteriores", []) + (
                [completa_["automatica"]] if "automatica" in completa_
                else []):
            if otra["esquema"] == version:
                return prenda, True, otra["nivel"]
    raise ValueError(f"Version de esquema desconocida: {version!r}")


def prenda_de_version(version: str) -> str:
    return _ficha(version)[0]


def esquema_de_version(version: str) -> type[BaseModel]:
    """La ficha (curada o completa, de cualquier prenda) de una version."""
    prenda, completa, nivel = _ficha(version)
    return (esquema_completo(prenda, nivel) if completa
            else esquema_curado(prenda))


def rutas_de_version(version: str) -> dict:
    """{nombre: ruta} de la ficha de una version (con los nombres que tenia,
    en su nivel)."""
    prenda, completa, nivel = _ficha(version)
    return rutas(prenda, completa, nivel)


# Lo que el pipeline importa de la camiseta
ParametrosCamiseta = esquema_curado(CAMISETA)
ParametrosCamisetaCompleta = esquema_completo(CAMISETA)
RUTAS = rutas(CAMISETA)
META_CAMISETA = meta(CAMISETA)
ESQUEMA_VERSION = esquema_version(CAMISETA)
