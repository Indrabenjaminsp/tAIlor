"""Catalogo de parametros: nivel automatico y nivel curado.

El nivel curado (`campos_curados`) es una capa encima: para las prendas
evaluadas a fondo, los campos elegidos a mano con su nombre y su descripcion
(`data/catalogo/curado.yaml`). Lo de abajo describe el nivel automatico.

Para una prenda (una opcion de `meta.upper`, `meta.bottom` y `meta.wb`),
devuelve los parametros de GarmentCode que esa prenda usa de verdad, con una
descripcion generada por codigo: tipo, rango y valor por defecto. Es la lista
de campos que E2 convertira en el esquema que rellena el modelo.

De donde sale, sin nada escrito a mano aqui:

  - **Que se lee**: el mapa de prendas (`data/catalogo/mapa_prendas.yaml`),
    leido del codigo de la libreria con fichero:linea.
  - **Tipo, rango y defecto**: la especificacion completa, `default.yaml`
    (no `t-shirt.yaml`: el diseno base de cada prenda se declara en curado.yaml).
  - **Que no se ofrece**: `data/catalogo/exclusiones.yaml`.

Reglas:

  - Un parametro esta vivo si lo lee **alguno** de los componentes de la
    prenda. Cada componente (la prenda, y en GodetSkirt / SkirtLevels cada
    falda que monta) tiene sus secciones y lo que ignora; el resultado es la
    union.
  - Faldas compuestas: si se conoce la falda elegida por un selector
    (`subprendas={"levels-skirt.base": "PencilSkirt"}`), solo cuenta esa y el
    selector deja de ofrecerse (ya esta decidido). Si no, cuentan todas sus
    opciones.
  - Lo que depende de valores (p. ej. con `shirt.strapless` verdadero no hay
    mangas) no se condiciona: se ofrece todo.

Determinista y sin llamadas al modelo ni a PyGarment.
"""

from dataclasses import dataclass, replace
from functools import lru_cache

import yaml

from validar_diseno import RAIZ_REPO, cargar_espec

DEFAULT_YAML = (RAIZ_REPO / "external" / "GarmentCode" / "assets"
                / "design_params" / "default.yaml")
MAPA_YAML = RAIZ_REPO / "data" / "catalogo" / "mapa_prendas.yaml"
EXCLUSIONES_YAML = RAIZ_REPO / "data" / "catalogo" / "exclusiones.yaml"
CURADO_YAML = RAIZ_REPO / "data" / "catalogo" / "curado.yaml"
PIEZAS_YAML = RAIZ_REPO / "data" / "catalogo" / "piezas.yaml"

PARTES = ("upper", "bottom", "wb")


@dataclass(frozen=True)
class Parametro:
    ruta: str          # con puntos, dentro de `design:` (p. ej. "pants.length")
    tipo: str          # float, int, bool, select, select_null
    rango: tuple       # [min, max] o las opciones (tras exclusiones)
    defecto: object    # valor de default.yaml
    descripcion: str   # generada por codigo, o escrita a mano si es curado
    nombre: str = None  # nombre que ve el modelo; solo en el nivel curado


def _leer_yaml(ruta):
    with open(ruta, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=1)
def cargar_mapa() -> dict:
    return _leer_yaml(MAPA_YAML)


@lru_cache(maxsize=1)
def cargar_exclusiones() -> dict:
    return _leer_yaml(EXCLUSIONES_YAML)


@lru_cache(maxsize=1)
def cargar_curado() -> dict:
    return _leer_yaml(CURADO_YAML)


@lru_cache(maxsize=1)
def cargar_piezas() -> dict:
    """Que es cada pieza de `meta`, en castellano."""
    return _leer_yaml(PIEZAS_YAML)["piezas"]


@lru_cache(maxsize=1)
def cargar_resumen_e1() -> dict:
    """Lo que solo lee E1 de cada pieza: que se puede ajustar
    (`puede`), que no puede hacer (`no_puede`) y, si cambia, que es (`es`)."""
    return _leer_yaml(PIEZAS_YAML)["e1"]


@lru_cache(maxsize=1)
def especificacion() -> dict:
    """La especificacion completa (todas las secciones)."""
    return cargar_espec(DEFAULT_YAML)


def _es_hoja(nodo) -> bool:
    return isinstance(nodo, dict) and "v" in nodo and "type" in nodo


def _hojas(nodo: dict, prefijo: str = ""):
    """(ruta, nodo) de cada parametro, en el orden de default.yaml."""
    for clave, valor in nodo.items():
        ruta = f"{prefijo}{clave}"
        if _es_hoja(valor):
            yield ruta, valor
        elif isinstance(valor, dict):
            yield from _hojas(valor, ruta + ".")


def _bajo(ruta: str, raiz: str) -> bool:
    return ruta == raiz or ruta.startswith(raiz + ".")


def _opciones(ruta: str) -> list:
    nodo = especificacion()
    for clave in ruta.split("."):
        nodo = nodo[clave]
    return [o for o in nodo["range"] if o is not None]


def _componentes(clase: str, ignora_extra: list, subprendas: dict,
                 fijados: set) -> list:
    """[(secciones, ignora)] de la prenda y de las faldas que monta."""
    entrada = cargar_mapa()["prendas"][clase]
    ignora = [i["ruta"] for i in entrada.get("ignora", [])] + ignora_extra
    salida = [([s["ruta"] for s in entrada["secciones"]], ignora)]
    for sub in entrada.get("subprendas", []):
        selector = sub["selector"]
        if selector in subprendas:
            elegida = subprendas[selector]
            if elegida not in _opciones(selector):
                raise ValueError(f"{selector}={elegida!r} no es una opcion "
                                 f"({_opciones(selector)})")
            elegidas = [elegida]
            fijados.add(selector)
        else:
            elegidas = _opciones(selector)
        for c in elegidas:
            forzado = [i["ruta"] for i in sub["ignora"].get(c, [])]
            salida += _componentes(c, forzado + ignora_extra, subprendas,
                                   fijados)
    return salida


def _texto(valor) -> str:
    return "null" if valor is None else str(valor)


def descripcion_automatica(ruta: str, tipo: str, rango: tuple, defecto) -> str:
    if tipo in ("float", "int"):
        que = f"{'numero' if tipo == 'float' else 'entero'} entre {rango[0]} y {rango[1]}"
    elif tipo == "bool":
        que = "verdadero o falso"
    else:
        ops = list(rango)
        # `select_null` admite null aunque el rango no lo liste (p. ej.
        # pencil-skirt.style_side_cut en default.yaml)
        if tipo == "select_null" and None not in ops:
            ops.append(None)
        que = "una de: " + ", ".join(_texto(o) for o in ops)
    return f"{ruta}: {que}; por defecto {_texto(defecto)}"


def parametros(upper=None, bottom=None, wb=None,
               subprendas: dict = None) -> list:
    """Parametros vivos de la prenda `meta` dada, en el orden de default.yaml."""
    mapa = cargar_mapa()
    subprendas = dict(subprendas or {})
    meta = dict(upper=upper, bottom=bottom, wb=wb)

    componentes, fijados = [], set()
    for parte, clase in meta.items():
        if clase is None:
            continue
        entrada = mapa["prendas"].get(clase)
        if entrada is None or entrada["parte"] != parte:
            raise ValueError(f"{clase!r} no es una opcion de meta.{parte}")
        ignora_regla = [r for regla in mapa["reglas"]
                        if all(meta.get(p) == c
                               for p, c in regla["cuando"].items())
                        for r in regla["ignora"].get(clase, [])]
        componentes += _componentes(clase, ignora_regla, subprendas, fijados)

    sobran = set(subprendas) - fijados
    if sobran:
        raise ValueError(f"selectores que esta prenda no tiene: {sorted(sobran)}")

    excl = cargar_exclusiones()
    fuera = [e["ruta"] for e in excl["parametros"]]
    quitar = {e["ruta"]: set(e["quitar"]) for e in excl["opciones"]}

    resultado = []
    for ruta, nodo in _hojas(especificacion()):
        vivo = any(any(_bajo(ruta, s) for s in secciones)
                   and not any(_bajo(ruta, i) for i in ignora)
                   for secciones, ignora in componentes)
        if (not vivo or ruta in fijados
                or any(_bajo(ruta, f) for f in fuera)):
            continue
        rango = nodo["range"]
        if nodo["type"] in ("select", "select_null"):
            rango = [o for o in rango if o not in quitar.get(ruta, ())]
        rango = tuple(rango)
        resultado.append(Parametro(
            ruta=ruta, tipo=nodo["type"], rango=rango, defecto=nodo["v"],
            descripcion=descripcion_automatica(ruta, nodo["type"], rango,
                                               nodo["v"])))
    return resultado


def campos_curados(prenda: str) -> list:
    """Nivel curado: los campos elegidos a mano para una prenda evaluada.

    Tipo, rango y defecto son los del nivel automatico (default.yaml); nombre y
    descripcion, los de `data/catalogo/curado.yaml`. Un campo curado que la
    prenda no use de verdad es un error. Una prenda sin curar no tiene
    ninguno: lista vacia.
    """
    entrada = cargar_curado()["prendas"][prenda]
    vivos = {p.ruta: p for p in parametros(**entrada["meta"])}
    campos = []
    for c in entrada.get("campos", []):
        if c["ruta"] not in vivos:
            raise ValueError(f"{prenda}: {c['ruta']} no es un parametro vivo "
                             f"de {entrada['meta']}")
        campos.append(replace(vivos[c["ruta"]], nombre=c["nombre"],
                              descripcion=c["descripcion"]))
    return campos


if __name__ == "__main__":
    # Ejemplos: python src/catalogo.py Shirt Pants
    #           python src/catalogo.py --curado camiseta
    import sys
    if sys.argv[1:2] == ["--curado"]:
        ps = campos_curados(sys.argv[2])
        for p in ps:
            print(f"{p.nombre} -> {p.ruta} ({p.tipo}, {p.rango}, "
                  f"defecto {_texto(p.defecto)})\n    {p.descripcion}")
    else:
        args = (sys.argv[1:] + [None, None, None])[:3]
        args = [None if a in (None, "-", "None") else a for a in args]
        ps = parametros(*args)
        for p in ps:
            print(p.descripcion)
    print(f"\n{len(ps)} parametros")
