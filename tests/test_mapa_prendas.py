"""Tests del mapa prenda -> secciones vivas (`data/catalogo/mapa_prendas.yaml`).

El mapa se escribio a mano leyendo el codigo del submodulo. Estos tests no
comprueban que la lectura sea correcta (eso lo dicen las referencias
fichero:linea), sino que el mapa es coherente con la especificacion: si el
submodulo cambia una seccion o una prenda, fallan.
"""

import re
import subprocess
from pathlib import Path

import pytest
import yaml

from validar_diseno import cargar_espec

RAIZ_REPO = Path(__file__).resolve().parent.parent
MAPA_YAML = RAIZ_REPO / "data" / "catalogo" / "mapa_prendas.yaml"
CLON = RAIZ_REPO / "external" / "GarmentCode"
PROGRAMAS = CLON / "assets" / "garment_programs"
DEFAULT_YAML = CLON / "assets" / "design_params" / "default.yaml"


@pytest.fixture(scope="module")
def mapa():
    with open(MAPA_YAML, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@pytest.fixture(scope="module")
def espec():
    """La especificacion completa (todas las secciones), no la de la camiseta."""
    return cargar_espec(DEFAULT_YAML)


def existe(espec: dict, ruta: str) -> bool:
    nodo = espec
    for clave in ruta.split("."):
        if not isinstance(nodo, dict) or clave not in nodo:
            return False
        nodo = nodo[clave]
    return True


def opciones(espec: dict, ruta: str) -> set:
    nodo = espec
    for clave in ruta.split("."):
        nodo = nodo[clave]
    return {o for o in nodo["range"] if o is not None}


def todas_las_rutas(mapa: dict):
    """(prenda, ruta) de cada ruta citada en el mapa."""
    for nombre, p in mapa["prendas"].items():
        for s in p["secciones"]:
            yield nombre, s["ruta"]
        for i in p.get("ignora", []):
            yield nombre, i["ruta"]
        for sub in p.get("subprendas", []):
            yield nombre, sub["selector"]
            for lista in sub["ignora"].values():
                for i in lista:
                    yield nombre, i["ruta"]
    for regla in mapa["reglas"]:
        for nombre, rutas in regla["ignora"].items():
            for r in rutas:
                yield nombre, r


def todos_los_donde(mapa: dict):
    for p in mapa["prendas"].values():
        for item in p["secciones"] + p.get("ignora", []):
            yield item["donde"]
        for sub in p.get("subprendas", []):
            yield sub["donde"]
            for lista in sub["ignora"].values():
                for i in lista:
                    yield i["donde"]
    for regla in mapa["reglas"]:
        yield regla["donde"]


def test_cada_prenda_de_meta_tiene_entrada_y_ninguna_sobra(mapa, espec):
    esperadas = {(clase, parte)
                 for parte, ruta in (("upper", "meta.upper"),
                                     ("bottom", "meta.bottom"),
                                     ("wb", "meta.wb"))
                 for clase in opciones(espec, ruta)}
    en_mapa = {(nombre, p["parte"]) for nombre, p in mapa["prendas"].items()}
    assert en_mapa == esperadas


def test_toda_ruta_del_mapa_existe_en_la_especificacion(mapa, espec):
    faltan = [(n, r) for n, r in todas_las_rutas(mapa) if not existe(espec, r)]
    assert faltan == []


def test_lo_ignorado_cuelga_de_una_seccion_de_la_prenda(mapa):
    for nombre, p in mapa["prendas"].items():
        vivas = [s["ruta"] for s in p["secciones"]]
        for i in p.get("ignora", []):
            assert any(i["ruta"].startswith(v + ".") for v in vivas), (nombre, i)


def test_subprendas_cubren_las_opciones_del_selector(mapa, espec):
    for nombre, p in mapa["prendas"].items():
        for sub in p.get("subprendas", []):
            elegibles = opciones(espec, sub["selector"])
            assert set(sub["ignora"]) <= elegibles, (nombre, sub["selector"])
            # Cada falda elegible tiene su propia entrada en el mapa
            assert elegibles <= set(mapa["prendas"]), (nombre, elegibles)
            # Lo que la llamada fuerza cuelga de las secciones de esa falda
            for clase, lista in sub["ignora"].items():
                vivas = [s["ruta"] for s in mapa["prendas"][clase]["secciones"]]
                for i in lista:
                    assert any(i["ruta"].startswith(v + ".") for v in vivas), (
                        nombre, clase, i)


def test_reglas_nombran_prendas_del_mapa(mapa):
    for regla in mapa["reglas"]:
        for parte, clase in regla["cuando"].items():
            assert mapa["prendas"][clase]["parte"] == parte
        assert set(regla["ignora"]) <= set(mapa["prendas"])


def test_referencias_de_codigo_apuntan_a_lineas_que_existen(mapa):
    patron = re.compile(r"([\w]+\.py):(\d+)(?:-(\d+))?")
    for donde in todos_los_donde(mapa):
        refs = patron.findall(donde)
        assert refs, donde
        for fichero, ini, fin in refs:
            ruta = PROGRAMAS / fichero
            assert ruta.is_file(), donde
            n_lineas = len(ruta.read_text(encoding="utf-8").splitlines())
            assert 1 <= int(ini) <= int(fin or ini) <= n_lineas, donde


def test_el_mapa_es_del_submodulo_fijado(mapa):
    # Si el submodulo cambia de commit, hay que releer el codigo y el mapa.
    try:
        cabeza = subprocess.run(
            ["git", "-C", str(CLON), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("no se puede leer el commit del submodulo con git")
    assert cabeza.startswith(str(mapa["submodulo"]))
