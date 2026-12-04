"""Tests del catalogo, niveles automatico y curado.

Los casos salen del mapa de prendas (lo que cada prenda lee o ignora segun el
codigo de GarmentCode) y de las exclusiones. El nivel curado de la
camiseta se compara con la foto del esquema escrito a mano (ya
retirado). No se llama al LLM ni a PyGarment.
"""

import itertools
import json
from pathlib import Path

import pytest

from catalogo import (
    PARTES, campos_curados, cargar_curado, cargar_exclusiones,
    especificacion, parametros,
)


def rutas(**meta) -> set:
    return {p.ruta for p in parametros(**meta)}


def nodo(ruta: str) -> dict:
    n = especificacion()
    for clave in ruta.split("."):
        n = n[clave]
    return n


# --- Lo que cada prenda ofrece y lo que no --------------------------------

def test_shirt_ofrece_largo_y_holgura_pero_no_strapless():
    r = rutas(upper="Shirt")
    assert {"shirt.length", "shirt.width", "shirt.flare"} <= r
    assert "shirt.strapless" not in r
    assert {"collar.f_collar", "sleeve.length", "sleeve.cuff.type"} <= r


def test_fittedshirt_ofrece_strapless_pero_no_largo_ni_holgura():
    r = rutas(upper="FittedShirt")
    assert "shirt.strapless" in r
    assert not {"shirt.length", "shirt.width", "shirt.flare"} & r


def test_solo_las_secciones_de_la_prenda():
    r = rutas(bottom="Pants")
    assert r and all(x.startswith("pants.") for x in r)
    assert all(x.startswith("waistband.") for x in rutas(wb="FittedWB"))


def test_con_fittedshirt_la_parte_de_abajo_no_ofrece_rise():
    assert "pants.rise" in rutas(upper="Shirt", bottom="Pants")
    assert "pants.rise" not in rutas(upper="FittedShirt", bottom="Pants")
    assert "levels-skirt.rise" not in rutas(upper="FittedShirt",
                                            bottom="SkirtLevels")


def test_faldas_de_vuelo_segun_su_clase():
    circ = rutas(bottom="SkirtCircle")
    asim = rutas(bottom="AsymmSkirtCircle")
    pan = rutas(bottom="SkirtManyPanels")
    assert "flare-skirt.cut.add" in circ and "flare-skirt.cut.add" in asim
    assert not any(x.startswith("flare-skirt.asymm") for x in circ)
    assert "flare-skirt.asymm.front_length" in asim
    assert not any(x.startswith("flare-skirt.skirt-many-panels")
                   for x in circ | asim)
    assert "flare-skirt.skirt-many-panels.n_panels" in pan
    assert not any(x.startswith(("flare-skirt.cut", "flare-skirt.asymm"))
                   for x in pan)


# --- Faldas compuestas ------------------------------------------------------

def test_skirtlevels_con_base_y_nivel_conocidos():
    r = rutas(bottom="SkirtLevels",
              subprendas={"levels-skirt.base": "PencilSkirt",
                          "levels-skirt.level": "Skirt2"})
    # Base lapiz: su largo y su rise los fija la falda de capas
    assert "pencil-skirt.flare" in r
    assert not {"pencil-skirt.length", "pencil-skirt.rise",
                "pencil-skirt.front_slit"} & r
    # Nivel Skirt2: sin largo, ni corte, ni volante; el rise si se lee
    assert {"skirt.rise", "skirt.flare"} <= r
    assert not {"skirt.length", "skirt.bottom_cut", "skirt.ruffle"} & r
    # Ninguna falda de vuelo, y los selectores ya no se ofrecen
    assert not any(x.startswith("flare-skirt") for x in r)
    assert not {"levels-skirt.base", "levels-skirt.level"} & r


def test_skirtlevels_sin_base_conocida_ofrece_la_union():
    r = rutas(bottom="SkirtLevels")
    assert {"levels-skirt.base", "levels-skirt.level"} <= r
    assert {"flare-skirt.suns", "pencil-skirt.flare", "skirt.flare"} <= r
    # Ninguna base ni nivel lee estos: siguen fuera
    assert not {"skirt.length", "flare-skirt.cut.add",
                "pencil-skirt.front_slit"} & r


def test_godet_con_fittedshirt_quita_el_rise_de_su_base():
    sub = {"godet-skirt.base": "Skirt2"}
    assert "skirt.rise" in rutas(bottom="GodetSkirt", subprendas=sub)
    assert "skirt.rise" not in rutas(upper="FittedShirt", bottom="GodetSkirt",
                                     subprendas=sub)
    assert "skirt.bottom_cut" not in rutas(bottom="GodetSkirt", subprendas=sub)


def test_subprenda_invalida_da_error():
    with pytest.raises(ValueError):
        parametros(bottom="GodetSkirt",
                   subprendas={"godet-skirt.base": "SkirtCircle"})
    with pytest.raises(ValueError):
        parametros(bottom="Pants", subprendas={"godet-skirt.base": "Skirt2"})


# --- Exclusiones --------------------------------------------------------------

def test_exclusiones_coherentes_con_la_especificacion():
    excl = cargar_exclusiones()
    for e in excl["parametros"]:
        nodo(e["ruta"])  # KeyError si no existe
    for e in excl["opciones"]:
        assert set(e["quitar"]) <= set(nodo(e["ruta"])["range"])


def test_pencil_sin_logo_siggraph():
    [p] = [p for p in parametros(bottom="PencilSkirt")
           if p.ruta == "pencil-skirt.style_side_cut"]
    assert p.rango == ("Sun",)   # default.yaml no lista null; es select_null
    assert "SIGGRAPH_logo" not in p.descripcion
    assert "una de: Sun, null" in p.descripcion


# --- Sobre todo el espacio -----------------------------------------------------

def _combinaciones():
    meta = especificacion()["meta"]
    return itertools.product(*(meta[p]["range"] for p in PARTES))


def test_ninguna_combinacion_ofrece_algo_excluido_y_todo_cuadra():
    for upper, bottom, wb in _combinaciones():
        for p in parametros(upper=upper, bottom=bottom, wb=wb):
            assert not p.ruta.startswith("left"), (upper, bottom, wb)
            n = nodo(p.ruta)
            assert (p.tipo, p.defecto) == (n["type"], n["v"])
            assert p.ruta in p.descripcion


def test_prenda_desconocida_o_en_la_parte_equivocada_da_error():
    with pytest.raises(ValueError):
        parametros(upper="Pants")
    with pytest.raises(ValueError):
        parametros(bottom="Kimono")


def test_sin_prenda_no_hay_parametros():
    assert parametros() == []


def test_descripcion_automatica():
    [p] = [p for p in parametros(upper="Shirt") if p.ruta == "shirt.width"]
    assert p.descripcion == (
        f"shirt.width: numero entre {p.rango[0]} y {p.rango[1]}; "
        f"por defecto {p.defecto}")


# --- Nivel curado: la camiseta -----------------------------------------
# El curado debe ser copia fiel del esquema escrito a mano, ya retirado:
# se compara con su foto (tests/datos/esquema_camiseta_v2.json).

FOTO = Path(__file__).resolve().parent / "datos" / "esquema_camiseta_v2.json"


@pytest.fixture(scope="module")
def foto():
    with open(FOTO, "r", encoding="utf-8") as f:
        return json.load(f)


def _propiedad(foto: dict, campo: str) -> dict:
    """La parte no nula del anyOf [tipo, null] de un campo opcional."""
    (tipo,) = [t for t in foto["esquema"]["properties"][campo]["anyOf"]
               if t.get("type") != "null"]
    return tipo


def test_curado_camiseta_misma_prenda_y_version_que_el_esquema(foto):
    entrada = cargar_curado()["prendas"]["camiseta"]
    assert entrada["meta"] == foto["meta"]
    assert entrada["esquema"] == foto["version"]


def test_curado_camiseta_mismos_campos_y_rutas_en_el_mismo_orden(foto):
    campos = campos_curados("camiseta")
    assert [c.nombre for c in campos] == list(foto["esquema"]["properties"])
    assert {c.nombre: c.ruta.split(".") for c in campos} == foto["rutas"]


def test_curado_camiseta_descripciones_identicas(foto):
    for c in campos_curados("camiseta"):
        esperada = foto["esquema"]["properties"][c.nombre]["description"]
        assert c.descripcion == esperada, c.nombre


def test_curado_camiseta_rangos_de_default_yaml_iguales_a_los_del_esquema(foto):
    for c in campos_curados("camiseta"):
        t = _propiedad(foto, c.nombre)
        if c.tipo == "float":
            rango = (float(c.rango[0]), float(c.rango[1]))
            assert rango == (t["minimum"], t["maximum"]), c.nombre
        elif c.tipo == "select":
            assert list(c.rango) == t["enum"], c.nombre
        else:
            assert c.tipo == "bool" and t == {"type": "boolean"}, c.nombre


def test_campo_curado_que_la_prenda_no_usa_da_error(monkeypatch):
    falso = {"prendas": {"x": {"meta": {"upper": "FittedShirt"},
                               "campos": [{"nombre": "largo",
                                           "ruta": "shirt.length",
                                           "descripcion": "..."}]}}}
    monkeypatch.setattr("catalogo.cargar_curado", lambda: falso)
    with pytest.raises(ValueError):
        campos_curados("x")
