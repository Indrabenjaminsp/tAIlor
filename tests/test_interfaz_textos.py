"""traducciones de la interfaz a lenguaje de costurera (textos.py)."""

import re
import sys
from pathlib import Path

import pytest
import yaml

RAIZ_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ_REPO / "interfaz"))

import textos  # noqa: E402
from generar_esquema import especificacion, prendas, meta  # noqa: E402

CURADO = yaml.safe_load(
    (RAIZ_REPO / "data" / "catalogo" / "curado.yaml").read_text(encoding="utf-8"))
CAMISETA = {"upper": "Shirt", "bottom": None, "wb": None}
PANTALON = {"upper": None, "bottom": "Pants", "wb": "StraightWB"}


# --- Coherencia con el catalogo y la especificacion -------------------------

def test_todas_las_prendas_del_catalogo_tienen_nombre():
    assert set(textos.PRENDAS) == set(prendas())
    for prenda in prendas():
        assert textos.nombre_prenda(meta(prenda)) == textos.PRENDAS[prenda]


@pytest.mark.parametrize("prenda", ["camiseta", "pantalon"])
def test_campos_curados_cubiertos(prenda):
    campos = [c["nombre"] for c in CURADO["prendas"][prenda]["campos"]]
    assert sorted(textos.ORDEN[prenda]) == sorted(campos)
    for campo in campos:
        assert (campo in textos.NUMERICOS.get(prenda, {})
                or campo in textos.OPCIONES.get(prenda, {})), campo


@pytest.mark.parametrize("prenda", ["camiseta", "pantalon"])
def test_puntos_de_referencia_salen_de_la_descripcion(prenda):
    """Cada punto numerico aparece escrito en la descripcion de su campo, o
    es un extremo del rango del parametro en la especificacion (el minimo
    del escote, 0.3, pendientes punto 9)."""
    campos = {c["nombre"]: c for c in CURADO["prendas"][prenda]["campos"]}
    e = especificacion()
    for campo, puntos in textos.NUMERICOS[prenda].items():
        numeros = {float(n) for n in
                   re.findall(r"\d+\.\d+|\d+", campos[campo]["descripcion"])}
        nodo = e
        for clave in campos[campo]["ruta"].split("."):
            nodo = nodo[clave]
        extremos = {float(x) for x in nodo["range"]}
        for valor, _ in puntos:
            assert valor in numeros | extremos, (campo, valor)


def test_opciones_de_la_especificacion_cubiertas():
    e = especificacion()
    for campo, ruta in (("escote", ("collar", "f_collar")),
                        ("escote_trasero", ("collar", "b_collar"))):
        rango = e[ruta[0]][ruta[1]]["range"]
        assert set(textos.OPCIONES["camiseta"][campo]) == set(rango)
    rango = [o for o in e["pants"]["cuff"]["type"]["range"] if o is not None]
    assert set(textos.OPCIONES["pantalon"]["remate_bajo"]) == set(rango)
    for parte, opciones in textos.PIEZAS.items():
        rango = [o for o in e["meta"][parte]["range"] if o is not None]
        assert set(opciones) == set(rango), parte


# --- Tabla por prenda y campo -----------------------------------------------

@pytest.mark.parametrize("campo, valor, esperado", [
    ("holgura", 1.0, "Ajustada al cuerpo"),
    ("holgura", 1.05, "Ajuste normal"),
    ("holgura", 1.15, "Holgada"),
    ("holgura", 1.3, "Muy oversize"),
    ("holgura", 1.12, "Holgada"),            # el punto mas cercano
    ("largo_cuerpo", 1.2, "Largo a la cadera alta"),
    ("largo_cuerpo", 0.73, "Largo a la cintura"),
    ("largo_cuerpo", 3.5, "Largo hasta el tobillo"),
    ("largo_manga", 0.3, "Manga corta"),
    ("largo_manga", 1.0, "Manga larga"),
    ("largo_manga", 0.6, "Manga hasta el codo"),
    ("profundidad_escote", 0.4, "Escote de profundidad normal"),
    ("profundidad_escote", 2.0, "Escote muy pronunciado"),
    # El minimo de GarmentCode (0.3) ya no cae en "normal" (pendientes, 9)
    ("profundidad_escote", 0.3, "Escote lo más cerrado posible"),
    ("profundidad_escote", 0.32, "Escote lo más cerrado posible"),
    ("profundidad_escote", 0.38, "Escote de profundidad normal"),
    ("escote", "VNeckHalf", "Escote en pico"),
    ("escote", "CircleNeckHalf", "Escote redondo"),
    ("escote", "SquareNeckHalf", "Escote cuadrado"),
    ("escote_trasero", "VNeckHalf", "Espalda con escote en pico"),
    ("sin_mangas", True, "Sin mangas"),
    ("sin_mangas", False, None),
    ("holgura", None, None),
    ("escote", "NoExiste", None),
    ("no_es_un_campo", 1.0, None),
    ("holgura", "texto", None),
])
def test_camiseta(campo, valor, esperado):
    assert textos.palabra("camiseta", campo, valor) == esperado


@pytest.mark.parametrize("campo, valor, esperado", [
    ("largo_pantalon", 0.9, "Largo, hasta el tobillo"),
    ("largo_pantalon", 0.65, "Pirata, a media pantorrilla"),
    ("largo_pantalon", 0.45, "Bermuda, a la rodilla"),
    ("largo_pantalon", 0.2, "Muy corto, al muslo"),
    ("ancho_pernera", 1.25, "Pernera ancha"),
    ("ancho_pernera", 1.5, "Pernera muy ancha"),
    ("vuelo_bajo", 0.5, "Bajo pitillo"),
    ("vuelo_bajo", 0.78, "Bajo estrecho"),
    ("vuelo_bajo", 1.0, "Bajo recto"),
    ("vuelo_bajo", 1.15, "Bajo de campana"),
    ("tiro", 0.5, "Tiro bajo, a la cadera"),
    ("tiro", 0.8, "Tiro normal, a la cintura"),
    ("tiro", 1.0, "Talle alto"),
    ("remate_bajo", "CuffBand", "Puño recto en el bajo"),
    ("remate_bajo", None, None),
])
def test_pantalon(campo, valor, esperado):
    assert textos.palabra("pantalon", campo, valor) == esperado


# --- Chips de una pasada ----------------------------------------------------

def test_detalles_camiseta_de_la_pasada_simulada():
    # Los parametros no nulos de la camiseta simulada (registro_interfaz)
    parametros = {"holgura": 1.15, "largo_manga": 1.0, "escote": "VNeckHalf",
                  "largo_cuerpo": None, "otro_campo_automatico": 3}
    assert textos.detalles(CAMISETA, parametros) == [
        "Manga larga", "Holgada", "Escote en pico"]


def test_sin_mangas_oculta_el_largo_de_manga():
    assert textos.detalles(CAMISETA, {"sin_mangas": True,
                                      "largo_manga": 1.0}) == ["Sin mangas"]


def test_detalles_pantalon():
    assert textos.detalles(PANTALON, {"largo_pantalon": 0.65,
                                      "ancho_pernera": 1.25, "tiro": 0.5}) == [
        "Pirata, a media pantorrilla", "Pernera ancha", "Tiro bajo, a la cadera"]


def test_otras_prendas_sin_chips():
    falda = {"upper": None, "bottom": "SkirtCircle", "wb": "StraightWB"}
    assert textos.detalles(falda, {"holgura": 1.15}) == []
    assert textos.detalles(None, None) == []


# --- Nombres de prenda ------------------------------------------------------

def test_combinacion_automatica_con_sus_piezas():
    auto = {"upper": "FittedShirt", "bottom": "PencilSkirt", "wb": None}
    assert textos.nombre_prenda(auto) == "Cuerpo entallado y falda tubo"
    auto = {"upper": "Shirt", "bottom": "SkirtCircle", "wb": "FittedWB"}
    assert textos.nombre_prenda(auto) == (
        "Cuerpo suelto, falda de vuelo y cinturilla entallada")


def test_sin_prenda():
    assert textos.nombre_prenda(None) is None
    assert textos.nombre_prenda({}) is None


# --- Piezas del patron ------------------------------------------------------

def test_paneles_de_la_camiseta():
    paneles = ["left_sleeve_b", "left_sleeve_f", "left_btorso", "left_ftorso",
               "right_btorso", "right_ftorso", "right_sleeve_b",
               "right_sleeve_f"]
    assert textos.nombres_piezas(paneles) == ["delantero", "espalda", "manga"]


def test_panel_desconocido_omite_la_linea():
    assert textos.nombres_piezas(["left_ftorso", "pant_f_l"]) is None
    assert textos.nombres_piezas([]) is None
