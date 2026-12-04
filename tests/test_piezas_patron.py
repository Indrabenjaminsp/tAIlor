"""piezas con nombre, linea de hilo y grupos (src/piezas_patron.py).

Genera la prenda base de cada tipo del catalogo con el modelo simulado (sin
red ni coste) y comprueba nombres, grupos y rotulos de corte."""

import pytest
from svgpathtools import Line, Path as Trazo

import piezas_patron as pp
from generar_esquema import prendas
from modelo_simulado import ClienteSimulado, respuesta_simulada
from motor_pygarment import RAIZ_REPO
from pipeline import generar_desde_texto


@pytest.fixture(scope="module")
def grupos_por_prenda(tmp_path_factory):
    registro = tmp_path_factory.mktemp("registro") / "r.jsonl"
    salida = {}
    for prenda in prendas():
        r = generar_desde_texto(
            "prenda base", cliente=ClienteSimulado([respuesta_simulada(prenda)]),
            ruta_registro=registro, prenda=prenda, completa=True)
        assert r["patron_generado"], prenda
        salida[prenda] = pp.piezas_de_carpeta(RAIZ_REPO / r["patron"])
    return salida


def _tabla(grupos):
    return sorted((g.pieza.nombre, g.rotulo) for g in grupos)


# --- Prendas del catalogo -----------------------------------------------------

def test_camiseta(grupos_por_prenda):
    assert _tabla(grupos_por_prenda["camiseta"]) == sorted([
        ("Delantero", "Cortar 2 en espejo"),
        ("Espalda", "Cortar 2 en espejo"),
        ("Manga, mitad delantera", "Cortar 2 en espejo"),
        ("Manga, mitad trasera", "Cortar 2 en espejo"),
    ])


def test_pantalon(grupos_por_prenda):
    assert _tabla(grupos_por_prenda["pantalon"]) == sorted([
        ("Pantalón delantero", "Cortar 2 en espejo"),
        ("Pantalón trasero", "Cortar 2 en espejo"),
        ("Cinturilla delantera", "Cortar 1"),
        ("Cinturilla trasera", "Cortar 1"),
    ])


def test_delantera_y_trasera_nunca_se_juntan(grupos_por_prenda):
    """La falda de vuelo tiene delantera y trasera de la misma forma: se
    cosen a piezas distintas, asi que van por separado."""
    tabla = _tabla(grupos_por_prenda["falda_vuelo"])
    assert ("Falda delantera", "Cortar 1") in tabla
    assert ("Falda trasera", "Cortar 1") in tabla


def test_paneles_iguales(grupos_por_prenda):
    """Todos los paneles de la falda de paneles son iguales: un grupo con
    tantos cortes como paneles (4 en la prenda base)."""
    grupos = grupos_por_prenda["falda_paneles"]
    paneles = [g for g in grupos if g.pieza.nombre == "Panel de falda"]
    assert len(paneles) == 1
    n = paneles[0].cortar
    assert n >= 2 and paneles[0].rotulo == f"Cortar {n}"
    assert all(p.interno.startswith("skirt_panel_") for p in paneles[0].piezas)


def test_cunas_de_la_sirena(grupos_por_prenda):
    tabla = _tabla(grupos_por_prenda["falda_sirena"])
    assert ("Cuña delantera", "Cortar 2") in tabla
    assert ("Cuña trasera", "Cortar 2") in tabla


def test_volantes_numerados_y_separados(grupos_por_prenda):
    """Cada volante es su propia pieza, numerada desde 1, delante y detras
    por separado (la prenda base tiene uno por lado)."""
    nombres = [n for n, _ in _tabla(grupos_por_prenda["falda_volantes"])]
    delanteros = [n for n in nombres if n.startswith("Volante delantero ")]
    traseros = [n for n in nombres if n.startswith("Volante trasero ")]
    assert delanteros and len(delanteros) == len(traseros)
    assert "Volante delantero 1" in delanteros and "Volante trasero 1" in traseros
    assert len(set(nombres)) == len(nombres)


@pytest.mark.parametrize("prenda", prendas())
def test_toda_prenda_tiene_nombres_de_costura(grupos_por_prenda, prenda):
    grupos = grupos_por_prenda[prenda]
    internos = [p.interno for g in grupos for p in g.piezas]
    assert len(internos) == len(set(internos))           # cada pieza, una vez
    for g in grupos:
        assert "_" not in g.pieza.nombre, g.pieza.nombre  # nada tecnico
        assert not g.pieza.nombre.startswith("Pieza "), g.pieza.interno
        assert g.rotulo.startswith("Cortar ")


@pytest.mark.parametrize("prenda", prendas())
def test_linea_de_hilo(grupos_por_prenda, prenda):
    for g in grupos_por_prenda[prenda]:
        p = g.pieza
        if p.interno.startswith("wb"):
            assert p.hilo == 90 and p.caja[0] > p.caja[1]   # a lo largo
        elif "sleeve" in p.interno:
            assert p.hilo == 90                             # a lo largo del brazo
        else:
            assert p.hilo == 0                              # vertical


# --- Nombres y unidades sueltas -------------------------------------------------

@pytest.mark.parametrize("interno, nombre", [
    ("left_ftorso", "Delantero"), ("right_btorso", "Espalda"),
    ("left_sleeve_f", "Manga, mitad delantera"),
    ("pant_f_l", "Pantalón delantero"), ("wb_back", "Cinturilla trasera"),
    ("skirt_panel_5", "Panel de falda"), ("skirt_front_0", "Volante delantero 1"),
    ("skirt_back_2", "Volante trasero 3"), ("ins_skirt_front_1", "Cuña delantera"),
    ("skirt_front", "Falda delantera"), ("raro_xyz", None),
])
def test_nombre_pieza(interno, nombre):
    assert pp.nombre_pieza(interno) == nombre


def _pieza(interno, puntos):
    tramos = [Line(complex(*a), complex(*b))
              for a, b in zip(puntos, puntos[1:] + puntos[:1])]
    return pp.Pieza(interno, pp.nombre_pieza(interno) or "Pieza 1",
                    Trazo(*tramos), 0.0,
                    pp.nombre_pieza(interno) or pp._sin_lado(interno))


TRIANGULO = [(0, 0), (10, 0), (2, 20)]               # no simetrico
ESPEJO = [(0, 0), (-10, 0), (-2, 20)]
OTRO = [(0, 0), (14, 0), (3, 25)]            # ni igual ni espejo


def test_espejo_iguales_y_distintos():
    g = pp.agrupar([_pieza("left_ftorso", TRIANGULO),
                    _pieza("right_ftorso", ESPEJO)])
    assert [x.rotulo for x in g] == ["Cortar 2 en espejo"]
    g = pp.agrupar([_pieza("skirt_panel_0", TRIANGULO),
                    _pieza("skirt_panel_1", TRIANGULO)])
    assert [x.rotulo for x in g] == ["Cortar 2"]
    g = pp.agrupar([_pieza("left_ftorso", TRIANGULO),
                    _pieza("right_ftorso", OTRO)])
    assert sorted(x.pieza.nombre for x in g) == [
        "Delantero (lado derecho)", "Delantero (lado izquierdo)"]


def test_misma_forma_distinto_papel_no_se_juntan():
    g = pp.agrupar([_pieza("skirt_front", TRIANGULO),
                    _pieza("skirt_back", TRIANGULO)])
    assert len(g) == 2


def test_pieza_desconocida_no_ensena_el_nombre_interno():
    assert pp.nombre_pieza("left_hoodie_thing") in (None, "Capucha")
    assert pp.nombre_pieza("algo_nuevo") is None
