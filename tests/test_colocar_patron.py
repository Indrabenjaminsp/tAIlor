"""colocacion compacta de las piezas (src/colocar_patron.py).

Usa la prenda base de cada tipo del catalogo (modelo simulado, sin red)."""

import math
import xml.etree.ElementTree as ET

import pytest

import colocar_patron as cp
import piezas_patron as pp
from generar_esquema import prendas
from matplotlib.path import Path as Poligono
from modelo_simulado import ClienteSimulado, respuesta_simulada
from motor_pygarment import RAIZ_REPO
from pipeline import generar_desde_texto
import numpy as np


@pytest.fixture(scope="module")
def colocaciones(tmp_path_factory):
    registro = tmp_path_factory.mktemp("registro") / "r.jsonl"
    salida = {}
    for prenda in prendas():
        r = generar_desde_texto(
            "prenda base", cliente=ClienteSimulado([respuesta_simulada(prenda)]),
            ruta_registro=registro, prenda=prenda, completa=True)
        grupos = pp.piezas_de_carpeta(RAIZ_REPO / r["patron"])
        salida[prenda] = (grupos, cp.colocar(grupos))
    return salida


def _solapan(a, b, sep):
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    return not (ax1 + sep - 1e-6 <= bx0 or bx1 + sep - 1e-6 <= ax0
                or ay1 + sep - 1e-6 <= by0 or by1 + sep - 1e-6 <= ay0)


@pytest.mark.parametrize("prenda", prendas())
def test_cada_forma_una_vez_sin_solapes_y_dentro(colocaciones, prenda):
    grupos, col = colocaciones[prenda]
    assert len(col.piezas) == len(grupos)
    assert {id(c.grupo) for c in col.piezas} == {id(g) for g in grupos}
    cajas = [c.caja for c in col.piezas]
    for i, a in enumerate(cajas):
        x0, y0, x1, y1 = a
        assert x0 >= cp.MARGEN - 1e-6 and y0 >= cp.MARGEN - 1e-6
        assert x1 <= col.ancho - cp.MARGEN + 1e-6, prenda
        assert y1 <= col.alto + 1e-6, prenda
        for b in cajas[i + 1:]:
            assert not _solapan(a, b, cp.SEPARACION), prenda
    assert col.ancho == pytest.approx(col.columnas * cp.UTIL_ANCHO)
    assert col.alto == pytest.approx(col.filas * cp.UTIL_ALTO)


@pytest.mark.parametrize("prenda", prendas())
def test_girar_conserva_la_forma_y_gira_el_hilo(colocaciones, prenda):
    _, col = colocaciones[prenda]
    for c in col.piezas:
        w0, h0 = c.grupo.pieza.caja
        x0, y0, x1, y1 = c.caja
        w, h = x1 - x0, y1 - y0
        if c.girada:
            assert (w, h) == pytest.approx((h0, w0), abs=1e-6)
            assert c.hilo == (c.grupo.pieza.hilo + 90) % 180
        else:
            assert (w, h) == pytest.approx((w0, h0), abs=1e-6)
            assert c.hilo == c.grupo.pieza.hilo
        assert c.contorno.length() == pytest.approx(
            c.grupo.pieza.contorno.length(), rel=1e-6)


@pytest.mark.parametrize("prenda", prendas())
def test_texto_e_hilo_dentro_de_la_pieza(colocaciones, prenda):
    _, col = colocaciones[prenda]
    for c in col.piezas:
        pts = np.array([c.contorno.point(t) for t in np.linspace(0, 1, 600)])
        poligono = Poligono(np.column_stack([pts.real, pts.imag]))
        assert poligono.contains_point(c.interior), c.grupo.pieza.nombre
        a, b = cp._linea_de_hilo(c)
        assert poligono.contains_point(a) and poligono.contains_point(b)
        direccion = b - a
        angulo = math.degrees(math.atan2(abs(direccion[0]), abs(direccion[1])))
        assert angulo == pytest.approx(c.hilo % 180 if c.hilo % 180 <= 90
                                       else 180 - c.hilo % 180, abs=1)


@pytest.mark.parametrize("prenda", prendas())
def test_el_ancho_elegido_es_el_de_menos_folios(colocaciones, prenda):
    grupos, col = colocaciones[prenda]
    medidas = [cp._caja(cp._a_origen(g.pieza.contorno, False)) for g in grupos]
    for columnas in range(1, cp.MAX_COLUMNAS + 1):
        util = columnas * cp.UTIL_ANCHO - 2 * cp.MARGEN
        sitios, alto = cp._estanterias(medidas, util)
        ancho = max(x + (medidas[i][1] if g else medidas[i][0])
                    for i, g, x, _ in sitios)
        if ancho > util + 1e-6:
            continue
        filas = math.ceil((alto + 2 * cp.MARGEN) / cp.UTIL_ALTO)
        assert col.folios <= columnas * filas


def test_la_camiseta_gasta_menos_que_la_hoja_de_pygarment(colocaciones):
    """Comparado con trocear la hoja de PyGarment (mismo folio util)."""
    _, col = colocaciones["camiseta"]
    assert len(cp.folios_con_piezas(col)) < 48


@pytest.mark.parametrize("prenda", ["camiseta", "falda_paneles"])
def test_svg_valido_con_nombres_y_rotulos(colocaciones, prenda):
    grupos, col = colocaciones[prenda]
    raiz = ET.fromstring(cp.a_svg(col).split("?>", 1)[1])
    textos = [t.text for t in raiz.iter("{http://www.w3.org/2000/svg}text")]
    for g in grupos:
        assert g.pieza.nombre in textos and g.rotulo in textos
    assert raiz.get("width") == f"{col.ancho:.3f}cm"
