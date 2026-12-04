"""piquetes numerados entre bordes que se cosen (src/piquetes.py).

Casos sinteticos (pinza, pieza en espejo con los bordes en otro orden) y las
prendas base del catalogo con el modelo simulado (sin red)."""

import json

import numpy as np
import pytest
from matplotlib.path import Path as Poligono
from svgpathtools import Line, Path as Trazo

import colocar_patron as cp
import paginar as pg
import piezas_patron as pp
import piquetes as pq
from generar_esquema import prendas
from modelo_simulado import ClienteSimulado, respuesta_simulada
from motor_pygarment import RAIZ_REPO
from pipeline import generar_desde_texto


def _pieza(interno, puntos, papel=None):
    tramos = [Line(complex(*a), complex(*b))
              for a, b in zip(puntos, puntos[1:] + puntos[:1])]
    return pp.Pieza(interno, interno, Trazo(*tramos), 0.0, papel or interno)


def _cuadrado(interno, lado=10):
    return _pieza(interno, [(0, 0), (lado, 0), (lado, lado), (0, lado)])


# --- Casos sinteticos ------------------------------------------------------------

def test_mismo_numero_en_los_dos_lados_y_pinza_sin_numero():
    a, b = _cuadrado("a"), _cuadrado("b")
    costuras = [
        [{"panel": "a", "edge": 1}, {"panel": "b", "edge": 3}],
        [{"panel": "a", "edge": 0}, {"panel": "a", "edge": 2}],   # pinza
    ]
    assert pq.calcular([pp.Grupo([a]), pp.Grupo([b])], costuras) == {
        0: [(1, 1, 0.5)], 1: [(1, 3, 0.5)]}


def test_punto_medio_segun_longitud():
    from svgpathtools import CubicBezier
    curva = CubicBezier(0, 1 + 0j, 2 + 0j, 10 + 0j)   # puntos de control apinados
    t = pq.punto_medio(curva)
    assert t != pytest.approx(0.5, abs=0.05)
    assert curva.length(0, t) == pytest.approx(curva.length() / 2, rel=1e-3)


def test_pieza_en_espejo_lleva_su_piquete_al_borde_que_le_corresponde():
    """La pieza derecha no se imprime: su piquete va al borde de la izquierda
    que le corresponde en espejo, aunque PyGarment numere sus bordes en otro
    orden."""
    izq = _pieza("left_x", [(0, 0), (10, 0), (8, 20), (0, 20)], "X")
    # Espejo de la izquierda; bordes: 0 recto, 1 arriba, 2 inclinado, 3 abajo
    der = _pieza("right_x", [(10, 20), (10, 0), (0, 0), (2, 20)], "X")
    otra = _cuadrado("c", 20)
    grupos = [pp.Grupo([izq, der], en_espejo=["right_x"]), pp.Grupo([otra])]
    costuras = [
        [{"panel": "right_x", "edge": 2}, {"panel": "c", "edge": 0}],  # inclinado
        [{"panel": "right_x", "edge": 0}, {"panel": "c", "edge": 2}],  # recto
    ]
    salida = pq.calcular(grupos, costuras)
    assert {tramo for _, tramo, _ in salida[0]} == {1, 3}
    numeros = dict((tramo, n) for n, tramo, _ in salida[0])
    assert dict((tramo, n) for n, tramo, _ in salida[1]) == {
        0: numeros[1], 2: numeros[3]}


def test_borde_partido_va_al_punto_mas_cercano():
    """Si el borde de una copia no coincide con un borde entero de la pieza
    impresa (una mitad de la cintura), el piquete va a su sitio en ella."""
    a = _pieza("p_0", [(0, 0), (10, 0), (10, 20), (0, 20)], "P")
    # Misma forma con el borde de arriba partido en dos
    b = _pieza("p_1", [(0, 0), (5, 0), (10, 0), (10, 20), (0, 20)], "P")
    otra = _cuadrado("c", 20)
    grupos = [pp.Grupo([a, b]), pp.Grupo([otra])]
    costuras = [[{"panel": "p_1", "edge": 0}, {"panel": "c", "edge": 0}]]
    salida = pq.calcular(grupos, costuras)
    (n, tramo, t), = salida[0]
    assert tramo == 0 and t == pytest.approx(0.25, abs=0.01)


def test_costuras_simetricas_comparten_numero():
    """La costura izquierda y la derecha caen en el mismo sitio de la pieza
    impresa: un solo numero."""
    izq = _pieza("left_x", [(0, 0), (10, 0), (8, 20), (0, 20)], "X")
    der = _pieza("right_x", [(10, 20), (10, 0), (0, 0), (2, 20)], "X")
    otra_i = _pieza("left_y", [(0, 0), (6, 0), (6, 20), (0, 20)], "Y")
    otra_d = _pieza("right_y", [(0, 0), (6, 0), (6, 20), (0, 20)], "Y")
    grupos = [pp.Grupo([izq, der], en_espejo=["right_x"]),
              pp.Grupo([otra_i, otra_d])]
    costuras = [
        [{"panel": "left_x", "edge": 1}, {"panel": "left_y", "edge": 3}],
        [{"panel": "right_x", "edge": 2}, {"panel": "right_y", "edge": 3}],
    ]
    salida = pq.calcular(grupos, costuras)
    assert salida == {0: [(1, 1, 0.5)], 1: [(1, 3, 0.5)]}


# --- Prendas base ------------------------------------------------------------------

@pytest.fixture(scope="module")
def prendas_base(tmp_path_factory):
    registro = tmp_path_factory.mktemp("registro") / "r.jsonl"
    salida = {}
    for prenda in prendas():
        r = generar_desde_texto(
            "prenda base", cliente=ClienteSimulado([respuesta_simulada(prenda)]),
            ruta_registro=registro, prenda=prenda, completa=True)
        carpeta = RAIZ_REPO / r["patron"]
        datos = json.loads((carpeta / f"{carpeta.name}_specification.json")
                           .read_text(encoding="utf-8"))
        salida[prenda] = (pp.piezas_de_carpeta(carpeta),
                          datos["pattern"]["stitches"])
    return salida


@pytest.mark.parametrize("prenda", prendas())
def test_cada_costura_lleva_el_mismo_numero_en_sus_dos_lados(prendas_base, prenda):
    grupos, costuras = prendas_base[prenda]
    donde = {p.interno: (i, p) for i, g in enumerate(grupos) for p in g.piezas}
    numero_en = {(i, tramo, t): n for i, g in enumerate(grupos)
                 for n, tramo, t in g.piquetes}
    cosidas = 0
    for a, b in costuras:
        if a["panel"] == b["panel"]:
            continue                                    # pinza
        numeros = []
        for lado in (a, b):
            i, pieza = donde[lado["panel"]]
            sitio = pq._a_impresa(grupos[i], pieza, lado["edge"])
            assert sitio is not None, f"{lado} sin sitio en la pieza impresa"
            numeros.append(numero_en[(i, *sitio)])
        assert numeros[0] == numeros[1]
        cosidas += 1
    assert cosidas > 0


@pytest.mark.parametrize("prenda", prendas())
def test_numeros_seguidos_y_un_piquete_por_sitio(prendas_base, prenda):
    grupos, _ = prendas_base[prenda]
    numeros = {n for g in grupos for n, _, _ in g.piquetes}
    assert numeros == set(range(1, len(numeros) + 1))
    for g in grupos:
        sitios = [(tramo, round(t, 3)) for _, tramo, t in g.piquetes]
        assert len(sitios) == len(set(sitios))


@pytest.mark.parametrize("prenda", prendas())
def test_numero_suelto_solo_en_costura_de_una_pieza_con_su_copia(prendas_base, prenda):
    """Un numero que aparece una sola vez une las dos copias de una pieza
    (costura del centro): su grupo tiene mas de una pieza."""
    grupos, _ = prendas_base[prenda]
    veces = {}
    for g in grupos:
        for n, _, _ in g.piquetes:
            veces.setdefault(n, []).append(g)
    for n, gs in veces.items():
        if len(gs) == 1:
            assert gs[0].cortar >= 2, f"numero {n} suelto en {gs[0].pieza.nombre}"


@pytest.mark.parametrize("prenda", prendas())
def test_piquetes_colocados_sobre_el_borde_y_hacia_dentro(prendas_base, prenda):
    grupos, _ = prendas_base[prenda]
    colocacion = cp.colocar(grupos)
    total = 0
    for c in colocacion.piezas:
        assert len(c.piquetes) == len(c.grupo.piquetes)
        pts = np.array([c.contorno.point(t) for t in np.linspace(0, 1, 2000)])
        xy = np.column_stack([pts.real, pts.imag])
        poligono = Poligono(xy)
        for _, punto, normal in c.piquetes:
            p, n = np.array(punto), np.array(normal)
            assert np.linalg.norm(n) == pytest.approx(1)
            # Muestras cada ~0,1 cm: la distancia a la muestra mas cercana
            assert np.min(np.linalg.norm(xy - p, axis=1)) < 0.1
            assert poligono.contains_point(p + 0.2 * n)
            assert not poligono.contains_point(p - 0.2 * n)
            total += 1
    assert total > 0


# --- Dibujo ------------------------------------------------------------------------

def test_el_piquete_se_dibuja_en_el_folio(tmp_path):
    """Una raya que cruza el borde: la pagina tiene tinta a 0,25 cm dentro y
    fuera del borde, que sin piquete esta en blanco."""
    a = _pieza("a", [(2, 2), (12, 2), (12, 12), (2, 12)])
    grupo = pp.Grupo([a], piquetes=[(1, 1, 0.5)])        # borde derecho, x = 12
    colocada = cp.Colocada(grupo, False, 2, 2, a.contorno, 0.0, (7, 7),
                           cp._piquetes_colocados(a.contorno, grupo.piquetes))
    assert colocada.piquetes == [(1, (12.0, 7.0), (-1.0, 0.0))]
    colocacion = cp.Colocacion([colocada], cp.UTIL_ANCHO, cp.UTIL_ALTO, 1, 1)
    ppp = 254                                            # 100 px por cm

    def pixel(x, y, ruta):
        import matplotlib.image as mpimg
        pg.imagen_de_pagina(colocacion, 2, ruta, ppp=ppp)
        img = mpimg.imread(str(ruta))[:, :, :3].mean(axis=2)
        return img[round((pg.BORDE + y) * 100), round((pg.BORDE + x) * 100)]

    assert pixel(12.25, 7, tmp_path / "con.png") < 0.5
    assert pixel(11.75, 7, tmp_path / "con2.png") < 0.5
    colocada.piquetes = []
    assert pixel(12.25, 7, tmp_path / "sin.png") > 0.9


def test_las_instrucciones_explican_los_piquetes():
    texto = " ".join(pg.PASOS)
    assert "piquetes" in texto and "mismo número" in texto
