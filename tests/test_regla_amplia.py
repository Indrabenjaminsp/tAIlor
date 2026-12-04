"""regla amplia de prenda correcta (src/metricas.py).

En el conjunto del pantalon vale cualquier pantalon (misma parte de arriba y
de abajo, cualquier cinturilla). La pasada se lleva a la ficha del pantalon
por la ruta de cada campo, y un campo a null vale el defecto de SU prenda:
es el que recibe su patron. Caso real: PA2, "pantalones de
campana, ajustados arriba y de tiro alto", con la cinturilla entallada.
"""

import pytest

import metricas as m

PANTALON = "pantalon"
ENTALLADO = {"upper": None, "bottom": "Pants", "wb": "FittedWB"}


def _pa2(**cambios):
    """Una pasada de PA2 como las del registro (ficha anterior a los nombres curados)."""
    r = {"caso_id": "PA2", "ejecucion_id": "prueba", "valido": True,
         "esquema": "auto-v1:-+Pants+FittedWB", "prenda_detectada": ENTALLADO,
         "parametros": {"pants_flare": 1.2, "pants_rise": 1.0},
         "patron_generado": True, "coste_usd": 0.0,
         "verificaciones": {"arbol": [], "configuracion_prenda": [],
                            "autointerseccion": False}}
    r.update(cambios)
    return r


@pytest.mark.parametrize("piezas, estricta, amplia", [
    ({"upper": None, "bottom": "Pants", "wb": "StraightWB"}, True, True),
    (ENTALLADO, False, True),
    ({"upper": None, "bottom": "Pants", "wb": None}, False, True),
    ({"upper": "FittedShirt", "bottom": "Pants", "wb": None}, False, False),
    ({"upper": "Shirt", "bottom": "Pants", "wb": "StraightWB"}, False, False),
    ({"upper": None, "bottom": "SkirtCircle", "wb": "StraightWB"}, False, False),
])
def test_cualquier_pantalon_vale_con_la_regla_amplia(piezas, estricta, amplia):
    r = {"prenda_detectada": piezas}
    assert m.prenda_correcta(r, PANTALON, m.ESTRICTA) is estricta
    assert m.prenda_correcta(r, PANTALON, m.AMPLIA) is amplia


def test_sin_prenda_no_es_correcta_con_ninguna_regla():
    for regla in m.REGLAS:
        assert m.prenda_correcta({"prenda_detectada": None}, PANTALON, regla) \
            is False


def test_la_pasada_se_lleva_a_la_ficha_del_pantalon():
    r = m.a_la_ficha_de(_pa2(), PANTALON)
    assert r["esquema"] == "pantalon-v1-completa"
    assert r["parametros"]["vuelo_bajo"] == 1.2
    assert r["parametros"]["tiro"] == 1.0
    assert r["parametros"]["largo_pantalon"] is None
    # El defecto de su prenda, no el del pantalon (0.9 y 0.8)
    assert r["_defectos"]["largo_pantalon"] == 0.3
    assert r["_defectos"]["tiro"] == 1.0


def test_tambien_con_los_nombres_de_despues_de_d034():
    r = m.a_la_ficha_de(_pa2(esquema="auto-v2:-+Pants+FittedWB",
                             parametros={"vuelo_bajo": 1.2}), PANTALON)
    assert r["parametros"]["vuelo_bajo"] == 1.2


def test_la_prenda_del_catalogo_queda_tal_cual():
    r = _pa2(prenda_detectada={"upper": None, "bottom": "Pants",
                               "wb": "StraightWB"},
             esquema="pantalon-v1-completa")
    assert m.a_la_ficha_de(r, PANTALON) is r


def test_pa2_acierta_lo_pedido_pero_falla_el_largo():
    """El modelo dejo el largo a null: con la cinturilla entallada su patron
    sale corto (0.3) y el conjunto espera el largo normal (defecto, 0.9)."""
    gt = m.cargar_ground_truth(m.GROUND_TRUTH_POR_PRENDA[PANTALON])
    (fila,) = m.tabla_de_celdas(gt, [m.a_la_ficha_de(_pa2(), PANTALON)])
    assert fila.efectivos["largo_pantalon"] == 0.3
    assert fila.h["largo_pantalon"] is False
    assert fila.h["vuelo_bajo"] and fila.h["tiro"] and fila.h["ancho_pernera"]


def test_con_la_regla_estricta_pa2_es_prenda_equivocada():
    r = m._puntuable(_pa2(), PANTALON, m.ESTRICTA)
    assert r["valido"] is False and r["parametros"] is None


def test_un_null_con_el_mismo_defecto_sigue_siendo_acierto():
    """Si el defecto de su prenda coincide con el del pantalon (el ancho,
    1.0), dejarlo a null es acierto."""
    gt = m.cargar_ground_truth(m.GROUND_TRUTH_POR_PRENDA[PANTALON])
    (fila,) = m.tabla_de_celdas(gt, [m.a_la_ficha_de(_pa2(), PANTALON)])
    assert fila.efectivos["ancho_pernera"] == 1.0
    assert fila.h["remate_bajo"] is True
