"""Tests de la ficha de una sola llamada (K1).

La ficha une las piezas de E1 y los parametros de todas las piezas; `traducir`
lleva la respuesta a la ficha completa de la prenda elegida, la misma que vera
E3 en dos etapas. No se llama al LLM.
"""

import pytest
from pydantic import ValidationError

from catalogo import PARTES, campos_curados, especificacion, parametros
from detectar_prenda import esquema_e1
from generar_esquema import (
    campos_completos, esquema_completo, meta, prendas,
)
from una_llamada import (
    campos_una_llamada, esquema_una_llamada, sistema, traducir,
)

CAMISETA = {"parte_arriba": "Shirt", "parte_abajo": None, "cinturilla": None}
PANTALON = {"parte_arriba": None, "parte_abajo": "Pants",
            "cinturilla": "StraightWB"}
MONO = {"parte_arriba": "FittedShirt", "parte_abajo": "Pants",
        "cinturilla": None}


def _union_por_ruta() -> set:
    return {p.ruta for parte in PARTES
            for o in especificacion()["meta"][parte]["range"] if o
            for p in parametros(**{parte: o})}


# --- La ficha ----------------------------------------------------------------

def test_tiene_los_87_parametros_de_todas_las_piezas_una_vez():
    rutas = [c.ruta for c in campos_una_llamada()]
    assert len(rutas) == len(set(rutas)) == 87
    assert set(rutas) == _union_por_ruta()


@pytest.mark.parametrize("prenda", prendas())
def test_cubre_todos_los_campos_de_cada_prenda_del_catalogo(prenda):
    una = {c.ruta for c in campos_una_llamada()}
    assert {c.ruta for c in campos_completos(prenda)} <= una


@pytest.mark.parametrize("prenda", ["camiseta", "pantalon"])
def test_los_curados_conservan_nombre_y_descripcion(prenda):
    por_ruta = {c.ruta: c for c in campos_una_llamada()}
    for c in campos_curados(prenda):
        assert por_ruta[c.ruta].nombre == c.nombre
        assert por_ruta[c.ruta].descripcion == c.descripcion


def test_las_piezas_son_la_ficha_de_e1():
    esquema = esquema_una_llamada()
    assert esquema.model_fields["prenda"].annotation is esquema_e1()


def test_valida_tipos_rangos_y_campos_de_mas():
    esquema = esquema_una_llamada()
    esquema(prenda=CAMISETA, parametros={"largo_cuerpo": 1.0})
    with pytest.raises(ValidationError):           # fuera de rango
        esquema(prenda=CAMISETA, parametros={"holgura": 5.0})
    with pytest.raises(ValidationError):           # campo que no existe
        esquema(prenda=CAMISETA, parametros={"bolsillos": True})
    with pytest.raises(ValidationError):           # faltan las piezas
        esquema(parametros={})
    with pytest.raises(ValidationError):           # pieza que no existe
        esquema(prenda={**CAMISETA, "parte_arriba": "Chaqueta"},
                parametros={})


def test_el_prompt_lleva_la_ficha_y_que_usa_cada_pieza():
    texto = sistema()
    assert "{esquema}" not in texto
    assert "largo_pantalon" in texto and "largo_cuerpo" in texto
    assert "- parte de abajo Pants:" in texto


# --- La traduccion a la forma de dos etapas ------------------------------------

def _respuesta(prenda, **params):
    r = esquema_una_llamada()(prenda=prenda, parametros=params)
    return r.model_dump()


def test_camiseta_da_su_ficha_completa_con_los_mismos_nombres():
    piezas, prenda, params, fuera = traducir(
        _respuesta(CAMISETA, largo_cuerpo=1.0, holgura=1.15))
    assert piezas == meta("camiseta") and prenda == "camiseta"
    assert list(params) == list(esquema_completo("camiseta").model_fields)
    assert params["largo_cuerpo"] == 1.0 and params["holgura"] == 1.15
    assert sum(v is not None for v in params.values()) == 2
    assert fuera == []
    esquema_completo("camiseta")(**params)        # valida como en E3


def test_pantalon_da_su_ficha_completa():
    piezas, prenda, params, fuera = traducir(
        _respuesta(PANTALON, largo_pantalon=0.5))
    assert prenda == "pantalon" and fuera == []
    assert list(params) == list(esquema_completo("pantalon").model_fields)
    assert params["largo_pantalon"] == 0.5
    esquema_completo("pantalon")(**params)


def test_campo_de_una_pieza_no_elegida_queda_fuera():
    _, _, params, fuera = traducir(
        _respuesta(CAMISETA, largo_cuerpo=1.0, largo_pantalon=0.5))
    assert fuera == ["largo_pantalon"]
    assert "largo_pantalon" not in params


def test_el_mono_traduce_por_la_ruta_y_no_lee_el_tiro():
    # El largo del mono tambien se llama largo_pantalon (antes,
    # pants_length); con cuerpo entallado, GarmentCode no lee pants.rise
    # (mapa de prendas)
    _, prenda, params, fuera = traducir(
        _respuesta(MONO, largo_pantalon=0.5, tiro=0.9))
    assert prenda == "mono"
    assert params["largo_pantalon"] == 0.5
    assert fuera == ["tiro"]
    esquema_completo("mono")(**params)


def test_null_explicito_no_cuenta_como_relleno():
    _, _, _, fuera = traducir(_respuesta(CAMISETA, largo_pantalon=None))
    assert fuera == []


def test_prenda_vacia_sin_parametros():
    vacia = {"parte_arriba": None, "parte_abajo": None, "cinturilla": None}
    piezas, _, params, fuera = traducir(_respuesta(vacia))
    assert piezas == {"upper": None, "bottom": None, "wb": None}
    assert params == {} and fuera == []


def test_el_prompt_pide_solo_el_json_al_principio_y_al_final():
    # con la v1 el modelo razono por escrito antes del JSON; la v3
    # conserva lo de la v2 y anade la frase del resumen de piezas
    from una_llamada import PROMPT_CORRECCION_UNA, PROMPT_UNA
    assert PROMPT_UNA.name == "v3_una_llamada.txt"
    assert PROMPT_CORRECCION_UNA.name == "v2_correccion_una.txt"
    texto = sistema()
    assert texto.index("SOLO un objeto JSON") < texto.index("PRIMERA PARTE")
    assert texto.rstrip().endswith("sin ningun texto alrededor.")
