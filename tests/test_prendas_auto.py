"""Tests de las combinaciones sin nombre y de la #69.

E1 elige piezas; si la combinacion es la de un tipo del catalogo se usa su
entrada, si no, una prenda automatica (`auto:<arriba>+<abajo>+<cinturilla>`)
con la ficha completa automatica y los defectos de default.yaml. La falda
fruncida suelta (#69) es un error de configuracion que vuelve a E1. No se
llama al LLM.
"""

import pytest

import pipeline
from catalogo import parametros
from clasificar_errores import E1, clasificar_garmentcode
from generar_esquema import (
    campos_completos, diseno_base, esquema_completo, esquema_de_version,
    esquema_version, meta, prenda_de_meta, prenda_de_version, prendas,
    tiene_curada,
)
from modelo_simulado import ClienteSimulado
from motor_pygarment import (
    CUERPO_NEUTRO_YAML, ERROR_FALDA_FRUNCIDA_SUELTA, MetaGarment,
    comprobar_configuracion, generar_patron,
)

# Vestido de vuelo con cinturilla (#1): apto, sin nombre en el catalogo
VESTIDO_CON_CINTURILLA = {"upper": "FittedShirt", "bottom": "SkirtCircle",
                          "wb": "StraightWB"}
AUTO = "auto:FittedShirt+SkirtCircle+StraightWB"


# --- De la combinacion a la prenda -------------------------------------------

@pytest.mark.parametrize("prenda", prendas())
def test_la_combinacion_de_un_tipo_del_catalogo_da_ese_tipo(prenda):
    assert prenda_de_meta(meta(prenda)) == prenda


def test_una_combinacion_sin_nombre_da_una_prenda_automatica():
    assert prenda_de_meta(VESTIDO_CON_CINTURILLA) == AUTO
    assert prenda_de_meta({"upper": "Shirt", "bottom": "Pants",
                           "wb": None}) == "auto:Shirt+Pants+-"


def test_prenda_automatica_ficha_completa_con_sus_campos_vivos():
    assert not tiene_curada(AUTO)
    assert meta(AUTO) == VESTIDO_CON_CINTURILLA
    vivos = parametros(**VESTIDO_CON_CINTURILLA)
    assert len(esquema_completo(AUTO).model_fields) == len(vivos)
    nombres = [c.nombre for c in campos_completos(AUTO)]
    assert "waistband_width" in nombres and "vuelo_falda" in nombres


def test_prenda_automatica_describe_sus_piezas():
    texto = esquema_completo(AUTO).model_json_schema()["description"]
    assert "FittedShirt (cuerpo entallado" in texto
    assert "SkirtCircle (falda de vuelo" in texto
    assert "StraightWB (cinturilla recta" in texto
    sin_cinturilla = esquema_completo("auto:Shirt+Pants+-")
    assert "- cinturilla: ninguna" in sin_cinturilla.model_json_schema()[
        "description"]


def test_prenda_automatica_version_de_ida_y_vuelta():
    version = esquema_version(AUTO, completa=True)
    assert version == "auto-v3:FittedShirt+SkirtCircle+StraightWB"
    assert prenda_de_version(version) == AUTO
    assert esquema_de_version(version) is esquema_completo(AUTO)


def test_prenda_automatica_defectos_de_default_yaml():
    base = diseno_base(AUTO)
    assert (base["meta"]["upper"]["v"], base["meta"]["bottom"]["v"],
            base["meta"]["wb"]["v"]) == ("FittedShirt", "SkirtCircle",
                                         "StraightWB")
    assert base["sleeve"]["sleeveless"]["v"] is True    # default.yaml


@pytest.mark.parametrize("mala", [
    "auto-v1:Dress+-+-",                 # pieza inexistente
    "auto-v1:Pants+-+-",                 # pieza de otra parte
    "auto-v1:Shirt+Pants",               # faltan partes
])
def test_version_automatica_mal_formada(mala):
    with pytest.raises(ValueError):
        esquema_de_version(mala)


def test_prenda_automatica_pasa_pygarment():
    r = generar_patron(diseno_base(AUTO), CUERPO_NEUTRO_YAML, salida=None,
                       nombre="vestido")
    assert r.configuracion_prenda == [] and r.autointerseccion is False


def test_pipeline_simulado_con_una_prenda_automatica(tmp_path):
    linea = pipeline.generar_desde_texto(
        "x", cliente=ClienteSimulado([{"vuelo_falda": 1.0}]),
        ruta_registro=tmp_path / "r.jsonl", guardar_pdf=False,
        completa=True, prenda=AUTO)
    assert linea["valido"] is True and linea["patron_generado"] is True
    assert linea["esquema"] == "auto-v3:FittedShirt+SkirtCircle+StraightWB"
    assert linea["prompts"]["e3"] == "v3_extraccion_prenda_json.txt"


# --- La #69, imposible -----------------------------------------------------------

def _errores(upper, bottom, wb):
    design = diseno_base(prenda_de_meta(
        {"upper": upper, "bottom": bottom, "wb": wb}))
    return comprobar_configuracion(
        MetaGarment("prueba", _cuerpo(), design))


def _cuerpo():
    from assets.bodies.body_params import BodyParameters
    return BodyParameters(str(CUERPO_NEUTRO_YAML))


def test_falda_fruncida_suelta_es_imposible_y_vuelve_a_e1():
    errores = _errores(None, "Skirt2", None)
    assert errores == [ERROR_FALDA_FRUNCIDA_SUELTA]
    c = clasificar_garmentcode(errores)
    assert c.etapa == E1 and c.imputable_modelo


@pytest.mark.parametrize("piezas", [
    (None, "Skirt2", "StraightWB"),      # la falda fruncida del catalogo
    ("Shirt", "Skirt2", None),           # con parte de arriba se sujeta
    (None, "PencilSkirt", None),         # otras faldas sueltas, sin cambios
])
def test_falda_fruncida_sujeta_no_da_error(piezas):
    assert _errores(*piezas) == []
