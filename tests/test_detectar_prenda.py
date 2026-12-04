"""Tests de la etapa E1, detectar la prenda (`src/detectar_prenda.py`).

La ficha de E1 sale de la especificacion (`meta` de default.yaml) y de las
descripciones de `data/catalogo/piezas.yaml`; la llamada se prueba con el
modelo simulado. No se llama al LLM.
"""

import json

import anthropic
import httpx2
import pytest
from anthropic.lib._parse._transform import transform_schema
from pydantic import ValidationError

import registro as reg
from catalogo import PARTES, especificacion
from detectar_prenda import (
    CAMPOS, ESQUEMA_E1_VERSION, PROMPT_E1, cargar_piezas, detectar,
    esquema_e1, meta_de, opciones,
)
from extraer_parametros import EFFORT, MODELO
from modelo_simulado import ClienteSimulado

VESTIDO = {"parte_arriba": "FittedShirt", "parte_abajo": "SkirtCircle",
           "cinturilla": None}


def _linea(descripcion="un vestido de vuelo"):
    return reg.nueva_linea(descripcion=descripcion, configuracion="prueba",
                           modelo=MODELO, effort=EFFORT, max_tokens=1,
                           prompts={})


# --- La ficha sale de la especificacion -------------------------------------

@pytest.mark.parametrize("parte", PARTES)
def test_opciones_son_las_de_la_especificacion(parte):
    rango = especificacion()["meta"][parte]["range"]
    assert opciones(parte) == [o for o in rango if o is not None]
    assert None in rango            # select_null: la parte puede faltar


@pytest.mark.parametrize("parte", PARTES)
def test_cada_pieza_tiene_descripcion_y_no_sobra_ninguna(parte):
    assert list(cargar_piezas()[parte]) == opciones(parte)


def test_tres_campos_obligatorios_con_sus_opciones_y_null():
    esquema = esquema_e1().model_json_schema()
    assert list(esquema["properties"]) == [
        "parte_arriba", "parte_abajo", "cinturilla"]
    assert esquema["required"] == list(esquema["properties"])
    for parte in PARTES:
        prop = esquema["properties"][CAMPOS[parte]]
        (enum,) = [t for t in prop["anyOf"] if "enum" in t]
        assert enum["enum"] == opciones(parte)
        assert {"type": "null"} in prop["anyOf"]


@pytest.mark.parametrize("parte", PARTES)
def test_la_descripcion_explica_cada_opcion_y_el_null(parte):
    texto = esquema_e1().model_json_schema()["properties"][CAMPOS[parte]][
        "description"]
    # Con el resumen de cada pieza (test_resumen_e1.py)
    from detectar_prenda import descripcion_pieza
    for o in opciones(parte):
        assert f"- {o}: {descripcion_pieza(parte, o)}" in texto
    assert "- null: sin " in texto


def test_cabe_en_la_salida_estructurada():
    # hasta 24 opcionales y 16 que admitan null; E1 tiene 3
    transformado = transform_schema(esquema_e1().model_json_schema())
    assert len(transformado["properties"]) == 3


# --- Validacion ---------------------------------------------------------------

def test_acepta_una_combinacion_y_la_prenda_vacia():
    esquema = esquema_e1()
    assert esquema(**VESTIDO).model_dump() == VESTIDO
    vacia = {"parte_arriba": None, "parte_abajo": None, "cinturilla": None}
    assert esquema(**vacia).model_dump() == vacia   # lo para V, no E1


@pytest.mark.parametrize("respuesta", [
    {"parte_arriba": "FittedShirt", "parte_abajo": "SkirtCircle"},  # falta uno
    {**VESTIDO, "parte_abajo": "Dress"},                  # pieza inexistente
    {**VESTIDO, "parte_arriba": "Pants"},                 # pieza de otra parte
    {**VESTIDO, "mangas": True},                          # campo de E3
])
def test_rechaza(respuesta):
    with pytest.raises(ValidationError):
        esquema_e1()(**respuesta)


def test_meta_de():
    assert meta_de(VESTIDO) == {"upper": "FittedShirt",
                                "bottom": "SkirtCircle", "wb": None}


# --- La llamada, con el modelo simulado ---------------------------------------

def test_detectar_devuelve_la_prenda_y_registra_el_intento():
    cliente = ClienteSimulado([VESTIDO])
    linea = _linea()

    meta, error = detectar(linea, cliente=cliente)

    assert error is None
    assert meta == {"upper": "FittedShirt", "bottom": "SkirtCircle",
                    "wb": None}
    (intento,) = linea["intentos"]
    assert (intento["etapa"], intento["n"], intento["valido"]) == ("e1", 1, True)
    assert intento["parametros"] == VESTIDO
    assert linea["prompts"]["e1"] == "v3_e1_prenda.txt"


def test_detectar_pide_salida_estructurada_con_su_prompt():
    cliente = ClienteSimulado([VESTIDO])
    detectar(_linea("un mono de manga larga"), cliente=cliente)

    (llamada,) = cliente.llamadas
    assert llamada["model"] == MODELO
    assert llamada["system"] == PROMPT_E1.read_text(encoding="utf-8")
    assert llamada["messages"] == [{"role": "user",
                                    "content": "un mono de manga larga"}]
    assert llamada["output_config"]["format"]["schema"] == transform_schema(
        esquema_e1().model_json_schema())


def test_respuesta_invalida_no_da_prenda():
    cliente = ClienteSimulado([{**VESTIDO, "parte_abajo": "Dress"}])
    linea = _linea()

    meta, error = detectar(linea, cliente=cliente)

    assert meta is None
    assert isinstance(error, ValidationError)
    (intento,) = linea["intentos"]
    assert intento["valido"] is False
    assert json.loads(intento["salida_bruta"])["parte_abajo"] == "Dress"
    assert linea["valido"] is False


def test_error_de_la_api():
    caida = anthropic.APIConnectionError(
        request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages"))
    linea = _linea()

    meta, error = detectar(linea, cliente=ClienteSimulado([caida]))

    assert meta is None and error is caida
    assert linea["error"].startswith("APIConnectionError")


def test_el_prompt_dice_que_null_es_ninguna():
    texto = PROMPT_E1.read_text(encoding="utf-8")
    assert "null" in texto and "NO lleva esa pieza" in texto
    assert ESQUEMA_E1_VERSION == "e1-v2"
