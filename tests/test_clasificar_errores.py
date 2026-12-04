"""Tests del clasificador de errores: un test por tipo de fallo.

Cada test fija una fila de la tabla de rutas: si el fallo es del modelo y a
que etapa vuelve (E3, E1) o si se para sin reintentar.
"""

import anthropic
import httpx2
import pytest
from pydantic import ValidationError

from clasificar_errores import (
    E1, E3, clasificar_arbol, clasificar_autointerseccion,
    clasificar_excepcion_pygarment, clasificar_extraccion,
    clasificar_garmentcode,
)
from generar_esquema import ParametrosCamiseta


def _error_validacion(texto: str) -> ValidationError:
    """El error que da validar a mano la salida del modelo."""
    with pytest.raises(ValidationError) as e:
        ParametrosCamiseta.model_validate_json(texto)
    return e.value


def _es_del_modelo(c, etapa):
    assert c.imputable_modelo is True
    assert c.etapa == etapa


def _se_para(c):
    assert c.imputable_modelo is False
    assert c.etapa is None


# --------------------------------------------------------------------------
# Extraccion (E3)
# --------------------------------------------------------------------------

def test_fuera_de_rango_vuelve_a_e3_con_campo_y_valor():
    c = clasificar_extraccion(error=_error_validacion('{"holgura": 2.0}'))
    _es_del_modelo(c, E3)
    assert c.tipo == "validacion"
    assert c.mensaje == "holgura=2.0 fuera del rango [1.0, 1.3]"


def test_opcion_inexistente_vuelve_a_e3():
    c = clasificar_extraccion(error=_error_validacion('{"escote": "Redondo"}'))
    _es_del_modelo(c, E3)
    assert c.mensaje.startswith("escote='Redondo' no es una de las opciones:")
    assert "'VNeckHalf'" in c.mensaje


def test_tipo_incorrecto_vuelve_a_e3():
    c = clasificar_extraccion(error=_error_validacion('{"sin_mangas": "quizas"}'))
    _es_del_modelo(c, E3)
    assert c.mensaje == "sin_mangas='quizas': tiene que ser true, false o null"


def test_numero_como_texto_vuelve_a_e3():
    c = clasificar_extraccion(error=_error_validacion('{"holgura": "mucha"}'))
    _es_del_modelo(c, E3)
    assert c.mensaje == "holgura='mucha': tiene que ser un numero o null"


def test_campo_de_mas_vuelve_a_e3():
    """`extra="forbid"`: un campo que el esquema no tiene es del modelo."""
    c = clasificar_extraccion(error=_error_validacion('{"color": "rojo"}'))
    _es_del_modelo(c, E3)
    assert c.mensaje == "color: este parametro no existe; quitalo"


def test_json_mal_formado_vuelve_a_e3():
    c = clasificar_extraccion(error=_error_validacion('{"holgura": '))
    _es_del_modelo(c, E3)
    assert c.mensaje == "la respuesta no es un JSON valido"


def test_varios_errores_salen_todos_en_el_mensaje():
    c = clasificar_extraccion(
        error=_error_validacion('{"holgura": 2.0, "largo_manga": 9}'))
    assert c.mensaje == ("holgura=2.0 fuera del rango [1.0, 1.3]; "
                         "largo_manga=9 fuera del rango [0.1, 1.15]")


def test_por_debajo_del_minimo_da_el_rango_completo():
    c = clasificar_extraccion(error=_error_validacion('{"holgura": 0.8}'))
    assert c.mensaje == "holgura=0.8 fuera del rango [1.0, 1.3]"


def test_respuesta_sin_salida_vuelve_a_e3():
    c = clasificar_extraccion(error=None, stop_reason="end_turn")
    _es_del_modelo(c, E3)
    assert c.tipo == "sin_salida"


def test_negativa_del_modelo_para():
    c = clasificar_extraccion(stop_reason="refusal")
    _se_para(c)
    assert c.tipo == "negativa"


def test_corte_por_max_tokens_para_aunque_el_json_este_roto():
    """El JSON cortado da ValidationError, pero manda el stop_reason."""
    c = clasificar_extraccion(error=_error_validacion('{"holgura": '),
                              stop_reason="max_tokens")
    _se_para(c)
    assert c.tipo == "corte_max_tokens"


def test_error_de_la_api_para():
    peticion = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    c = clasificar_extraccion(
        error=anthropic.APIConnectionError(request=peticion))
    _se_para(c)
    assert c.tipo == "api"


def test_excepcion_desconocida_en_la_extraccion_para():
    c = clasificar_extraccion(error=RuntimeError("algo nuestro"))
    _se_para(c)
    assert c.tipo == "desconocido"


# --------------------------------------------------------------------------
# Arbol, GarmentCode, PyGarment, autointerseccion
# --------------------------------------------------------------------------

def test_arbol_invalido_es_nuestro_y_para():
    c = clasificar_arbol(["shirt.width.v: 2.0 fuera del rango [1.0, 1.3]"])
    _se_para(c)
    assert c.tipo == "arbol"
    assert "shirt.width" in c.mensaje


# Mensajes con la forma que escribe motor_pygarment.comprobar_configuracion.
LARGO = ("assert_total_length: TotalLengthError: MetaGarment::camiseta::ERROR"
         "::Total length 160 exceeds the floor length 150")
VACIA = "assert_non_empty: IncorrectElementConfiguration"
FALDA_SUELTA = "assert_skirt_waistband: IncorrectElementConfiguration"


def test_prenda_mas_larga_que_el_suelo_vuelve_a_e3():
    c = clasificar_garmentcode([LARGO])
    _es_del_modelo(c, E3)
    assert "floor length" in c.mensaje


def test_configuracion_de_prenda_imposible_vuelve_a_e1():
    # con la explicacion en castellano, no el nombre de la comprobacion
    c = clasificar_garmentcode([FALDA_SUELTA])
    _es_del_modelo(c, E1)
    assert "necesita cinturilla (solo si la persona pidio un vestido" in (
        c.mensaje)                              # la cinturilla primero
    assert "(assert_skirt_waistband)" in c.mensaje


def test_con_errores_de_e1_y_e3_gana_e1():
    c = clasificar_garmentcode([LARGO, FALDA_SUELTA])
    _es_del_modelo(c, E1)
    assert "floor length" not in c.mensaje      # solo lo que corrige E1


def test_prenda_vacia_no_representable_para():
    # es la respuesta correcta de E1, no un fallo que corregir
    c = clasificar_garmentcode([VACIA])
    _se_para(c)
    assert c.tipo == "prenda_vacia"
    assert "no corresponde a ninguna prenda" in c.mensaje


def test_error_de_garmentcode_desconocido_para():
    _se_para(clasificar_garmentcode([LARGO, "assert_algo_nuevo: OtroError"]))


def test_garmentcode_sin_errores_es_un_uso_incorrecto():
    with pytest.raises(ValueError):
        clasificar_garmentcode([])


def test_excepcion_de_pygarment_para():
    c = clasificar_excepcion_pygarment(KeyError("sleeve"))
    _se_para(c)
    assert c.tipo == "pygarment"
    assert "KeyError" in c.mensaje


def test_autointerseccion_vuelve_a_e3():
    c = clasificar_autointerseccion()
    _es_del_modelo(c, E3)
    assert c.tipo == "autointerseccion"
