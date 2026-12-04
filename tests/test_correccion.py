"""Tests del bucle de correccion con un reintento.

Con el modelo simulado y un `verificar` falso: sin red, sin coste y sin
PyGarment. Los tres de la ficha (corrige; falla dos veces y para; no
imputable sin segunda llamada) y las rutas que vienen de la verificacion.
"""

import json

import anthropic
import httpx2

from clasificar_errores import (
    clasificar_arbol, clasificar_autointerseccion, clasificar_garmentcode,
)
from correccion import extraer_con_correccion
from extraer_parametros import PROMPT_CORRECCION, primer_intento, reintentar
from modelo_simulado import RESPUESTA_POR_DEFECTO, ClienteSimulado

FUERA = {**RESPUESTA_POR_DEFECTO, "holgura": 1.5}       # maximo 1.3
SOBRANTE = RESPUESTA_POR_DEFECTO                        # no deberia usarse


def _verificar_que_falla(*fallos):
    """`verificar` falso: devuelve los fallos dados en orden y luego None."""
    pendientes = list(fallos)
    return lambda linea: pendientes.pop(0) if pendientes else None


# --------------------------------------------------------------------------
# Los tres de la ficha
# --------------------------------------------------------------------------

def test_corrige_a_la_segunda():
    cliente = ClienteSimulado([FUERA, RESPUESTA_POR_DEFECTO])
    r = extraer_con_correccion("una camiseta enorme", cliente=cliente)

    assert r["valido"] is True
    assert r["parametros"] == RESPUESTA_POR_DEFECTO
    assert [i["n"] for i in r["intentos"]] == [1, 2]
    assert r["intentos"][0]["valido"] is False          # a la primera, no
    (correccion,) = r["correcciones"]
    assert correccion["reintento"] is True
    assert correccion["tipo"] == "validacion"
    assert correccion["tras_intento"] == 1
    assert r["prompts"]["correccion_e3"] == PROMPT_CORRECCION.name


def test_el_reintento_es_conversacion_continuada_con_el_error():
    cliente = ClienteSimulado([FUERA, RESPUESTA_POR_DEFECTO])
    extraer_con_correccion("una camiseta enorme", cliente=cliente)

    primera, segunda = cliente.llamadas
    usuario, modelo, correccion = segunda["messages"]
    assert usuario == {"role": "user", "content": "una camiseta enorme"}
    assert modelo["role"] == "assistant"
    assert json.loads(modelo["content"]) == FUERA        # su respuesta, tal cual
    assert correccion["role"] == "user"
    assert "holgura=1.5" in correccion["content"]        # el error concreto
    assert "Corrige solo lo que causa este error" in correccion["content"]
    assert segunda["system"] == primera["system"]        # mismo prompt de E3
    assert segunda["output_config"] == primera["output_config"]


def test_falla_dos_veces_y_para():
    cliente = ClienteSimulado([FUERA, FUERA, SOBRANTE])
    r = extraer_con_correccion("una camiseta enorme", cliente=cliente)

    assert r["valido"] is False
    assert r["error"].startswith("ValidationError")      # error explicito
    assert r["parametros"] is None                       # sin recorte silencioso
    assert len(cliente.llamadas) == 2                    # nunca una tercera
    assert [c["reintento"] for c in r["correcciones"]] == [True, False]


def test_error_no_imputable_sin_segunda_llamada():
    caida = anthropic.APIConnectionError(
        request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages"))
    cliente = ClienteSimulado([caida, SOBRANTE])
    r = extraer_con_correccion("una camiseta", cliente=cliente)

    assert r["valido"] is False
    assert len(cliente.llamadas) == 1
    (correccion,) = r["correcciones"]
    assert correccion["imputable_modelo"] is False
    assert correccion["reintento"] is False
    assert correccion["tipo"] == "api"


# --------------------------------------------------------------------------
# Rutas que vienen de la verificacion posterior (arbol, PyGarment)
# --------------------------------------------------------------------------

def test_sin_fallos_no_hay_reintento():
    cliente = ClienteSimulado([RESPUESTA_POR_DEFECTO, SOBRANTE])
    r = extraer_con_correccion("una camiseta", cliente=cliente,
                               verificar=_verificar_que_falla())
    assert r["valido"] is True
    assert len(cliente.llamadas) == 1
    assert r["correcciones"] == []
    assert "correccion_e3" not in r["prompts"]


def test_autointerseccion_se_corrige_en_e3():
    cliente = ClienteSimulado([RESPUESTA_POR_DEFECTO, RESPUESTA_POR_DEFECTO])
    r = extraer_con_correccion(
        "una camiseta", cliente=cliente,
        verificar=_verificar_que_falla(clasificar_autointerseccion()))

    assert len(cliente.llamadas) == 2
    assert "autointersecta" in cliente.llamadas[1]["messages"][-1]["content"]
    (correccion,) = r["correcciones"]
    assert correccion["tipo"] == "autointerseccion"
    assert correccion["reintento"] is True


def test_un_solo_reintento_por_pasada_aunque_cambie_el_error():
    """Corrige el rango y luego se autointersecta: se para."""
    cliente = ClienteSimulado([FUERA, RESPUESTA_POR_DEFECTO, SOBRANTE])
    r = extraer_con_correccion(
        "una camiseta", cliente=cliente,
        verificar=_verificar_que_falla(clasificar_autointerseccion()))

    assert len(cliente.llamadas) == 2
    assert [(c["tipo"], c["reintento"]) for c in r["correcciones"]] == [
        ("validacion", True), ("autointerseccion", False)]


def test_arbol_invalido_para_sin_segunda_llamada():
    cliente = ClienteSimulado([RESPUESTA_POR_DEFECTO, SOBRANTE])
    r = extraer_con_correccion(
        "una camiseta", cliente=cliente,
        verificar=_verificar_que_falla(clasificar_arbol(["shirt.x: falta"])))
    assert len(cliente.llamadas) == 1
    assert r["correcciones"][0]["reintento"] is False


def test_error_de_e1_no_lo_reintenta_el_bucle_de_e3():
    # El bucle de E3 solo reintenta E3; los errores de E1 los reintenta el
    # pipeline. La prenda vacia ya no es de E1 (se para):
    # el ejemplo es una falda de vuelo suelta.
    cliente = ClienteSimulado([RESPUESTA_POR_DEFECTO, SOBRANTE])
    r = extraer_con_correccion(
        "una camiseta", cliente=cliente,
        verificar=_verificar_que_falla(clasificar_garmentcode(
            ["assert_skirt_waistband: IncorrectElementConfiguration"])))

    assert len(cliente.llamadas) == 1
    (correccion,) = r["correcciones"]
    assert correccion["imputable_modelo"] is True
    assert correccion["etapa"] == "e1"
    assert correccion["reintento"] is False


def test_sin_respuesta_anterior_el_error_va_en_el_mismo_mensaje():
    """Si el intento anterior no trajo texto, no hay turno del modelo que
    reenviar: descripcion y error van juntos en un solo mensaje."""
    caida = anthropic.APIConnectionError(
        request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages"))
    cliente = ClienteSimulado([caida, RESPUESTA_POR_DEFECTO])
    linea, _ = primer_intento("una camiseta", cliente=cliente)
    assert linea["intentos"][0]["salida_bruta"] is None

    reintentar(linea, "holgura=1.5: fuera de rango", cliente=cliente)
    (mensaje,) = cliente.llamadas[1]["messages"]
    assert mensaje["role"] == "user"
    assert mensaje["content"].startswith("una camiseta\n\n")
    assert "holgura=1.5: fuera de rango" in mensaje["content"]
    assert linea["valido"] is True


def test_las_dos_llamadas_quedan_en_el_registro():
    cliente = ClienteSimulado([FUERA, RESPUESTA_POR_DEFECTO])
    r = extraer_con_correccion("una camiseta", cliente=cliente)
    assert [i["etapa"] for i in r["intentos"]] == ["e3", "e3"]
    assert json.loads(r["intentos"][0]["salida_bruta"]) == FUERA
