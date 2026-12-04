"""Tests del paso de `messages.parse` a `messages.create`.

Fijan que el refactor no cambia lo que ve el modelo: con el cliente REAL de
`anthropic` y un transporte HTTP falso (sin red ni coste), la peticion que
envia `extraer()` es identica a la que enviaba `messages.parse`. Es un
experimento inicial convertido en test.
"""

import json

import anthropic
import httpx2
import pytest

from generar_esquema import ParametrosCamiseta, ParametrosCamisetaCompleta
from extraer_parametros import (
    EFFORT, MAX_TOKENS, MODELO, PROMPT, extraer, json_de, por_prompt,
    sistema_por_prompt,
)
from modelo_simulado import RESPUESTA_POR_DEFECTO


def _cliente_con_servidor_falso(salida: dict):
    """Cliente real de `anthropic`; el servidor falso guarda cada peticion."""
    peticiones = []

    def responder(peticion):
        peticiones.append(json.loads(peticion.content))
        return httpx2.Response(200, json={
            "id": "msg_falso", "type": "message", "role": "assistant",
            "model": "servidor-falso",
            "content": [{"type": "text", "text": json.dumps(salida)}],
            "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 2400, "output_tokens": 80},
        })

    cliente = anthropic.Anthropic(
        api_key="clave-falsa",
        http_client=httpx2.Client(transport=httpx2.MockTransport(responder)))
    return cliente, peticiones


def test_la_peticion_es_identica_a_la_de_messages_parse():
    cliente, peticiones = _cliente_con_servidor_falso(RESPUESTA_POR_DEFECTO)
    descripcion = "una camiseta holgada"

    cliente.messages.parse(
        model=MODELO, max_tokens=MAX_TOKENS, output_config={"effort": EFFORT},
        system=PROMPT.read_text(encoding="utf-8"),
        messages=[{"role": "user", "content": descripcion}],
        output_format=ParametrosCamiseta)
    extraer(descripcion, guardar=False, cliente=cliente)

    con_parse, con_create = peticiones
    assert con_create == con_parse


def test_con_el_cliente_real_la_invalida_conserva_texto_y_tokens():
    fuera = {**RESPUESTA_POR_DEFECTO, "holgura": 2.0}
    cliente, _ = _cliente_con_servidor_falso(fuera)
    r = extraer("una camiseta", guardar=False, cliente=cliente)

    (intento,) = r["intentos"]
    assert r["valido"] is False
    assert r["error"].startswith("ValidationError")
    assert json.loads(intento["salida_bruta"]) == fuera
    assert (intento["tokens_entrada"], intento["tokens_salida"]) == (2400, 80)
    assert intento["stop_reason"] == "end_turn"
    assert r["coste_usd"] > 0          # la llamada fallida tambien se paga


def test_con_el_cliente_real_la_valida_da_los_parametros():
    cliente, _ = _cliente_con_servidor_falso(RESPUESTA_POR_DEFECTO)
    r = extraer("una camiseta", guardar=False, cliente=cliente)
    assert r["valido"] is True
    assert r["parametros"] == RESPUESTA_POR_DEFECTO


# --------------------------------------------------------------------------
# Ficha completa por prompt
# --------------------------------------------------------------------------


@pytest.mark.parametrize("texto", [
    '{"holgura": 1.2}',
    '  {"holgura": 1.2}\n',
    '```json\n{"holgura": 1.2}\n```',
    '```\n{"holgura": 1.2}\n```',
])
def test_json_de_quita_el_bloque_de_codigo(texto):
    assert json_de(texto) == '{"holgura": 1.2}'


def test_json_de_no_arregla_lo_demas():
    assert json_de('Aqui tienes: {"holgura": 1.2}') == 'Aqui tienes: {"holgura": 1.2}'


def test_solo_la_ficha_completa_va_por_prompt():
    assert por_prompt("camiseta-v3") is True
    assert por_prompt("camiseta-v2") is False


def test_el_prompt_lleva_la_ficha_entera():
    sistema = sistema_por_prompt(ParametrosCamisetaCompleta)
    assert "{esquema}" not in sistema
    for campo in ParametrosCamisetaCompleta.model_fields:
        assert f'"{campo}"' in sistema
    assert "REGLA PRINCIPAL" in sistema               # el prompt de la v1, entero
