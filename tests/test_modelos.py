"""Comparacion de modelos: el modelo de cada pasada y la latencia.

Todo con el modelo simulado: se comprueba que el modelo pedido llega a cada
llamada y al registro, que cada intento guarda su latencia y que la
estimacion de coste usa el precio del modelo pedido.
"""

import pytest

import evaluar
import pipeline
import registro as reg
from extraer_parametros import MODELO
from modelo_simulado import (
    RESPUESTA_E1, RESPUESTA_UNA, ClienteSimulado, respuesta_simulada,
)

HAIKU = "claude-haiku-5-5"


def _pasada(tmp_path, respuestas, **opciones):
    cliente = ClienteSimulado(respuestas)
    linea = pipeline.generar_desde_texto(
        "una camiseta", cliente=cliente, ruta_registro=tmp_path / "r.jsonl",
        guardar_pdf=False, **opciones)
    return linea, cliente


def test_por_defecto_sigue_siendo_sonnet(tmp_path):
    linea, cliente = _pasada(tmp_path, [respuesta_simulada("camiseta")],
                             prenda="camiseta", completa=True)
    assert MODELO == "claude-sonnet-5-5"
    assert linea["modelo"]["pedido"] == MODELO
    assert [l["model"] for l in cliente.llamadas] == [MODELO]


def test_el_modelo_pedido_llega_a_e1_y_e3(tmp_path):
    linea, cliente = _pasada(
        tmp_path, [RESPUESTA_E1, respuesta_simulada("camiseta")],
        prenda=None, modelo=HAIKU)
    assert [l["model"] for l in cliente.llamadas] == [HAIKU, HAIKU]
    assert linea["modelo"]["pedido"] == HAIKU
    assert [i["etapa"] for i in linea["intentos"]] == ["e1", "e3"]


def test_el_modelo_pedido_llega_a_la_llamada_unica(tmp_path):
    linea, cliente = _pasada(tmp_path, [RESPUESTA_UNA], una_llamada=True,
                             modelo=HAIKU)
    assert [l["model"] for l in cliente.llamadas] == [HAIKU]
    assert linea["modelo"]["pedido"] == HAIKU


def test_cada_intento_guarda_su_latencia(tmp_path):
    linea, _ = _pasada(tmp_path, [RESPUESTA_E1, respuesta_simulada("camiseta")],
                       prenda=None)
    for intento in linea["intentos"]:
        assert isinstance(intento["latencia_s"], float)
        assert intento["latencia_s"] >= 0


def test_la_latencia_se_guarda_tambien_si_la_api_falla(tmp_path):
    import anthropic
    import httpx2
    error = anthropic.APIConnectionError(
        request=httpx2.Request("POST", "https://api.anthropic.com"))
    linea, _ = _pasada(tmp_path, [error], prenda="camiseta", completa=True)
    (intento,) = linea["intentos"]
    assert intento["valido"] is False and intento["latencia_s"] >= 0


def test_un_modelo_sin_precio_no_se_registra(tmp_path):
    with pytest.raises(ValueError, match="Sin precio"):
        _pasada(tmp_path, [respuesta_simulada("camiseta")], prenda="camiseta",
                completa=True, modelo="modelo-inventado")


def test_coste_con_el_precio_de_haiku():
    assert reg.coste_usd(HAIKU, 1_000_000, 1_000_000) == pytest.approx(0.60)
    assert reg.coste_usd(MODELO, 1_000_000, 1_000_000) == pytest.approx(12.0)


def test_la_linea_de_ordenes_rechaza_un_modelo_sin_precio():
    with pytest.raises(SystemExit):
        pipeline.main(["--simulado", "--modelo", "modelo-inventado", "x"])


def _linea_real(modelo):
    return {"registro_version": 2, "modelo": {"pedido": modelo},
            "intentos": [{"tokens_entrada": 100, "tokens_salida": 10}]}


def test_sin_historial_del_modelo_se_estima_con_los_tokens_de_sonnet():
    historial = [_linea_real(MODELO)]
    assert evaluar._con_historial(historial, HAIKU) == MODELO
    assert evaluar._con_historial(historial + [_linea_real(HAIKU)],
                                  HAIKU) == HAIKU


def test_la_estimacion_usa_el_precio_del_modelo_pedido():
    llamadas = [(1_000_000, 0)]
    sonnet = evaluar.estimar_coste(llamadas, 1, MODELO)
    haiku = evaluar.estimar_coste(llamadas, 1, HAIKU)
    assert sonnet["por_pasada"] == pytest.approx(2.0)
    assert haiku["por_pasada"] == pytest.approx(0.10)
