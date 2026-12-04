"""Otros proveedores: OpenAI y Ollama por la misma forma de llamada
(src/proveedores.py). Con un cliente de chat falso: sin red ni clave."""

import json
from types import SimpleNamespace

import httpx
import openai
import pytest

import pipeline
import proveedores as pv
import registro as reg
from detectar_prenda import esquema_e1
from extraer_parametros import formato_salida
from modelo_simulado import RESPUESTA_E1, respuesta_simulada

LUNA = "gpt-6-luna"
LOCAL = "ollama/qwen3:4b"


def _respuesta(texto, fin="stop", modelo="gpt-6-luna-2026", entrada=100,
               salida=20, negativa=None):
    return SimpleNamespace(
        model=modelo,
        choices=[SimpleNamespace(
            finish_reason=fin,
            message=SimpleNamespace(content=texto, refusal=negativa))],
        usage=SimpleNamespace(prompt_tokens=entrada, completion_tokens=salida))


class ChatFalso:
    """Imita `openai.OpenAI().chat.completions.create`."""

    def __init__(self, respuestas):
        self.respuestas = list(respuestas)
        self.peticiones = []
        self.chat = SimpleNamespace(completions=self)

    def create(self, **peticion):
        self.peticiones.append(peticion)
        r = self.respuestas.pop(0)
        if isinstance(r, BaseException):
            raise r
        return r if not isinstance(r, dict) else _respuesta(json.dumps(r))


# --- Que proveedor ----------------------------------------------------------------

@pytest.mark.parametrize("modelo, proveedor", [
    ("claude-sonnet-5-5", pv.ANTHROPIC), ("claude-haiku-5-5", pv.ANTHROPIC),
    (LUNA, pv.OPENAI_), ("gpt-6-sol", pv.OPENAI_), (LOCAL, pv.OLLAMA),
])
def test_proveedor_por_el_nombre(modelo, proveedor):
    assert pv.proveedor_de(modelo) == proveedor


def test_modelo_desconocido():
    with pytest.raises(ValueError):
        pv.proveedor_de("modelo-inventado")


def test_precios():
    assert reg.precio(LUNA) == (0.10, 0.50)
    assert reg.precio("gpt-6-sol") == (2.00, 10.00)
    assert reg.precio(LOCAL) == (0.0, 0.0)
    assert reg.precio("modelo-inventado") is None


# --- La peticion -------------------------------------------------------------------

def _peticion(ollama=False, **opciones):
    chat = ChatFalso([_respuesta("{}")])
    cliente = pv.ClienteChat(chat, ollama=ollama)
    argumentos = dict(model=LOCAL if ollama else LUNA, max_tokens=2048,
                      output_config={"effort": "medium"}, system="SISTEMA",
                      messages=[{"role": "user", "content": "hola"}])
    argumentos.update(opciones)
    cliente.messages.create(**argumentos)
    return chat.peticiones[0]


def test_peticion_a_openai():
    p = _peticion()
    assert p["model"] == LUNA
    assert p["messages"][0] == {"role": "developer", "content": "SISTEMA"}
    assert p["messages"][1] == {"role": "user", "content": "hola"}
    assert p["max_completion_tokens"] == 2048
    assert p["reasoning_effort"] == "medium"
    assert "response_format" not in p


def test_peticion_a_ollama_sin_prefijo_y_sin_razonamiento():
    p = _peticion(ollama=True)
    assert p["model"] == "qwen3:4b"
    assert p["messages"][0] == {"role": "system", "content": "SISTEMA"}
    assert p["reasoning_effort"] == "none"


def test_en_ollama_la_ficha_de_e1_va_tambien_en_el_prompt():
    """Ollama solo usa el esquema para forzar la forma: el modelo no ve las
    explicaciones de las opciones si no van en el prompt."""
    formato = formato_salida(esquema_e1())
    p = _peticion(ollama=True,
                  output_config={"effort": "medium", "format": formato})
    sistema = p["messages"][0]["content"]
    assert sistema.startswith("SISTEMA")
    assert "SkirtLevels" in sistema and "volantes" in sistema
    assert p["response_format"]["json_schema"]["schema"] == formato["schema"]


def test_en_openai_la_ficha_no_se_repite_en_el_prompt():
    formato = formato_salida(esquema_e1())
    p = _peticion(output_config={"effort": "medium", "format": formato})
    assert p["messages"][0]["content"] == "SISTEMA"


def test_reintento_en_la_misma_conversacion():
    turnos = [{"role": "user", "content": "d"},
              {"role": "assistant", "content": "{}"},
              {"role": "user", "content": "error"}]
    p = _peticion(messages=turnos)
    assert [m["role"] for m in p["messages"]] == [
        "developer", "user", "assistant", "user"]


def test_la_ficha_de_e1_va_como_esquema_estricto():
    formato = formato_salida(esquema_e1())
    p = _peticion(output_config={"effort": "medium", "format": formato})
    rf = p["response_format"]
    assert rf["type"] == "json_schema"
    assert rf["json_schema"]["schema"] == formato["schema"]
    assert rf["json_schema"]["strict"] is True


def test_esquema_con_campos_opcionales_no_es_estricto():
    esquema = {"type": "object", "properties": {"a": {}, "b": {}},
               "required": ["a"], "additionalProperties": False}
    assert pv._estricto(esquema) is False


# --- La respuesta --------------------------------------------------------------------

@pytest.mark.parametrize("fin, esperado", [
    ("stop", "end_turn"), ("length", "max_tokens"),
    ("content_filter", "refusal"),
])
def test_motivo_de_fin(fin, esperado):
    r = pv.traducir_respuesta(_respuesta("{}", fin=fin), LUNA)
    assert r.stop_reason == esperado


def test_negativa_sin_texto():
    r = pv.traducir_respuesta(_respuesta(None, negativa="no"), LUNA)
    assert r.stop_reason == "refusal" and r.content == []


def test_tokens_y_modelo():
    r = pv.traducir_respuesta(_respuesta("{}", entrada=1234, salida=56), LUNA)
    assert (r.usage.input_tokens, r.usage.output_tokens) == (1234, 56)
    assert r.model == "gpt-6-luna-2026"
    assert r.content[0].type == "text" and r.content[0].text == "{}"
    local = pv.traducir_respuesta(_respuesta("{}", modelo="qwen3:4b"), LOCAL)
    assert local.model == LOCAL


# --- De punta a punta, con el pipeline -------------------------------------------------

def _pasada(tmp_path, modelo, respuestas, ollama=False):
    chat = ChatFalso(respuestas)
    linea = pipeline.generar_desde_texto(
        "una camiseta", cliente=pv.ClienteChat(chat, ollama=ollama),
        ruta_registro=tmp_path / "r.jsonl", guardar_pdf=False, prenda=None,
        modelo=modelo)
    return linea, chat


def test_dos_etapas_con_openai(tmp_path):
    linea, chat = _pasada(tmp_path, LUNA,
                          [RESPUESTA_E1, respuesta_simulada("camiseta")])
    assert linea["valido"] is True and linea["patron_generado"] is True
    assert linea["modelo"]["pedido"] == LUNA
    assert [p["model"] for p in chat.peticiones] == [LUNA, LUNA]
    assert "response_format" in chat.peticiones[0]          # E1
    assert "response_format" not in chat.peticiones[1]      # E3, por prompt
    # 2 llamadas de 100 + 20 tokens al precio de Luna
    assert linea["coste_usd"] == pytest.approx(2 * (100 * 0.10 + 20 * 0.50) / 1e6)


def test_dos_etapas_con_un_modelo_local(tmp_path):
    linea, chat = _pasada(tmp_path, LOCAL,
                          [RESPUESTA_E1, respuesta_simulada("camiseta")],
                          ollama=True)
    assert linea["valido"] is True
    assert [p["model"] for p in chat.peticiones] == ["qwen3:4b"] * 2
    assert linea["coste_usd"] == 0.0
    assert linea["modelo"]["real"] == LOCAL


def test_respuesta_cortada_no_se_reintenta(tmp_path):
    cortada = _respuesta('{"parte_arriba": "Sh', fin="length")
    linea, chat = _pasada(tmp_path, LUNA, [cortada])
    assert linea["valido"] is False
    assert len(chat.peticiones) == 1
    assert linea["correcciones"][0]["tipo"] == "corte_max_tokens"


def test_un_error_de_la_api_de_openai_no_se_reintenta(tmp_path):
    error = openai.APIConnectionError(
        request=httpx.Request("POST", "https://api.openai.com/v1"))
    linea, chat = _pasada(tmp_path, LUNA, [error])
    assert linea["valido"] is False
    assert len(chat.peticiones) == 1
    assert linea["correcciones"][0]["tipo"] == "api"
    assert linea["intentos"][0]["latencia_s"] >= 0


def test_la_linea_de_ordenes_acepta_los_modelos_nuevos():
    assert pipeline._modelo(LUNA) == LUNA
    assert pipeline._modelo(LOCAL) == LOCAL
    with pytest.raises(Exception):
        pipeline._modelo("modelo-inventado")
