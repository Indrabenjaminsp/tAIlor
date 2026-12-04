"""Otros proveedores de modelos para la comparacion.

El sistema llama al modelo en tres sitios (E1, E3 y la llamada unica), todos
con la forma del cliente de Anthropic: `cliente.messages.create(model=...,
max_tokens=..., output_config=..., system=..., messages=...)` y una respuesta
con `content`, `stop_reason`, `usage` y `model`. Aqui se da un cliente con esa
misma forma que por dentro llama a la API de chat de OpenAI. La usan tambien
los modelos locales de Ollama, que la imitan en su propio servidor. Asi ni las
etapas, ni la correccion, ni el modelo simulado, ni las metricas cambian: solo
cambia como se hace la llamada.

Lo que se traduce:

  - el prompt de sistema va como primer mensaje (`developer` en OpenAI,
    `system` en Ollama); los turnos `user` y `assistant` del reintento, igual;
  - la salida estructurada de E1 (`output_config.format`) pasa a
    `response_format` con el mismo JSON Schema; estricta si todos los campos
    son obligatorios (lo exige OpenAI), como en la ficha de E1;
  - el esfuerzo (`output_config.effort`) pasa a `reasoning_effort` en OpenAI.
    No mide lo mismo que en Claude: se declara como limite de la comparacion.
    En Ollama el razonamiento se apaga (`reasoning_effort: "none"`): con
    el, el modelo de 0,8b paso 193 s en una llamada de E1 sin llegar a
    responder; sin el, 3,7 s. Sonnet apenas razona en esta tarea (30-80 tokens
    de salida por llamada);
  - en Ollama, la ficha de E1 va ademas en el prompt de sistema
    (`prompts/v1_esquema_en_prompt_local.txt`): Ollama usa el esquema
    solo para forzar la forma de la respuesta y el modelo no ve las
    explicaciones de cada opcion, que Claude y OpenAI si reciben (prompt de
    E1: 367 tokens en Ollama frente a ~1.800 en Claude);
  - el motivo de fin: `stop` -> `end_turn`, `length` -> `max_tokens`, filtro
    de contenido o negativa -> `refusal` (lo que mira `clasificar_errores`);
  - los tokens: `prompt_tokens` y `completion_tokens` (en OpenAI incluyen los
    de razonamiento, que se cobran);
  - los errores de la API de OpenAI se tratan como los de Anthropic
    (`ERRORES_API`): no se reintentan.

El modelo se elige por su nombre: `claude-...` es Anthropic; los de
`OPENAI` son de OpenAI; `ollama/<nombre>` es un modelo local de Ollama (a
Ollama se le envia `<nombre>`).
"""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import anthropic
import openai
from dotenv import load_dotenv

ANTHROPIC, OPENAI_, OLLAMA = "anthropic", "openai", "ollama"
PREFIJO_OLLAMA = "ollama/"
# Modelos de OpenAI de la comparacion. El identificador exacto se
# confirma con la lista de modelos de la cuenta antes de ejecutar.
OPENAI = {"gpt-6-luna", "gpt-6-sol", "gpt-6.2-sol"}
# Servidor local de Ollama (su API compatible con la de OpenAI)
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/v1")

ERRORES_API = (anthropic.APIError, openai.APIError)

PROMPT_ESQUEMA_LOCAL = (Path(__file__).resolve().parent.parent / "prompts"
                        / "v1_esquema_en_prompt_local.txt")

_FIN = {"stop": "end_turn", "length": "max_tokens",
        "content_filter": "refusal"}


def proveedor_de(modelo: str) -> str:
    if modelo.startswith("claude-"):
        return ANTHROPIC
    if modelo in OPENAI:
        return OPENAI_
    if modelo.startswith(PREFIJO_OLLAMA):
        return OLLAMA
    raise ValueError(f"No se sabe de que proveedor es el modelo '{modelo}'.")


def cliente_para(modelo: str):
    """El cliente real del proveedor del modelo (lee las claves de `.env`)."""
    load_dotenv()
    proveedor = proveedor_de(modelo)
    if proveedor == ANTHROPIC:
        return anthropic.Anthropic()
    if proveedor == OPENAI_:
        return ClienteChat(openai.OpenAI())
    # Ollama no pide clave, pero el SDK necesita una
    return ClienteChat(openai.OpenAI(base_url=OLLAMA_URL, api_key="ollama"),
                       ollama=True)


def _estricto(esquema: dict) -> bool:
    """El modo estricto de OpenAI exige todos los campos obligatorios y sin
    campos de mas (la ficha de E1 lo cumple)."""
    return (set(esquema.get("properties", {})) == set(esquema.get("required", []))
            and esquema.get("additionalProperties") is False)


class ClienteChat:
    """Cliente con la forma de `anthropic.Anthropic()` para `messages.create`,
    que llama a la API de chat de OpenAI (o de Ollama)."""

    def __init__(self, cliente, ollama: bool = False):
        self._cliente = cliente
        self.ollama = ollama
        self.messages = self            # cliente.messages.create(...)

    def create(self, *, model, max_tokens, output_config, system, messages):
        modelo = (model[len(PREFIJO_OLLAMA):]
                  if self.ollama and model.startswith(PREFIJO_OLLAMA) else model)
        rol = "system" if self.ollama else "developer"
        formato = output_config.get("format")
        if formato and self.ollama:
            system = system + PROMPT_ESQUEMA_LOCAL.read_text(
                encoding="utf-8").replace("{esquema}", json.dumps(
                    formato["schema"], ensure_ascii=False, indent=2))
        peticion = {
            "model": modelo,
            "messages": [{"role": rol, "content": system}] + [
                {"role": m["role"], "content": m["content"]} for m in messages],
            "max_completion_tokens": max_tokens,
        }
        if self.ollama:
            peticion["reasoning_effort"] = "none"       # sin razonamiento
        elif output_config.get("effort"):
            peticion["reasoning_effort"] = output_config["effort"]
        if formato:
            peticion["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "ficha", "schema": formato["schema"],
                                "strict": _estricto(formato["schema"])}}
        respuesta = self._cliente.chat.completions.create(**peticion)
        return traducir_respuesta(respuesta, model)


def traducir_respuesta(respuesta, modelo_pedido: str):
    """Una respuesta de chat, con la forma de una de Anthropic."""
    eleccion = respuesta.choices[0]
    mensaje = eleccion.message
    negativa = getattr(mensaje, "refusal", None)
    fin = "refusal" if negativa else _FIN.get(eleccion.finish_reason,
                                              eleccion.finish_reason)
    texto = None if negativa else mensaje.content
    uso = respuesta.usage
    # Ollama devuelve el nombre sin prefijo: se registra con el nuestro
    modelo = (modelo_pedido if modelo_pedido.startswith(PREFIJO_OLLAMA)
              else respuesta.model)
    return SimpleNamespace(
        model=modelo, stop_reason=fin,
        usage=SimpleNamespace(
            input_tokens=getattr(uso, "prompt_tokens", 0) or 0,
            output_tokens=getattr(uso, "completion_tokens", 0) or 0),
        content=[SimpleNamespace(type="text", text=texto)] if texto else [])
