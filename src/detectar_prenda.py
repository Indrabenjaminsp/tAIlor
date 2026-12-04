"""Etapa E1: detectar la prenda.

A partir de la descripcion, el modelo elige las tres piezas de GarmentCode
(`meta` de la especificacion): parte de arriba, parte de abajo y cinturilla.
E1 elige piezas de la especificacion, no
uno de los tipos con nombre del catalogo, para que el sistema siga abierto y
para que una combinacion imposible (falda de vuelo suelta) sea un error que la
correccion pueda devolver a E1.

La ficha de E1 se genera, como la de E3:

  - **opciones**: `default.yaml` (`meta.upper`, `meta.bottom`, `meta.wb`);
  - **que es cada opcion**: `data/catalogo/piezas.yaml`, en castellano.

Los tres campos son obligatorios y admiten null: aqui null es "la prenda no
lleva esa pieza", no "no se menciona" (al reves que en E3). Tres campos caben
en la salida estructurada de la API (hasta 16 que admitan null), asi
que E1 va por salida estructurada y se valida a mano igual que E3.

El pipeline la encadena antes de E3. `reintentar` le devuelve un
error de combinacion de piezas (o de validacion) una vez, en la misma
conversacion, como hace E3.

Uso (imprime lo que ve el modelo, sin llamarlo):

    python src/detectar_prenda.py
"""

import json
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

import anthropic
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model

sys.path.insert(0, str(Path(__file__).resolve().parent))
from catalogo import (  # noqa: E402
    PARTES, RAIZ_REPO, cargar_piezas, cargar_resumen_e1, especificacion,
)
from extraer_parametros import (  # noqa: E402
    EFFORT, MAX_TOKENS, MODELO, _texto, formato_salida,
)
import proveedores  # noqa: E402
import registro as reg  # noqa: E402

# v3: las opciones dicen que se puede ajustar y que no; el prompt
# pide elegir la pieza que pueda expresar lo que se pide. La v2 queda.
PROMPT_E1 = RAIZ_REPO / "prompts" / "v3_e1_prenda.txt"
# v2: respetar el tipo de prenda pedido; la v1 convirtio una falda
# en un vestido para cumplir "sin cinturilla".
PROMPT_CORRECCION_E1 = RAIZ_REPO / "prompts" / "v2_correccion_e1.txt"
ESQUEMA_E1_VERSION = "e1-v2"     # resumen de cada pieza

# Nombre del campo que ve el modelo para cada parte de `meta`
CAMPOS = {"upper": "parte_arriba", "bottom": "parte_abajo", "wb": "cinturilla"}
_SIN = {"upper": "sin parte de arriba", "bottom": "sin parte de abajo",
        "wb": "sin cinturilla"}
_QUE = {"upper": "Parte de arriba", "bottom": "Parte de abajo",
        "wb": "Cinturilla"}


def opciones(parte: str) -> list:
    """Las piezas de una parte, tal como las da la especificacion (sin null)."""
    return [o for o in especificacion()["meta"][parte]["range"]
            if o is not None]


def descripcion_pieza(parte: str, pieza: str) -> str:
    """Una opcion de E1: que es, que se puede ajustar y que no puede hacer.
    Misma estructura en todas las piezas."""
    resumen = cargar_resumen_e1()[parte][pieza]
    es = resumen.get("es") or cargar_piezas()[parte][pieza]
    return (f"{es}. Se puede ajustar: {resumen['puede']}. "
            f"No puede: {resumen['no_puede']}.")


def _descripcion(parte: str) -> str:
    lineas = [f"{_QUE[parte]} de la prenda. Opciones:"]
    lineas += [f"- {o}: {descripcion_pieza(parte, o)}" for o in opciones(parte)]
    lineas.append(f"- null: {_SIN[parte]}")
    return "\n".join(lineas)


@lru_cache(maxsize=1)
def esquema_e1() -> type[BaseModel]:
    """La ficha de E1 como modelo Pydantic: tres campos obligatorios."""
    campos = {}
    for parte in PARTES:
        anotacion = Optional[Literal[tuple(opciones(parte))]]
        # Sin defecto: obligatorio (el modelo tiene que decidir cada pieza)
        campos[CAMPOS[parte]] = (anotacion, Field(
            description=_descripcion(parte)))
    return create_model(
        "PrendaDetectada",
        __config__=ConfigDict(extra="forbid"),
        __doc__="Las piezas de GarmentCode que forman la prenda descrita.",
        **campos,
    )


def meta_de(respuesta: dict) -> dict:
    """{upper, bottom, wb} a partir de la respuesta validada de E1."""
    return {parte: respuesta[CAMPOS[parte]] for parte in PARTES}


def detectar(linea: dict, cliente=None):
    """Una llamada a E1: la anade a `linea` como intento (etapa `e1`).

    Devuelve `(meta, error)`: `meta` es {upper, bottom, wb} o None si la
    respuesta no se pudo validar; `error`, la excepcion (o None), como en E3.
    """
    linea["prompts"]["e1"] = PROMPT_E1.name
    return _llamar(linea, [{"role": "user",
                            "content": linea["entrada"]["descripcion"]}],
                   cliente)


def reintentar(linea: dict, mensaje_error: str, cliente=None):
    """Segundo intento de E1 con el error de vuelta.

    Conversacion continuada: la descripcion, la respuesta anterior de E1 tal
    cual (su turno) y el error (`prompts/v2_correccion_e1.txt`). Devuelve
    `(meta, error)` como `detectar`.
    """
    descripcion = linea["entrada"]["descripcion"]
    correccion = PROMPT_CORRECCION_E1.read_text(encoding="utf-8").format(
        error=mensaje_error)
    anterior = [i for i in linea["intentos"] if i["etapa"] == "e1"][-1][
        "salida_bruta"]
    if anterior:
        mensajes = [{"role": "user", "content": descripcion},
                    {"role": "assistant", "content": anterior},
                    {"role": "user", "content": correccion}]
    else:
        # Sin texto anterior no hay turno del modelo que reenviar
        mensajes = [{"role": "user",
                     "content": descripcion + "\n\n" + correccion}]
    linea["prompts"]["correccion_e1"] = PROMPT_CORRECCION_E1.name
    return _llamar(linea, mensajes, cliente)


def _llamar(linea: dict, mensajes: list, cliente):
    """Una llamada a E1: la anade a `linea` como intento y devuelve
    `(meta, error)`."""
    if cliente is None:
        cliente = proveedores.cliente_para(linea["modelo"]["pedido"])
    esquema = esquema_e1()
    inicio = time.perf_counter()
    try:
        respuesta = cliente.messages.create(
            model=linea["modelo"]["pedido"],
            max_tokens=linea["modelo"]["max_tokens"],
            output_config={"effort": linea["modelo"]["effort"],
                           "format": formato_salida(esquema)},
            system=PROMPT_E1.read_text(encoding="utf-8"),
            messages=mensajes,
        )
    except proveedores.ERRORES_API as e:
        reg.anadir_intento(linea, etapa="e1", valido=False,
                           error=f"{type(e).__name__}: {e}",
                           latencia_s=time.perf_counter() - inicio)
        return None, e
    latencia = time.perf_counter() - inicio

    texto = _texto(respuesta)
    elegida, error, excepcion = None, "Respuesta sin salida estructurada", None
    if texto is not None:
        try:
            elegida = esquema.model_validate_json(texto).model_dump()
            error = None
        except ValidationError as e:
            error, excepcion = f"{type(e).__name__}: {e}", e
    reg.anadir_intento(
        linea, etapa="e1", valido=elegida is not None,
        parametros=elegida, error=error,
        salida_bruta=texto, stop_reason=respuesta.stop_reason,
        tokens_entrada=respuesta.usage.input_tokens,
        tokens_salida=respuesta.usage.output_tokens,
        modelo_real=respuesta.model, latencia_s=latencia)
    return (None if elegida is None else meta_de(elegida)), excepcion


if __name__ == "__main__":
    print("--- Prompt de sistema ---")
    print(PROMPT_E1.read_text(encoding="utf-8"))
    print(f"--- Ficha de E1 ({ESQUEMA_E1_VERSION}, JSON Schema) ---")
    print(json.dumps(esquema_e1().model_json_schema(), ensure_ascii=False,
                     indent=2))
