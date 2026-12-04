"""Llamada al LLM: descripcion en lenguaje natural -> parametros validados.

`extraer()` es UNA sola llamada con salida estructurada (la v0). El reintento
con el error de vuelta es `reintentar()`, y quien decide cuando se usa
es el bucle de `correccion.py`.

Cada ejecucion se registra en `data/registro_experimentos.jsonl` con la linea
v2 de `registro.py` (las lineas anteriores son v1 y no se tocan).
El registro existe desde la primera llamada, no se reconstruye despues.

Uso:

    python src/extraer_parametros.py "una camiseta holgada de manga larga"
"""

import json
import sys
import time
from pathlib import Path

import anthropic
from anthropic.lib._parse._transform import transform_schema
from dotenv import load_dotenv
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generar_esquema import (  # noqa: E402
    CAMISETA, ESQUEMA_VERSION, ParametrosCamiseta, esquema_de_version,
    esquema_version,
)
import proveedores  # noqa: E402
import registro as reg  # noqa: E402

RAIZ_REPO = Path(__file__).resolve().parent.parent
PROMPT = RAIZ_REPO / "prompts" / "v1_extraccion_parametros.txt"
PROMPT_CORRECCION = RAIZ_REPO / "prompts" / "v1_correccion_e3.txt"
# Ficha completa: la ficha va en el prompt y la respuesta se
# valida a mano, sin salida estructurada.
PROMPT_JSON = RAIZ_REPO / "prompts" / "v2_extraccion_json.txt"
# Cualquier otra prenda: prompt generico, sin ejemplos de una prenda
# concreta; lo especifico va en las descripciones de la ficha.
PROMPT_PRENDA = RAIZ_REPO / "prompts" / "v3_extraccion_prenda_json.txt"
REGISTRO = RAIZ_REPO / "data" / "registro_experimentos.jsonl"

# Parametros de la llamada. Quedan registrados en cada linea del log.
# NOTA: los modelos actuales de Claude no aceptan `temperature` (error 400);
# el parametro equivalente de control es `output_config.effort`.
# Modelo principal. Opus y Haiku quedan como comparacion.
MODELO = "claude-sonnet-5-5"
EFFORT = "medium"
MAX_TOKENS = 2048

# Formato de salida estructurada: el MISMO que construye `messages.parse` del
# SDK. Se usa `messages.create` y se valida a mano porque `parse`, si la
# validacion falla, descarta la respuesta (texto, tokens y stop_reason, H5).
# Que la peticion es identica lo fija test_extraer_parametros.py.
def formato_salida(esquema) -> dict:
    return {"type": "json_schema",
            "schema": transform_schema(esquema.model_json_schema())}


# La ficha de 7 campos, la unica que va por salida estructurada.
FORMATO_SALIDA = formato_salida(ParametrosCamiseta)


def por_prompt(version: str) -> bool:
    """Si la ficha va en el prompt en vez de por salida estructurada.

    La salida estructurada de la API admite como mucho 24 campos
    opcionales y 16 que admitan null (dos llamadas reales del 2026-11-02).
    La ficha completa (38) no cabe: va en el prompt y
    se valida igual, con Pydantic, el reintento y las verificaciones.

    Las fichas de otras prendas tambien van por prompt, con el
    generico: solo la ficha de 7 de la camiseta sigue por salida estructurada.
    """
    return version != ESQUEMA_VERSION


def prompt_de(version: str) -> Path:
    """El prompt de E3 de cada ficha: la camiseta conserva los suyos (v1 con
    salida estructurada, v2 con la ficha completa) para seguir siendo
    comparable; el resto de prendas, el generico."""
    if version == ESQUEMA_VERSION:
        return PROMPT
    # La ficha sin curar de la camiseta lleva el mismo prompt que la
    # curada: entre las dos solo cambian los textos de la ficha
    if version in (esquema_version(CAMISETA, completa=True),
                   esquema_version(CAMISETA, completa=True, automatica=True)):
        return PROMPT_JSON
    return PROMPT_PRENDA


def sistema_por_prompt(esquema, prompt: Path = PROMPT_JSON) -> str:
    """El prompt de sistema con la ficha dentro (JSON Schema de Pydantic)."""
    ficha = json.dumps(esquema.model_json_schema(), ensure_ascii=False,
                       indent=2)
    return prompt.read_text(encoding="utf-8").replace("{esquema}", ficha)


def json_de(texto: str) -> str:
    """El JSON de una respuesta pedida por prompt, sin un posible bloque de
    codigo alrededor (```json ... ```). No arregla nada mas: si no es JSON
    valido, falla la validacion y el reintento se lo dice al modelo."""
    t = texto.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else ""
        if t.rstrip().endswith("```"):
            t = t.rstrip()[:-3]
    return t.strip()


def extraer(descripcion: str, medidas="mean_all.yaml",
            guardar: bool = True, cliente=None,
            ruta_registro: Path = REGISTRO, configuracion: str = "v0",
            ejecucion_id: str = None, caso_id: str = None,
            repeticion: int = None) -> dict:
    """Pide los parametros al LLM y devuelve la linea de registro v2.

    `guardar=False` deja la linea sin escribir, para que quien llama pueda
    anadirle el patron generado y guardar UNA sola linea con todo. Lo usa
    `pipeline.py`.

    `cliente=None` usa el cliente real de Anthropic. Se puede pasar otro con
    la misma forma, como `modelo_simulado.ClienteSimulado`, para probar sin red.
    """
    linea, _ = primer_intento(
        descripcion, medidas=medidas, cliente=cliente,
        configuracion=configuracion, ejecucion_id=ejecucion_id,
        caso_id=caso_id, repeticion=repeticion)
    if guardar:
        guardar_registro(linea, ruta_registro)
    return linea


def primer_intento(descripcion: str, medidas="mean_all.yaml", cliente=None,
                   configuracion: str = "v0", ejecucion_id: str = None,
                   caso_id: str = None, repeticion: int = None,
                   completa: bool = False, prenda: str = CAMISETA,
                   modelo: str = MODELO, automatica: bool = False):
    """Como `extraer()`, sin guardar, y devolviendo tambien el error.

    Devuelve `(linea, error)`: `error` es la excepcion de la llamada o de la
    validacion (o None). La necesita el bucle de correccion (`correccion.py`)
    para clasificar el fallo, que en la linea solo queda como texto.

    `completa=True` usa la ficha completa; `prenda`, la de esa prenda
    del catalogo; `automatica=True`, la completa sin curar (solo
    camiseta y pantalon). La version queda en la linea (`esquema`), y de
    ella la toman el reintento y la verificacion.
    """
    version = esquema_version(prenda, completa, automatica)
    prompt = prompt_de(version)
    linea = reg.nueva_linea(
        descripcion=descripcion, configuracion=configuracion, modelo=modelo,
        effort=EFFORT, max_tokens=MAX_TOKENS, prompts={"e3": prompt.name},
        medidas=medidas, ejecucion_id=ejecucion_id, caso_id=caso_id,
        repeticion=repeticion, esquema=version)
    error = _llamar(linea, [{"role": "user", "content": descripcion}], cliente)
    return linea, error


def reintentar(linea: dict, mensaje_error: str, cliente=None):
    """Segundo intento de E3 con el error de vuelta.

    Conversacion continuada: la descripcion, la respuesta anterior del modelo
    tal cual (su turno) y un mensaje con el error concreto
    (`prompts/v1_correccion_e3.txt`). Anade el intento a `linea` y devuelve el
    error del nuevo intento (o None), como `primer_intento`.
    """
    descripcion = linea["entrada"]["descripcion"]
    correccion = PROMPT_CORRECCION.read_text(encoding="utf-8").format(
        error=mensaje_error)
    anterior = linea["intentos"][-1]["salida_bruta"]
    if anterior:
        mensajes = [{"role": "user", "content": descripcion},
                    {"role": "assistant", "content": anterior},
                    {"role": "user", "content": correccion}]
    else:
        # Sin texto anterior no hay turno del modelo que reenviar (un turno
        # vacio no es valido): el error va en el mismo mensaje.
        mensajes = [{"role": "user", "content": descripcion + "\n\n" + correccion}]
    linea["prompts"]["correccion_e3"] = PROMPT_CORRECCION.name
    return _llamar(linea, mensajes, cliente)


def _llamar(linea: dict, mensajes: list, cliente):
    """Una llamada a E3: la anade a `linea` como intento y devuelve el error."""
    if cliente is None:
        cliente = proveedores.cliente_para(linea["modelo"]["pedido"])
    esquema = esquema_de_version(linea["esquema"])
    if por_prompt(linea["esquema"]):
        sistema = sistema_por_prompt(esquema, prompt_de(linea["esquema"]))
        salida = {"effort": EFFORT}
    else:
        sistema = PROMPT.read_text(encoding="utf-8")
        salida = {"effort": EFFORT, "format": formato_salida(esquema)}

    salida["effort"] = linea["modelo"]["effort"]
    inicio = time.perf_counter()
    try:
        respuesta = cliente.messages.create(
            model=linea["modelo"]["pedido"],
            max_tokens=linea["modelo"]["max_tokens"],
            output_config=salida,
            system=sistema,
            messages=mensajes,
        )
    except proveedores.ERRORES_API as e:
        # Sin respuesta no hay tokens ni salida en bruto que guardar.
        reg.anadir_intento(linea, etapa="e3", valido=False,
                           error=f"{type(e).__name__}: {e}",
                           latencia_s=time.perf_counter() - inicio)
        return e
    latencia = time.perf_counter() - inicio

    # Hay respuesta: texto, tokens y stop_reason se registran tambien si la
    # validacion falla (H5).
    texto = _texto(respuesta)
    parametros, error, excepcion = None, "Respuesta sin salida estructurada", None
    if texto is not None:
        try:
            json_texto = json_de(texto) if por_prompt(linea["esquema"]) else texto
            parametros = esquema.model_validate_json(json_texto).model_dump()
            error = None
        except ValidationError as e:
            error, excepcion = f"{type(e).__name__}: {e}", e
    reg.anadir_intento(
        linea, etapa="e3", valido=parametros is not None,
        parametros=parametros, error=error,
        salida_bruta=texto, stop_reason=respuesta.stop_reason,
        tokens_entrada=respuesta.usage.input_tokens,
        tokens_salida=respuesta.usage.output_tokens,
        modelo_real=respuesta.model, latencia_s=latencia)
    return excepcion


def _texto(respuesta):
    """El texto tal cual del primer bloque de texto de la respuesta.

    Comprobado en la primera llamada real: el JSON viene ahi.
    """
    for bloque in getattr(respuesta, "content", None) or []:
        if getattr(bloque, "type", None) == "text":
            return bloque.text
    return None


def guardar_registro(linea: dict, ruta: Path = REGISTRO) -> None:
    reg.guardar(linea, ruta)


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2

    descripcion = " ".join(sys.argv[1:])
    r = extraer(descripcion)

    intento = r["intentos"][-1]
    print(f'descripcion : "{descripcion}"')
    print(f"modelo      : {r['modelo']['real'] or r['modelo']['pedido']}  "
          f"(effort={r['modelo']['effort']})")
    print(f"valido      : {r['valido']}")
    if not r["valido"]:
        print(f"error       : {r.get('error')}")
        return 1

    print(f"tokens      : {intento['tokens_entrada']} entrada / "
          f"{intento['tokens_salida']} salida   coste: {r['coste_usd']:.4f} USD")
    print()
    print("--- Parametros (null = se queda el valor por defecto) ---")
    for k, v in r["parametros"].items():
        marca = "  (defecto)" if v is None else ""
        print(f"  {k:20s} {str(v):18s}{marca}")
    print()
    print(f"registrado en {REGISTRO.relative_to(RAIZ_REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
