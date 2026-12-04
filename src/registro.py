"""Linea de registro v2: una linea autosuficiente por pasada.

Este modulo solo **construye** la linea; no llama al LLM ni a PyGarment. Asi
el formato del registro es codigo determinista con tests, y quien ejecuta el
sistema (pipeline, evaluador) solo tiene que ir rellenandola.

Que resuelve frente al registro v1 (`extraer_parametros.py`):

  - **Identificadores** `ejecucion_id`, `caso_id` y `repeticion`, sin los que
    `metricas.py` no puede puntuar ni separar evaluaciones (H8).
  - **Un intento por llamada**, con su salida en bruto, para que un reintento
    no borre lo que paso en el primero (H5).
  - **Coste** de la pasada, sumado sobre todos sus intentos.

`valido` y `parametros` siguen en el nivel superior y con el mismo
significado (resultado final de la pasada): es lo que lee `metricas.py`.

**Datos personales.** De la imagen y del fichero de cuerpo solo se guarda el
nombre, nunca el contenido.

Uso (imprime una linea de ejemplo, no escribe nada):

    python src/registro.py
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

RAIZ_REPO = Path(__file__).resolve().parent.parent
REGISTRO = RAIZ_REPO / "data" / "registro_experimentos.jsonl"

REGISTRO_VERSION = 2
MODALIDADES = ("texto", "imagen")
VERIFICACIONES = ("arbol", "configuracion_prenda", "autointerseccion")

# USD por millon de tokens (entrada, salida), precios publicados.
# claude-opus-5 se queda: lo usan las lineas antiguas del registro.
# Haiku 5.5 (comparacion de modelos): precio para prompts de hasta
# 100.000 tokens (0.50 / 2.50 por encima; los del sistema no pasan de ~19.000).
PRECIOS = {
    "claude-opus-5": (5.00, 25.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    # OpenAI, precios publicados el 2026-11-18
    "gpt-6-luna": (0.10, 0.50),
    "gpt-6-sol": (2.00, 10.00),
    "gpt-6.2-sol": (2.00, 10.00),   # la version mas reciente de Sol en la cuenta
}
# Modelos locales de Ollama: sin coste por token. Su coste es el
# tiempo, que queda en la latencia de cada intento.
PREFIJO_LOCAL = "ollama/"


def precio(modelo: str):
    """(entrada, salida) en USD por millon de tokens, o None si no se sabe."""
    if modelo.startswith(PREFIJO_LOCAL):
        return (0.0, 0.0)
    return PRECIOS.get(modelo)


def modelo_conocido(modelo: str) -> str:
    """El modelo, si tiene precio (para `--modelo`); si no, error."""
    if precio(modelo) is None:
        raise ValueError(f"Sin precio para el modelo '{modelo}'.")
    return modelo


def nuevo_ejecucion_id(configuracion: str, momento: datetime = None) -> str:
    """Fecha-hora + configuracion, legible para escribirlo en --ejecucion."""
    momento = momento or datetime.now(timezone.utc)
    return f"{momento:%Y%m%dT%H%M}-{configuracion}"


def coste_usd(modelo: str, tokens_entrada: int, tokens_salida: int) -> float:
    if precio(modelo) is None:
        raise ValueError(f"Sin precio para el modelo '{modelo}'. "
                         "Anadelo a PRECIOS antes de registrar.")
    entrada, salida = precio(modelo)
    return (tokens_entrada * entrada + tokens_salida * salida) / 1_000_000


def _nombre(ruta):
    return None if ruta is None else Path(ruta).name


def nueva_linea(*, descripcion: str, configuracion: str, modelo: str,
                effort: str, max_tokens: int, prompts: dict,
                modalidad: str = "texto", imagen=None, medidas="mean_all",
                ejecucion_id: str = None, caso_id: str = None,
                repeticion: int = None, esquema: str = None,
                momento: datetime = None) -> dict:
    """Linea vacia de una pasada: aun sin intentos ni patron."""
    if modalidad not in MODALIDADES:
        raise ValueError(f"Modalidad '{modalidad}' no valida: {MODALIDADES}.")
    if modalidad == "imagen" and imagen is None:
        raise ValueError("Modalidad imagen sin imagen.")
    if caso_id is not None and (ejecucion_id is None or repeticion is None):
        raise ValueError("Una pasada de evaluacion (con caso_id) necesita "
                         "ejecucion_id y repeticion.")
    modelo_conocido(modelo)

    return {
        "registro_version": REGISTRO_VERSION,
        "momento": (momento or datetime.now(timezone.utc)).isoformat(),
        "ejecucion_id": ejecucion_id,
        "caso_id": caso_id,
        "repeticion": repeticion,
        "configuracion": configuracion,
        "modalidad": modalidad,
        "entrada": {"descripcion": descripcion, "imagen": _nombre(imagen)},
        "medidas": _nombre(medidas),
        "modelo": {"pedido": modelo, "real": None, "effort": effort,
                   "max_tokens": max_tokens},
        "prompts": dict(prompts),
        "esquema": esquema,
        "intentos": [],
        "verificaciones": dict.fromkeys(VERIFICACIONES),
        "valido": False,
        "parametros": None,
        "patron_generado": None,
        "patron": None,
        "error": None,
        "coste_usd": 0.0,
    }


def anadir_intento(linea: dict, *, etapa: str, valido: bool,
                   parametros: dict = None, error: str = None,
                   salida_bruta: str = None, stop_reason: str = None,
                   tokens_entrada: int = 0, tokens_salida: int = 0,
                   modelo_real: str = None, latencia_s: float = None) -> dict:
    """Anade una llamada al modelo. El ultimo intento es el resultado final.

    `latencia_s`: segundos de reloj de la llamada, de la peticion a
    la respuesta (o al error). Las lineas anteriores no la tienen."""
    n = 1 + sum(1 for i in linea["intentos"] if i["etapa"] == etapa)
    linea["intentos"].append({
        "etapa": etapa, "n": n, "stop_reason": stop_reason,
        "tokens_entrada": tokens_entrada, "tokens_salida": tokens_salida,
        "salida_bruta": salida_bruta, "valido": valido, "error": error,
        "parametros": parametros if valido else None,
        "latencia_s": None if latencia_s is None else round(latencia_s, 3),
    })
    if modelo_real is not None:
        linea["modelo"]["real"] = modelo_real

    linea["valido"] = valido
    linea["parametros"] = parametros if valido else None
    linea["error"] = None if valido else error
    linea["coste_usd"] = round(sum(
        coste_usd(linea["modelo"]["pedido"], i["tokens_entrada"],
                  i["tokens_salida"]) for i in linea["intentos"]), 6)
    return linea


def registrar_correccion(linea: dict, *, tipo: str, etapa, imputable: bool,
                         mensaje: str, reintento: bool) -> dict:
    """Anota un fallo que vio el bucle de correccion y que se hizo.

    `correcciones` solo existe en las pasadas con bucle: una linea sin el
    campo es una pasada sin correccion (v0). `tras_intento` es el numero de
    llamadas hechas cuando aparecio el fallo.
    """
    linea.setdefault("correcciones", []).append({
        "tras_intento": len(linea["intentos"]), "tipo": tipo, "etapa": etapa,
        "imputable_modelo": imputable, "mensaje": mensaje,
        "reintento": reintento,
    })
    return linea


def reiniciar_resultado(linea: dict) -> dict:
    """Borra verificaciones y patron antes de un reintento.

    La linea describe el resultado del ULTIMO intento; el fallo que motivo el
    reintento queda en `correcciones`. Sin esto, un reintento que da
    parametros invalidos dejaria el patron del intento anterior.
    """
    linea["verificaciones"] = dict.fromkeys(VERIFICACIONES)
    linea["patron_generado"] = None
    linea["patron"] = None
    return linea


def registrar_verificacion(linea: dict, nombre: str, resultado) -> dict:
    if nombre not in VERIFICACIONES:
        raise ValueError(f"Verificacion '{nombre}' desconocida: {VERIFICACIONES}.")
    linea["verificaciones"][nombre] = resultado
    return linea


def registrar_patron(linea: dict, *, generado: bool, ruta=None,
                     error: str = None) -> dict:
    linea["patron_generado"] = generado
    linea["patron"] = None if ruta is None else Path(ruta).as_posix()
    if not generado:
        linea["error"] = error
    return linea


def guardar(linea: dict, ruta: Path = REGISTRO) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with open(ruta, "a", encoding="utf-8") as f:
        f.write(json.dumps(linea, ensure_ascii=False) + "\n")


def _ejemplo() -> dict:
    """Pasada de evaluacion inventada, solo para ver la forma de la linea.

    Es de una configuracion con correccion (Fase 3): la v0 no reintenta, asi
    que una linea v0 nunca tiene dos intentos.
    """
    momento = datetime(2026, 10, 18, 10, 30, tzinfo=timezone.utc)
    linea = nueva_linea(
        descripcion="una camiseta entallada de manga corta con cuello redondo",
        configuracion="v0_correccion", modelo="claude-opus-5", effort="medium",
        max_tokens=2048, prompts={"e3": "v1_extraccion_parametros.txt"},
        ejecucion_id=nuevo_ejecucion_id("v0_correccion", momento), caso_id="E1",
        repeticion=1, momento=momento)
    anadir_intento(linea, etapa="e3", valido=False, tokens_entrada=2150,
                   tokens_salida=70, stop_reason="end_turn",
                   error="ValidationError: holgura 0.9 fuera de rango [1.0, 1.3]",
                   modelo_real="claude-opus-5")
    params = {"largo_cuerpo": None, "holgura": 1.02, "sin_mangas": None,
              "largo_manga": 0.3, "escote": "CircleNeckHalf",
              "profundidad_escote": None, "escote_trasero": None}
    anadir_intento(linea, etapa="e3", valido=True, parametros=params,
                   salida_bruta=json.dumps(params), tokens_entrada=2230,
                   tokens_salida=72, stop_reason="end_turn")
    registrar_patron(linea, generado=True,
                     ruta="data/salida/camiseta_20261018_103012")
    return linea


if __name__ == "__main__":
    print(json.dumps(_ejemplo(), ensure_ascii=False, indent=2))
    sys.exit(0)
