"""Configuracion "una sola llamada" para la comparacion K1.

En el sistema de dos etapas, E1 elige la prenda y despues E2 genera la ficha
con los parametros que esa prenda desbloquea: E3 solo ve esos. Aqui no hay
primer paso: cuando se escribe la ficha todavia no se sabe la prenda, asi que
el modelo recibe a la vez las tres piezas de E1 y los parametros de TODAS las
piezas (87: los 122 de default.yaml menos los 3 de `meta`, que son la
eleccion de las piezas, y los 32 de `left`, excluidos del catalogo).

Todo se genera con el mismo codigo que las dos etapas:

  - piezas: la ficha de E1 (`detectar_prenda.esquema_e1`);
  - parametros: cada parametro de GarmentCode una vez, con su nombre y su
    descripcion curados si lo estan en la camiseta o el pantalon (no
    comparten rutas) y, si no, los automaticos; tipo y rango, de default.yaml.

Como en E3 (mas de 16 campos con null), la ficha va en el prompt
(`prompts/v2_una_llamada.txt`), sin salida estructurada.

Lo que se mide despues es lo mismo que en dos etapas: `traducir` lleva la
respuesta a la ficha completa de la prenda elegida (por la ruta de cada
campo), y la pasada se puntua igual. Un parametro relleno que no esta en esa
ficha (el largo del pantalon en una camiseta) es un error con reintento:
en dos etapas no podria pasar, aqui se cuenta.

Limitacion declarada: los defectos que se describen son los de default.yaml
(la prenda no se conoce todavia) y las descripciones curadas hablan de la
camiseta o del pantalon aunque el campo lo use otra prenda (el top entallado
lee `shirt.length`).

La llamada (`llamar`, `reintentar`) va por prompt y se valida a mano,
como E3 con la ficha completa; la pasada entera (comprobaciones, correccion
con un reintento, verificacion) la encadena `pipeline.py --una`.

Uso (imprime lo que ve el modelo, sin llamarlo):

    python src/una_llamada.py
    python src/una_llamada.py --tokens     # cuenta tokens con la API (0 USD)
"""

import json
import sys
import time
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import anthropic
from dotenv import load_dotenv
from pydantic import (
    BaseModel, ConfigDict, Field, ValidationError, create_model,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import proveedores  # noqa: E402
import registro as reg  # noqa: E402
from catalogo import (  # noqa: E402
    PARTES, RAIZ_REPO, campos_curados, parametros,
)
from detectar_prenda import CAMPOS, esquema_e1, meta_de, opciones  # noqa: E402
from extraer_parametros import (  # noqa: E402
    EFFORT, MAX_TOKENS, MODELO, _texto, json_de,
)
from generar_esquema import (  # noqa: E402
    _modelo, nombre_automatico, prenda_de_meta, prendas, rutas, tiene_curada,
)

# v2: en la primera pasada real el modelo razono por escrito
# antes del JSON y gasto el reintento; la v2 pide solo el JSON al principio
# y al final. La v1 queda en el repo.
# v3: la misma frase que E1 v3 sobre el resumen de cada pieza
PROMPT_UNA = RAIZ_REPO / "prompts" / "v3_una_llamada.txt"
ESQUEMA_UNA_VERSION = "una-v2"   # la ficha de E1 con el resumen

_QUE = {"upper": "parte de arriba", "bottom": "parte de abajo",
        "wb": "cinturilla"}


@lru_cache(maxsize=1)
def _por_pieza() -> tuple:
    """`(campos, usados)`: los campos de la ficha unica, en orden de pieza
    (las de arriba, las de abajo, las cinturillas) y, dentro, de default.yaml;
    y {(parte, pieza): [nombres de los campos que lee]}."""
    curados = {}
    for prenda in prendas():
        if tiene_curada(prenda):
            for c in campos_curados(prenda):
                if c.ruta in curados and curados[c.ruta].nombre != c.nombre:
                    raise ValueError(f"{c.ruta}: curado con dos nombres")
                curados[c.ruta] = c
    campos, usados = {}, {}
    for parte in PARTES:
        for pieza in opciones(parte):
            usados[(parte, pieza)] = []
            for p in parametros(**{parte: pieza}):
                if p.ruta not in campos:
                    campos[p.ruta] = curados.get(p.ruta) or replace(
                        p, nombre=nombre_automatico(p.ruta))
                usados[(parte, pieza)].append(campos[p.ruta].nombre)
    nombres = [c.nombre for c in campos.values()]
    if len(set(nombres)) != len(nombres):
        raise ValueError("ficha de una sola llamada: nombres repetidos")
    return list(campos.values()), usados


def campos_una_llamada() -> list:
    """Los parametros de todas las piezas, cada uno una vez (87)."""
    return _por_pieza()[0]


def _descripcion_parametros() -> str:
    lineas = ["Los parametros de todas las piezas. Rellena solo los de las "
              "piezas que hayas elegido; cada pieza usa estos:"]
    for (parte, pieza), nombres in _por_pieza()[1].items():
        lineas.append(f"- {_QUE[parte]} {pieza}: {', '.join(nombres)}")
    return "\n".join(lineas)


@lru_cache(maxsize=1)
def esquema_una_llamada() -> type[BaseModel]:
    """La ficha de una sola llamada: `prenda` (las tres piezas de E1,
    obligatorias) y `parametros` (todos opcionales; null = el defecto)."""
    Parametros = _modelo("ParametrosTodasLasPiezas",
                         _descripcion_parametros(), campos_una_llamada())
    return create_model(
        "PrendaYParametros",
        __config__=ConfigDict(extra="forbid"),
        __doc__="La prenda descrita (sus piezas) y sus parametros de diseno.",
        prenda=(esquema_e1(), Field(description="Las piezas de la prenda.")),
        parametros=(Parametros, Field(
            description="Solo los parametros que la descripcion pide.")),
    )


def traducir(respuesta: dict) -> tuple:
    """La respuesta validada, llevada a la forma de las dos etapas.

    Devuelve `(piezas, prenda, parametros, fuera)`:

      - `piezas`: {upper, bottom, wb}, como `prenda_detectada` de E1;
      - `prenda`: la de esas piezas (`prenda_de_meta`: del catalogo o
        automatica), cuya ficha completa es la que usaria E3;
      - `parametros`: los campos de esa ficha, con sus nombres (todos, a None
        los no rellenos), tal como los devolveria E3;
      - `fuera`: nombres (de la ficha unica) rellenos que esa ficha no tiene.
        Si no esta vacia, es un error; quien llama decide el reintento.
    """
    piezas = meta_de(respuesta["prenda"])
    prenda = prenda_de_meta(piezas)
    ficha = {".".join(ruta): nombre
             for nombre, ruta in rutas(prenda, completa=True).items()}
    ruta_de = {c.nombre: c.ruta for c in campos_una_llamada()}
    params = {nombre: None for nombre in ficha.values()}
    fuera = []
    for nombre, valor in respuesta["parametros"].items():
        if valor is None:
            continue
        ruta = ruta_de[nombre]
        if ruta in ficha:
            params[ficha[ruta]] = valor
        else:
            fuera.append(nombre)
    return piezas, prenda, params, fuera


def sistema() -> str:
    """El prompt de sistema con la ficha dentro, como en E3."""
    ficha = json.dumps(esquema_una_llamada().model_json_schema(),
                       ensure_ascii=False, indent=2)
    return PROMPT_UNA.read_text(encoding="utf-8").replace("{esquema}", ficha)


# --------------------------------------------------------------------------
# La llamada
# --------------------------------------------------------------------------

ETAPA = "una"
PROMPT_CORRECCION_UNA = RAIZ_REPO / "prompts" / "v2_correccion_una.txt"


def mensaje_fuera(fuera: list) -> str:
    """Lo que lee el modelo en el reintento si relleno parametros de piezas
    que la prenda elegida no lleva."""
    return (f"La prenda que elegiste no usa estos parametros: "
            f"{', '.join(fuera)}. En tu nueva respuesta, dejalos fuera.")


def llamar(linea: dict, cliente=None):
    """La llamada unica: la anade a `linea` como intento (etapa `una`).

    Devuelve `(respuesta, error)`: `respuesta` es el dict validado
    ({prenda, parametros}) o None; `error`, la excepcion (o None), como E1.
    """
    linea["prompts"][ETAPA] = PROMPT_UNA.name
    return _llamar(linea, [{"role": "user",
                            "content": linea["entrada"]["descripcion"]}],
                   cliente)


def reintentar(linea: dict, mensaje_error: str, cliente=None):
    """Segundo intento con el error de vuelta, en la misma conversacion
    (`prompts/v2_correccion_una.txt`), como en E1 y E3."""
    descripcion = linea["entrada"]["descripcion"]
    correccion = PROMPT_CORRECCION_UNA.read_text(encoding="utf-8").format(
        error=mensaje_error)
    anterior = [i for i in linea["intentos"] if i["etapa"] == ETAPA][-1][
        "salida_bruta"]
    if anterior:
        mensajes = [{"role": "user", "content": descripcion},
                    {"role": "assistant", "content": anterior},
                    {"role": "user", "content": correccion}]
    else:
        # Sin texto anterior no hay turno del modelo que reenviar
        mensajes = [{"role": "user",
                     "content": descripcion + "\n\n" + correccion}]
    linea["prompts"]["correccion_una"] = PROMPT_CORRECCION_UNA.name
    return _llamar(linea, mensajes, cliente)


def _llamar(linea: dict, mensajes: list, cliente):
    """Una llamada: la anade a `linea` y devuelve `(respuesta, error)`."""
    if cliente is None:
        cliente = proveedores.cliente_para(linea["modelo"]["pedido"])
    esquema = esquema_una_llamada()
    inicio = time.perf_counter()
    try:
        # Sin `format`: la ficha va en el prompt
        respuesta = cliente.messages.create(
            model=linea["modelo"]["pedido"],
            max_tokens=linea["modelo"]["max_tokens"],
            output_config={"effort": linea["modelo"]["effort"]},
            system=sistema(), messages=mensajes)
    except proveedores.ERRORES_API as e:
        reg.anadir_intento(linea, etapa=ETAPA, valido=False,
                           error=f"{type(e).__name__}: {e}",
                           latencia_s=time.perf_counter() - inicio)
        return None, e
    latencia = time.perf_counter() - inicio

    texto = _texto(respuesta)
    validada, error, excepcion = None, "Respuesta sin texto", None
    if texto is not None:
        try:
            validada = esquema.model_validate_json(json_de(texto)).model_dump()
            error = None
        except ValidationError as e:
            error, excepcion = f"{type(e).__name__}: {e}", e
    reg.anadir_intento(
        linea, etapa=ETAPA, valido=validada is not None,
        parametros=validada, error=error, salida_bruta=texto,
        stop_reason=respuesta.stop_reason,
        tokens_entrada=respuesta.usage.input_tokens,
        tokens_salida=respuesta.usage.output_tokens,
        modelo_real=respuesta.model, latencia_s=latencia)
    return validada, excepcion


def _contar_tokens(texto_sistema: str) -> int:
    """Tokens de entrada de una peticion con este sistema y una descripcion
    corta, con el contador de la API (no llama al modelo, 0 USD)."""
    load_dotenv()
    return anthropic.Anthropic().messages.count_tokens(
        model=MODELO, system=texto_sistema,
        messages=[{"role": "user", "content": "una camiseta de manga larga"}],
    ).input_tokens


if __name__ == "__main__":
    texto = sistema()
    print(texto)
    print(f"\n--- Ficha {ESQUEMA_UNA_VERSION}: {len(CAMPOS)} piezas + "
          f"{len(campos_una_llamada())} parametros; prompt de "
          f"{len(texto)} caracteres ---")
    if "--tokens" in sys.argv[1:]:
        from extraer_parametros import PROMPT_JSON, sistema_por_prompt
        from generar_esquema import esquema_completo
        print(f"tokens de entrada, una sola llamada : {_contar_tokens(texto)}")
        # Referencia: E3 de la camiseta con la ficha completa (en el registro
        # unos 7.300 tokens de entrada)
        e3 = sistema_por_prompt(esquema_completo("camiseta"), PROMPT_JSON)
        print(f"tokens de entrada, E3 camiseta      : {_contar_tokens(e3)}")
