"""Calculo de las metricas v2. No llama al LLM.

Lee el conjunto de referencia (`data/entrada/ground_truth.yaml`) y las salidas
ya registradas (`data/registro_experimentos.jsonl`), y calcula las metricas.
Es codigo determinista y con tests: **repuntuar no cuesta dinero**, asi que si
cambia un intervalo del ground truth se vuelve a puntuar sobre las mismas
salidas sin volver a llamar al modelo.

Como se calcula
---------------

Primero se construye la **tabla de celdas** (`tabla_de_celdas`): una fila por
pasada y una columna por parametro, con el acierto de cada celda

    h[p, j] = 1  si la pasada es valida y su valor efectivo cae en A[c, j]

donde A[c, j], el conjunto admisible de la celda, se escribe en el ground truth
como `defecto`, un intervalo `[min, max]`, un valor exacto o, cuando hay varias
respuestas validas para un parametro de opciones, `{uno_de: [A, B, ...]}`.

mas, por fila, si la pasada es valida (v), si genero un patron apto (g) y si
su caso es de guarda. Una pasada invalida falla todas sus celdas. Cada metrica
es despues una funcion pequena que recorre esa tabla, con esta notacion:

    tpg     tasa de patron generado       media de g sobre todas las pasadas
    ap      acierto en lo pedido          h sobre las celdas de Ped_c   (principal)
    anp     acierto en lo no pedido       h sobre las celdas de NoPed_c
    cont    contencion                    `null` literal en NoPed_c, solo validas
    ac      acierto completo              g * todas las h, casos con contenido
    ti      tasa de invencion             1 - (g * todas las h), casos de guarda
    estab   estabilidad del veredicto     las R repeticiones, mismo h por celda
    coste   coste por pasada (USD)        media de coste_usd

Un caso es **de guarda** si no pide nada (todas sus celdas evaluables son
`defecto`): se deduce del ground truth, no se etiqueta a mano.

**Ficha completa (esquema camiseta-v3)**: la pasada lleva 38 campos.
Los 31 nuevos que el ground truth no menciona valen `defecto` (ground truth
v2). Para que la v3 siga siendo comparable con la v2, lo no pedido se parte en
dos: `anp` y `cont` miden solo los 7 campos de siempre, y `anp_nuevos` mide los
31 nuevos (si el modelo rellena lo que nadie pidio). AC, TI y la estabilidad
cuentan todas las celdas: con la v3 son mas exigentes que con la v2.

**Cualquier prenda**: los campos y sus defectos salen de la ficha de
cada pasada (su `esquema`) y del diseno base de su prenda, no de la camiseta
fija. "Los 7 de siempre" son los campos CURADOS de la prenda (descripcion
escrita a mano) y "los nuevos", los AUTOMATICOS de su ficha completa: en la
camiseta, los mismos 7 y 31 de antes. Las lineas sin `esquema` (Fase 2) son de
la ficha de 7 de la camiseta.

**Con E1 delante**: si las pasadas de un conjunto de
parametros son de una ejecucion `e1e3` (la prenda la detecto el sistema), la
prenda esperada es la del catalogo de ese conjunto (camiseta: `Shirt` solo;
pantalon: `Pants` con cinturilla recta), y otra prenda es prenda equivocada
(regla `estricta`). Hay ademas la regla
`amplia` (opcion b): vale la misma parte de arriba y de abajo con cualquier
cinturilla ("cualquier pantalon"); la pasada se traduce a la ficha de la
prenda esperada por la ruta de cada campo y el valor efectivo de un
campo a null es el defecto de SU prenda, que es el que recibe su patron. Se
dan las dos. Se dan tres lecturas: P(prenda correcta); de punta a
punta, con la prenda equivocada como fallo (criterio: quien pide una
camiseta y recibe un vestido no tiene lo que pidio); y los detalles solo en las
pasadas con la prenda correcta. `--final` junta las tres partes del conjunto
final (72 casos).

**Pantalon**: el conjunto de referencia se elige por la prenda de la
ejecucion (`GROUND_TRUTH_POR_PRENDA`), y la linea base usa la misma ficha que la
ejecucion con la que se compara (con la completa, los campos automaticos
tambien son celdas).

**Linea base trivial**: lo que sacaria un sistema que devolviera siempre
`null`, sin entender nada. Se calcula con las mismas funciones.

**Intervalo de confianza al 95 % por casos** (`intervalos`): las pasadas no
son independientes (son R repeticiones de cada caso), asi que se remuestrean
**casos** con reemplazo, B = 10 000 veces, se recalcula cada metrica en cada
muestra y se toman los percentiles 2,5 y 97,5. Semilla fija: el mismo registro
da siempre el mismo intervalo. Las muestras en las que una metrica no esta
definida (p. ej. ningun caso de guarda para TI) no cuentan para esa metrica.

**Diagnostico, no resultado**: la micro (todas las celdas juntas) y la
estabilidad por valor. Sirven para buscar donde falla el prompt; no se reportan
como metricas.

Uso:

    python src/metricas.py                    # la unica ejecucion, o la linea base
    python src/metricas.py --ejecucion <id>   # obligatorio si hay varias
    python src/metricas.py --comparar <id A> <id B>   # diferencia B - A por caso
    python src/metricas.py --correccion <id>  # K2: a la primera frente a tras
                                              # corregir, en la misma ejecucion
    python src/metricas.py --registro data/registro_simulado.jsonl
                                              # puntuar una pasada simulada
"""

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generar_esquema import (  # noqa: E402
    CAMISETA, ESQUEMA_VERSION, RUTAS, diseno_base, es_automatica,
    esquema_version, meta, prenda_de_version, rutas, rutas_de_version,
    tiene_curada,
)
from registro import VERIFICACIONES, coste_usd  # noqa: E402
from una_llamada import ETAPA as ETAPA_UNA, traducir  # noqa: E402

RAIZ_REPO = Path(__file__).resolve().parent.parent
GROUND_TRUTH = RAIZ_REPO / "data" / "entrada" / "ground_truth.yaml"
# Conjunto de referencia de parametros de cada prenda evaluada a fondo
GROUND_TRUTH_POR_PRENDA = {
    CAMISETA: GROUND_TRUTH,
    "pantalon": RAIZ_REPO / "data" / "entrada" / "ground_truth_pantalon.yaml",
}
REGISTRO = RAIZ_REPO / "data" / "registro_experimentos.jsonl"

NO_EVALUABLE = "indiferente"
POR_DEFECTO = "defecto"
UNO_DE = "uno_de"   # celda {uno_de: [A, B, ...]}: vale cualquiera de esas opciones

# Valor efectivo de una celda cuando la pasada no produjo parametros. Distinto
# de cualquier valor real, para que la estabilidad por valor lo vea como otra
# respuesta.
SIN_SALIDA = object()

# Intervalo de confianza.
REMUESTREOS = 10_000
SEMILLA = 0
NIVEL = 0.95

# Orden y nombre de las metricas en la salida.
METRICAS = {
    "tpg": "Tasa de patron generado",
    "ap": "Acierto en lo pedido",
    "anp": "Acierto en lo no pedido",
    "anp_nuevos": "No pedido, campos nuevos",
    "cont": "Contencion",
    "ac": "Acierto completo",
    "ti": "Tasa de invencion",
    "estab": "Estabilidad del veredicto",
    "coste": "Coste por pasada (USD)",
}


def cargar_ground_truth(ruta: Path = GROUND_TRUTH) -> dict:
    with open(ruta, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# Ficha completa de la camiseta: sus campos y su version
RUTAS_COMPLETA = rutas(CAMISETA, completa=True)
ESQUEMA_COMPLETO = esquema_version(CAMISETA, completa=True)


def ficha(registro: dict) -> tuple:
    """`(prenda, completa)` de la ficha con que se hizo la pasada.

    Sale de su `esquema`. Las lineas sin `esquema` (las primeras pasadas)
    son de la ficha de 7 de la camiseta. Una prenda sin curar solo tiene la
    ficha completa.
    """
    version = registro.get("esquema") or ESQUEMA_VERSION
    prenda = prenda_de_version(version)
    completa = (not tiene_curada(prenda)
                or version == esquema_version(prenda, completa=True)
                or es_automatica(version))     # sin curar: completa
    return prenda, completa


def a_nombres_curados(registro: dict) -> dict:
    """Una pasada con la ficha sin curar llevada a la ficha curada de
    su prenda, para puntuarla con el mismo conjunto de referencia: cada campo
    pasa por su ruta al nombre curado (mismos campos y mismos defectos; solo
    cambian nombres y descripciones). `esquema_sin_curar` guarda la version
    con que se hizo. Cualquier otra pasada, tal cual."""
    version = registro.get("esquema")
    if not version or not es_automatica(version):
        return registro
    prenda = prenda_de_version(version)
    curado_de = {r: n for n, r in rutas(prenda, completa=True).items()}
    params = registro.get("parametros")
    if params is not None:
        propias = rutas_de_version(version)
        params = {curado_de[propias[n]]: v for n, v in params.items()}
    return {**registro, "esquema": esquema_version(prenda, completa=True),
            "esquema_sin_curar": version, "parametros": params}


def _curados(prenda: str) -> frozenset:
    """Los campos curados de la prenda ("los 7 de siempre" en la camiseta)."""
    return frozenset(rutas(prenda)) if tiene_curada(prenda) else frozenset()


def defectos(espec: dict = None, prenda: str = CAMISETA) -> dict:
    """Valor por defecto de cada campo de la ficha completa de la prenda
    (incluye los curados), leido de su diseno base (el de la camiseta es
    igual a t-shirt.yaml, test_generar_esquema.py). Con `espec`, de ese arbol:
    los campos que no esten se omiten (los tests usan un arbol con solo los 7);
    si una pasada los necesita, `tabla_de_celdas` falla con KeyError."""
    if espec is None:
        espec = diseno_base(prenda)
    resultado = {}
    for campo, ruta in rutas(prenda, completa=True).items():
        nodo = espec
        for clave in ruta:
            nodo = nodo.get(clave) if isinstance(nodo, dict) else None
        if nodo is not None:
            resultado[campo] = nodo["v"]
    return resultado


def campos_nuevos(registro: dict) -> frozenset:
    """Los campos automaticos (no curados) de la ficha completa, si la pasada
    la uso; si no, ninguno. En la camiseta, los 31 nuevos."""
    prenda, completa = ficha(registro)
    if not completa:
        return frozenset()
    return frozenset(rutas(prenda, completa=True)) - _curados(prenda)


def esperado_de_la_pasada(esperado_caso: dict, registro: dict) -> dict:
    """Las celdas de una pasada. De los campos curados, los que lista el
    ground truth (como con la ficha de 7). Con la ficha completa, ademas los
    automaticos, `defecto` si el ground truth no los menciona. Lo que el
    ground truth diga de campos que la ficha no tiene se ignora."""
    curados = _curados(ficha(registro)[0])
    esperado = {j: e for j, e in esperado_caso.items() if j in curados}
    for j in sorted(campos_nuevos(registro)):
        esperado[j] = esperado_caso.get(j, POR_DEFECTO)
    return esperado


def valor_efectivo(valor, defecto):
    """`null` significa 'se queda el defecto': es ese valor el que hace patron."""
    return defecto if valor is None else valor


def acierta(esperado, efectivo, defecto) -> bool:
    """Si el valor efectivo cae en el conjunto admisible del ground truth."""
    if esperado == POR_DEFECTO:
        return efectivo == defecto
    if isinstance(esperado, dict):          # {uno_de: [opciones validas]}
        return efectivo in esperado[UNO_DE]
    if isinstance(esperado, list):          # intervalo [min, max]
        minimo, maximo = esperado
        return isinstance(efectivo, (int, float)) and minimo <= efectivo <= maximo
    return efectivo == esperado             # valor exacto (opcion o booleano)


def parametros_validos(registro: dict):
    """Los parametros de una pasada, o None si la pasada es invalida.

    Invalida = el registro dice `valido: false` (asi lo escribe
    extraer_parametros.py al fallar) o no trae parametros. Una invalida no es
    "todo null": no produjo ningun patron.
    """
    if registro.get("valido") is False:
        return None
    return registro.get("parametros")


def patron_apto(registro: dict) -> bool:
    """g: hay patron y pasa todas las verificaciones.

    Patron generado, arbol sin errores, comprobaciones de GarmentCode sin
    errores y sin autointerseccion. Una linea sin verificaciones registradas
    (p. ej. del registro v1) no cuenta como patron apto.
    """
    if registro.get("patron_generado") is not True:
        return False
    v = registro.get("verificaciones") or {}
    return (v.get("arbol") == [] and v.get("configuracion_prenda") == []
            and v.get("autointerseccion") is False)


def a_la_primera(registro: dict) -> dict:
    """La pasada como habria quedado sin el bucle de correccion (K2).

    "A la primera" y "tras corregir" se reportan por separado, y salen
    de la MISMA ejecucion. Si no hubo reintento, el primer intento es el
    resultado final y la linea se devuelve tal cual. Si lo hubo, el primer
    intento fallo (eso lo motivo) y se reconstruye con lo que quedo en el
    registro:

      - fallo la validacion: pasada invalida, con lo que diga el intento 1;
      - fallo una verificacion posterior (autointerseccion, largo): parametros
        validos del intento 1, pero sin patron apto;
      - coste: solo el de la primera llamada.

    Pasadas con E1: el primer intento es de E1, no de E3.
      - si reintento E1, su primera prenda era imposible o no valida: sin
        reintento la pasada se habria parado ahi (invalida, sin E3); coste,
        el de esa llamada;
      - si reintento E3, como arriba con el primer intento de E3; coste, el
        de E1 mas esa llamada.

    Una sola llamada (K1): el primer intento de la llamada unica,
    ver `_a_la_primera_una`.

    No escribe nada: devuelve una copia.
    """
    correcciones = registro.get("correcciones") or []
    if not any(c["reintento"] for c in correcciones):
        return registro
    intentos = registro["intentos"]
    if any(i["etapa"] == ETAPA_UNA for i in intentos):
        return _a_la_primera_una(registro, correcciones)
    e1 = [i for i in intentos if i["etapa"] == "e1"]
    reintento_e1 = any(c["reintento"] and c["etapa"] == "e1"
                       for c in correcciones)
    linea = dict(registro)
    if reintento_e1:
        primero, pagados = e1[0], [e1[0]]
        linea.update(intentos=[primero], valido=False, parametros=None)
    else:
        primero = next(i for i in intentos if i["etapa"] == "e3")
        pagados = e1 + [primero]
        linea.update(intentos=pagados, valido=primero["valido"],
                     parametros=(primero["parametros"] if primero["valido"]
                                 else None))
    linea.update(
        verificaciones=dict.fromkeys(VERIFICACIONES),
        patron_generado=False, patron=None,
        error=correcciones[0]["mensaje"],
        coste_usd=sum(coste_usd(registro["modelo"]["pedido"],
                                i["tokens_entrada"], i["tokens_salida"])
                      for i in pagados))
    return linea


def _a_la_primera_una(registro: dict, correcciones: list) -> dict:
    """"A la primera" de una pasada de una sola llamada que reintento.

    El primer intento fallo (eso motivo el reintento). Se reconstruye con su
    respuesta, traducida como en la pasada (`una_llamada.traducir`), y la
    comprobacion que fallo (`comprobacion` de la primera correccion):

      - `respuesta`: no valido; sin prenda;
      - `piezas` o `campos`: la prenda de esa respuesta, pero la pasada no
        valida (asi queda tambien la pasada final si falla ahi);
      - `verificacion`: la prenda y los parametros de esa respuesta, validos,
        sin patron apto (como E3 cuando falla una verificacion).

    Coste: solo el de la primera llamada.
    """
    primero = registro["intentos"][0]
    linea = dict(registro)
    linea.update(intentos=[primero], valido=False, parametros=None,
                 prenda_detectada=None, esquema=None)
    if primero["valido"]:
        piezas, prenda, params, _ = traducir(primero["parametros"])
        linea.update(prenda_detectada=piezas,
                     esquema=esquema_version(prenda, completa=True))
        if correcciones[0].get("comprobacion") == "verificacion":
            linea.update(valido=True, parametros=params)
    linea.update(
        verificaciones=dict.fromkeys(VERIFICACIONES),
        patron_generado=False, patron=None,
        error=correcciones[0]["mensaje"],
        coste_usd=coste_usd(registro["modelo"]["pedido"],
                            primero["tokens_entrada"], primero["tokens_salida"]))
    return linea


def es_guarda(esperado_caso: dict) -> bool:
    """Caso de guarda: no pide nada, todas sus celdas evaluables son `defecto`."""
    return all(e == POR_DEFECTO for e in esperado_caso.values()
               if e != NO_EVALUABLE)


# --------------------------------------------------------------------------
# Tabla de celdas
# --------------------------------------------------------------------------

@dataclass
class Fila:
    """Una pasada en la tabla de celdas."""
    caso_id: str
    guarda: bool
    valida: bool                      # v_p
    apta: bool                        # g_p
    h: dict                           # campo evaluable -> acierto de la celda
    pedidas: frozenset                # Ped_c (el resto de h es NoPed_c)
    nuevas: frozenset = frozenset()   # campos de la ficha completa
    literal: dict = None              # salida tal cual (None si invalida)
    efectivos: dict = field(default_factory=dict)   # solo para diagnostico
    coste: float = 0.0

    @property
    def no_pedidas(self):
        """No pedidas de los 7 campos de siempre (ANP y Cont)."""
        return [j for j in self.h if j not in self.pedidas | self.nuevas]

    @property
    def no_pedidas_nuevas(self):
        """No pedidas de los campos nuevos de la ficha completa."""
        return [j for j in self.h if j in self.nuevas - self.pedidas]


def tabla_de_celdas(ground_truth: dict, registros: list, espec: dict = None) -> list:
    """Una `Fila` por pasada de evaluacion. Ignora lo que no es del ground truth.

    Si las pasadas son de varias ejecuciones, error: mezclarlas daria un numero
    que no es de ninguna (H2). Se filtra antes con `filtrar_ejecucion`.
    """
    casos = {c["id"]: c["esperado"] for c in ground_truth["casos"]}
    propias = [a_nombres_curados(r) for r in registros
               if r.get("caso_id") in casos]

    ids = {r.get("ejecucion_id") for r in propias}
    if len(ids) > 1:
        raise ValueError("Pasadas de varias ejecuciones mezcladas: "
                         f"{_lista_ids(ids)}. Filtra una con filtrar_ejecucion().")
    fichas = {campos_nuevos(r) for r in propias}
    if len(fichas) > 1:
        raise ValueError("Pasadas con la ficha de 7 campos y con la completa "
                         "mezcladas en la misma ejecucion.")
    prendas = {ficha(r)[0] for r in propias}
    if len(prendas) > 1:
        raise ValueError(f"Pasadas de varias prendas mezcladas: "
                         f"{sorted(prendas)}.")
    defs = defectos(espec, next(iter(prendas), CAMISETA))

    tabla = []
    for r in propias:
        esperado = esperado_de_la_pasada(casos[r["caso_id"]], r)
        params = parametros_validos(r)
        evaluables = {j: e for j, e in esperado.items() if e != NO_EVALUABLE}
        if params is None:
            h = dict.fromkeys(evaluables, False)
            efectivos = dict.fromkeys(evaluables, SIN_SALIDA)
        else:
            # Regla amplia: un null deja el defecto de SU prenda
            propios = r.get("_defectos") or {}
            efectivos = {j: valor_efectivo(params.get(j),
                                           propios.get(j, defs[j]))
                         for j in evaluables}
            h = {j: acierta(e, efectivos[j], defs[j]) for j, e in evaluables.items()}
        tabla.append(Fila(
            caso_id=r["caso_id"], guarda=es_guarda(esperado),
            valida=params is not None, apta=patron_apto(r), h=h,
            pedidas=frozenset(j for j, e in evaluables.items() if e != POR_DEFECTO),
            nuevas=campos_nuevos(r) & frozenset(evaluables),
            literal=params, efectivos=efectivos,
            coste=r.get("coste_usd") or 0.0))
    return tabla


# --------------------------------------------------------------------------
# Las metricas. Cada una devuelve None si no hay nada que medir.
# --------------------------------------------------------------------------

def _division(numerador, denominador):
    return numerador / denominador if denominador else None


def tasa_patron_generado(tabla: list):
    return _division(sum(f.apta for f in tabla), len(tabla))


def acierto_pedido(tabla: list):
    celdas = [f.h[j] for f in tabla for j in f.pedidas]
    return _division(sum(celdas), len(celdas))


def acierto_no_pedido(tabla: list):
    celdas = [f.h[j] for f in tabla for j in f.no_pedidas]
    return _division(sum(celdas), len(celdas))


def acierto_no_pedido_nuevos(tabla: list):
    """Como ANP, en los campos nuevos de la ficha completa. Sin ellos, None."""
    celdas = [f.h[j] for f in tabla for j in f.no_pedidas_nuevas]
    return _division(sum(celdas), len(celdas))


def contencion(tabla: list):
    """Solo pasadas validas: si no hubo salida, no hay contencion que medir."""
    celdas = [f.literal.get(j) is None for f in tabla if f.valida
              for j in f.no_pedidas]
    return _division(sum(celdas), len(celdas))


def _completa(f: Fila) -> bool:
    return f.apta and all(f.h.values())


def acierto_completo(tabla: list):
    filas = [f for f in tabla if not f.guarda]
    return _division(sum(_completa(f) for f in filas), len(filas))


def tasa_invencion(tabla: list):
    filas = [f for f in tabla if f.guarda]
    aciertos = _division(sum(_completa(f) for f in filas), len(filas))
    return None if aciertos is None else 1 - aciertos


def _por_caso(tabla: list) -> dict:
    grupos = defaultdict(list)
    for f in tabla:
        grupos[f.caso_id].append(f)
    return grupos


def estabilidad_veredicto(tabla: list):
    """Por caso y celda: todas las repeticiones aciertan, o todas fallan."""
    celdas = [len({f.h[j] for f in filas}) == 1
              for filas in _por_caso(tabla).values() for j in filas[0].h]
    return _division(sum(celdas), len(celdas))


def coste_por_pasada(tabla: list):
    return _division(sum(f.coste for f in tabla), len(tabla))


CALCULO = {
    "tpg": tasa_patron_generado,
    "ap": acierto_pedido,
    "anp": acierto_no_pedido,
    "anp_nuevos": acierto_no_pedido_nuevos,
    "cont": contencion,
    "ac": acierto_completo,
    "ti": tasa_invencion,
    "estab": estabilidad_veredicto,
    "coste": coste_por_pasada,
}


# --------------------------------------------------------------------------
# Intervalo de confianza por casos
# --------------------------------------------------------------------------

def intervalos(tabla: list, remuestreos: int = REMUESTREOS,
               semilla: int = SEMILLA, nivel: float = NIVEL) -> dict:
    """Intervalo de confianza de cada metrica, remuestreando casos.

    Devuelve {metrica: (inferior, superior)}, o None si la metrica no esta
    definida en ninguna muestra. Un caso que sale dos veces en una muestra
    cuenta como dos casos (se renombra), tambien para la estabilidad.
    """
    grupos = _por_caso(tabla)
    casos = sorted(grupos)
    if not casos:
        return dict.fromkeys(METRICAS)

    rng = np.random.default_rng(semilla)
    valores = {clave: [] for clave in METRICAS}
    for _ in range(remuestreos):
        muestra = []
        for k, i in enumerate(rng.integers(0, len(casos), size=len(casos))):
            muestra += [replace(f, caso_id=f"{casos[i]}#{k}")
                        for f in grupos[casos[i]]]
        for clave in METRICAS:
            v = CALCULO[clave](muestra)
            if v is not None:
                valores[clave].append(v)

    cola = 100 * (1 - nivel) / 2
    return {clave: (float(np.percentile(v, cola)),
                    float(np.percentile(v, 100 - cola))) if v else None
            for clave, v in valores.items()}


def comparar(tabla_a: list, tabla_b: list, remuestreos: int = REMUESTREOS,
             semilla: int = SEMILLA, nivel: float = NIVEL) -> dict:
    """Diferencia B - A de cada metrica, emparejada por caso.

    Las dos ejecuciones deben cubrir los mismos casos. El *bootstrap* remuestrea
    casos y usa la MISMA muestra de casos en A y en B: asi la variacion entre
    casos (unos son mas faciles que otros) no se confunde con la diferencia
    entre configuraciones. Devuelve {metrica: {a, b, diferencia, ic}}.
    """
    grupos_a, grupos_b = _por_caso(tabla_a), _por_caso(tabla_b)
    if set(grupos_a) != set(grupos_b):
        raise ValueError(f"Las ejecuciones no cubren los mismos casos: "
                         f"{sorted(grupos_a)} frente a {sorted(grupos_b)}.")
    casos = sorted(grupos_a)

    def resta(b, a):
        return None if a is None or b is None else b - a

    resultado = {}
    for clave in METRICAS:
        a, b = CALCULO[clave](tabla_a), CALCULO[clave](tabla_b)
        resultado[clave] = {"a": a, "b": b, "diferencia": resta(b, a), "ic": None}
    if not casos:
        return resultado

    rng = np.random.default_rng(semilla)
    valores = {clave: [] for clave in METRICAS}
    for _ in range(remuestreos):
        indices = rng.integers(0, len(casos), size=len(casos))
        muestra_a, muestra_b = [], []
        for k, i in enumerate(indices):
            muestra_a += [replace(f, caso_id=f"{casos[i]}#{k}") for f in grupos_a[casos[i]]]
            muestra_b += [replace(f, caso_id=f"{casos[i]}#{k}") for f in grupos_b[casos[i]]]
        for clave in METRICAS:
            d = resta(CALCULO[clave](muestra_b), CALCULO[clave](muestra_a))
            if d is not None:
                valores[clave].append(d)

    cola = 100 * (1 - nivel) / 2
    for clave, v in valores.items():
        if v:
            resultado[clave]["ic"] = (float(np.percentile(v, cola)),
                                      float(np.percentile(v, 100 - cola)))
    return resultado


# --------------------------------------------------------------------------
# Diagnostico (no son resultados)
# --------------------------------------------------------------------------

def micro(tabla: list):
    """La m1_micro: todas las celdas evaluables juntas."""
    celdas = [v for f in tabla for v in f.h.values()]
    return _division(sum(celdas), len(celdas))


def estabilidad_valor(tabla: list):
    """La estabilidad: mismo valor efectivo en todas las repeticiones."""
    celdas = [len({f.efectivos[j] for f in filas}) == 1
              for filas in _por_caso(tabla).values() for j in filas[0].h]
    return _division(sum(celdas), len(celdas))


def rellenados_sin_pedir(tabla: list) -> dict:
    """Campos nuevos (ficha completa) que el modelo relleno sin que se le
    pidiera: {campo: pasadas con un valor no null}. Solo pasadas validas."""
    cuenta = defaultdict(int)
    for f in tabla:
        if f.valida:
            for j in f.no_pedidas_nuevas:
                if f.literal.get(j) is not None:
                    cuenta[j] += 1
    return dict(sorted(cuenta.items()))


def valores_indiferentes(ground_truth: dict, tabla: list) -> dict:
    """Que puso el modelo en las celdas `indiferente` (no puntuan), p. ej.
    shirt_flare en C1 y S2 (ground truth v2): {"C1.shirt_flare": [valores]}."""
    casos = {c["id"]: c["esperado"] for c in ground_truth["casos"]}
    valores = defaultdict(list)
    for f in tabla:
        if not f.valida:
            continue
        for j, e in casos[f.caso_id].items():
            if e == NO_EVALUABLE and j in f.literal:
                valores[f"{f.caso_id}.{j}"].append(f.literal[j])
    return dict(sorted(valores.items()))


# --------------------------------------------------------------------------
# Evaluacion completa
# --------------------------------------------------------------------------

def evaluar(ground_truth: dict, registros: list, espec: dict = None,
            remuestreos: int = 0) -> dict:
    """Todas las metricas de una ejecucion. `registros` son lineas del JSONL.

    Con `remuestreos > 0` anade el intervalo de confianza por casos.
    """
    tabla = tabla_de_celdas(ground_truth, registros, espec)
    detalle = {}
    for caso_id, filas in _por_caso(tabla).items():
        detalle[caso_id] = {
            "pasadas": len(filas),
            "guarda": filas[0].guarda,
            "aciertos_completos": sum(_completa(f) for f in filas),
            "celdas_fallidas": sorted({j for f in filas for j, ok in f.h.items()
                                       if not ok}),
        }
    return {
        "resultado": {clave: CALCULO[clave](tabla) for clave in METRICAS},
        "diagnostico": {"micro": micro(tabla),
                        "estabilidad_valor": estabilidad_valor(tabla),
                        "rellenados_sin_pedir": rellenados_sin_pedir(tabla),
                        "indiferentes": valores_indiferentes(ground_truth,
                                                             tabla)},
        "pasadas": len(tabla),
        "pasadas_invalidas": sum(not f.valida for f in tabla),
        "detalle": detalle,
        "intervalos": intervalos(tabla, remuestreos) if remuestreos else None,
    }


def linea_base_todo_null(ground_truth: dict, espec: dict = None,
                         esquema: str = None) -> dict:
    """Que sacaria un sistema que devolviera siempre `null`, sin entender nada.

    Mismas formulas, con todo `null`, pasada valida y patron apto (v = g = 1).
    `esquema`: la ficha que se simula, la misma que la ejecucion con
    la que se compara; sin el, la de 7 de la camiseta (como antes).
    """
    prenda, completa = ficha({"esquema": esquema})
    if esquema and es_automatica(esquema):
        # Todo null es la misma respuesta con la ficha sin curar
        esquema = esquema_version(prenda, completa=True)
    registros = [{"caso_id": c["id"], "valido": True, "esquema": esquema,
                  "parametros": dict.fromkeys(rutas(prenda, completa)),
                  "patron_generado": True, "coste_usd": 0.0,
                  "verificaciones": {"arbol": [], "configuracion_prenda": [],
                                     "autointerseccion": False}}
                 for c in ground_truth["casos"]]
    return evaluar(ground_truth, registros, espec)


# --------------------------------------------------------------------------
# Ejecuciones y registro
# --------------------------------------------------------------------------

def _lista_ids(ids) -> str:
    return ", ".join(sorted("(sin ejecucion_id)" if i is None else str(i)
                            for i in ids))


def filtrar_ejecucion(registros: list, ejecucion_id: str) -> list:
    """Solo las pasadas de evaluacion (con caso_id) de una ejecucion."""
    return [r for r in registros
            if r.get("caso_id") and r.get("ejecucion_id") == ejecucion_id]


def elegir_ejecucion(registros: list, pedida: str = None):
    """Que ejecucion puntuar. Nunca elige en silencio entre varias.

    Sin ninguna en el registro devuelve None (se imprime solo la linea base).
    Con una sola, esa. Con varias, hay que pedirla: si no, error con la lista.
    """
    ids = {r["ejecucion_id"] for r in registros
           if r.get("caso_id") and r.get("ejecucion_id")}
    if pedida is not None:
        if pedida not in ids:
            raise ValueError(f"No hay ninguna ejecucion '{pedida}' en el registro. "
                             f"Disponibles: {_lista_ids(ids) or 'ninguna'}.")
        return pedida
    if len(ids) > 1:
        raise ValueError(f"Hay varias ejecuciones en el registro: {_lista_ids(ids)}. "
                         "Elige una con --ejecucion <id>.")
    return next(iter(ids), None)


def ground_truth_de(registros: list) -> dict:
    """El conjunto de referencia de la prenda de unas pasadas. Sin
    pasadas, el de la camiseta. Una prenda sin conjunto es un error."""
    prendas = {ficha(r)[0] for r in registros}
    if len(prendas) > 1:
        raise ValueError(f"Pasadas de varias prendas mezcladas: "
                         f"{sorted(prendas)}.")
    prenda = next(iter(prendas), CAMISETA)
    if prenda not in GROUND_TRUTH_POR_PRENDA:
        raise ValueError(f"La prenda '{prenda}' no tiene conjunto de "
                         f"referencia de parametros (D-016: solo "
                         f"{sorted(GROUND_TRUTH_POR_PRENDA)}).")
    return cargar_ground_truth(GROUND_TRUTH_POR_PRENDA[prenda])


def leer_registros(ruta: Path = REGISTRO) -> list:
    if not ruta.exists():
        return []
    with open(ruta, "r", encoding="utf-8") as f:
        return [json.loads(linea) for linea in f if linea.strip()]


# --------------------------------------------------------------------------
# Salida
# --------------------------------------------------------------------------

def _formato(clave, valor):
    if valor is None:
        return "   --  "
    return f"{valor:7.4f}" if clave == "coste" else f"{valor:7.1%}"


def _formato_ic(clave, ic):
    if ic is None:
        return "--"
    a, b = (_formato(clave, x).strip() for x in ic)
    return f"[{a}, {b}]"


def _tabla(columnas: dict, ic: dict = None) -> None:
    """columnas: titulo -> resultado de evaluar(). `ic`: intervalos de la
    primera columna, que se imprimen a su derecha."""
    titulos = list(columnas)
    cabecera = f"{'metrica':28s}{titulos[0]:>12s}"
    if ic is not None:
        cabecera += f"{'IC 95 %':>20s}"
    cabecera += "".join(f"{t:>12s}" for t in titulos[1:])
    print(cabecera)
    print("-" * len(cabecera))
    for clave, nombre in METRICAS.items():
        valor = columnas[titulos[0]]["resultado"][clave]
        fila = f"{nombre:28s}{_formato(clave, valor):>12s}"
        if ic is not None:
            fila += f"{_formato_ic(clave, ic[clave]):>20s}"
        fila += "".join(f"{_formato(clave, columnas[t]['resultado'][clave]):>12s}"
                        for t in titulos[1:])
        print(fila)


def _formato_diferencia(clave, valor):
    if valor is None:
        return "--"
    if clave == "coste":
        return f"{valor:+.4f}"
    return f"{100 * valor:+.1f} pp"


def _imprimir_comparacion(gt: dict, todos: list, id_a: str, id_b: str) -> int:
    """Tabla A | B | B - A | IC 95 % de la diferencia (emparejada por caso)."""
    for ejecucion in (id_a, id_b):
        try:
            elegir_ejecucion(todos, ejecucion)
        except ValueError as e:
            print(f"ERROR: {e}")
            return 2
    try:
        regs_a = de_punta_a_punta(filtrar_ejecucion(todos, id_a))
        regs_b = de_punta_a_punta(filtrar_ejecucion(todos, id_b))
        tabla_a = tabla_de_celdas(gt, regs_a)
        tabla_b = tabla_de_celdas(gt, regs_b)
        r = comparar(tabla_a, tabla_b)
    except ValueError as e:
        print(f"ERROR: {e}")
        return 2

    for nombre, ejecucion, tabla, regs in (("A", id_a, tabla_a, regs_a),
                                           ("B", id_b, tabla_b, regs_b)):
        nota = ("; con deteccion: prenda equivocada = fallo"
                if con_e1(filtrar_ejecucion(todos, ejecucion)) else "")
        print(f"{nombre}: {ejecucion}  ({len(tabla)} pasadas{nota})")
    print(f"Diferencia B - A emparejada por caso: bootstrap, {REMUESTREOS} "
          f"remuestreos, semilla {SEMILLA} (pp = puntos porcentuales)\n")
    cabecera = (f"{'metrica':28s}{'A':>10s}{'B':>10s}{'B - A':>12s}"
                f"{'IC 95 % de B - A':>24s}")
    print(cabecera)
    print("-" * len(cabecera))
    for clave, nombre in METRICAS.items():
        c = r[clave]
        ic = ("--" if c["ic"] is None else
              f"[{_formato_diferencia(clave, c['ic'][0])}, "
              f"{_formato_diferencia(clave, c['ic'][1])}]")
        print(f"{nombre:28s}{_formato(clave, c['a']):>10s}"
              f"{_formato(clave, c['b']):>10s}"
              f"{_formato_diferencia(clave, c['diferencia']):>12s}{ic:>24s}")
    return 0


def resumen_correccion(registros: list) -> dict:
    """Cuantas pasadas reintentaron y que paso. Registros de UNA ejecucion."""
    con_reintento = [r for r in registros
                     if any(c["reintento"] for c in r.get("correcciones") or [])]
    fallos = defaultdict(int)
    for r in registros:
        for c in r.get("correcciones") or []:
            fallos[(c["tipo"], c["reintento"])] += 1
    return {
        "pasadas": len(registros),
        "con_reintento": len(con_reintento),
        "corregidas": sum(patron_apto(r) for r in con_reintento),
        "fallos": dict(fallos),
    }


def _imprimir_correccion(gt: dict, todos: list, ejecucion: str) -> int:
    """K2: a la primera frente a tras corregir, de la misma ejecucion."""
    try:
        elegir_ejecucion(todos, ejecucion)
    except ValueError as e:
        print(f"ERROR: {e}")
        return 2
    registros = filtrar_ejecucion(todos, ejecucion)
    if not registros or any("correcciones" not in r for r in registros):
        print(f"ERROR: la ejecucion {ejecucion} no lleva bucle de correccion "
              "(sin el campo 'correcciones'; p. ej. una v0).")
        return 2

    # Con deteccion, como en --comparar: prenda equivocada = fallo, puntuada
    # con la ficha del conjunto (antes se paraba con "fichas mezcladas" si E1
    # elegia otra prenda; sin deteccion no cambia nada)
    r = comparar(
        tabla_de_celdas(gt, de_punta_a_punta([a_la_primera(x)
                                              for x in registros])),
        tabla_de_celdas(gt, de_punta_a_punta(registros)))
    s = resumen_correccion(registros)

    print(f"Ejecucion: {ejecucion}  ({s['pasadas']} pasadas)")
    print(f"Pasadas con reintento: {s['con_reintento']}  "
          f"(con patron apto tras corregir: {s['corregidas']})")
    for (tipo, reintento), n in sorted(s["fallos"].items()):
        accion = "con reintento" if reintento else "sin reintento"
        print(f"  fallo {tipo:18s} {accion:15s} {n}")
    print(f"\nDiferencia tras corregir - a la primera, emparejada por caso: "
          f"bootstrap, {REMUESTREOS} remuestreos, semilla {SEMILLA} "
          f"(pp = puntos porcentuales)\n")
    cabecera = (f"{'metrica':28s}{'a la primera':>14s}{'tras corregir':>15s}"
                f"{'diferencia':>12s}{'IC 95 %':>24s}")
    print(cabecera)
    print("-" * len(cabecera))
    for clave, nombre in METRICAS.items():
        c = r[clave]
        ic = ("--" if c["ic"] is None else
              f"[{_formato_diferencia(clave, c['ic'][0])}, "
              f"{_formato_diferencia(clave, c['ic'][1])}]")
        print(f"{nombre:28s}{_formato(clave, c['a']):>14s}"
              f"{_formato(clave, c['b']):>15s}"
              f"{_formato_diferencia(clave, c['diferencia']):>12s}{ic:>24s}")
    return 0


# --------------------------------------------------------------------------
# Conjuntos de parametros con E1 delante
# --------------------------------------------------------------------------

def con_e1(registros: list) -> bool:
    """Si las pasadas son de una ejecucion en la que E1 detecto la prenda."""
    return any("prenda_detectada" in r for r in registros)


def prenda_del_conjunto(registros: list) -> str:
    """La prenda del conjunto de parametros al que pertenecen todos los casos."""
    ids = {r.get("caso_id") for r in registros}
    for prenda, ruta in GROUND_TRUTH_POR_PRENDA.items():
        if ids and ids <= {c["id"] for c in cargar_ground_truth(ruta)["casos"]}:
            return prenda
    raise ValueError(f"Los casos {sorted(map(str, ids))} no son de un unico "
                     f"conjunto de parametros.")


ESTRICTA, AMPLIA = "estricta", "amplia"
REGLAS = (ESTRICTA, AMPLIA)


def prenda_correcta(registro: dict, prenda: str, regla: str = ESTRICTA) -> bool:
    """Opcion a (`estricta`): correcta solo la combinacion del
    catalogo. Opcion b (`amplia`): la misma parte de arriba y de abajo,
    con cualquier cinturilla."""
    detectada = registro.get("prenda_detectada")
    if regla == ESTRICTA or not detectada:
        return detectada == meta(prenda)
    esperada = meta(prenda)
    return all(detectada.get(p) == esperada[p] for p in ("upper", "bottom"))


def a_la_ficha_de(registro: dict, prenda: str) -> dict:
    """La pasada con otra cinturilla, llevada a la ficha de la prenda esperada
    (regla `amplia`). Cada campo pasa por su ruta (los nombres pueden
    ser los de antes de curarlos); los que la ficha esperada no tenga se
    descartan. `_defectos`: el defecto de la prenda de la pasada en cada
    campo, porque un null deja ESE valor en su patron (con la cinturilla
    entallada, el largo por defecto es 0.3, corto, y no 0.9)."""
    if registro.get("prenda_detectada") == meta(prenda) or not registro.get(
            "esquema"):
        return registro
    nombre_de = {r: n for n, r in rutas(prenda, completa=True).items()}
    params = registro.get("parametros")
    traducidos = None
    if params is not None:
        traducidos = dict.fromkeys(nombre_de.values())
        propias = rutas_de_version(registro["esquema"])
        for nombre, valor in params.items():
            ruta = propias.get(nombre)
            if ruta in nombre_de:
                traducidos[nombre_de[ruta]] = valor
    base = diseno_base(prenda_de_version(registro["esquema"]))
    defectos_propios = {}
    for ruta, nombre in nombre_de.items():
        nodo = base
        for clave in ruta:
            nodo = nodo.get(clave) if isinstance(nodo, dict) else None
        if nodo is not None:
            defectos_propios[nombre] = nodo["v"]
    return {**registro, "esquema": esquema_version(prenda, completa=True),
            "parametros": traducidos, "_defectos": defectos_propios}


def _puntuable(registro: dict, prenda: str, regla: str) -> dict:
    """La pasada como se puntua de punta a punta con esa regla."""
    if not prenda_correcta(registro, prenda, regla):
        return _como_fallo(registro, prenda)
    return a_la_ficha_de(registro, prenda) if regla == AMPLIA else registro


def _como_fallo(registro: dict, prenda: str) -> dict:
    """La pasada con la prenda equivocada, como fallo de punta a punta: todas
    sus celdas fallan (la ficha es la de la prenda esperada)."""
    return {**registro, "esquema": esquema_version(prenda, completa=True),
            "valido": False, "parametros": None, "patron_generado": False}


def evaluar_con_e1(registros: list, remuestreos: int = 0,
                   regla: str = ESTRICTA) -> dict:
    """Las tres lecturas de un conjunto de parametros evaluado con E1."""
    prenda = prenda_del_conjunto(registros)
    gt = cargar_ground_truth(GROUND_TRUTH_POR_PRENDA[prenda])
    por_caso = defaultdict(list)
    for r in registros:
        por_caso[r["caso_id"]].append(prenda_correcta(r, prenda, regla))
    proporciones = {c: sum(v) / len(v) for c, v in por_caso.items()}
    bien = [_puntuable(r, prenda, regla) for r in registros
            if prenda_correcta(r, prenda, regla)]
    punta = [_puntuable(r, prenda, regla) for r in registros]
    return {
        "prenda": prenda,
        "regla": regla,
        "ground_truth": gt,
        "p_prenda": sum(proporciones.values()) / len(proporciones),
        "p_prenda_por_caso": proporciones,
        "punta_a_punta": evaluar(gt, punta, remuestreos=remuestreos),
        # Primero se reconstruye el primer intento y despues la prenda
        # equivocada pasa a fallo: si no, los parametros de otra prenda se
        # compararian con los campos de esta
        # La prenda se mira en el intento reconstruido: con una sola llamada
        # el primer intento puede tener otra prenda que la final;
        # en dos etapas `a_la_primera` conserva la final y no cambia nada
        "a_la_primera": evaluar(gt, [_puntuable(p, prenda, regla)
                                     for p in map(a_la_primera, registros)]),
        "con_prenda_bien": evaluar(gt, bien) if bien else None,
        "pasadas_prenda_mal": len(registros) - len(bien),
    }


def de_punta_a_punta(registros: list, regla: str = ESTRICTA) -> list:
    """Las pasadas de una ejecucion como se puntuan de punta a punta: si la
    prenda la eligio el sistema (E1 o una sola llamada), la prenda
    equivocada es un fallo; si estaba fijada, tal cual. Lo usa
    `--comparar`."""
    if not con_e1(registros):
        return registros
    prenda = prenda_del_conjunto(registros)
    return [_puntuable(r, prenda, regla) for r in registros]


def _imprimir_con_e1(registros: list, ejecucion: str) -> int:
    r = evaluar_con_e1(registros, remuestreos=REMUESTREOS)
    base = linea_base_todo_null(r["ground_truth"],
                                esquema=esquema_version(r["prenda"],
                                                        completa=True))
    print(f"Ejecucion: {ejecucion}  (con E1; conjunto de {r['prenda']}, "
          f"{len(registros)} pasadas)")
    print(f"Prenda correcta (la del catalogo): {r['p_prenda']:.1%} de media por "
          f"caso; pasadas con la prenda equivocada: {r['pasadas_prenda_mal']}")
    print(f"IC 95 % por casos: bootstrap, {REMUESTREOS} remuestreos, "
          f"semilla {SEMILLA}\n")
    print("De punta a punta (prenda equivocada = fallo):")
    _tabla({"punta a punta": r["punta_a_punta"],
            "a la primera": r["a_la_primera"], "linea base": base},
           ic=r["punta_a_punta"]["intervalos"])
    print()
    if r["con_prenda_bien"] is None:
        print("Ninguna pasada con la prenda correcta: no hay detalles que medir.")
    else:
        print("Detalles, solo en las pasadas con la prenda correcta:")
        _tabla({"prenda bien": r["con_prenda_bien"]})
    return 0


def tabla_final(deteccion: dict, parametros: list) -> list:
    """Filas de la tabla unica del conjunto final.

    `deteccion`: resultado de `metricas_prenda.evaluar`; `parametros`: los de
    `evaluar_con_e1` (camiseta, pantalon). La prenda correcta del total es la
    media sobre los casos de las tres partes (cada caso pesa igual).
    """
    filas = [{"parte": "solo prenda", "casos": deteccion["casos"],
              "prenda": deteccion["resultado"]["completo"],
              "punta": None, "detalles": None}]
    por_caso = [f["completo"] for f in deteccion["detalle"].values()]
    for r in parametros:
        filas.append({
            "parte": f"prenda y detalles: {r['prenda']}",
            "casos": len(r["p_prenda_por_caso"]), "prenda": r["p_prenda"],
            "punta": r["punta_a_punta"]["resultado"]["ac"],
            "detalles": (None if r["con_prenda_bien"] is None
                         else r["con_prenda_bien"]["resultado"]["ac"])})
        por_caso += list(r["p_prenda_por_caso"].values())
    filas.append({"parte": "total", "casos": len(por_caso),
                  "prenda": sum(por_caso) / len(por_caso),
                  "punta": None, "detalles": None})
    return filas


_TITULO_REGLA = {
    ESTRICTA: "Regla estricta (D-027, opcion a): solo la prenda del catalogo.",
    AMPLIA: ("Regla amplia (D-035, opcion b): la misma parte de arriba y de "
             "abajo, con cualquier cinturilla."),
}


def _imprimir_final(todos: list, ids: list, gt_prendas: Path = None) -> int:
    """`gt_prendas`: otro conjunto de deteccion (p. ej., la v2)."""
    import metricas_prenda as mp          # importa PyGarment: solo aqui
    det, *otras = ids
    try:
        gt_det = (mp.cargar_ground_truth(gt_prendas) if gt_prendas
                  else mp.cargar_ground_truth())
        print(f"Conjunto de deteccion {gt_det['version']}")
        deteccion = mp.evaluar(gt_det, filtrar_ejecucion(todos, det))
        por_regla = {regla: [evaluar_con_e1(filtrar_ejecucion(todos, i),
                                            regla=regla) for i in otras]
                     for regla in REGLAS}
    except ValueError as e:
        print(f"ERROR: {e}")
        return 2
    print("Conjunto de evaluacion final (D-027). Acierto completo; los "
          "detalles, en las pasadas con la prenda correcta. Por D-009, con "
          "las dos reglas de prenda correcta.")
    for regla in REGLAS:
        print(f"\n{_TITULO_REGLA[regla]}\n")
        cabecera = (f"{'parte':30s}{'casos':>6s}{'prenda correcta':>17s}"
                    f"{'punta a punta':>15s}{'detalles':>11s}")
        print(cabecera)
        print("-" * len(cabecera))
        for f in tabla_final(deteccion, por_regla[regla]):
            print(f"{f['parte']:30s}{f['casos']:6d}"
                  f"{_formato('', f['prenda']):>17s}"
                  f"{_formato('', f['punta']):>15s}"
                  f"{_formato('', f['detalles']):>11s}")
    return 0


def main(argv: list = None) -> int:
    ap = argparse.ArgumentParser(description="Puntua una ejecucion del registro.")
    ap.add_argument("--ejecucion", metavar="ID",
                    help="ejecucion_id a puntuar (obligatorio si hay varias)")
    ap.add_argument("--registro", metavar="RUTA", type=Path, default=REGISTRO,
                    help="fichero JSONL a leer (por defecto, el de evidencia)")
    ap.add_argument("--comparar", nargs=2, metavar=("A", "B"),
                    help="dos ejecucion_id: diferencia B - A emparejada por caso")
    ap.add_argument("--correccion", metavar="ID",
                    help="K2 de una ejecucion con bucle: a la primera frente "
                         "a tras corregir")
    ap.add_argument("--final", nargs="+", metavar="ID",
                    help="tabla unica del conjunto final (D-027): la ejecucion "
                         "de deteccion y las de camiseta y pantalon con E1")
    ap.add_argument("--gt", metavar="RUTA", type=Path,
                    help="con --final: otro conjunto de deteccion (p. ej. "
                         "data/entrada/anteriores/ground_truth_prendas_v2.yaml,"
                         " D-009); por defecto, el vigente")
    args = ap.parse_args(argv)

    todos = leer_registros(args.registro)
    if args.registro.resolve() != REGISTRO.resolve():
        print(f"Registro: {args.registro} (NO es el registro de evidencia)\n")
    if args.final:
        return _imprimir_final(todos, args.final, args.gt)
    pedida = (args.comparar[0] if args.comparar else args.correccion
              or args.ejecucion)
    try:
        ejecucion = elegir_ejecucion(todos, pedida)
        registros = filtrar_ejecucion(todos, ejecucion) if ejecucion else []
        if con_e1(registros) and not (args.comparar or args.correccion):
            return _imprimir_con_e1(registros, ejecucion)
        # Con deteccion, el conjunto es el de los casos, no el de cada
        # prenda elegida
        gt = (cargar_ground_truth(GROUND_TRUTH_POR_PRENDA[
                  prenda_del_conjunto(registros)])
              if con_e1(registros) else ground_truth_de(registros))
    except ValueError as e:
        print(f"ERROR: {e}")
        return 2
    if args.comparar:
        return _imprimir_comparacion(gt, todos, *args.comparar)
    if args.correccion:
        return _imprimir_correccion(gt, todos, args.correccion)

    # La linea base con la misma ficha que la ejecucion
    base = linea_base_todo_null(
        gt, esquema=registros[0].get("esquema") if registros else None)

    if not registros:
        print("No hay ninguna ejecucion con 'caso_id' en el registro.")
        print("Todavia no se ha lanzado la evaluacion (src/evaluar.py).\n")
        print(f"Linea base trivial (devolver siempre null), sobre "
              f"{len(gt['casos'])} casos:\n")
        _tabla({"linea base": base})
        return 0

    r = evaluar(gt, registros, remuestreos=REMUESTREOS)
    print(f"Ejecucion: {ejecucion}")
    print(f"Pasadas evaluadas: {r['pasadas']}  "
          f"(invalidas: {r['pasadas_invalidas']})")
    print(f"IC 95 % por casos: bootstrap, {REMUESTREOS} remuestreos, "
          f"semilla {SEMILLA}\n")
    _tabla({"resultado": r, "linea base": base}, ic=r["intervalos"])
    print()
    print("Diagnostico (no son resultados, D-017):")
    print(f"  {'micro (D-009)':26s}{_formato('', r['diagnostico']['micro']):>12s}")
    print(f"  {'estabilidad por valor':26s}"
          f"{_formato('', r['diagnostico']['estabilidad_valor']):>12s}")
    rellenados = r["diagnostico"]["rellenados_sin_pedir"]
    if any(f.nuevas for f in tabla_de_celdas(gt, registros)):
        print("  campos nuevos rellenados sin pedirlos (pasadas):",
              ", ".join(f"{j} {n}" for j, n in rellenados.items()) or "ninguno")
    for celda, valores in r["diagnostico"]["indiferentes"].items():
        print(f"  {celda} (indiferente, no puntua): {valores}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
