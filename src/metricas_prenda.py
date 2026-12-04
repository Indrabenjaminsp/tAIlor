"""Metricas de la deteccion de prenda, etapa E1. No llama al LLM.

Lee el conjunto de deteccion (`data/entrada/ground_truth_prendas.yaml`) y las
pasadas de una ejecucion con E1 (configuracion `e1e3`, sin `--prenda`), y
calcula lo que fija el PLAN DE ANALISIS de la cabecera de ese conjunto, escrito
antes de ejecutar nada:

  - **Unidad: el caso.** Cada caso se repite R veces; por caso se calcula la
    proporcion de aciertos y cada metrica es la media sobre casos (todos pesan
    igual). IC 95 % por *bootstrap* sobre casos, no sobre pasadas: las
    repeticiones de un caso no son independientes.
  - **Acierto completo** (principal): la pasada acierta las tres piezas
    evaluables (las celdas `indiferente` no cuentan).
  - **Acierto estricto**: solo las celdas con una unica respuesta valida (sin
    `uno_de` ni `indiferente`), porque las `uno_de` son mas faciles.
  - **Acierto por pieza** (arriba, abajo, cinturilla), solo celdas evaluables.
  - **Por grupo**: descriptivo (de 2 a 26 casos por grupo; no se comparan).
  - **Estabilidad**: casos con la misma prenda en todas sus repeticiones.
  - **A la primera frente a tras corregir**: la prenda del primer intento de
    E1 frente a la final (K2 en E1).
  - **Lineas base** sin modelo: (a) responder siempre la combinacion que mas
    casos acierta; (b) elegir al azar una de las combinaciones aptas.

Que se evalua de cada pasada: la prenda FINAL (`prenda_detectada`), tras la
correccion si la hubo. Una pasada sin prenda (E1 no valido) falla todas sus
celdas. La prenda vacia (las tres a null) es la respuesta correcta en los
casos no representables.

`tambien_vale: dos_prendas`: acierta tambien una pasada que avise de que son
dos prendas (`aviso: dos_prendas` en la linea). El aviso aun no existe en el
sistema (mejora pendiente): hasta entonces, nunca se da.

Las combinaciones aptas salen de las comprobaciones de GarmentCode
(`motor_pygarment.comprobar_piezas`), no de una regla escrita a mano.

Uso:

    python src/metricas_prenda.py                    # lineas base (sin modelo)
    python src/metricas_prenda.py --ejecucion <id>   # puntuar una ejecucion e1e3
    python src/metricas_prenda.py --registro data/registro_simulado.jsonl ...
"""

import argparse
import itertools
import json
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from catalogo import PARTES, especificacion  # noqa: E402
from detectar_prenda import meta_de  # noqa: E402
from una_llamada import ETAPA as ETAPA_UNA  # noqa: E402
from generar_esquema import diseno_base, prenda_de_meta  # noqa: E402
from motor_pygarment import CUERPO_NEUTRO_YAML, comprobar_piezas  # noqa: E402

RAIZ_REPO = Path(__file__).resolve().parent.parent
GROUND_TRUTH_PRENDAS = RAIZ_REPO / "data" / "entrada" / "ground_truth_prendas.yaml"
REGISTRO = RAIZ_REPO / "data" / "registro_experimentos.jsonl"

NO_EVALUABLE = "indiferente"
UNO_DE = "uno_de"
DOS_PRENDAS = "dos_prendas"

# Intervalo de confianza: los mismos que metricas.py
REMUESTREOS = 10_000
SEMILLA = 0
NIVEL = 0.95

METRICAS = {
    "completo": "Acierto completo",
    "estricto": "Acierto estricto",
    "upper": "Acierto parte de arriba",
    "bottom": "Acierto parte de abajo",
    "wb": "Acierto cinturilla",
    "estabilidad": "Estabilidad",
}


def cargar_ground_truth(ruta: Path = GROUND_TRUTH_PRENDAS) -> dict:
    with open(ruta, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def leer_registros(ruta: Path = REGISTRO) -> list:
    if not ruta.exists():
        return []
    with open(ruta, "r", encoding="utf-8") as f:
        return [json.loads(linea) for linea in f if linea.strip()]


# --------------------------------------------------------------------------
# Celdas
# --------------------------------------------------------------------------

def celda_ok(esperado, valor) -> bool:
    if isinstance(esperado, dict):
        return valor in esperado[UNO_DE]
    return valor == esperado


def evaluables(caso: dict) -> dict:
    """Las celdas que se evaluan: {pieza: esperado}, sin las `indiferente`."""
    return {p: caso["esperado"][p] for p in PARTES
            if caso["esperado"][p] != NO_EVALUABLE}


def exactas(caso: dict) -> dict:
    """Las celdas con una unica respuesta valida."""
    return {p: e for p, e in evaluables(caso).items() if not isinstance(e, dict)}


def acierta_completo(caso: dict, piezas, aviso=None) -> bool:
    """Si una prenda (o None) acierta el caso entero."""
    if aviso == DOS_PRENDAS and caso.get("tambien_vale") == DOS_PRENDAS:
        return True
    if piezas is None:
        return False
    return all(celda_ok(e, piezas[p]) for p, e in evaluables(caso).items())


def celdas(caso: dict, piezas, cuales: dict) -> list:
    """Acierto de cada celda de `cuales` (todas fallan si no hay prenda)."""
    if piezas is None:
        return [False] * len(cuales)
    return [celda_ok(e, piezas[p]) for p, e in cuales.items()]


# --------------------------------------------------------------------------
# Pasadas
# --------------------------------------------------------------------------

def prenda_final(registro: dict):
    """La prenda que acabo usando la pasada: {upper, bottom, wb} o None."""
    if "prenda_detectada" not in registro:
        raise ValueError(f"La pasada {registro.get('caso_id')} no es de una "
                         "ejecucion con E1 (sin 'prenda_detectada').")
    return registro["prenda_detectada"]


def prenda_a_la_primera(registro: dict):
    """La prenda del primer intento de E1, antes de cualquier reintento. Con
    una sola llamada, la del primer intento de esa llamada (su
    respuesta lleva las piezas en `prenda`)."""
    for intento in registro.get("intentos") or []:
        if intento["etapa"] == "e1":
            if not intento["valido"]:
                return None
            return meta_de(intento["parametros"])
        if intento["etapa"] == ETAPA_UNA:
            if not intento["valido"]:
                return None
            return meta_de(intento["parametros"]["prenda"])
    return None


# --------------------------------------------------------------------------
# Metricas, con el caso como unidad
# --------------------------------------------------------------------------

def _media(valores: list):
    return sum(valores) / len(valores) if valores else None


def por_caso(casos: dict, pasadas: dict, primera: bool = False) -> dict:
    """{caso_id: {metrica: proporcion}} para los casos con pasadas.

    `pasadas`: {caso_id: [registros]}. Con `primera`, la prenda del primer
    intento de E1 en vez de la final.
    """
    resultado = {}
    for caso_id, regs in pasadas.items():
        caso = casos[caso_id]
        piezas = [prenda_a_la_primera(r) if primera else prenda_final(r)
                  for r in regs]
        avisos = [None if primera else r.get("aviso") for r in regs]
        fila = {"completo": _media([acierta_completo(caso, p, a)
                                    for p, a in zip(piezas, avisos)]),
                "estricto": _media([c for p in piezas
                                    for c in celdas(caso, p, exactas(caso))])}
        for parte in PARTES:
            cuales = {k: v for k, v in evaluables(caso).items() if k == parte}
            fila[parte] = _media([c for p in piezas
                                  for c in celdas(caso, p, cuales)])
        fila["estabilidad"] = float(len({json.dumps(p, sort_keys=True)
                                         for p in piezas}) == 1)
        resultado[caso_id] = fila
    return resultado


def agregar(filas: list) -> dict:
    """Media sobre casos de cada metrica (los casos sin celdas no cuentan)."""
    return {m: _media([f[m] for f in filas if f[m] is not None])
            for m in METRICAS}


def intervalos(filas: list, remuestreos: int = REMUESTREOS,
               semilla: int = SEMILLA, nivel: float = NIVEL) -> dict:
    """IC de cada metrica remuestreando casos con reemplazo."""
    if not filas:
        return dict.fromkeys(METRICAS)
    rng = np.random.default_rng(semilla)
    valores = defaultdict(list)
    for _ in range(remuestreos):
        muestra = [filas[i] for i in rng.integers(0, len(filas), len(filas))]
        for m, v in agregar(muestra).items():
            if v is not None:
                valores[m].append(v)
    cola = 100 * (1 - nivel) / 2
    return {m: (float(np.percentile(valores[m], cola)),
                float(np.percentile(valores[m], 100 - cola)))
            if valores[m] else None for m in METRICAS}


def evaluar(ground_truth: dict, registros: list, remuestreos: int = 0) -> dict:
    """Todas las metricas de UNA ejecucion. Las pasadas de casos que no son
    del conjunto se ignoran; varias ejecuciones mezcladas, error."""
    casos = {c["id"]: c for c in ground_truth["casos"]}
    propias = [r for r in registros if r.get("caso_id") in casos]
    ids = {r.get("ejecucion_id") for r in propias}
    if len(ids) > 1:
        raise ValueError(f"Pasadas de varias ejecuciones mezcladas: "
                         f"{sorted(map(str, ids))}.")
    pasadas = defaultdict(list)
    for r in propias:
        pasadas[r["caso_id"]].append(r)

    final = por_caso(casos, pasadas)
    primera = por_caso(casos, pasadas, primera=True)
    grupos = defaultdict(list)
    for caso_id, fila in final.items():
        grupos[casos[caso_id]["tipo"]].append(fila)
    return {
        "resultado": agregar(list(final.values())),
        "a_la_primera": agregar(list(primera.values())),
        "por_grupo": {g: {"casos": len(f), **agregar(f)}
                      for g, f in sorted(grupos.items())},
        "intervalos": (intervalos(list(final.values()), remuestreos)
                       if remuestreos else None),
        "casos": len(final),
        "pasadas": len(propias),
        # Con una sola llamada, sus reintentos (pueden cambiar la prenda)
        "con_reintento_e1": sum(
            any(c["etapa"] in ("e1", ETAPA_UNA) and c["reintento"]
                for c in r.get("correcciones") or []) for r in propias),
        "detalle": final,
    }


def comparar(ground_truth: dict, registros_a: list, registros_b: list,
             remuestreos: int = REMUESTREOS, semilla: int = SEMILLA,
             nivel: float = NIVEL) -> dict:
    """Diferencia B - A de cada metrica, emparejada por caso (K1).

    Como `metricas.comparar`: las dos ejecuciones cubren los mismos
    casos y el *bootstrap* remuestrea casos usando la MISMA muestra en A y en
    B. Devuelve {metrica: {a, b, diferencia, ic}}.
    """
    a = evaluar(ground_truth, registros_a)["detalle"]
    b = evaluar(ground_truth, registros_b)["detalle"]
    if set(a) != set(b):
        raise ValueError(f"Las ejecuciones no cubren los mismos casos: "
                         f"{sorted(set(a) ^ set(b))} solo en una.")
    casos = sorted(a)
    filas_a, filas_b = [a[c] for c in casos], [b[c] for c in casos]

    def resta(x, y):
        return None if x is None or y is None else x - y

    media_a, media_b = agregar(filas_a), agregar(filas_b)
    resultado = {m: {"a": media_a[m], "b": media_b[m],
                     "diferencia": resta(media_b[m], media_a[m]), "ic": None}
                 for m in METRICAS}
    if not casos or not remuestreos:
        return resultado
    rng = np.random.default_rng(semilla)
    valores = defaultdict(list)
    for _ in range(remuestreos):
        indices = rng.integers(0, len(casos), len(casos))
        ma = agregar([filas_a[i] for i in indices])
        mb = agregar([filas_b[i] for i in indices])
        for m in METRICAS:
            d = resta(mb[m], ma[m])
            if d is not None:
                valores[m].append(d)
    cola = 100 * (1 - nivel) / 2
    for m, v in valores.items():
        resultado[m]["ic"] = (float(np.percentile(v, cola)),
                              float(np.percentile(v, 100 - cola)))
    return resultado


# --------------------------------------------------------------------------
# Lineas base sin modelo (plan de analisis)
# --------------------------------------------------------------------------

def todas_las_combinaciones() -> list:
    """Las 81 combinaciones de `meta` de la especificacion, como dicts."""
    opciones = [especificacion()["meta"][p]["range"] for p in PARTES]
    return [dict(zip(PARTES, c)) for c in itertools.product(*opciones)]


@lru_cache(maxsize=1)
def _aptas() -> tuple:
    return tuple(json.dumps(c, sort_keys=True)
                 for c in todas_las_combinaciones()
                 if not comprobar_piezas(diseno_base(prenda_de_meta(c)),
                                         CUERPO_NEUTRO_YAML))


def combinaciones_aptas() -> list:
    """Las combinaciones que pasan las comprobaciones de piezas de GarmentCode
    (y la #69)."""
    return [json.loads(c) for c in _aptas()]


def linea_base_constante(ground_truth: dict) -> tuple:
    """(a) Responder siempre lo mismo: la combinacion (de las 81) que mas casos
    acierta. Devuelve (combinacion, acierto completo)."""
    casos = ground_truth["casos"]
    mejor = max(todas_las_combinaciones(),
                key=lambda c: sum(acierta_completo(k, c) for k in casos))
    return mejor, _media([acierta_completo(k, mejor) for k in casos])


def linea_base_azar(ground_truth: dict) -> float:
    """(b) Elegir al azar una combinacion apta: acierto completo esperado,
    media sobre casos de la proporcion de aptas que aciertan."""
    aptas = combinaciones_aptas()
    return _media([_media([acierta_completo(k, c) for c in aptas])
                   for k in ground_truth["casos"]])


# --------------------------------------------------------------------------
# Salida
# --------------------------------------------------------------------------

def _pct(v):
    return "   --  " if v is None else f"{v:7.1%}"


def _imprimir_lineas_base(gt: dict) -> None:
    combo, constante = linea_base_constante(gt)
    print(f"Lineas base sin modelo, sobre {len(gt['casos'])} casos "
          f"({len(combinaciones_aptas())} combinaciones aptas):")
    print(f"  (a) siempre {combo}: acierto completo {_pct(constante).strip()}")
    print(f"  (b) al azar entre las aptas: acierto completo "
          f"{_pct(linea_base_azar(gt)).strip()}")


def _pp(v):
    return "   --  " if v is None else f"{100 * v:+6.1f} pp"


def _imprimir_comparacion(gt: dict, ruta: Path, id_a: str, id_b: str) -> int:
    todos = leer_registros(ruta)
    regs = {i: [r for r in todos if r.get("ejecucion_id") == i]
            for i in (id_a, id_b)}
    for i, rs in regs.items():
        if not rs:
            print(f"ERROR: no hay ninguna pasada de la ejecucion '{i}' "
                  f"en {ruta}.")
            return 2
    try:
        r = comparar(gt, regs[id_a], regs[id_b])
    except ValueError as e:
        print(f"ERROR: {e}")
        return 2
    print(f"A: {id_a}  ({len(regs[id_a])} pasadas)")
    print(f"B: {id_b}  ({len(regs[id_b])} pasadas)")
    print(f"Diferencia B - A emparejada por caso: bootstrap, {REMUESTREOS} "
          f"remuestreos, semilla {SEMILLA} (pp = puntos porcentuales)\n")
    cabecera = (f"{'metrica':26s}{'A':>9s}{'B':>9s}{'B - A':>11s}"
                f"{'IC 95 % de B - A':>24s}")
    print(cabecera)
    print("-" * len(cabecera))
    for m, nombre in METRICAS.items():
        c = r[m]
        ic = ("--" if c["ic"] is None else
              f"[{_pp(c['ic'][0]).strip()}, {_pp(c['ic'][1]).strip()}]")
        print(f"{nombre:26s}{_pct(c['a']):>9s}{_pct(c['b']):>9s}"
              f"{_pp(c['diferencia']):>11s}{ic:>24s}")
    return 0


def main(argv: list = None) -> int:
    ap = argparse.ArgumentParser(description="Puntua la deteccion de prenda.")
    ap.add_argument("--ejecucion", metavar="ID",
                    help="ejecucion_id (configuracion e1e3) a puntuar")
    ap.add_argument("--registro", metavar="RUTA", type=Path, default=REGISTRO)
    ap.add_argument("--comparar", nargs=2, metavar=("A", "B"),
                    help="dos ejecuciones: diferencia B - A emparejada por "
                         "caso (P4.13b2, K1)")
    ap.add_argument("--gt", metavar="RUTA", type=Path,
                    default=GROUND_TRUTH_PRENDAS,
                    help="conjunto de deteccion (por defecto, el vigente; la "
                         "v2 sigue en data/entrada/anteriores/, D-009)")
    args = ap.parse_args(argv)

    gt = cargar_ground_truth(args.gt)
    print(f"Conjunto de deteccion {gt['version']}\n")
    if args.comparar:
        return _imprimir_comparacion(gt, args.registro, *args.comparar)
    if not args.ejecucion:
        _imprimir_lineas_base(gt)
        return 0

    registros = [r for r in leer_registros(args.registro)
                 if r.get("ejecucion_id") == args.ejecucion]
    if not registros:
        print(f"ERROR: no hay ninguna pasada de la ejecucion "
              f"'{args.ejecucion}' en {args.registro}.")
        return 2
    try:
        r = evaluar(gt, registros, remuestreos=REMUESTREOS)
    except ValueError as e:
        print(f"ERROR: {e}")
        return 2

    print(f"Ejecucion: {args.ejecucion}  ({r['pasadas']} pasadas, "
          f"{r['casos']} casos; con reintento de E1: {r['con_reintento_e1']})")
    print(f"IC 95 % por casos: bootstrap, {REMUESTREOS} remuestreos, "
          f"semilla {SEMILLA}\n")
    cabecera = (f"{'metrica':26s}{'tras corregir':>15s}{'IC 95 %':>20s}"
                f"{'a la primera':>15s}")
    print(cabecera)
    print("-" * len(cabecera))
    for m, nombre in METRICAS.items():
        ic = r["intervalos"][m]
        ic_txt = "--" if ic is None else f"[{_pct(ic[0]).strip()}, {_pct(ic[1]).strip()}]"
        print(f"{nombre:26s}{_pct(r['resultado'][m]):>15s}{ic_txt:>20s}"
              f"{_pct(r['a_la_primera'][m]):>15s}")
    print("\nPor grupo (descriptivo, D-027): acierto completo")
    for g, v in r["por_grupo"].items():
        print(f"  {g:18s} {v['casos']:3d} casos  {_pct(v['completo'])}")
    print()
    _imprimir_lineas_base(gt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
