"""Coste y latencia por pasada de una o varias ejecuciones (evaluacion final).

Comprobacion suelta, de solo lectura, sobre el registro de evidencia
(`data/registro_experimentos.jsonl`). No forma parte del flujo de la app.

Por ejecucion: pasadas, coste total y por pasada (`coste_usd`), y latencia por
pasada (suma de `latencia_s` de todos sus intentos: E1, E3 y reintentos) con
mediana, media y percentil 90; tambien por etapa. La latencia se registra
desde el 2026-11-19: las ejecuciones anteriores salen "sin latencia".
Las pasadas sin respuesta (error de conexion) se cuentan aparte.

Uso:
  python scripts/latencia_coste.py 20261105T2129-e1-prendas 2026...-e1-prendas
"""

import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

REGISTRO = (Path(__file__).resolve().parent.parent / "data"
            / "registro_experimentos.jsonl")


def _p90(valores: list) -> float:
    ordenados = sorted(valores)
    return ordenados[min(len(ordenados) - 1, int(0.9 * len(ordenados)))]


def resumen(registros: list) -> dict:
    coste = sum(r.get("coste_usd") or 0 for r in registros)
    por_pasada, por_etapa = [], defaultdict(list)
    sin_respuesta = 0
    for r in registros:
        intentos = r.get("intentos") or []
        lat = [i.get("latencia_s") for i in intentos]
        # Error de conexion (K1): intento con tokens 0 y `APIConnectionError`
        if "Connection" in str(r.get("error") or "") or any(
                "Connection" in str(i.get("error") or "") for i in intentos):
            sin_respuesta += 1
            continue
        if lat and all(x is not None for x in lat):
            por_pasada.append(sum(lat))
            for i in intentos:
                por_etapa[i["etapa"]].append(i["latencia_s"])
    return {"pasadas": len(registros), "coste": coste,
            "coste_pasada": coste / len(registros) if registros else 0,
            "sin_respuesta": sin_respuesta, "lat": por_pasada,
            "lat_etapa": dict(por_etapa)}


def _lat(valores: list) -> str:
    if not valores:
        return "sin latencia"
    return (f"mediana {st.median(valores):.2f} s, media {st.mean(valores):.2f} s,"
            f" p90 {_p90(valores):.2f} s")


def main(ids: list) -> int:
    todos = [json.loads(l) for l in open(REGISTRO, encoding="utf-8")]
    for ejecucion in ids:
        regs = [r for r in todos if r.get("ejecucion_id") == ejecucion]
        if not regs:
            print(f"{ejecucion}: no esta en el registro")
            continue
        s = resumen(regs)
        print(f"{ejecucion}: {s['pasadas']} pasadas, {s['coste']:.4f} USD "
              f"({s['coste_pasada']:.4f} por pasada), "
              f"{s['sin_respuesta']} sin respuesta")
        print(f"  latencia por pasada: {_lat(s['lat'])}")
        for etapa, v in sorted(s["lat_etapa"].items()):
            print(f"  {etapa}: {len(v)} llamadas, {_lat(v)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
