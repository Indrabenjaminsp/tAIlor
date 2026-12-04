"""Comparacion de modelos: tablas, criterio y CSV.

Comprobacion de solo lectura sobre el registro de evidencia, como
`latencia_coste.py`. No calcula nada por su cuenta: llama a las funciones de
`src/metricas.py` (camiseta y pantalon de punta a punta, `evaluar_con_e1`,
`comparar`), `src/metricas_prenda.py` (deteccion, `evaluar`, `comparar`) y
`scripts/latencia_coste.py` (`resumen`), con IC al 95 % por bootstrap de
casos, 10 000 remuestreos y semilla 0.

Criterio de suficiencia, fijado antes de ejecutar:
  - puntuacion que decide: conjunto de deteccion vigente (v3) y regla amplia
    del pantalon; la estricta se da al lado, sin umbral;
  - suficiente si, con la estimacion puntual: (a) deteccion, (b) acierto
    completo de punta a punta en camiseta y (c) en pantalon quedan como mucho
    10 puntos por debajo de Sonnet; y (d) TPG >= 95 % sobre las pasadas de
    camiseta y pantalon juntas;
  - contraste con NGL (Haiku y Luna): dos etapas - una llamada > 0 en
    deteccion y en acierto completo de camiseta y de pantalon.

Las ejecuciones de cada modelo se buscan por su nombre (el modelo va
al final del `ejecucion_id`); de cada nombre se toma la mas reciente.

Uso:
  python scripts/comparar_modelos.py [--csv modelos_resumen.csv]
"""

import argparse
import csv
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "scripts"))

import metricas as mt  # noqa: E402
import metricas_prenda as mp  # noqa: E402
from latencia_coste import _p90, resumen  # noqa: E402

UMBRAL_PP = 0.10          # 10 puntos
TPG_MINIMO = 0.95         # criterio (d)
REFERENCIA = "claude-sonnet-5-5"
SONNET = {"prendas": "20261123T1901-e1-prendas",
          "camiseta": "20261123T1905-e1e3-camiseta",
          "pantalon": "20261123T1912-e1e3-pantalon"}
# K1 de Sonnet (version anterior, sin nombres curados ni resumen de piezas) y su pareja de dos
# etapas de la misma version: solo informativo, no entra en el criterio
SONNET_ANTERIOR = {
    "dos": {"prendas": "20261105T2129-e1-prendas",
            "camiseta": "20261105T2133-e1e3-camiseta",
            "pantalon": "20261105T2144-e1e3-pantalon"},
    "una": {"prendas": "20261107T1359-k1-prendas",
            "camiseta": "20261107T1447-k1-camiseta",
            "pantalon": "20261107T1452-k1-pantalon"}}
MODELOS = ["claude-haiku-5-5", "gpt-6-luna", "gpt-6.2-sol",
           "ollama/qwen3.5:0.8b", "ollama/qwen3.5:4b"]
CON_UNA = ("claude-haiku-5-5", "gpt-6-luna")
NOMBRE = {"dos": {"prendas": "e1-prendas", "camiseta": "e1e3-camiseta",
                  "pantalon": "e1e3-pantalon"},
          "una": {c: f"k1-{c}" for c in ("prendas", "camiseta", "pantalon")}}


def sufijo(modelo: str) -> str:
    return modelo.replace("/", "-").replace(":", "-")


def buscar(todos: list, nombre: str, modelo: str):
    """La ejecucion mas reciente `<fecha>-<nombre>-<modelo>`."""
    fin = f"-{nombre}-{sufijo(modelo)}"
    ids = sorted({r["ejecucion_id"] for r in todos
                  if (r.get("ejecucion_id") or "").endswith(fin)
                  and r["modelo"]["pedido"] == modelo})
    return ids[-1] if ids else None


def deteccion(todos, ejecucion, gt):
    regs = mt.filtrar_ejecucion(todos, ejecucion)
    r = mp.evaluar(gt, regs, remuestreos=mp.REMUESTREOS)
    return {"ac": r["resultado"]["completo"], "ic": r["intervalos"]["completo"],
            "estricto": r["resultado"]["estricto"],
            "estab": r["resultado"]["estabilidad"],
            "estab_ic": r["intervalos"]["estabilidad"],
            "casos": r["casos"], "pasadas": r["pasadas"],
            "reintento_e1": r["con_reintento_e1"], "detalle": r["detalle"],
            "regs": regs}


def parametros(todos, ejecucion, regla):
    regs = mt.filtrar_ejecucion(todos, ejecucion)
    r = mt.evaluar_con_e1(regs, remuestreos=mt.REMUESTREOS, regla=regla)
    p = r["punta_a_punta"]
    return {"prenda_ok": r["p_prenda"], "res": p["resultado"],
            "ic": p["intervalos"], "pasadas": len(regs),
            "prenda_mal": r["pasadas_prenda_mal"],
            "patron_real": sum(bool(x.get("patron_generado")) for x in regs),
            "bien": (r["con_prenda_bien"] or {}).get("resultado"),
            "detalle": p["detalle"], "diag": p["diagnostico"],
            "regs": regs}


def comparar_parametros(todos, id_a, id_b, regla):
    gt = None
    tablas = []
    for i in (id_a, id_b):
        regs = mt.de_punta_a_punta(mt.filtrar_ejecucion(todos, i), regla)
        prenda = mt.prenda_del_conjunto(regs)
        gt = mt.cargar_ground_truth(mt.GROUND_TRUTH_POR_PRENDA[prenda])
        tablas.append(mt.tabla_de_celdas(gt, regs))
    return mt.comparar(*tablas)


def comparar_deteccion(todos, id_a, id_b, gt):
    return mp.comparar(gt, mt.filtrar_ejecucion(todos, id_a),
                       mt.filtrar_ejecucion(todos, id_b))


def latencia(todos, ids):
    regs = [r for i in ids if i for r in mt.filtrar_ejecucion(todos, i)]
    s = resumen(regs)
    lat = s["lat"]
    return {"coste": s["coste"], "pasadas": s["pasadas"],
            "coste_pasada": s["coste_pasada"], "sin_respuesta":
            s["sin_respuesta"],
            "mediana": statistics.median(lat) if lat else None,
            "p90": _p90(lat) if lat else None, "lat": lat}


def pct(v):
    return "--" if v is None else f"{100 * v:.1f} %"


def ic(par):
    return "--" if not par else f"[{100 * par[0]:.1f}, {100 * par[1]:.1f}]"


def seg(v):
    return "--" if v is None else f"{v:.2f} s"


def pp(v):
    return "--" if v is None else f"{100 * v:+.1f} pp"


def errores_de_pasada(regs) -> Counter:
    """Errores registrados en los intentos (JSON no valido, API, etc.)."""
    c = Counter()
    for r in regs:
        for i in r.get("intentos") or []:
            if i.get("error"):
                c[f"{i.get('etapa')}: {str(i['error']).split(':')[0]}"] += 1
    return c


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path)
    args = ap.parse_args(argv)
    todos = mt.leer_registros()
    gt_det = mp.cargar_ground_truth()
    print(f"Conjunto de deteccion {gt_det['version']} (vigente, decide)\n")

    ejec = {REFERENCIA: {"dos": SONNET}}
    for m in MODELOS:
        ejec[m] = {"dos": {c: buscar(todos, n, m)
                           for c, n in NOMBRE["dos"].items()}}
        if m in CON_UNA:
            ejec[m]["una"] = {c: buscar(todos, n, m)
                              for c, n in NOMBRE["una"].items()}

    filas_csv = []
    resultados = {}
    for m, confs in ejec.items():
        for conf, ids in confs.items():
            print(f"=== {m} ({'dos etapas' if conf == 'dos' else 'una llamada'})")
            if not all(ids.values()):
                print(f"  faltan ejecuciones: {ids}\n")
                continue
            for c, i in ids.items():
                print(f"  {c}: {i}")
            d = deteccion(todos, ids["prendas"], gt_det)
            par = {regla: {c: parametros(todos, ids[c], regla)
                           for c in ("camiseta", "pantalon")}
                   for regla in mt.REGLAS}
            resultados[(m, conf)] = {"det": d, "par": par, "ids": ids}
            una_rep = d["pasadas"] == d["casos"]
            print(f"  Deteccion: AC-E1 {pct(d['ac'])} {ic(d['ic'])}; "
                  f"estricto {pct(d['estricto'])}; estabilidad "
                  f"{'no se calcula (1 repeticion)' if una_rep else pct(d['estab']) + ' ' + ic(d['estab_ic'])}; "
                  f"{d['pasadas']} pasadas, {d['reintento_e1']} con reintento")
            lat_d = latencia(todos, [ids["prendas"]])
            print(f"    coste {lat_d['coste']:.4f} USD ({lat_d['coste_pasada']:.5f}"
                  f" por pasada); latencia mediana {seg(lat_d['mediana'])} p90 "
                  f"{seg(lat_d['p90'])}; sin respuesta {lat_d['sin_respuesta']}")
            filas_csv.append({
                "modelo": m, "configuracion": conf, "parte": "deteccion",
                "ejecucion_id": ids["prendas"], "casos": d["casos"],
                "pasadas": d["pasadas"], "ac_e1": d["ac"],
                "ac_e1_ic_inf": d["ic"][0], "ac_e1_ic_sup": d["ic"][1],
                "estab": None if una_rep else d["estab"],
                "coste_total_usd": lat_d["coste"],
                "coste_pasada_usd": lat_d["coste_pasada"],
                "latencia_mediana_s": lat_d["mediana"],
                "latencia_p90_s": lat_d["p90"]})
            for c in ("camiseta", "pantalon"):
                a, e = par[mt.AMPLIA][c], par[mt.ESTRICTA][c]
                res, i_ = a["res"], a["ic"]
                lat = latencia(todos, [ids[c]])
                una_rep = a["pasadas"] == len(a["detalle"])
                print(f"  {c} (amplia; estricta al lado): prenda correcta "
                      f"{pct(a['prenda_ok'])} ({pct(e['prenda_ok'])}); "
                      f"{a['pasadas']} pasadas, {a['prenda_mal']} con prenda mal")
                for k in ("tpg", "ap", "anp", "cont", "ac", "ti", "estab"):
                    if k == "estab" and una_rep:
                        print("    estab: no se calcula (1 repeticion)")
                        continue
                    print(f"    {k:5s} {pct(res[k]):>8s} {ic(i_[k]):>16s}   "
                          f"estricta {pct(e['res'][k])}")
                print(f"    con la prenda bien: AC {pct((a['bien'] or {}).get('ac'))}"
                      f", AP {pct((a['bien'] or {}).get('ap'))}, Cont "
                      f"{pct((a['bien'] or {}).get('cont'))}")
                print(f"    patron generado en la pasada real (cualquier prenda): "
                      f"{a['patron_real']} de {a['pasadas']}")
                print(f"    coste {lat['coste']:.4f} USD ({lat['coste_pasada']:.5f}"
                      f" por pasada); latencia mediana {seg(lat['mediana'])} p90 "
                      f"{seg(lat['p90'])}; sin respuesta {lat['sin_respuesta']}")
                print(f"    errores en intentos: {dict(errores_de_pasada(a['regs']))}")
                print(f"    rellenados sin pedir: {a['diag']['rellenados_sin_pedir']}")
                fallos = {k: v for k, v in a["detalle"].items()
                          if v["aciertos_completos"] < v["pasadas"]}
                print(f"    casos con fallos: " + "; ".join(
                    f"{k} {v['pasadas'] - v['aciertos_completos']}/{v['pasadas']}"
                    f" {v['celdas_fallidas']}" for k, v in sorted(fallos.items())))
                filas_csv.append({
                    "modelo": m, "configuracion": conf, "parte": c,
                    "ejecucion_id": ids[c], "casos": len(a["detalle"]),
                    "pasadas": a["pasadas"], "ac_e1": a["prenda_ok"],
                    "ac_e1_estricta": e["prenda_ok"],
                    **{k: res[k] for k in ("tpg", "ap", "anp", "cont", "ac", "ti")},
                    "ac_ic_inf": i_["ac"][0], "ac_ic_sup": i_["ac"][1],
                    "ac_estricta": e["res"]["ac"],
                    "estab": None if una_rep else res["estab"],
                    "coste_total_usd": lat["coste"],
                    "coste_pasada_usd": lat["coste_pasada"],
                    "latencia_mediana_s": lat["mediana"],
                    "latencia_p90_s": lat["p90"]})
            print()

    # ---------------- Comparacion emparejada con Sonnet ----------------
    print("=== Emparejada por caso frente a Sonnet (B - A, A = Sonnet)")
    for m in MODELOS:
        if (m, "dos") not in resultados:
            continue
        ids = resultados[(m, "dos")]["ids"]
        r = comparar_deteccion(todos, SONNET["prendas"], ids["prendas"], gt_det)
        print(f"  {m} deteccion: {pp(r['completo']['diferencia'])} "
              f"{ic(r['completo']['ic'])}")
        for c in ("camiseta", "pantalon"):
            for regla in mt.REGLAS:
                rc = comparar_parametros(todos, SONNET[c], ids[c], regla)
                print(f"  {m} {c} ({regla}): AC {pp(rc['ac']['diferencia'])} "
                      f"{ic(rc['ac']['ic'])}; AP {pp(rc['ap']['diferencia'])} "
                      f"{ic(rc['ap']['ic'])}; TPG {pp(rc['tpg']['diferencia'])} "
                      f"{ic(rc['tpg']['ic'])}")

    # ---------------- Criterio de suficiencia ----------------
    print("\n=== Criterio de D-042 (estimacion puntual; v3 y regla amplia)")
    s = resultados[(REFERENCIA, "dos")]
    ref = {"det": s["det"]["ac"],
           "camiseta": s["par"][mt.AMPLIA]["camiseta"]["res"]["ac"],
           "pantalon": s["par"][mt.AMPLIA]["pantalon"]["res"]["ac"]}
    print(f"  Sonnet: deteccion {pct(ref['det'])}, camiseta {pct(ref['camiseta'])}"
          f", pantalon {pct(ref['pantalon'])}")
    for m in MODELOS:
        if (m, "dos") not in resultados:
            continue
        r = resultados[(m, "dos")]
        a = r["par"][mt.AMPLIA]
        val = {"det": r["det"]["ac"], "camiseta": a["camiseta"]["res"]["ac"],
               "pantalon": a["pantalon"]["res"]["ac"]}
        # Margen de 1e-9 para que una diferencia de exactamente 10 puntos no
        # falle por redondeo de coma flotante
        ok = {k: val[k] - ref[k] >= -UMBRAL_PP - 1e-9 for k in val}
        n = a["camiseta"]["pasadas"] + a["pantalon"]["pasadas"]
        con_patron = sum(a[c]["res"]["tpg"] * a[c]["pasadas"]
                         for c in ("camiseta", "pantalon"))
        tpg = con_patron / n
        real = sum(a[c]["patron_real"] for c in ("camiseta", "pantalon")) / n
        ok["tpg"] = tpg >= TPG_MINIMO - 1e-9
        print(f"  {m}: " + ", ".join(
            f"{k} {pp(val[k] - ref[k])} {'cumple' if ok[k] else 'NO cumple'}"
            for k in ("det", "camiseta", "pantalon"))
              + f"; TPG {pct(tpg)} ({round(con_patron)} de {n}) "
              f"{'cumple' if ok['tpg'] else 'NO cumple'} [patron en la pasada "
              f"real, cualquier prenda: {pct(real)}] -> "
              f"{'SUFICIENTE' if all(ok.values()) else 'NO SUFICIENTE'}")

    # ---------------- Contraste con NGL ----------------
    print("\n=== Contraste con NGL: dos etapas - una llamada (A = una, B = dos)")
    for m in CON_UNA:
        if (m, "una") not in resultados or (m, "dos") not in resultados:
            continue
        dos, una = resultados[(m, "dos")]["ids"], resultados[(m, "una")]["ids"]
        r = comparar_deteccion(todos, una["prendas"], dos["prendas"], gt_det)
        print(f"  {m} deteccion: {pp(r['completo']['diferencia'])} "
              f"{ic(r['completo']['ic'])}")
        for c in ("camiseta", "pantalon"):
            for regla in mt.REGLAS:
                rc = comparar_parametros(todos, una[c], dos[c], regla)
                print(f"  {m} {c} ({regla}): AC {pp(rc['ac']['diferencia'])} "
                      f"{ic(rc['ac']['ic'])}; coste "
                      f"{rc['coste']['diferencia']:+.5f} USD por pasada")
    print("  Sonnet, version anterior (P4.13a frente a K1; informativo):")
    r = comparar_deteccion(todos, SONNET_ANTERIOR["una"]["prendas"],
                           SONNET_ANTERIOR["dos"]["prendas"], gt_det)
    print(f"    deteccion: {pp(r['completo']['diferencia'])} "
          f"{ic(r['completo']['ic'])}")
    for c in ("camiseta", "pantalon"):
        for regla in mt.REGLAS:
            rc = comparar_parametros(todos, SONNET_ANTERIOR["una"][c],
                                     SONNET_ANTERIOR["dos"][c], regla)
            print(f"    {c} ({regla}): AC {pp(rc['ac']['diferencia'])} "
                  f"{ic(rc['ac']['ic'])}")

    if args.csv:
        # Columnas en el orden en que aparecen por primera vez (fijo). Antes
        # se ordenaban con un set y los empates dependian de la semilla de
        # hash de Python: mismos valores, columnas en otro orden (2026-11-26)
        campos = list(dict.fromkeys(k for f in filas_csv for k in f))
        with open(args.csv, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=campos)
            w.writeheader()
            for fila in filas_csv:
                w.writerow({k: (round(v, 6) if isinstance(v, float) else v)
                            for k, v in fila.items()})
        print(f"\nCSV: {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
