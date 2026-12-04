"""Correcciones por modelo y configuracion (comparacion de modelos y Sonnet final).

Comprobacion de solo lectura sobre el registro de evidencia, como
`comparar_modelos.py`, del que toma las mismas ejecuciones. No forma parte del
sistema ni cambia ninguna metrica.

Por modelo y configuracion (deteccion + camiseta + pantalon juntas):
  - correccion de la prenda: pasadas en las que un error de E1 se devolvio a
    E1 (`correcciones` con `etapa == "e1"` y `reintento`);
  - correccion de los parametros: lo mismo con `etapa == "e3"`;
  - reintento de la llamada unica (configuracion k1, `etapa == "una"`);
  - de esas, cuantas acabaron bien: patron apto (`patron_apto`) o,
    en la ejecucion de solo deteccion, que no genera patron, una prenda que
    pasa las comprobaciones (`valido`). "Acabar bien" no implica acertar;
  - el tipo de error, por el mensaje registrado;
  - las pasadas con un segundo fallo del modelo despues del unico reintento;
  - las respuestas "no se puede hacer" (prenda vacia), que se paran sin
    corregir porque son una respuesta valida, no un error.

Uso:
  python scripts/tabla_correcciones.py
"""

import sys
from collections import Counter
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "scripts"))

import metricas as mt  # noqa: E402
from comparar_modelos import CON_UNA, MODELOS, NOMBRE, SONNET, buscar  # noqa: E402

CONJUNTOS = ("prendas", "camiseta", "pantalon")
TIPOS = [("necesita cin", "falda sin cinturilla"),
         ("TotalLength", "mas larga que el suelo"),
         ("no existe", "campo que no existe"),
         ("fuera del rango", "fuera de rango"),
         ("tiene que ser un numero", "tipo equivocado"),
         ("JSON", "JSON no valido")]


def tipos_de(correccion: dict) -> list:
    m = correccion["mensaje"]
    return [nombre for clave, nombre in TIPOS if clave in m] or [correccion["tipo"]]


def resumen(registros: list) -> dict:
    d = {"pasadas": len(registros), "vacia": 0, "segundo_fallo": 0,
         "tipos": Counter()}
    for etapa in ("e1", "e3", "una"):
        d[etapa], d[etapa + "_bien"] = 0, 0
    for r in registros:
        cs = r.get("correcciones") or []
        bien = (r["valido"] is True if r.get("configuracion") == "e1"
                else mt.patron_apto(r))
        d["vacia"] += any(c["tipo"] == "prenda_vacia" for c in cs)
        reintentos = [c for c in cs if c["reintento"]]
        for c in reintentos:
            d[c["etapa"]] += 1
            d[c["etapa"] + "_bien"] += bien
            d["tipos"].update(tipos_de(c))
        d["segundo_fallo"] += bool(reintentos) and any(
            not c["reintento"] and c["imputable_modelo"] for c in cs)
    return d


def main() -> int:
    todos = mt.leer_registros(mt.REGISTRO)
    filas = [("claude-sonnet-5-5", "dos", [SONNET[c] for c in CONJUNTOS])]
    for modelo in MODELOS:
        for conf in ("dos", "una") if modelo in CON_UNA else ("dos",):
            filas.append((modelo, conf, [buscar(todos, NOMBRE[conf][c], modelo)
                                         for c in CONJUNTOS]))
    print(f"{'modelo':22s}{'conf':6s}{'pasadas':>8s}{'prenda':>10s}"
          f"{'param.':>10s}{'una':>10s}{'2.o fallo':>10s}{'no se puede':>12s}"
          "  tipos")
    for modelo, conf, ids in filas:
        regs = [r for i in ids for r in mt.filtrar_ejecucion(todos, i)]
        d = resumen(regs)
        celda = {e: f"{d[e]} ({d[e + '_bien']})" for e in ("e1", "e3", "una")}
        tipos = "; ".join(f"{k} {v}" for k, v in d["tipos"].most_common())
        print(f"{modelo:22s}{conf:6s}{d['pasadas']:>8d}{celda['e1']:>10s}"
              f"{celda['e3']:>10s}{celda['una']:>10s}{d['segundo_fallo']:>10d}"
              f"{d['vacia']:>12d}  {tipos or '-'}")
    print("\nEntre parentesis, las que acabaron bien: patron apto o, en la "
          "deteccion, prenda que pasa las comprobaciones.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
