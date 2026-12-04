"""el conjunto de deteccion v3 solo cambia P20.

La v2 se conserva tal cual en data/entrada/anteriores/ para dar las dos
puntuaciones; la v3 admite ademas la falda de vuelo en "un vestido camisero
hasta la rodilla" (2026-11-23).
"""

from pathlib import Path

import metricas_prenda as mp

RAIZ = Path(__file__).resolve().parent.parent
V2 = RAIZ / "data" / "entrada" / "anteriores" / "ground_truth_prendas_v2.yaml"


def test_versiones():
    assert mp.cargar_ground_truth()["version"] == "v3"
    assert mp.cargar_ground_truth(V2)["version"] == "v2"


def test_solo_cambia_p20_y_solo_anade_la_falda_de_vuelo():
    v2 = {c["id"]: c for c in mp.cargar_ground_truth(V2)["casos"]}
    v3 = {c["id"]: c for c in mp.cargar_ground_truth()["casos"]}
    assert set(v2) == set(v3)
    distintos = {i for i in v2 if v2[i]["esperado"] != v3[i]["esperado"]}
    assert distintos == {"P20"}
    assert v2["P20"]["descripcion"] == v3["P20"]["descripcion"]
    antes = v2["P20"]["esperado"]["bottom"]["uno_de"]
    despues = v3["P20"]["esperado"]["bottom"]["uno_de"]
    assert despues == antes + ["SkirtCircle"]
    for parte in ("upper", "wb"):
        assert v2["P20"]["esperado"][parte] == v3["P20"]["esperado"][parte]


def test_la_falda_de_vuelo_acierta_en_v3_y_no_en_v2():
    pasada = {"caso_id": "P20", "ejecucion_id": "prueba", "valido": True,
              "prenda_detectada": {"upper": "Shirt", "bottom": "SkirtCircle",
                                   "wb": None},
              "intentos": [], "correcciones": []}
    v2 = mp.evaluar(mp.cargar_ground_truth(V2), [pasada])
    v3 = mp.evaluar(mp.cargar_ground_truth(), [pasada])
    assert v2["resultado"]["completo"] == 0.0
    assert v3["resultado"]["completo"] == 1.0
