"""Tests de las metricas de deteccion de prenda (`src/metricas_prenda.py`).

Con un conjunto pequeno inventado se comprueba cada calculo del plan de
analisis; con el conjunto real, que las lineas base coinciden con la cuenta
independiente previa (otra implementacion, con la regla de las
combinaciones escrita a mano). No se llama al LLM.
"""

import pytest

import metricas_prenda as mp

ARRIBA = {"upper": "Shirt", "bottom": None, "wb": None}
FALDA = {"upper": None, "bottom": "SkirtCircle", "wb": "StraightWB"}
VESTIDO = {"upper": "FittedShirt", "bottom": "SkirtCircle", "wb": None}

# Dos casos: uno exacto y uno con celdas abiertas
GT = {"version": "prueba", "casos": [
    {"id": "A", "tipo": "catalogo", "esperado": dict(ARRIBA)},
    {"id": "B", "tipo": "sin_nombre",
     "esperado": {"upper": {"uno_de": ["FittedShirt", "Shirt"]},
                  "bottom": "SkirtCircle", "wb": "indiferente"}},
    {"id": "D", "tipo": "dos_prendas", "tambien_vale": "dos_prendas",
     "esperado": {"upper": "Shirt", "bottom": "Pants", "wb": "indiferente"}},
]}


def _campos(piezas):
    return {"parte_arriba": piezas["upper"], "parte_abajo": piezas["bottom"],
            "cinturilla": piezas["wb"]}


def pasada(caso, piezas, primera=None, ejecucion="E", aviso=None):
    """Una pasada e1e3. Con `primera`, E1 reintento y su primer intento dio
    esa prenda (None = no valido)."""
    intentos, correcciones = [], []
    if primera is not None:
        intentos.append({"etapa": "e1", "valido": True,
                         "parametros": _campos(primera)})
        correcciones.append({"etapa": "e1", "reintento": True})
    intentos.append({"etapa": "e1", "valido": piezas is not None,
                     "parametros": None if piezas is None else _campos(piezas)})
    linea = {"caso_id": caso, "ejecucion_id": ejecucion,
             "prenda_detectada": piezas, "intentos": intentos,
             "correcciones": correcciones}
    if aviso:
        linea["aviso"] = aviso
    return linea


# --- Celdas ----------------------------------------------------------------------

def test_celdas_exactas_uno_de_e_indiferente():
    b = GT["casos"][1]
    assert set(mp.evaluables(b)) == {"upper", "bottom"}      # wb indiferente
    assert set(mp.exactas(b)) == {"bottom"}                   # upper es uno_de
    assert mp.acierta_completo(b, VESTIDO)                    # wb no cuenta
    assert mp.acierta_completo(b, {**VESTIDO, "upper": "Shirt"})
    assert not mp.acierta_completo(b, FALDA)
    assert not mp.acierta_completo(b, None)                   # sin prenda


def test_aviso_de_dos_prendas_solo_vale_donde_se_admite():
    d, a = GT["casos"][2], GT["casos"][0]
    assert mp.acierta_completo(d, None, aviso="dos_prendas")
    assert not mp.acierta_completo(a, None, aviso="dos_prendas")


# --- Metricas con el caso como unidad -------------------------------------------

def test_acierto_completo_es_media_sobre_casos():
    # A: 2 de 2 bien; B: 1 de 2 bien -> (1 + 0.5) / 2 = 0.75 (media por caso,
    # no 3 de 4 pasadas)
    regs = [pasada("A", ARRIBA), pasada("A", ARRIBA),
            pasada("B", VESTIDO), pasada("B", FALDA)]
    r = mp.evaluar(GT, regs)
    assert r["resultado"]["completo"] == pytest.approx(0.75)
    assert r["casos"] == 2 and r["pasadas"] == 4


def test_estricto_y_por_pieza():
    regs = [pasada("A", ARRIBA), pasada("B", FALDA)]
    r = mp.evaluar(GT, regs)["resultado"]
    # B con FALDA: upper (uno_de) falla, bottom (exacta) acierta
    assert r["estricto"] == pytest.approx((1.0 + 1.0) / 2)   # A 3/3, B 1/1
    assert r["upper"] == pytest.approx((1.0 + 0.0) / 2)
    assert r["bottom"] == pytest.approx(1.0)
    assert r["wb"] == pytest.approx(1.0)                      # solo A la evalua


def test_estabilidad():
    regs = [pasada("A", ARRIBA), pasada("A", ARRIBA),
            pasada("B", VESTIDO), pasada("B", {**VESTIDO, "upper": "Shirt"})]
    # B acierta en las dos, pero con prendas distintas: no es estable
    r = mp.evaluar(GT, regs)["resultado"]
    assert r["estabilidad"] == pytest.approx(0.5)
    assert r["completo"] == pytest.approx(1.0)


def test_a_la_primera_frente_a_tras_corregir():
    # B: E1 dio primero una falda suelta (imposible), y tras el reintento,
    # el vestido
    suelta = {"upper": None, "bottom": "SkirtCircle", "wb": None}
    regs = [pasada("A", ARRIBA), pasada("B", VESTIDO, primera=suelta)]
    r = mp.evaluar(GT, regs)
    assert r["resultado"]["completo"] == pytest.approx(1.0)
    assert r["a_la_primera"]["completo"] == pytest.approx(0.5)
    assert r["con_reintento_e1"] == 1


def test_por_grupo_e_intervalos():
    regs = [pasada("A", ARRIBA), pasada("B", FALDA)]
    r = mp.evaluar(GT, regs, remuestreos=200)
    assert r["por_grupo"]["catalogo"]["completo"] == 1.0
    assert r["por_grupo"]["sin_nombre"]["completo"] == 0.0
    inferior, superior = r["intervalos"]["completo"]
    assert 0.0 <= inferior <= 0.5 <= superior <= 1.0


def test_errores_de_uso():
    with pytest.raises(ValueError, match="mezcladas"):
        mp.evaluar(GT, [pasada("A", ARRIBA, ejecucion="E"),
                        pasada("B", VESTIDO, ejecucion="F")])
    with pytest.raises(ValueError, match="no es de una ejecucion con E1"):
        mp.evaluar(GT, [{"caso_id": "A", "ejecucion_id": "E"}])


# --- Lineas base: cruce con la cuenta independiente --------------------

def test_combinaciones_de_la_especificacion():
    assert len(mp.todas_las_combinaciones()) == 81
    # 75 aptas para PyGarment, menos la #69 = 74
    assert len(mp.combinaciones_aptas()) == 74


def test_lineas_base_de_la_v1_coinciden_con_p4_10a():
    """Cuenta con otra implementacion, sobre los 42 casos de la v1):
    siempre "camiseta" 7 de 42 = 16,7 %; azar entre las 74 aptas, 4,9 %.
    La v1 sale de la v2 conservada (la v3 cambio P20)."""
    gt = mp.cargar_ground_truth(mp.RAIZ_REPO / "data" / "entrada" / "anteriores"
                                / "ground_truth_prendas_v2.yaml")
    v1 = {**gt, "casos": [c for c in gt["casos"] if c["id"] not in ("P45", "P46")]}
    assert len(v1["casos"]) == 42
    combo, constante = mp.linea_base_constante(v1)
    assert combo == {"upper": "Shirt", "bottom": None, "wb": None}
    assert constante == pytest.approx(7 / 42)
    assert mp.linea_base_azar(v1) == pytest.approx(0.049, abs=0.0005)


def test_main_sin_ejecucion_imprime_las_lineas_base(capsys):
    assert mp.main([]) == 0
    salida = capsys.readouterr().out
    assert "Lineas base sin modelo, sobre 44 casos" in salida
    assert "74 combinaciones aptas" in salida


def test_main_puntua_una_ejecucion(tmp_path, capsys):
    import json
    ruta = tmp_path / "r.jsonl"
    ruta.write_text(json.dumps({**pasada("P01", ARRIBA), "ejecucion_id": "X"}),
                    encoding="utf-8")
    assert mp.main(["--registro", str(ruta), "--ejecucion", "X"]) == 0
    assert "1 pasadas, 1 casos" in capsys.readouterr().out
    assert mp.main(["--registro", str(ruta), "--ejecucion", "nada"]) == 2


# --- Una sola llamada (K1) ------------------------------------------------

def pasada_una(caso, piezas, primera=None, ejecucion="K"):
    """Una pasada k1. Con `primera`, reintento y su primer intento dio esa
    prenda."""
    intentos, correcciones = [], []
    if primera is not None:
        intentos.append({"etapa": "una", "valido": True,
                         "parametros": {"prenda": _campos(primera),
                                        "parametros": {}}})
        correcciones.append({"etapa": "una", "reintento": True})
    intentos.append({"etapa": "una", "valido": True,
                     "parametros": {"prenda": _campos(piezas),
                                    "parametros": {}}})
    return {"caso_id": caso, "ejecucion_id": ejecucion,
            "prenda_detectada": piezas, "intentos": intentos,
            "correcciones": correcciones}


def test_a_la_primera_con_una_sola_llamada():
    r = pasada_una("A", ARRIBA, primera=FALDA)
    assert mp.prenda_a_la_primera(r) == FALDA
    assert mp.prenda_final(r) == ARRIBA
    e = mp.evaluar(GT, [r])
    assert e["resultado"]["completo"] == 1.0
    assert e["a_la_primera"]["completo"] == 0.0
    assert e["con_reintento_e1"] == 1


def test_comparar_emparejada_por_caso():
    a = [pasada("A", ARRIBA, ejecucion="A"), pasada("B", VESTIDO, ejecucion="A")]
    b = [pasada_una("A", ARRIBA, ejecucion="B"),
         pasada_una("B", FALDA, ejecucion="B")]
    r = mp.comparar(GT, a, b, remuestreos=200)
    assert r["completo"]["a"] == 1.0 and r["completo"]["b"] == 0.5
    assert r["completo"]["diferencia"] == pytest.approx(-0.5)
    lo, hi = r["completo"]["ic"]
    assert -1.0 <= lo <= -0.5 <= hi <= 0.0
    igual = mp.comparar(GT, a, a, remuestreos=50)
    assert igual["completo"]["diferencia"] == 0.0
    assert igual["completo"]["ic"] == (0.0, 0.0)
    with pytest.raises(ValueError, match="mismos casos"):
        mp.comparar(GT, a, b[:1], remuestreos=0)
