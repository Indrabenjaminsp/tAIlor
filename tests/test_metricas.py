"""Tests del calculo de metricas v2. No llaman al LLM.

Se usa un ground truth de juguete y registros sinteticos escritos a mano, para
poder afirmar el resultado exacto de cada metrica. La idea es comprobar que las
cuentas estan bien **antes** de gastar dinero en llamadas reales.
"""

import json

import pytest

import metricas
from metricas import (POR_DEFECTO, acierta, cargar_ground_truth, es_guarda,
                      evaluar, linea_base_todo_null, tabla_de_celdas,
                      valor_efectivo)

# Defectos reales de t-shirt.yaml, fijados aqui para no depender del submodulo
# en los tests de calculo puro.
DEFECTOS = {
    "largo_cuerpo": 1.2,
    "holgura": 1.05,
    "sin_mangas": False,
    "largo_manga": 0.3,
    "escote": "CircleNeckHalf",
    "profundidad_escote": 0.4,
    "escote_trasero": "CircleNeckHalf",
}

VERIFICADO = {"arbol": [], "configuracion_prenda": [], "autointerseccion": False}


@pytest.fixture
def espec_falsa():
    """Arbol minimo con los defectos de arriba, con la forma que espera el codigo."""
    return {
        "shirt": {"length": {"v": 1.2}, "width": {"v": 1.05}},
        "sleeve": {"sleeveless": {"v": False}, "length": {"v": 0.3}},
        "collar": {"f_collar": {"v": "CircleNeckHalf"},
                   "fc_depth": {"v": 0.4},
                   "b_collar": {"v": "CircleNeckHalf"}},
    }


@pytest.fixture
def gt():
    """Un caso con contenido: dos celdas pedidas, una inerte y cuatro al defecto."""
    return {
        "casos": [{
            "id": "T1",
            "descripcion": "camiseta de tirantes, ancha",
            "esperado": {
                "largo_cuerpo": POR_DEFECTO,
                "holgura": [1.12, 1.25],
                "sin_mangas": True,
                "largo_manga": "indiferente",
                "escote": POR_DEFECTO,
                "profundidad_escote": POR_DEFECTO,
                "escote_trasero": POR_DEFECTO,
            },
        }]
    }


@pytest.fixture
def gt_guarda():
    """Un caso de guarda: todo al defecto, como V1, V2 y N1."""
    return {"casos": [{"id": "G1", "descripcion": "una camiseta normal",
                       "esperado": dict.fromkeys(DEFECTOS, POR_DEFECTO)}]}


def pasada(caso_id="T1", coste=0.0, **campos):
    """Una pasada completa y verificada: lo no indicado va a null."""
    return {"caso_id": caso_id, "valido": True,
            "parametros": {c: campos.get(c) for c in DEFECTOS},
            "patron_generado": True, "verificaciones": dict(VERIFICADO),
            "coste_usd": coste}


def invalida(caso_id="G1"):
    """Como la escribe extraer_parametros.py al fallar."""
    return {"caso_id": caso_id, "valido": False, "parametros": None,
            "error": "ValidationError: holgura fuera de rango"}


def resultado(gt, registros, espec):
    return evaluar(gt, registros, espec)["resultado"]


BIEN = dict(holgura=1.2, sin_mangas=True)          # acierta las dos pedidas de T1


# --------------------------------------------------------------------------
# Piezas sueltas
# --------------------------------------------------------------------------

def test_null_se_normaliza_al_defecto():
    """`null` es el defecto, porque es lo que hace patron."""
    assert valor_efectivo(None, 1.05) == 1.05
    assert valor_efectivo(1.2, 1.05) == 1.2


@pytest.mark.parametrize("valor, esperado_ok", [
    (1.12, True),    # extremo inferior incluido
    (1.25, True),    # extremo superior incluido
    (1.18, True),
    (1.11, False),
    (1.26, False),
])
def test_los_intervalos_incluyen_sus_extremos(valor, esperado_ok):
    assert acierta([1.12, 1.25], valor, 1.05) is esperado_ok


@pytest.mark.parametrize("valor, esperado_ok", [
    ("CircleNeckHalf", True),
    ("VNeckHalf", True),
    ("SquareNeckHalf", False),
])
def test_celda_uno_de_acierta_con_cualquiera_de_sus_opciones(valor, esperado_ok):
    """varias respuestas validas para un parametro de opciones."""
    celda = {"uno_de": ["CircleNeckHalf", "VNeckHalf"]}
    assert acierta(celda, valor, "CircleNeckHalf") is esperado_ok


def test_celda_uno_de_cuenta_como_pedida(gt, espec_falsa):
    """Pide algo, asi que el caso deja de ser de guarda y la celda va a Ped_c."""
    esperado = gt["casos"][0]["esperado"]
    esperado["escote"] = {"uno_de": ["CircleNeckHalf", "VNeckHalf"]}
    assert es_guarda({"escote": esperado["escote"],
                      "holgura": POR_DEFECTO}) is False
    (fila,) = tabla_de_celdas(gt, [pasada(escote="VNeckHalf", **BIEN)], espec_falsa)
    assert "escote" in fila.pedidas and fila.h["escote"] is True


def test_celda_al_defecto_acierta_con_null_y_con_el_valor_explicito():
    assert acierta(POR_DEFECTO, valor_efectivo(None, 0.3), 0.3) is True
    assert acierta(POR_DEFECTO, valor_efectivo(0.3, 0.3), 0.3) is True
    assert acierta(POR_DEFECTO, valor_efectivo(0.9, 0.3), 0.3) is False


def test_guarda_se_deduce_del_ground_truth(gt, gt_guarda):
    assert es_guarda(gt_guarda["casos"][0]["esperado"]) is True
    assert es_guarda(gt["casos"][0]["esperado"]) is False


def test_los_casos_de_guarda_del_conjunto_real():
    # v3: F5, "sin capucha ni cuello", tambien es de guarda
    casos = cargar_ground_truth()["casos"]
    assert {c["id"] for c in casos if es_guarda(c["esperado"])} == {
        "V1", "V2", "N1", "F5"}


def test_la_celda_inerte_no_entra_en_la_tabla(gt, espec_falsa):
    """`largo_manga` con sin_mangas=True no cuenta, valga lo que valga."""
    (fila,) = tabla_de_celdas(gt, [pasada(largo_manga=1.15, **BIEN)], espec_falsa)
    assert "largo_manga" not in fila.h
    assert len(fila.h) == 6                      # 7 campos - 1 inerte
    assert fila.pedidas == {"holgura", "sin_mangas"}


# --------------------------------------------------------------------------
# Una metrica, un test
# --------------------------------------------------------------------------

def test_pasada_perfecta_puntua_todo_a_uno(gt, espec_falsa):
    r = resultado(gt, [pasada(**BIEN)], espec_falsa)
    assert r["tpg"] == r["ap"] == r["anp"] == r["cont"] == r["ac"] == 1.0
    assert r["ti"] is None                       # no hay casos de guarda


def test_tpg_exige_patron_y_todas_las_verificaciones(gt, espec_falsa):
    sin_patron = {**pasada(**BIEN), "patron_generado": False}
    cruzado = {**pasada(**BIEN), "verificaciones": {**VERIFICADO,
                                                    "autointerseccion": True}}
    arbol_roto = {**pasada(**BIEN), "verificaciones": {**VERIFICADO,
                                                       "arbol": ["x: fuera"]}}
    largo = {**pasada(**BIEN), "verificaciones": {
        **VERIFICADO, "configuracion_prenda": ["assert_total_length: ..."]}}
    v1 = {k: v for k, v in pasada(**BIEN).items() if k != "verificaciones"}
    for mala in (sin_patron, cruzado, arbol_roto, largo, v1):
        assert resultado(gt, [pasada(**BIEN), mala], espec_falsa)["tpg"] == 0.5


def test_ap_mide_solo_lo_pedido(gt, espec_falsa):
    r = resultado(gt, [pasada(holgura=1.5, sin_mangas=True)], espec_falsa)
    assert r["ap"] == 0.5                         # acierta sin_mangas, falla holgura
    assert r["anp"] == 1.0                        # lo no pedido sigue intacto


def test_anp_mide_si_estropea_lo_no_pedido(gt, espec_falsa):
    r = resultado(gt, [pasada(escote="VNeckHalf", **BIEN)], espec_falsa)
    assert r["ap"] == 1.0
    assert r["anp"] == pytest.approx(3 / 4)


def test_rellenar_con_el_defecto_no_baja_anp_pero_si_la_contencion(gt, espec_falsa):
    """Devolver el propio defecto en vez de null da el mismo patron (ANP
    intacta) pero es rellenar algo que no se pidio (Cont baja)."""
    r = resultado(gt, [pasada(escote="CircleNeckHalf", **BIEN)], espec_falsa)
    assert r["anp"] == 1.0
    assert r["cont"] == pytest.approx(3 / 4)


def test_ac_es_todo_o_nada_y_exige_patron(gt, espec_falsa):
    un_fallo = pasada(holgura=1.5, sin_mangas=True)
    sin_patron = {**pasada(**BIEN), "patron_generado": False}
    assert resultado(gt, [un_fallo], espec_falsa)["ac"] == 0.0
    assert resultado(gt, [sin_patron], espec_falsa)["ac"] == 0.0
    assert resultado(gt, [pasada(**BIEN), un_fallo], espec_falsa)["ac"] == 0.5


def test_ti_cuenta_las_pasadas_de_guarda_que_cambian_algo(gt_guarda, espec_falsa):
    contenida = pasada("G1")
    inventa = pasada("G1", holgura=1.2)
    r = resultado(gt_guarda, [contenida, inventa], espec_falsa)
    assert r["ti"] == 0.5
    assert r["ac"] is None                       # no hay casos con contenido


def test_estabilidad_es_del_veredicto_no_del_valor(gt, espec_falsa):
    """1.2 y 1.18 aciertan las dos: el veredicto es estable aunque el valor no."""
    r = evaluar(gt, [pasada(**BIEN), pasada(holgura=1.18, sin_mangas=True)],
                espec_falsa)
    assert r["resultado"]["estab"] == 1.0
    assert r["diagnostico"]["estabilidad_valor"] == pytest.approx(5 / 6)


def test_estabilidad_detecta_un_veredicto_que_cambia(gt, espec_falsa):
    r = resultado(gt, [pasada(**BIEN), pasada(holgura=1.5, sin_mangas=True)],
                  espec_falsa)
    assert r["estab"] == pytest.approx(5 / 6)     # solo holgura cambia de veredicto


def test_coste_es_la_media_por_pasada(gt, espec_falsa):
    r = resultado(gt, [pasada(coste=0.01, **BIEN), pasada(coste=0.03, **BIEN)],
                  espec_falsa)
    assert r["coste"] == pytest.approx(0.02)


def test_micro_queda_como_diagnostico(gt, espec_falsa):
    r = evaluar(gt, [pasada(holgura=1.5, sin_mangas=True)], espec_falsa)
    assert r["diagnostico"]["micro"] == pytest.approx(5 / 6)
    assert "micro" not in r["resultado"]


# --------------------------------------------------------------------------
# Pasadas invalidas: nunca puntuan como "todo null"
# --------------------------------------------------------------------------

def test_invalida_en_caso_de_guarda_suspende(gt_guarda, espec_falsa):
    r = evaluar(gt_guarda, [invalida()], espec_falsa)
    assert r["pasadas_invalidas"] == 1
    assert r["resultado"]["anp"] == 0.0
    assert r["resultado"]["ti"] == 1.0
    assert r["resultado"]["tpg"] == 0.0


def test_valido_false_sin_clave_parametros_tambien_es_invalida(gt_guarda, espec_falsa):
    linea = {"caso_id": "G1", "valido": False, "error": "APIError"}
    assert evaluar(gt_guarda, [linea], espec_falsa)["pasadas_invalidas"] == 1


def test_invalida_queda_fuera_de_la_contencion(gt_guarda, espec_falsa):
    r = resultado(gt_guarda, [pasada("G1"), invalida()], espec_falsa)
    assert r["cont"] == 1.0                      # solo cuenta la valida
    assert resultado(gt_guarda, [invalida()], espec_falsa)["cont"] is None


def test_invalida_entre_validas_es_inestable(gt_guarda, espec_falsa):
    r = resultado(gt_guarda, [pasada("G1"), invalida()], espec_falsa)
    assert r["estab"] == 0.0


def test_la_valida_todo_null_aprueba_la_guarda(gt_guarda, espec_falsa):
    """Devolver todo null en un caso de guarda es la respuesta correcta."""
    r = resultado(gt_guarda, [pasada("G1")], espec_falsa)
    assert r["ti"] == 0.0 and r["anp"] == 1.0 and r["cont"] == 1.0


# --------------------------------------------------------------------------
# Registros y ejecuciones
# --------------------------------------------------------------------------

def test_se_ignoran_registros_de_casos_desconocidos(gt, espec_falsa):
    registros = [pasada(**BIEN), {"caso_id": "OTRO", "parametros": {}},
                 {"descripcion": "prueba suelta sin caso_id"}]
    assert evaluar(gt, registros, espec_falsa)["pasadas"] == 1


def de(ejecucion_id, registro):
    return {**registro, "ejecucion_id": ejecucion_id}


@pytest.fixture
def registro_dos_ejecuciones():
    """Dos evaluaciones del mismo caso en el mismo registro: una acierta, otra no."""
    return [de("A", pasada(**BIEN)),
            de("A", pasada(**BIEN)),
            de("B", pasada(holgura=1.5, sin_mangas=True)),
            {"descripcion": "prueba suelta, sin caso_id ni ejecucion"}]


def test_dos_ejecuciones_se_puntuan_por_separado(gt, espec_falsa,
                                                 registro_dos_ejecuciones):
    a = metricas.filtrar_ejecucion(registro_dos_ejecuciones, "A")
    b = metricas.filtrar_ejecucion(registro_dos_ejecuciones, "B")
    assert resultado(gt, a, espec_falsa)["ac"] == 1.0
    assert resultado(gt, b, espec_falsa)["ac"] == 0.0
    assert evaluar(gt, a, espec_falsa)["pasadas"] == 2


def test_evaluar_rechaza_ejecuciones_mezcladas(gt, espec_falsa,
                                               registro_dos_ejecuciones):
    with pytest.raises(ValueError, match="A.*B"):
        evaluar(gt, registro_dos_ejecuciones, espec_falsa)


def test_elegir_ejecucion_sin_ninguna_devuelve_none():
    assert metricas.elegir_ejecucion([{"descripcion": "suelta"}]) is None


def test_elegir_ejecucion_con_una_sola_la_usa():
    assert metricas.elegir_ejecucion([de("A", pasada())]) == "A"


def test_elegir_ejecucion_con_varias_obliga_a_elegir(registro_dos_ejecuciones):
    with pytest.raises(ValueError, match="A.*B"):
        metricas.elegir_ejecucion(registro_dos_ejecuciones)
    assert metricas.elegir_ejecucion(registro_dos_ejecuciones, "B") == "B"


def test_elegir_ejecucion_inexistente_es_error(registro_dos_ejecuciones):
    with pytest.raises(ValueError, match="Z"):
        metricas.elegir_ejecucion(registro_dos_ejecuciones, "Z")


# --------------------------------------------------------------------------
# Linea base
# --------------------------------------------------------------------------

def test_linea_base_de_juguete(gt, espec_falsa):
    """No entiende nada: acierta las 4 celdas al defecto y falla las 2 pedidas."""
    r = linea_base_todo_null(gt, espec_falsa)["resultado"]
    assert r["ap"] == 0.0 and r["anp"] == 1.0 and r["ac"] == 0.0


def test_linea_base_de_la_v1_coincide_con_las_cuentas_a_mano():
    """Metricas sobre el ground truth v1: AP 17,6 % (3 de 17: manga corta y cuello
    redondo de E1, escote de C1, que son justo el defecto), ANP 100 %, AC 0 %,
    TI 0 %. La micro, ahora diagnostico, 79,7 % (55 de 69).
    (Borrador-2: AP 2 de 16; C1 no pedia el escote.)

    Desde la v3 se calcula sobre los 10 casos de la v1, que no han
    cambiado: sus numeros siguen valiendo."""
    gt = cargar_ground_truth()
    gt = {**gt, "casos": [c for c in gt["casos"] if c["id"] in CASOS_V1]}
    r = linea_base_todo_null(gt)
    assert r["resultado"]["ap"] == pytest.approx(3 / 17)
    assert r["resultado"]["anp"] == 1.0
    assert r["resultado"]["ac"] == 0.0
    assert r["resultado"]["ti"] == 0.0
    assert r["resultado"]["tpg"] == r["resultado"]["cont"] == 1.0
    assert r["diagnostico"]["micro"] == pytest.approx(55 / 69)


CASOS_V1 = {"E1", "E2", "E3", "V1", "V2", "N1", "N2", "C1", "S1", "S2"}


def test_linea_base_de_la_v3():
    """v3, los 17 casos, con la linea base de siempre, que simula la
    ficha de 7 campos (los campos nuevos no son celdas: las pasadas reales con
    la ficha completa si los puntuan, `esperado_de_la_pasada`).
    AP 5 de 26: las celdas pedidas de los 7 campos (17 de la v1 + 9 de F1-F7);
    aciertan gratis las 3 de la v1, la manga corta de F2 ([0.20, 0.40] incluye
    el defecto 0.3) y el escote redondo de F6. AC 1 de 13 (casos que no son de
    guarda): F2, porque sin la solapa como celda solo pide la manga corta.
    Linea base con la ficha completa: aparte."""
    r = linea_base_todo_null(cargar_ground_truth())["resultado"]
    assert r["ap"] == pytest.approx(5 / 26)
    assert r["anp"] == 1.0
    assert r["ac"] == pytest.approx(1 / 13)
    assert r["ti"] == 0.0


# --------------------------------------------------------------------------
# Intervalo de confianza por casos
# --------------------------------------------------------------------------

@pytest.fixture
def gt_dos_casos(gt):
    """T1 y T2 piden lo mismo: dos casos para poder remuestrear."""
    t1 = gt["casos"][0]
    return {"casos": [t1, {**t1, "id": "T2"}]}


def test_el_intervalo_contiene_el_valor_puntual(gt_dos_casos, espec_falsa):
    regs = [pasada("T1", **BIEN), pasada("T2", holgura=1.5, sin_mangas=True)]
    r = evaluar(gt_dos_casos, regs, espec_falsa, remuestreos=500)
    inf, sup = r["intervalos"]["ac"]
    assert r["resultado"]["ac"] == 0.5
    assert inf <= 0.5 <= sup
    assert (inf, sup) == (0.0, 1.0)      # con 2 casos, el intervalo es enorme


def test_con_casos_identicos_el_intervalo_es_un_punto(gt_dos_casos, espec_falsa):
    regs = [pasada("T1", **BIEN), pasada("T2", **BIEN)]
    ic = evaluar(gt_dos_casos, regs, espec_falsa, remuestreos=500)["intervalos"]
    assert ic["ac"] == (1.0, 1.0)
    assert ic["ti"] is None              # no hay guarda en ninguna muestra


def test_misma_semilla_mismo_intervalo(gt_dos_casos, espec_falsa):
    regs = [pasada("T1", **BIEN), pasada("T2", holgura=1.5, sin_mangas=True)]
    tabla = tabla_de_celdas(gt_dos_casos, regs, espec_falsa)
    assert metricas.intervalos(tabla, 300) == metricas.intervalos(tabla, 300)


def test_sin_pasadas_no_hay_intervalo(gt, espec_falsa):
    assert set(metricas.intervalos([], 10).values()) == {None}
    assert evaluar(gt, [pasada(**BIEN)], espec_falsa)["intervalos"] is None


# --------------------------------------------------------------------------
# Comparacion emparejada por caso
# --------------------------------------------------------------------------

def test_comparar_una_ejecucion_consigo_misma_da_diferencia_cero(gt_dos_casos, espec_falsa):
    tabla = tabla_de_celdas(gt_dos_casos, [pasada("T1", **BIEN), pasada("T2", **BIEN)],
                            espec_falsa)
    r = metricas.comparar(tabla, tabla, remuestreos=300)
    assert r["ap"]["diferencia"] == 0.0 and r["ap"]["ic"] == (0.0, 0.0)


def test_comparar_da_b_menos_a_y_el_emparejamiento_no_baja_de_cero(gt_dos_casos, espec_falsa):
    """B arregla T2 y empata en T1: la diferencia por caso nunca es negativa,
    asi que el intervalo emparejado tampoco puede bajar de 0."""
    a = tabla_de_celdas(gt_dos_casos, [pasada("T1", **BIEN),
                                       pasada("T2", holgura=1.5, sin_mangas=True)],
                        espec_falsa)
    b = tabla_de_celdas(gt_dos_casos, [pasada("T1", **BIEN), pasada("T2", **BIEN)],
                        espec_falsa)
    r = metricas.comparar(a, b, remuestreos=500)
    assert (r["ac"]["a"], r["ac"]["b"], r["ac"]["diferencia"]) == (0.5, 1.0, 0.5)
    assert r["ac"]["ic"][0] >= 0.0


def test_comparar_ejecuciones_con_casos_distintos_es_error(gt_dos_casos, espec_falsa):
    a = tabla_de_celdas(gt_dos_casos, [pasada("T1", **BIEN)], espec_falsa)
    b = tabla_de_celdas(gt_dos_casos, [pasada("T2", **BIEN)], espec_falsa)
    with pytest.raises(ValueError):
        metricas.comparar(a, b, remuestreos=10)


def test_main_compara_dos_ejecuciones_del_registro(tmp_path, monkeypatch, gt_dos_casos):
    lineas = [{**pasada(c, **BIEN), "ejecucion_id": e}
              for e in ("A", "B") for c in ("T1", "T2")]
    ruta = tmp_path / "r.jsonl"
    ruta.write_text("".join(json.dumps(l) + "\n" for l in lineas), encoding="utf-8")
    monkeypatch.setattr(metricas, "cargar_ground_truth", lambda ruta=None: gt_dos_casos)
    assert metricas.main(["--registro", str(ruta), "--comparar", "A", "B"]) == 0
    assert metricas.main(["--registro", str(ruta), "--comparar", "A", "Z"]) == 2


# --------------------------------------------------------------------------
# K2: a la primera frente a tras corregir, de la misma ejecucion
# --------------------------------------------------------------------------

MODELO_PRUEBA = "claude-sonnet-5-5"


def intento(valido, parametros=None, entrada=2400, salida=80):
    return {"etapa": "e3", "valido": valido, "tokens_entrada": entrada,
            "tokens_salida": salida,
            "parametros": parametros if valido else None}


def correccion(tipo, reintento=True):
    return {"tras_intento": 1, "tipo": tipo, "etapa": "e3",
            "imputable_modelo": True, "mensaje": f"fallo {tipo}",
            "reintento": reintento}


def con_bucle(caso_id="T1", intentos=None, correcciones=(), **campos):
    """Pasada v0c: la final es `pasada(**campos)`, con sus intentos."""
    final = pasada(caso_id, **campos)
    return {**final, "ejecucion_id": "C", "modelo": {"pedido": MODELO_PRUEBA},
            "intentos": intentos or [intento(True, final["parametros"])],
            "correcciones": list(correcciones)}


def test_sin_reintento_a_la_primera_es_la_misma_pasada():
    r = con_bucle(**BIEN)
    assert metricas.a_la_primera(r) is r


def test_parar_sin_reintento_no_cambia_la_pasada():
    """Un fallo no imputable se registra, pero no hubo segundo intento."""
    r = con_bucle(correcciones=[correccion("arbol", reintento=False)], **BIEN)
    assert metricas.a_la_primera(r) is r


def test_corregida_tras_validacion_era_invalida_a_la_primera():
    final = pasada(**BIEN)["parametros"]
    r = con_bucle(intentos=[intento(False, entrada=2400), intento(True, final, entrada=2600)],
                  correcciones=[correccion("validacion")], **BIEN)
    primera = metricas.a_la_primera(r)
    assert primera["valido"] is False and primera["parametros"] is None
    assert primera["patron_generado"] is False
    assert len(primera["intentos"]) == 1
    assert primera["coste_usd"] == metricas.coste_usd(MODELO_PRUEBA, 2400, 80)
    assert r["valido"] is True                       # el original no se toca


def test_corregida_tras_autointerseccion_era_valida_pero_sin_patron_apto():
    params = pasada(**BIEN)["parametros"]
    r = con_bucle(intentos=[intento(True, params), intento(True, params)],
                  correcciones=[correccion("autointerseccion")], **BIEN)
    primera = metricas.a_la_primera(r)
    assert primera["valido"] is True
    assert primera["parametros"] == params
    assert metricas.patron_apto(primera) is False
    assert metricas.patron_apto(r) is True


def test_k2_mide_lo_que_arregla_la_correccion(gt_dos_casos, espec_falsa):
    """T1 se corrige tras un fallo de validacion; T2 sale bien a la primera."""
    final = pasada(**BIEN)["parametros"]
    dos_llamadas = 2 * metricas.coste_usd(MODELO_PRUEBA, 2400, 80)
    regs = [con_bucle("T1", intentos=[intento(False), intento(True, final)],
                      correcciones=[correccion("validacion")],
                      coste=dos_llamadas, **BIEN),
            con_bucle("T2", **BIEN)]
    primera = tabla_de_celdas(gt_dos_casos, [metricas.a_la_primera(r) for r in regs],
                              espec_falsa)
    final_ = tabla_de_celdas(gt_dos_casos, regs, espec_falsa)
    r = metricas.comparar(primera, final_, remuestreos=300)
    assert (r["ac"]["a"], r["ac"]["b"], r["ac"]["diferencia"]) == (0.5, 1.0, 0.5)
    assert (r["tpg"]["a"], r["tpg"]["b"]) == (0.5, 1.0)
    assert r["coste"]["a"] < r["coste"]["b"]         # el reintento se paga


def test_sin_reintentos_k2_da_diferencia_cero(gt_dos_casos, espec_falsa):
    regs = [con_bucle("T1", **BIEN), con_bucle("T2", **BIEN)]
    primera = tabla_de_celdas(gt_dos_casos, [metricas.a_la_primera(r) for r in regs],
                              espec_falsa)
    r = metricas.comparar(primera, tabla_de_celdas(gt_dos_casos, regs, espec_falsa),
                          remuestreos=300)
    assert all(r[k]["diferencia"] in (0, 0.0, None) for k in metricas.METRICAS)


def test_resumen_cuenta_reintentos_y_corregidas():
    final = pasada(**BIEN)["parametros"]
    regs = [con_bucle("T1", intentos=[intento(False), intento(True, final)],
                      correcciones=[correccion("validacion")], **BIEN),
            con_bucle("T2", correcciones=[correccion("api", reintento=False)], **BIEN)]
    s = metricas.resumen_correccion(regs)
    assert (s["pasadas"], s["con_reintento"], s["corregidas"]) == (2, 1, 1)
    assert s["fallos"] == {("validacion", True): 1, ("api", False): 1}


def test_main_correccion(tmp_path, monkeypatch, gt_dos_casos):
    final = pasada(**BIEN)["parametros"]
    lineas = [con_bucle("T1", intentos=[intento(False), intento(True, final)],
                        correcciones=[correccion("validacion")], **BIEN),
              con_bucle("T2", **BIEN),
              {**pasada("T1", **BIEN), "ejecucion_id": "V0"},     # sin bucle
              {**pasada("T2", **BIEN), "ejecucion_id": "V0"}]
    ruta = tmp_path / "r.jsonl"
    ruta.write_text("".join(json.dumps(l) + "\n" for l in lineas), encoding="utf-8")
    monkeypatch.setattr(metricas, "cargar_ground_truth", lambda ruta=None: gt_dos_casos)
    assert metricas.main(["--registro", str(ruta), "--correccion", "C"]) == 0
    assert metricas.main(["--registro", str(ruta), "--correccion", "V0"]) == 2
    assert metricas.main(["--registro", str(ruta), "--correccion", "Z"]) == 2


def test_main_correccion_con_deteccion_de_prenda(tmp_path, capsys):
    """Con E1, --correccion puntua como --comparar (prenda equivocada = fallo)
    y no se para aunque E1 eligiera otra prenda. Pasadas reales de la comparacion de modelos:
    Luna corrigio S2 dos veces (largo mayor que el suelo), con camiseta +
    falda, y en otras pasadas eligio "ninguna prenda" o el top entallado."""
    ejecucion = "20261124T2111-e1e3-camiseta-gpt-6-luna"
    regs = metricas.filtrar_ejecucion(metricas.leer_registros(), ejecucion)
    assert len({r["esquema"] for r in regs}) > 1       # fichas distintas
    ruta = tmp_path / "r.jsonl"
    ruta.write_text("".join(json.dumps(r) + "\n" for r in regs),
                    encoding="utf-8")
    assert metricas.main(["--registro", str(ruta),
                          "--correccion", ejecucion]) == 0
    salida = capsys.readouterr().out
    assert "Pasadas con reintento: 2  (con patron apto tras corregir: 2)" in salida
    assert "fallo garmentcode" in salida


# --------------------------------------------------------------------------
# Ficha completa (esquema camiseta-v3, ground truth v2)
# --------------------------------------------------------------------------

V3 = metricas.ESQUEMA_COMPLETO
NUEVOS = sorted(set(metricas.RUTAS_COMPLETA) - set(DEFECTOS))


@pytest.fixture(scope="module")
def espec_real():
    from validar_diseno import cargar_espec
    return cargar_espec()


def pasada_v3(caso_id="T1", **campos):
    """Como `pasada`, con la ficha completa: 38 campos, lo no indicado a null."""
    p = pasada(caso_id, **{c: v for c, v in campos.items() if c in DEFECTOS})
    p["parametros"] = {c: campos.get(c) for c in metricas.RUTAS_COMPLETA}
    p["esquema"] = V3
    return p


def test_hay_31_campos_nuevos():
    assert len(NUEVOS) == 31


def test_v3_todo_null_no_inventa_en_los_nuevos(gt, espec_real):
    r = resultado(gt, [pasada_v3(**BIEN)], espec_real)
    assert r["ap"] == r["anp"] == r["cont"] == r["ac"] == 1.0
    assert r["anp_nuevos"] == 1.0


def test_v3_inventar_un_campo_nuevo_baja_anp_nuevos_y_no_el_anp(gt_guarda,
                                                              espec_real):
    r = evaluar(gt_guarda, [pasada_v3("G1",
                                      collar_component_style="Hood2Panels")],
                espec_real)
    assert r["resultado"]["anp"] == 1.0                    # los 7, intactos
    assert r["resultado"]["cont"] == 1.0
    assert r["resultado"]["anp_nuevos"] == pytest.approx(30 / 31)
    assert r["resultado"]["ti"] == 1.0                     # caso de guarda: inventa
    assert r["diagnostico"]["rellenados_sin_pedir"] == {
        "collar_component_style": 1}


def test_v3_el_defecto_literal_no_es_inventar(gt_guarda, espec_real):
    # Devolver el mismo valor que el defecto acierta (como en los 7)
    r = resultado(gt_guarda, [pasada_v3("G1", shirt_flare=1.0)], espec_real)
    assert r["anp_nuevos"] == 1.0


def test_v2_no_mide_campos_nuevos_y_no_cambia(gt, espec_falsa):
    r = resultado(gt, [pasada(**BIEN)], espec_falsa)
    assert r["anp_nuevos"] is None
    assert r["ap"] == r["anp"] == r["ac"] == 1.0


def test_campo_del_gt_que_la_ficha_no_tiene_se_ignora(gt, espec_falsa):
    gt["casos"][0]["esperado"]["shirt_flare"] = [1.1, 1.6]   # pedido, pero v2
    r = resultado(gt, [pasada(**BIEN)], espec_falsa)
    assert r["ap"] == 1.0


def test_indiferente_no_puntua_pero_se_informa(gt, espec_real):
    gt["casos"][0]["esperado"]["shirt_flare"] = "indiferente"
    r = evaluar(gt, [pasada_v3(**BIEN, shirt_flare=1.3)], espec_real)
    assert r["resultado"]["anp_nuevos"] == 1.0
    assert r["diagnostico"]["indiferentes"]["T1.shirt_flare"] == [1.3]


def test_no_se_mezclan_fichas_en_una_ejecucion(gt, espec_real):
    with pytest.raises(ValueError):
        tabla_de_celdas(gt, [pasada(**BIEN), pasada_v3(**BIEN)], espec_real)


# Las ejecuciones reales de la camiseta puntuan igual que con la ficha de 7
# (valores de los informes de entonces, redondeados a 0,1 pp).
@pytest.mark.parametrize("ejecucion, esperado", [
    ("20261025T1550-v0", dict(ap=0.906, anp=1.0, cont=0.923, ac=0.771, ti=0.0,
                              estab=0.986)),
    ("20261027T1835-v0c", dict(ap=1.0, anp=1.0, cont=0.942, ac=1.0, ti=0.0,
                               estab=1.0, tpg=1.0)),
])
def test_ejecuciones_reales_puntuan_igual(ejecucion, esperado):
    registros = metricas.filtrar_ejecucion(metricas.leer_registros(), ejecucion)
    r = evaluar(cargar_ground_truth(), registros)["resultado"]
    for clave, valor in esperado.items():
        assert r[clave] == pytest.approx(valor, abs=0.0005), clave
    assert r["anp_nuevos"] is None


# --------------------------------------------------------------------------
# Cualquier prenda: la camiseta no cambia
# --------------------------------------------------------------------------

def test_defectos_de_la_camiseta_iguales_desde_el_diseno_base():
    # Antes se leian de t-shirt.yaml; ahora del diseno base de la prenda
    from validar_diseno import cargar_espec
    assert metricas.defectos() == metricas.defectos(cargar_espec())
    assert len(metricas.defectos()) == 38


def test_ficha_de_una_pasada():
    assert metricas.ficha({}) == ("camiseta", False)        # Fase 2, sin esquema
    assert metricas.ficha({"esquema": "camiseta-v2"}) == ("camiseta", False)
    assert metricas.ficha({"esquema": V3}) == ("camiseta", True)
    assert metricas.ficha({"esquema": "pantalon-v1-completa"}) == (
        "pantalon", True)
    assert metricas.ficha({"esquema": "falda_tubo-v1-completa"}) == (
        "falda_tubo", True)
    # Los automaticos de la camiseta son los 31 nuevos de siempre
    assert metricas.campos_nuevos({"esquema": V3}) == frozenset(NUEVOS)
    assert metricas.campos_nuevos({}) == frozenset()


# --------------------------------------------------------------------------
# Pantalon: su conjunto, sus defectos y la linea base de su ficha
# --------------------------------------------------------------------------

PANTALON = "pantalon-v1-completa"


@pytest.fixture(scope="module")
def gt_pantalon():
    return cargar_ground_truth(metricas.GROUND_TRUTH_POR_PRENDA["pantalon"])


def pasada_pantalon(caso_id="PA1", ejecucion="P", **campos):
    """Pasada de pantalon con la ficha completa (12 campos), lo no indicado a
    null."""
    return {"caso_id": caso_id, "ejecucion_id": ejecucion, "repeticion": 1,
            "valido": True, "esquema": PANTALON,
            "parametros": {c: campos.get(c)
                           for c in metricas.rutas("pantalon", completa=True)},
            "patron_generado": True, "verificaciones": dict(VERIFICADO),
            "coste_usd": 0.0}


def test_defectos_del_pantalon():
    d = metricas.defectos(prenda="pantalon")
    assert len(d) == 12
    assert d["largo_pantalon"] == 0.9 and d["tiro"] == 0.8    # curado.yaml
    assert d["ancho_pernera"] == 1.0 and d["remate_bajo"] is None


def test_el_conjunto_se_elige_por_la_prenda():
    assert len(metricas.ground_truth_de([pasada_pantalon()])["casos"]) == 11
    assert metricas.ground_truth_de([pasada(**BIEN)]) == cargar_ground_truth()
    assert metricas.ground_truth_de([]) == cargar_ground_truth()
    with pytest.raises(ValueError, match="no tiene conjunto"):
        metricas.ground_truth_de([{"esquema": "falda_tubo-v1-completa"}])
    with pytest.raises(ValueError, match="mezcladas"):
        metricas.ground_truth_de([pasada_pantalon(), pasada(**BIEN)])


def test_pantalon_con_sus_intervalos(gt_pantalon):
    # PA1 "largos y rectos de tiro alto": largo y recto son el defecto
    bien = resultado(gt_pantalon, [pasada_pantalon(tiro=0.95)], None)
    assert bien["ap"] == bien["ac"] == 1.0
    sin_tiro = resultado(gt_pantalon, [pasada_pantalon()], None)
    assert sin_tiro["ap"] == pytest.approx(2 / 3) and sin_tiro["ac"] == 0.0


def test_pantalon_curados_y_automaticos(gt_pantalon):
    # Rellenar la cinturilla (automatico) sin pedirla baja anp_nuevos, no anp
    r = resultado(gt_pantalon,
                  [pasada_pantalon(tiro=0.95, waistband_width=0.5)], None)
    assert r["anp"] == 1.0
    assert r["anp_nuevos"] == pytest.approx(6 / 7)


def test_linea_base_del_pantalon(gt_pantalon):
    """Cuentas sobre el fichero: 21 celdas pedidas, 3 gratis (largo y
    recto de PA1, ajustado de PA2); ningun caso entero; los dos de guarda
    (PA6, PA7) no inventan."""
    r = metricas.linea_base_todo_null(gt_pantalon, esquema=PANTALON)
    assert r["resultado"]["ap"] == pytest.approx(3 / 21)
    assert r["resultado"]["ac"] == 0.0
    assert r["resultado"]["ti"] == 0.0


def test_linea_base_de_la_camiseta_con_la_ficha_completa():
    """v3 con la ficha completa: las 26 celdas pedidas de los 7 campos mas
    las 7 de los campos nuevos (capucha, solapa, cuello vuelto, punos) = 33;
    gratis las mismas 5 (ningun campo nuevo pedido es el defecto). Con la
    solapa como celda, F2 ya no se acierta entera: AC 0."""
    r = metricas.linea_base_todo_null(cargar_ground_truth(), esquema=V3)
    assert r["resultado"]["ap"] == pytest.approx(5 / 33)
    assert r["resultado"]["ac"] == 0.0
    assert r["resultado"]["anp_nuevos"] == 1.0


def test_main_puntua_una_ejecucion_de_pantalon(tmp_path, capsys):
    ruta = tmp_path / "r.jsonl"
    ruta.write_text("\n".join(json.dumps(pasada_pantalon(c["id"]))
                              for c in cargar_ground_truth(
                                  metricas.GROUND_TRUTH_POR_PRENDA["pantalon"]
                              )["casos"]), encoding="utf-8")
    assert metricas.main(["--registro", str(ruta), "--ejecucion", "P"]) == 0
    assert "Pasadas evaluadas: 11" in capsys.readouterr().out


# --------------------------------------------------------------------------
# A la primera con E1 delante
# --------------------------------------------------------------------------

def intento_e1(valido=True, entrada=1770, salida=40):
    return {"etapa": "e1", "valido": valido, "tokens_entrada": entrada,
            "tokens_salida": salida, "parametros": None}


def test_a_la_primera_si_reintento_e1_se_habria_parado_en_e1():
    final = pasada(**BIEN)["parametros"]
    r = con_bucle(intentos=[intento_e1(), intento_e1(entrada=2043),
                            intento(True, final)],
                  correcciones=[{**correccion("garmentcode"), "etapa": "e1"}],
                  **BIEN)
    primera = metricas.a_la_primera(r)
    assert primera["valido"] is False and primera["parametros"] is None
    assert [i["etapa"] for i in primera["intentos"]] == ["e1"]
    assert primera["coste_usd"] == metricas.coste_usd(MODELO_PRUEBA, 1770, 40)


def test_a_la_primera_si_reintento_e3_tras_e1_usa_el_primer_e3():
    final = pasada(**BIEN)["parametros"]
    r = con_bucle(intentos=[intento_e1(), intento(False, entrada=2400),
                            intento(True, final, entrada=2600)],
                  correcciones=[correccion("validacion")], **BIEN)
    primera = metricas.a_la_primera(r)
    assert primera["valido"] is False                 # el primer E3 no valido
    assert [i["etapa"] for i in primera["intentos"]] == ["e1", "e3"]
    assert primera["coste_usd"] == pytest.approx(
        metricas.coste_usd(MODELO_PRUEBA, 1770, 40)
        + metricas.coste_usd(MODELO_PRUEBA, 2400, 80))


# --------------------------------------------------------------------------
# Conjuntos de parametros con E1 delante
# --------------------------------------------------------------------------

CAMISETA_META = {"upper": "Shirt", "bottom": None, "wb": None}
TOP = {"upper": "FittedShirt", "bottom": None, "wb": None}


def pasada_e1(caso_id, prenda, ejecucion="E", **campos):
    """Pasada e1e3 de un caso de la camiseta: E1 detecto `prenda`."""
    p = pasada_v3(caso_id, **campos)
    p.update(ejecucion_id=ejecucion, repeticion=1, prenda_detectada=prenda,
             modelo={"pedido": MODELO_PRUEBA}, correcciones=[],
             intentos=[intento_e1(), intento(True, p["parametros"])])
    if prenda != CAMISETA_META:          # la ficha de la prenda que eligio
        p["esquema"] = "top_entallado-v1-completa"
        p["parametros"] = {}
    return p


def test_prenda_correcta_es_la_del_catalogo():
    assert metricas.prenda_correcta({"prenda_detectada": CAMISETA_META},
                                    "camiseta")
    assert not metricas.prenda_correcta({"prenda_detectada": TOP}, "camiseta")
    pantalon = {"upper": None, "bottom": "Pants", "wb": "StraightWB"}
    assert metricas.prenda_correcta({"prenda_detectada": pantalon}, "pantalon")
    assert not metricas.prenda_correcta(
        {"prenda_detectada": {**pantalon, "wb": None}}, "pantalon")  # opcion a


def test_prenda_del_conjunto():
    assert metricas.prenda_del_conjunto([{"caso_id": "E1"}, {"caso_id": "F5"}]) \
        == "camiseta"
    assert metricas.prenda_del_conjunto([{"caso_id": "PA3"}]) == "pantalon"
    with pytest.raises(ValueError, match="unico conjunto"):
        metricas.prenda_del_conjunto([{"caso_id": "E1"}, {"caso_id": "PA3"}])


def test_las_tres_lecturas_con_e1():
    # V1 (de guarda): una pasada con la camiseta y todo null (acierta) y otra
    # con el top entallado (prenda equivocada)
    regs = [pasada_e1("V1", CAMISETA_META), pasada_e1("V1", TOP)]
    r = metricas.evaluar_con_e1(regs)
    assert r["prenda"] == "camiseta"
    assert r["p_prenda"] == pytest.approx(0.5)
    assert r["pasadas_prenda_mal"] == 1
    assert r["punta_a_punta"]["resultado"]["ti"] == pytest.approx(0.5)
    assert r["con_prenda_bien"]["resultado"]["ti"] == 0.0


def test_a_la_primera_con_prenda_equivocada_sigue_siendo_fallo():
    # La prenda equivocada reintento E3; su primer E3 no puede acabar
    # puntuado contra los campos de la camiseta
    mal = pasada_e1("V1", TOP)
    mal["intentos"] = [intento_e1(), intento(True, {}), intento(True, {})]
    mal["correcciones"] = [correccion("autointerseccion")]
    r = metricas.evaluar_con_e1([mal])
    assert r["a_la_primera"]["resultado"]["ti"] == 1.0
    assert r["punta_a_punta"]["resultado"]["ti"] == 1.0


def test_tabla_final_tres_partes_y_total():
    deteccion = {"casos": 2, "resultado": {"completo": 0.5},
                 "detalle": {"P01": {"completo": 1.0}, "P02": {"completo": 0.0}}}
    camiseta = metricas.evaluar_con_e1([pasada_e1("V1", CAMISETA_META)])
    filas = metricas.tabla_final(deteccion, [camiseta])
    assert [f["parte"] for f in filas] == [
        "solo prenda", "prenda y detalles: camiseta", "total"]
    assert filas[1]["prenda"] == 1.0
    total = filas[-1]
    assert total["casos"] == 3
    assert total["prenda"] == pytest.approx((1.0 + 0.0 + 1.0) / 3)


def test_main_puntua_una_ejecucion_con_e1(tmp_path, capsys):
    ruta = tmp_path / "r.jsonl"
    ruta.write_text("\n".join(json.dumps(r) for r in
                              [pasada_e1("V1", CAMISETA_META),
                               pasada_e1("E1", TOP)]), encoding="utf-8")
    assert metricas.main(["--registro", str(ruta), "--ejecucion", "E"]) == 0
    salida = capsys.readouterr().out
    assert "con E1; conjunto de camiseta" in salida
    assert "pasadas con la prenda equivocada: 1" in salida


# --------------------------------------------------------------------------
# Una sola llamada (K1)
# --------------------------------------------------------------------------

CAMPOS_CAMISETA = {"parte_arriba": "Shirt", "parte_abajo": None,
                   "cinturilla": None}
CAMPOS_TOP = {"parte_arriba": "FittedShirt", "parte_abajo": None,
              "cinturilla": None}


def intento_una(prenda=None, entrada=18000, salida=70, **params):
    """Una llamada unica; `prenda=None`, respuesta que no valida."""
    return {"etapa": "una", "valido": prenda is not None,
            "tokens_entrada": entrada, "tokens_salida": salida,
            "parametros": (None if prenda is None
                           else {"prenda": prenda, "parametros": params})}


def pasada_k1(caso_id, intentos, comprobacion=None, ejecucion="K"):
    """Pasada k1 que acaba con la camiseta (todo null). Con `comprobacion`,
    reintento: el primer intento fallo en esa comprobacion."""
    p = pasada_e1(caso_id, CAMISETA_META, ejecucion=ejecucion)
    p.update(configuracion="k1", intentos=intentos)
    if comprobacion:
        p["correcciones"] = [{**correccion("x"), "etapa": "una",
                              "comprobacion": comprobacion}]
    return p


def test_k1_sin_reintento_a_la_primera_es_la_misma_pasada():
    r = pasada_k1("V1", [intento_una(CAMPOS_CAMISETA)])
    assert metricas.a_la_primera(r) is r


def test_k1_a_la_primera_con_campos_de_otra_pieza_es_invalida_con_su_prenda():
    r = pasada_k1("V1", [intento_una(CAMPOS_TOP, entrada=18500),
                         intento_una(CAMPOS_CAMISETA)], comprobacion="campos")
    primera = metricas.a_la_primera(r)
    assert primera["prenda_detectada"] == TOP
    assert primera["esquema"] == "top_entallado-v3-completa"
    assert primera["valido"] is False and primera["parametros"] is None
    assert [i["etapa"] for i in primera["intentos"]] == ["una"]
    assert primera["coste_usd"] == metricas.coste_usd(MODELO_PRUEBA, 18500, 70)
    assert r["prenda_detectada"] == CAMISETA_META          # no toca la final


def test_k1_a_la_primera_si_fallo_la_verificacion_conserva_sus_parametros():
    r = pasada_k1("V1", [intento_una(CAMPOS_CAMISETA, holgura=1.2),
                         intento_una(CAMPOS_CAMISETA)],
                  comprobacion="verificacion")
    primera = metricas.a_la_primera(r)
    assert primera["valido"] is True and primera["parametros"]["holgura"] == 1.2
    assert primera["esquema"] == "camiseta-v3"
    assert primera["patron_generado"] is False


def test_k1_a_la_primera_con_respuesta_invalida_queda_sin_prenda():
    r = pasada_k1("V1", [intento_una(None), intento_una(CAMPOS_CAMISETA)],
                  comprobacion="respuesta")
    primera = metricas.a_la_primera(r)
    assert primera["prenda_detectada"] is None and primera["esquema"] is None
    assert primera["valido"] is False


def test_k1_a_la_primera_con_otra_prenda_es_fallo_aunque_la_final_acierte():
    r = pasada_k1("V1", [intento_una(CAMPOS_TOP), intento_una(CAMPOS_CAMISETA)],
                  comprobacion="campos")
    e = metricas.evaluar_con_e1([r])
    assert e["punta_a_punta"]["resultado"]["ti"] == 0.0
    assert e["a_la_primera"]["resultado"]["ti"] == 1.0


def test_de_punta_a_punta_solo_cambia_las_pasadas_con_deteccion():
    fija = pasada_v3("V1")
    assert metricas.de_punta_a_punta([fija]) == [fija]
    bien, mal = pasada_e1("V1", CAMISETA_META), pasada_e1("E1", TOP)
    r = metricas.de_punta_a_punta([bien, mal])
    assert r[0] is bien
    assert r[1]["valido"] is False and r[1]["esquema"] == V3


def test_main_compara_dos_ejecuciones_con_deteccion(tmp_path, capsys):
    ruta = tmp_path / "r.jsonl"
    regs = [pasada_e1("V1", CAMISETA_META, ejecucion="A"),
            pasada_e1("E1", CAMISETA_META, ejecucion="A"),
            pasada_k1("V1", [intento_una(CAMPOS_CAMISETA)], ejecucion="B"),
            pasada_e1("E1", TOP, ejecucion="B")]
    ruta.write_text("\n".join(json.dumps(r) for r in regs), encoding="utf-8")
    assert metricas.main(["--registro", str(ruta), "--comparar", "A", "B"]) == 0
    salida = capsys.readouterr().out
    assert "prenda equivocada = fallo" in salida
