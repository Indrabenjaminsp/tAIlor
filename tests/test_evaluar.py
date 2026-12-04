"""Tests de evaluar.py. No llaman al LLM ni ensamblan patrones reales:
el modelo es el simulado y PyGarment se sustituye."""

import json

import pytest

import evaluar
import metricas
import pipeline
from motor_pygarment import ResultadoPatron


# --------------------------------------------------------------------------
# Estimacion de coste
# --------------------------------------------------------------------------

def _v1(entrada, salida, prompt="v1_extraccion_parametros.txt", imagen=None):
    return {"prompt": prompt, "modelo_pedido": "claude-opus-5", "imagen": imagen,
            "tokens_entrada": entrada, "tokens_salida": salida}


def _v2(entrada, salida, modalidad="texto"):
    return {"registro_version": 2, "modalidad": modalidad,
            "modelo": {"pedido": "claude-opus-5"},
            "prompts": {"e3": "v1_extraccion_parametros.txt"},
            "intentos": [{"tokens_entrada": entrada, "tokens_salida": salida}]}


def test_el_historial_lee_v1_y_v2_y_descarta_imagen_otros_prompts_y_sin_tokens():
    registros = [
        _v1(2000, 60), _v2(2200, 80),
        _v1(3500, 90, imagen="foto.png"),                # imagen
        _v1(2100, 70, prompt="v1m_extraccion_multimodal.txt"),
        _v2(3600, 90, modalidad="imagen"),
        _v2(0, 0),                                       # simulado / fallo de API
    ]
    assert evaluar.tokens_del_historial(registros, modelo="claude-opus-5") == [
        (2000, 60), (2200, 80)]


def test_la_estimacion_usa_las_medianas_y_el_precio_del_modelo():
    """Medianas 2100 y 70: (2100*5 + 70*25) / 1e6 = 0,01225 USD por pasada."""
    e = evaluar.estimar_coste([(2000, 60), (2100, 70), (2300, 90)], pasadas=50,
                              modelo="claude-opus-5")
    assert e["tokens_entrada"] == 2100 and e["tokens_salida"] == 70
    assert e["por_pasada"] == pytest.approx(0.01225)
    assert e["total"] == pytest.approx(0.6125)


def test_el_historial_de_otro_modelo_no_cuenta():
    """las llamadas de Opus no estiman el coste de Sonnet."""
    assert evaluar.tokens_del_historial([_v1(2000, 60)], modelo="claude-sonnet-5-5") == []


def test_sin_historial_no_se_inventa_una_estimacion():
    with pytest.raises(ValueError):
        evaluar.estimar_coste([], pasadas=50)


# --------------------------------------------------------------------------
# Evaluacion simulada
# --------------------------------------------------------------------------

GT = {"version": "prueba", "repeticiones_por_caso": 2, "casos": [
    {"id": "A", "descripcion": "camiseta holgada de manga larga",
     "esperado": {"holgura": [1.12, 1.25], "largo_manga": [0.9, 1.15]}},
    {"id": "B", "descripcion": "una camiseta normal",
     "esperado": {"holgura": "defecto", "largo_manga": "defecto"}},
]}


@pytest.fixture
def sin_pygarment(monkeypatch):
    """PyGarment sustituido; guarda la carpeta de salida que se le pidio."""
    salidas = []

    def falso(design, cuerpo, salida, *a, **k):
        salidas.append(salida)
        return ResultadoPatron(carpeta=None, configuracion_prenda=[],
                               autointerseccion=False)
    monkeypatch.setattr(pipeline, "generar_patron", falso)
    return salidas


def test_una_linea_por_caso_y_repeticion_con_sus_identificadores(tmp_path, sin_pygarment):
    destino = tmp_path / "registro_simulado.jsonl"
    evaluar.evaluar_simulado(GT["casos"], 2, destino, "EJ-1", informar=lambda _: None)

    lineas = [json.loads(l) for l in destino.read_text(encoding="utf-8").splitlines()]
    assert [(l["caso_id"], l["repeticion"]) for l in lineas] == [
        ("A", 1), ("A", 2), ("B", 1), ("B", 2)]
    assert {l["ejecucion_id"] for l in lineas} == {"EJ-1"}
    assert all(l["patron_generado"] is True and l["patron"] is None for l in lineas)


def test_no_se_guarda_el_pdf_de_cada_pasada(tmp_path, sin_pygarment):
    evaluar.evaluar_simulado(GT["casos"], 1, tmp_path / "r.jsonl", "EJ-1",
                             informar=lambda _: None)
    assert sin_pygarment == [None, None]


def test_la_ejecucion_simulada_se_puede_puntuar(tmp_path, sin_pygarment, monkeypatch):
    """La cadena entera: evaluar -> registrar -> metricas --registro."""
    destino = tmp_path / "registro_simulado.jsonl"
    evaluar.evaluar_simulado(GT["casos"], 2, destino, "EJ-1", informar=lambda _: None)
    monkeypatch.setattr(metricas, "cargar_ground_truth", lambda ruta=None: GT)

    registros = metricas.filtrar_ejecucion(metricas.leer_registros(destino), "EJ-1")
    espec = {"shirt": {"length": {"v": 1.2}, "width": {"v": 1.05}},
             "sleeve": {"sleeveless": {"v": False}, "length": {"v": 0.3}},
             "collar": {"f_collar": {"v": "CircleNeckHalf"}, "fc_depth": {"v": 0.4},
                        "b_collar": {"v": "CircleNeckHalf"}}}
    r = metricas.evaluar(GT, registros, espec)
    # Respuesta fija: holgura 1.15 y manga 1.0. Acierta A entero, falla B entero.
    assert r["pasadas"] == 4
    assert r["resultado"]["ap"] == 1.0 and r["resultado"]["ti"] == 1.0
    assert metricas.main(["--registro", str(destino), "--ejecucion", "EJ-1"]) == 0


def test_caso_desconocido_es_error_explicito():
    with pytest.raises(ValueError):
        evaluar.seleccionar_casos(GT, ["A", "Z"])


def test_sin_modo_no_ejecuta_ninguna_pasada(monkeypatch):
    """Nadie gasta por error: sin --simular ni --real, nada."""
    monkeypatch.setattr(pipeline, "generar_desde_texto",
                        lambda *a, **k: pytest.fail("no deberia ejecutar pasadas"))
    assert evaluar.main(["--casos", "E1", "--repeticiones", "1"]) == 2


def test_real_usa_el_modelo_real_y_el_registro_de_evidencia(monkeypatch):
    """cliente None (el real), registro de evidencia, sin PDF, ids de
    evaluacion. El pipeline se sustituye: aqui no se llama al modelo."""
    llamadas = []

    def falso(descripcion, **k):
        llamadas.append(k)
        return {"valido": True, "patron_generado": True, "coste_usd": 0.0125,
                "verificaciones": {"arbol": [], "autointerseccion": False}}
    monkeypatch.setattr(pipeline, "generar_desde_texto", falso)

    assert evaluar.main(["--real", "--casos", "E1", "--repeticiones", "1"]) == 0
    (k,) = llamadas
    assert k["cliente"] is None
    assert k["ruta_registro"] == evaluar.REGISTRO
    assert k["guardar_pdf"] is False
    assert k["caso_id"] == "E1" and k["repeticion"] == 1
    assert not k["ejecucion_id"].endswith("-simulado")
    # por defecto, la ficha completa
    assert k["completa"] is True
    assert k["ejecucion_id"].endswith("-v0c-completa")


def test_siete_vuelve_a_la_ficha_de_la_v0c(monkeypatch):
    llamadas = []

    def falso(descripcion, **k):
        llamadas.append(k)
        return {"valido": True, "patron_generado": True, "coste_usd": 0.0,
                "verificaciones": {"arbol": [], "autointerseccion": False}}
    monkeypatch.setattr(pipeline, "generar_desde_texto", falso)

    assert evaluar.main(["--real", "--siete", "--casos", "E1",
                         "--repeticiones", "1"]) == 0
    (k,) = llamadas
    assert k["completa"] is False and k["ejecucion_id"].endswith("-v0c")


def test_simular_y_real_a_la_vez_es_error():
    with pytest.raises(SystemExit):
        evaluar.main(["--simular", "--real"])


# --------------------------------------------------------------------------
# Ficha completa
# --------------------------------------------------------------------------

def test_escalar_a_completa_sube_entrada_y_salida():
    (e, s), = evaluar.escalar_a_completa([(2400, 70)])
    assert e > 2400 * 2                                  # esquema ~3,4 veces mayor
    assert s == pytest.approx(70 * 38 / 7)


def test_el_historial_se_puede_filtrar_por_ficha():
    v3 = {**_v2(6000, 400), "esquema": "camiseta-v3"}
    v2 = {**_v2(2400, 70), "esquema": "camiseta-v2"}
    assert evaluar.tokens_del_historial(
        [v2, v3, _v1(2000, 60)], modelo="claude-opus-5",
        esquema="camiseta-v3") == [(6000, 400)]


def test_pasadas_con_ficha_completa(tmp_path, sin_pygarment):
    destino = tmp_path / "registro_simulado.jsonl"
    casos = evaluar.seleccionar_casos(metricas.cargar_ground_truth(), ["E1"])
    lineas = evaluar.ejecutar_pasadas(
        casos, 1, destino, "x-v0c-completa",
        nuevo_cliente=evaluar.ClienteSimulado, informar=lambda *_: None,
        completa=True)
    assert lineas[0]["esquema"] == "camiseta-v3"
    assert lineas[0]["configuracion"] == "v0c-completa"


# --------------------------------------------------------------------------
# Conjuntos y modos: deteccion (solo E1), con E1, pantalon
# --------------------------------------------------------------------------

def _gt(conjunto):
    return metricas.cargar_ground_truth(evaluar.ruta_conjunto(conjunto))


def _pasadas(conjunto, ids, e1, tmp_path):
    m = evaluar.modo(conjunto, e1)
    casos = evaluar.seleccionar_casos(_gt(conjunto), ids)
    return evaluar.ejecutar_pasadas(
        casos, 1, tmp_path / "r.jsonl", "X",
        nuevo_cliente=evaluar.cliente_simulado(m), informar=lambda *_: None,
        completa=True, prenda=m["prenda"], solo_e1=m["solo_e1"])


def test_modos_y_nombres_de_las_ejecuciones():
    assert evaluar.modo("prendas", False) == {
        "prenda": None, "solo_e1": True, "nombre": "e1-prendas"}
    assert evaluar.modo("camiseta", True)["nombre"] == "e1e3-camiseta"
    assert evaluar.modo("pantalon", False)["prenda"] == "pantalon"
    assert evaluar.modo("camiseta", False)["nombre"] == "v0c-completa"   # como antes


def test_el_nombre_de_la_ejecucion_lleva_el_modelo_si_no_es_sonnet():
    # identificadores claros por modelo; Sonnet, como siempre
    assert evaluar.nombre_con_modelo("e1-prendas") == "e1-prendas"
    assert evaluar.nombre_con_modelo(
        "e1-prendas", "claude-sonnet-5-5") == "e1-prendas"
    assert evaluar.nombre_con_modelo(
        "k1-camiseta", "gpt-6-luna") == "k1-camiseta-gpt-6-luna"
    assert evaluar.nombre_con_modelo(
        "e1e3-pantalon", "ollama/qwen3.5:0.8b") == \
        "e1e3-pantalon-ollama-qwen3.5-0.8b"


def test_deteccion_solo_e1_sin_e3_ni_pygarment(tmp_path, sin_pygarment):
    import metricas_prenda
    lineas = _pasadas("prendas", ["P01", "P24"], False, tmp_path)
    assert sin_pygarment == []                         # PyGarment no se llama
    for l in lineas:
        assert l["configuracion"] == "e1"
        assert [i["etapa"] for i in l["intentos"]] == ["e1"]
        assert l["prenda_detectada"] == {"upper": "Shirt", "bottom": None,
                                         "wb": None}   # E1 simulado: camiseta
    # Se puntua con metricas_prenda: P01 (camiseta) acierta, P24 no
    r = metricas_prenda.evaluar(metricas_prenda.cargar_ground_truth(), lineas)
    assert r["resultado"]["completo"] == pytest.approx(0.5)


def test_camiseta_con_e1(tmp_path, sin_pygarment):
    (l,) = _pasadas("camiseta", ["E1"], True, tmp_path)
    assert l["configuracion"] == "e1e3"
    assert l["esquema"] == "camiseta-v3"
    assert [i["etapa"] for i in l["intentos"]] == ["e1", "e3"]
    assert metricas.evaluar_con_e1([{**l, "ejecucion_id": "X"}])["p_prenda"] == 1.0


def test_pantalon_con_la_prenda_fija(tmp_path, sin_pygarment):
    (l,) = _pasadas("pantalon", ["PA1"], False, tmp_path)
    assert l["esquema"] == "pantalon-v1-completa"


def test_el_historial_de_e3_no_cuenta_los_intentos_de_e1():
    linea = {**_v2(6000, 400), "esquema": "camiseta-v3"}
    linea["prompts"] = {**linea["prompts"], "e1": "v3_e1_prenda.txt"}
    linea["intentos"] = [{"etapa": "e1", "tokens_entrada": 1770,
                          "tokens_salida": 40}] + linea["intentos"]
    assert evaluar.tokens_del_historial([linea], modelo="claude-opus-5",
                                        esquema="camiseta-v3") == [(6000, 400)]
    assert evaluar.llamadas_e1([linea], modelo="claude-opus-5") == [(1770, 40)]


def test_el_historial_de_e1_solo_cuenta_el_prompt_actual():
    """las llamadas con el prompt anterior de E1 no cuentan."""
    def e1(prompt, entrada):
        return {"registro_version": 2, "modelo": {"pedido": "claude-opus-5"},
                "prompts": {"e1": prompt},
                "intentos": [{"etapa": "e1", "tokens_entrada": entrada,
                              "tokens_salida": 40}]}
    registros = [e1("v2_e1_prenda.txt", 1780), e1("v3_e1_prenda.txt", 3340)]
    assert evaluar.PROMPT_E1.name == "v3_e1_prenda.txt"
    assert evaluar.llamadas_e1(registros, modelo="claude-opus-5") == [
        (3340, 40)]
    assert evaluar.llamadas_e1(registros, modelo="claude-opus-5",
                               prompt="v2_e1_prenda.txt") == [(1780, 40)]


def test_main_deteccion_real_pide_solo_e1(monkeypatch):
    llamadas = []

    def falso(descripcion, **k):
        llamadas.append(k)
        return {"valido": True, "configuracion": "e1", "coste_usd": 0.004,
                "prenda_detectada": None, "error": None}
    monkeypatch.setattr(pipeline, "generar_desde_texto", falso)
    assert evaluar.main(["--real", "--conjunto", "prendas", "--casos", "P01",
                         "--repeticiones", "1"]) == 0
    (k,) = llamadas
    assert k["prenda"] is None and k["solo_e1"] is True
    assert k["ejecucion_id"].endswith("-e1-prendas")


def test_siete_solo_con_la_camiseta_fija():
    with pytest.raises(SystemExit):
        evaluar.main(["--simular", "--siete", "--e1"])
    with pytest.raises(SystemExit):
        evaluar.main(["--simular", "--siete", "--conjunto", "pantalon"])


# --------------------------------------------------------------------------
# Una sola llamada (K1)
# --------------------------------------------------------------------------

def test_modo_una_llamada_con_cualquier_conjunto():
    for conjunto in ("prendas", "camiseta", "pantalon"):
        m = evaluar.modo(conjunto, False, una=True)
        assert m == {"prenda": None, "solo_e1": False, "una": True,
                     "nombre": f"k1-{conjunto}"}
    assert "una" not in evaluar.modo("prendas", False)      # como antes


@pytest.mark.parametrize("conjunto,caso,esquema", [
    ("prendas", "P01", "camiseta-v3"),
    ("camiseta", "E1", "camiseta-v3"),
    ("pantalon", "PA1", "camiseta-v3"),      # el simulado siempre: camiseta
])
def test_pasadas_de_una_sola_llamada(tmp_path, sin_pygarment, conjunto, caso,
                                     esquema):
    m = evaluar.modo(conjunto, False, una=True)
    casos = evaluar.seleccionar_casos(_gt(conjunto), [caso])
    (l,) = evaluar.ejecutar_pasadas(
        casos, 1, tmp_path / "r.jsonl", "X",
        nuevo_cliente=evaluar.cliente_simulado(m), informar=lambda *_: None,
        prenda=m["prenda"], solo_e1=m["solo_e1"], una=m["una"])
    assert l["configuracion"] == "k1" and l["caso_id"] == caso
    assert [i["etapa"] for i in l["intentos"]] == ["una"]
    assert l["esquema"] == esquema and l["valido"]
    assert sin_pygarment == [None]           # la verificacion, sin guardar PDF


def test_escalar_a_una_sube_la_entrada_y_suma_la_salida_de_e1():
    (e, s), = evaluar.escalar_a_una([(7000, 300)], [(1700, 40), (1800, 60)])
    # unos 18.500 frente a 7.300; la ficha de E1 lleva
    # el resumen de cada pieza y el prompt unico crece un 7,5 %
    assert 2 < e / 7000 < 3.3
    assert s == 350


def test_main_una_real_pide_una_llamada_y_no_admite_e1(monkeypatch):
    llamadas = []

    def falso(descripcion, **k):
        llamadas.append(k)
        return {"valido": True, "configuracion": "k1", "coste_usd": 0.04,
                "prenda_detectada": None, "error": None,
                "verificaciones": {"arbol": [], "autointerseccion": []},
                "patron_generado": True}
    monkeypatch.setattr(pipeline, "generar_desde_texto", falso)
    assert evaluar.main(["--real", "--una", "--conjunto", "prendas",
                         "--casos", "P01", "--repeticiones", "1"]) == 0
    (k,) = llamadas
    assert k["una_llamada"] is True and k["solo_e1"] is False
    assert k["ejecucion_id"].endswith("-k1-prendas")
    with pytest.raises(SystemExit):
        evaluar.main(["--simular", "--una", "--e1"])


def test_una_parte_sin_historial_del_modelo_usa_los_tokens_de_sonnet():
    """Luna tiene historial, pero de E1 solo con el prompt anterior:
    esa parte se estima con los tokens de Sonnet y se avisa."""
    def e1(modelo, prompt, entrada):
        return {"registro_version": 2, "modalidad": "texto",
                "modelo": {"pedido": modelo}, "prompts": {"e1": prompt},
                "intentos": [{"etapa": "e1", "tokens_entrada": entrada,
                              "tokens_salida": 40}]}
    historial = [e1("gpt-6-luna", "v2_e1_prenda.txt", 900),
                 e1(evaluar.MODELO, "v3_e1_prenda.txt", 3340)]
    m = evaluar.modo("prendas", False)
    (etapa, e), = evaluar._estimacion(historial, "prendas", m, True, 10,
                                      modelo="gpt-6-luna")
    assert etapa == "E1"
    assert e["tokens_entrada"] == 3340
    assert e["tokens_de"] == evaluar.MODELO
    (_, propia), = evaluar._estimacion(historial, "prendas", m, True, 10)
    assert "tokens_de" not in propia
