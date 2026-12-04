"""Tests del modelo sustituible y del registro v2 en el pipeline.

No llaman al LLM ni generan patrones: PyGarment se sustituye por una funcion
falsa en los tests del pipeline. Comprueban que el sistema funciona igual con
el cliente falso que con el real en lo que necesita (respuesta valida, fuera
de rango, error de la API), que escribe la linea v2 y que nada se escribe en
el registro de evidencia.
"""

import json

import anthropic
import httpx2
import pytest

import extraer_parametros
import pipeline
from motor_pygarment import ResultadoPatron
from extraer_parametros import MODELO, extraer
from generar_esquema import ESQUEMA_VERSION
from metricas import parametros_validos
from modelo_simulado import (MODELO_SIMULADO, RESPUESTA_POR_DEFECTO,
                             ClienteSimulado)


def test_respuesta_valida_da_pasada_valida_en_formato_v2():
    r = extraer("una camiseta holgada", guardar=False,
                cliente=ClienteSimulado([RESPUESTA_POR_DEFECTO]))
    assert r["registro_version"] == 2
    assert r["valido"] is True
    assert r["parametros"] == RESPUESTA_POR_DEFECTO
    assert r["modelo"]["real"] == MODELO_SIMULADO   # la linea delata que es falsa
    assert r["configuracion"] == "v0"
    assert r["prompts"] == {"e3": "v1_extraccion_parametros.txt"}
    assert r["esquema"] == ESQUEMA_VERSION
    (intento,) = r["intentos"]
    assert (intento["tokens_entrada"], intento["tokens_salida"]) == (0, 0)
    assert json.loads(intento["salida_bruta"]) == RESPUESTA_POR_DEFECTO
    assert r["coste_usd"] == 0.0


def test_el_cliente_recibe_la_misma_llamada_que_el_real():
    cliente = ClienteSimulado()
    extraer("una camiseta holgada", guardar=False, cliente=cliente)
    (llamada,) = cliente.llamadas
    assert llamada["model"] == MODELO
    assert llamada["messages"] == [{"role": "user",
                                    "content": "una camiseta holgada"}]
    assert llamada["system"]                          # el prompt v1, no vacio


def test_respuesta_fuera_de_rango_es_invalida_como_en_el_sdk():
    fuera = {**RESPUESTA_POR_DEFECTO, "holgura": 1.5}   # maximo 1.3
    r = extraer("enorme", guardar=False, cliente=ClienteSimulado([fuera]))
    assert r["valido"] is False
    assert r["error"].startswith("ValidationError")
    assert r["parametros"] is None
    assert parametros_validos(r) is None               # metricas la ve invalida


def test_respuesta_invalida_conserva_salida_bruta_y_stop_reason():
    """H5: con `create` + validacion a mano no se pierde nada."""
    fuera = {**RESPUESTA_POR_DEFECTO, "holgura": 1.5}
    r = extraer("enorme", guardar=False, cliente=ClienteSimulado([fuera]))
    (intento,) = r["intentos"]
    assert intento["valido"] is False
    assert json.loads(intento["salida_bruta"]) == fuera
    assert intento["stop_reason"] == "end_turn"
    assert r["modelo"]["real"] == MODELO_SIMULADO


def test_error_de_la_api_es_pasada_invalida():
    caida = anthropic.APIConnectionError(
        request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages"))
    r = extraer("una camiseta", guardar=False, cliente=ClienteSimulado([caida]))
    assert r["valido"] is False
    assert r["error"].startswith("APIConnectionError")


def test_sin_respuestas_preparadas_es_error_explicito():
    with pytest.raises(RuntimeError):
        extraer("una camiseta", guardar=False, cliente=ClienteSimulado([]))


def test_las_respuestas_se_devuelven_en_orden():
    """Base del reintento (Fase 3): primero una mala, luego una buena."""
    cliente = ClienteSimulado([{**RESPUESTA_POR_DEFECTO, "holgura": 1.5},
                               RESPUESTA_POR_DEFECTO])
    assert extraer("x", guardar=False, cliente=cliente)["valido"] is False
    assert extraer("x", guardar=False, cliente=cliente)["valido"] is True


def test_guarda_en_el_registro_indicado_y_no_toca_el_de_evidencia(tmp_path):
    evidencia = extraer_parametros.REGISTRO
    antes = evidencia.read_bytes() if evidencia.exists() else b""

    destino = tmp_path / "registro_simulado.jsonl"
    extraer("una camiseta", cliente=ClienteSimulado(), ruta_registro=destino)

    assert len(destino.read_text(encoding="utf-8").splitlines()) == 1
    despues = evidencia.read_bytes() if evidencia.exists() else b""
    assert despues == antes


# --------------------------------------------------------------------------
# Pipeline con el registro v2. PyGarment sustituido por una funcion
# falsa: estos tests miran el registro, no el patron.
# --------------------------------------------------------------------------

def _lineas(ruta):
    return [json.loads(l) for l in ruta.read_text(encoding="utf-8").splitlines()]


def test_pipeline_escribe_una_linea_v2_con_el_patron(tmp_path, monkeypatch):
    carpeta = pipeline.RAIZ_REPO / "data" / "salida" / "camiseta_falsa"
    monkeypatch.setattr(pipeline, "generar_patron", lambda *a, **k: ResultadoPatron(
        carpeta=carpeta, configuracion_prenda=[], autointerseccion=False))
    destino = tmp_path / "registro_simulado.jsonl"

    pipeline.generar_desde_texto("x", cliente=ClienteSimulado(),
                                 ruta_registro=destino)

    (linea,) = _lineas(destino)
    assert linea["registro_version"] == 2
    assert linea["medidas"] == "mean_all.yaml"
    assert linea["patron_generado"] is True
    assert linea["patron"] == "data/salida/camiseta_falsa"
    assert linea["verificaciones"] == {"arbol": [], "configuracion_prenda": [],
                                       "autointerseccion": False}
    assert parametros_validos(linea) == RESPUESTA_POR_DEFECTO


def test_pipeline_registra_el_fallo_de_pygarment(tmp_path, monkeypatch):
    def falla(*a, **k):
        raise ValueError("autointerseccion imposible")
    monkeypatch.setattr(pipeline, "generar_patron", falla)
    destino = tmp_path / "registro_simulado.jsonl"

    pipeline.generar_desde_texto("x", cliente=ClienteSimulado(),
                                 ruta_registro=destino)

    (linea,) = _lineas(destino)
    assert linea["patron_generado"] is False
    assert linea["error"] == "ValueError: autointerseccion imposible"
    assert linea["valido"] is True                     # los parametros si valian


def test_pipeline_con_respuesta_invalida_no_llama_a_pygarment(tmp_path, monkeypatch):
    def no_deberia(*a, **k):
        raise AssertionError("PyGarment no debe recibir parametros invalidos")
    monkeypatch.setattr(pipeline, "generar_patron", no_deberia)
    destino = tmp_path / "registro_simulado.jsonl"
    fuera = {**RESPUESTA_POR_DEFECTO, "holgura": 1.5}

    # Dos respuestas: la primera invalida provoca el reintento.
    pipeline.generar_desde_texto("x", cliente=ClienteSimulado([fuera, fuera]),
                                 ruta_registro=destino)

    (linea,) = _lineas(destino)
    assert linea["valido"] is False
    assert linea["patron_generado"] is None
    assert len(linea["intentos"]) == 2


def test_arbol_corrupto_no_llega_a_pygarment(tmp_path, monkeypatch):
    """un bug nuestro que corrompe el arbol (aqui, una holgura fuera de
    rango escrita despues de validar los parametros) se para antes de PyGarment."""
    def no_deberia(*a, **k):
        raise AssertionError("PyGarment no debe recibir un arbol invalido")
    aplicar_real = pipeline.aplicar

    def aplicar_con_bug(*argumentos):
        design = aplicar_real(*argumentos)
        design["shirt"]["width"]["v"] = 9.9
        return design

    monkeypatch.setattr(pipeline, "generar_patron", no_deberia)
    monkeypatch.setattr(pipeline, "aplicar", aplicar_con_bug)
    destino = tmp_path / "registro_simulado.jsonl"

    pipeline.generar_desde_texto("x", cliente=ClienteSimulado(),
                                 ruta_registro=destino)

    (linea,) = _lineas(destino)
    assert linea["valido"] is True                     # el LLM no fallo
    assert linea["verificaciones"]["arbol"] == [
        "shirt.width: 9.9 fuera del rango [1.0, 1.3]"]
    assert linea["error"].startswith("Arbol invalido (1 errores)")
    assert linea["patron_generado"] is None            # PyGarment ni se intento


def test_comprobacion_de_garmentcode_fallida_no_da_patron(tmp_path, monkeypatch):
    """si una comprobacion de la libreria falla no hay PDF."""
    monkeypatch.setattr(pipeline, "generar_patron", lambda *a, **k: ResultadoPatron(
        configuracion_prenda=["assert_total_length: TotalLengthError: demasiado larga"]))
    destino = tmp_path / "registro_simulado.jsonl"

    # TotalLengthError es de E3: hay reintento, y el PyGarment falso vuelve a fallar.
    pipeline.generar_desde_texto(
        "x", cliente=ClienteSimulado([RESPUESTA_POR_DEFECTO] * 2),
        ruta_registro=destino)

    (linea,) = _lineas(destino)
    assert linea["patron_generado"] is False
    assert linea["patron"] is None
    assert linea["verificaciones"]["configuracion_prenda"] == [
        "assert_total_length: TotalLengthError: demasiado larga"]
    assert linea["error"].startswith("Comprobacion de GarmentCode")


def test_autointerseccion_se_registra_y_el_pdf_se_guarda(tmp_path, monkeypatch):
    """El PDF se guarda para ver donde se cruza, pero la linea
    dice que se autointersecta (para las metricas no es un patron generado)."""
    carpeta = pipeline.RAIZ_REPO / "data" / "salida" / "camiseta_cruzada"
    monkeypatch.setattr(pipeline, "generar_patron", lambda *a, **k: ResultadoPatron(
        carpeta=carpeta, configuracion_prenda=[], autointerseccion=True))
    destino = tmp_path / "registro_simulado.jsonl"

    # La autointerseccion es de E3: hay reintento, y vuelve a cruzarse.
    pipeline.generar_desde_texto(
        "x", cliente=ClienteSimulado([RESPUESTA_POR_DEFECTO] * 2),
        ruta_registro=destino)

    (linea,) = _lineas(destino)
    assert linea["patron_generado"] is True
    assert linea["patron"] == "data/salida/camiseta_cruzada"
    assert linea["verificaciones"]["autointerseccion"] is True


# --------------------------------------------------------------------------
# Pipeline con el bucle de correccion. PyGarment sustituido.
# --------------------------------------------------------------------------

def _pygarment_que_responde(*resultados):
    """PyGarment falso: devuelve los resultados dados en orden."""
    pendientes = list(resultados)
    return lambda *a, **k: pendientes.pop(0)


BIEN = ResultadoPatron(carpeta=None, configuracion_prenda=[], autointerseccion=False)
CRUZADO = ResultadoPatron(carpeta=None, configuracion_prenda=[], autointerseccion=True)


def test_pipeline_es_v0c_y_sin_fallos_hace_una_llamada(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "generar_patron", _pygarment_que_responde(BIEN))
    cliente = ClienteSimulado([RESPUESTA_POR_DEFECTO, RESPUESTA_POR_DEFECTO])
    destino = tmp_path / "r.jsonl"

    pipeline.generar_desde_texto("x", cliente=cliente, ruta_registro=destino)

    (linea,) = _lineas(destino)
    assert linea["configuracion"] == "v0c"
    assert len(cliente.llamadas) == 1
    assert linea["correcciones"] == []
    assert linea["patron_generado"] is True


def test_pipeline_corrige_un_rango_y_genera_el_patron(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "generar_patron", _pygarment_que_responde(BIEN))
    fuera = {**RESPUESTA_POR_DEFECTO, "holgura": 1.5}
    destino = tmp_path / "r.jsonl"

    pipeline.generar_desde_texto(
        "x", cliente=ClienteSimulado([fuera, RESPUESTA_POR_DEFECTO]),
        ruta_registro=destino)

    (linea,) = _lineas(destino)                        # UNA linea con todo
    assert [i["valido"] for i in linea["intentos"]] == [False, True]
    assert linea["valido"] is True
    assert linea["patron_generado"] is True
    assert linea["error"] is None
    (c,) = linea["correcciones"]
    assert (c["tipo"], c["reintento"]) == ("validacion", True)


def test_pipeline_corrige_una_autointerseccion(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "generar_patron",
                        _pygarment_que_responde(CRUZADO, BIEN))
    destino = tmp_path / "r.jsonl"

    pipeline.generar_desde_texto(
        "x", cliente=ClienteSimulado([RESPUESTA_POR_DEFECTO] * 2),
        ruta_registro=destino)

    (linea,) = _lineas(destino)
    assert linea["verificaciones"]["autointerseccion"] is False   # el ultimo
    assert linea["patron_generado"] is True
    assert linea["correcciones"][0]["tipo"] == "autointerseccion"


def test_reintento_invalido_no_deja_el_patron_del_primer_intento(tmp_path, monkeypatch):
    """Se autointersecta, se reintenta y la respuesta es invalida: la linea
    describe el ultimo intento (sin patron), no el primero."""
    monkeypatch.setattr(pipeline, "generar_patron", _pygarment_que_responde(CRUZADO))
    fuera = {**RESPUESTA_POR_DEFECTO, "holgura": 1.5}
    destino = tmp_path / "r.jsonl"

    pipeline.generar_desde_texto(
        "x", cliente=ClienteSimulado([RESPUESTA_POR_DEFECTO, fuera]),
        ruta_registro=destino)

    (linea,) = _lineas(destino)
    assert linea["valido"] is False
    assert linea["patron_generado"] is None
    assert linea["verificaciones"]["autointerseccion"] is None
    assert [c["tipo"] for c in linea["correcciones"]] == [
        "autointerseccion", "validacion"]


def test_arbol_corrupto_no_se_reintenta(tmp_path, monkeypatch):
    aplicar_real = pipeline.aplicar

    def aplicar_con_bug(*argumentos):
        design = aplicar_real(*argumentos)
        design["shirt"]["width"]["v"] = 9.9
        return design

    monkeypatch.setattr(pipeline, "aplicar", aplicar_con_bug)
    cliente = ClienteSimulado([RESPUESTA_POR_DEFECTO] * 2)

    pipeline.generar_desde_texto("x", cliente=cliente,
                                 ruta_registro=tmp_path / "r.jsonl")

    assert len(cliente.llamadas) == 1                  # fallo nuestro: no se paga otra



# --------------------------------------------------------------------------
# Ficha completa: configuracion v0c-completa, esquema camiseta-v3
# --------------------------------------------------------------------------

def test_pipeline_con_ficha_completa_envia_38_campos_y_lo_registra(
        tmp_path, monkeypatch):
    disenos = []

    def pygarment(design, *a, **k):
        disenos.append(design)
        return BIEN
    monkeypatch.setattr(pipeline, "generar_patron", pygarment)
    capucha = {**RESPUESTA_POR_DEFECTO, "collar_component_style": "Hood2Panels"}
    cliente = ClienteSimulado([capucha])
    destino = tmp_path / "r.jsonl"

    pipeline.generar_desde_texto("x", cliente=cliente, ruta_registro=destino,
                                 completa=True)

    (linea,) = _lineas(destino)
    assert linea["configuracion"] == "v0c-completa"
    assert linea["esquema"] == "camiseta-v3"
    # la ficha va en el prompt, sin salida estructurada
    llamada = cliente.llamadas[0]
    assert "format" not in llamada["output_config"]
    assert '"collar_component_style"' in llamada["system"]
    assert '"sleeve_cuff_skirt_ruffle"' in llamada["system"]
    assert linea["prompts"]["e3"] == "v2_extraccion_json.txt"
    assert len(linea["parametros"]) == 38
    assert linea["parametros"]["collar_component_style"] == "Hood2Panels"
    (design,) = disenos                     # llega al arbol de PyGarment
    assert design["collar"]["component"]["style"]["v"] == "Hood2Panels"
    assert design["shirt"]["width"]["v"] == 1.15


def test_sin_completa_la_peticion_no_cambia(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "generar_patron", _pygarment_que_responde(BIEN))
    cliente = ClienteSimulado()
    pipeline.generar_desde_texto("x", cliente=cliente,
                                 ruta_registro=tmp_path / "r.jsonl")
    assert (cliente.llamadas[0]["output_config"]["format"]
            == extraer_parametros.FORMATO_SALIDA)


def test_ficha_completa_reintenta_un_rango_de_un_campo_nuevo(tmp_path,
                                                             monkeypatch):
    # El mensaje de error lee el rango de la ficha completa (clasificar_errores)
    monkeypatch.setattr(pipeline, "generar_patron", _pygarment_que_responde(BIEN))
    fuera = {**RESPUESTA_POR_DEFECTO, "collar_fc_angle": 200}
    cliente = ClienteSimulado([fuera, RESPUESTA_POR_DEFECTO])
    destino = tmp_path / "r.jsonl"

    pipeline.generar_desde_texto("x", cliente=cliente, ruta_registro=destino,
                                 completa=True)

    (linea,) = _lineas(destino)
    (c,) = linea["correcciones"]
    assert c["tipo"] == "validacion" and c["reintento"] is True
    assert "collar_fc_angle" in c["mensaje"] and "[70, 110]" in c["mensaje"]
    # el reintento usa la misma ficha, en el prompt
    assert cliente.llamadas[1]["system"] == cliente.llamadas[0]["system"]
    assert "format" not in cliente.llamadas[1]["output_config"]
    assert linea["patron_generado"] is True



def test_ficha_completa_acepta_el_json_envuelto_en_un_bloque_de_codigo(
        tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "generar_patron", _pygarment_que_responde(BIEN))
    texto = "```json\n" + json.dumps({"holgura": 1.2}) + "\n```"
    destino = tmp_path / "r.jsonl"

    pipeline.generar_desde_texto("x", cliente=ClienteSimulado([texto]),
                                 ruta_registro=destino, completa=True)

    (linea,) = _lineas(destino)
    assert linea["valido"] is True and linea["parametros"]["holgura"] == 1.2
    assert linea["intentos"][0]["salida_bruta"] == texto   # tal cual llego


def test_ficha_completa_json_roto_se_reintenta(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "generar_patron", _pygarment_que_responde(BIEN))
    cliente = ClienteSimulado(["Aqui tienes: {holgura: 1.2", RESPUESTA_POR_DEFECTO])
    destino = tmp_path / "r.jsonl"

    pipeline.generar_desde_texto("x", cliente=cliente, ruta_registro=destino,
                                 completa=True)

    (linea,) = _lineas(destino)
    (c,) = linea["correcciones"]
    assert c["tipo"] == "validacion" and c["reintento"] is True
    assert "JSON" in c["mensaje"]
    assert linea["patron_generado"] is True


@pytest.mark.parametrize("argumentos, completa", [
    ([], True),                      # por defecto, la completa
    (["--prenda", "camiseta", "--siete"], False),
])
def test_pipeline_por_defecto_usa_la_ficha_completa(monkeypatch, argumentos,
                                                    completa):
    pedidas = []

    def falso(descripcion, **k):
        pedidas.append(k["completa"])
        return {"valido": False, "error": "parado en el test",
                "correcciones": []}
    monkeypatch.setattr(pipeline, "generar_desde_texto", falso)
    pipeline.main(["--simulado", *argumentos, "x"])
    assert pedidas == [completa]


# --------------------------------------------------------------------------
# Otras prendas: el pantalon
# --------------------------------------------------------------------------

def test_pipeline_pantalon_lleva_su_ficha_su_prompt_y_su_prenda(tmp_path,
                                                                monkeypatch):
    llamadas_pygarment = []

    def pygarment(design, *a, **k):
        llamadas_pygarment.append((design, k))
        return BIEN
    monkeypatch.setattr(pipeline, "generar_patron", pygarment)
    cliente = ClienteSimulado([{"largo_pantalon": 0.65, "tiro": 0.5,
                                "waistband_width": 0.3}])
    destino = tmp_path / "r.jsonl"

    pipeline.generar_desde_texto("un pantalon pirata", cliente=cliente,
                                 ruta_registro=destino, completa=True,
                                 prenda="pantalon")

    (linea,) = _lineas(destino)
    assert linea["esquema"] == "pantalon-v1-completa"
    assert linea["prompts"]["e3"] == "v3_extraccion_prenda_json.txt"
    sistema = cliente.llamadas[0]["system"]
    assert '"largo_pantalon"' in sistema and "camiseta" not in sistema.lower()
    assert "format" not in cliente.llamadas[0]["output_config"]
    ((design, k),) = llamadas_pygarment
    assert k["nombre"] == "pantalon"
    assert (design["meta"]["upper"]["v"], design["meta"]["bottom"]["v"],
            design["meta"]["wb"]["v"]) == (None, "Pants", "StraightWB")
    assert design["pants"]["length"]["v"] == 0.65
    assert design["pants"]["rise"]["v"] == 0.5
    assert design["waistband"]["width"]["v"] == 0.3
    assert design["pants"]["flare"]["v"] == 1.0        # no mencionado: defecto


def test_pantalon_no_acepta_campos_de_camiseta(tmp_path, monkeypatch):
    # La ficha del pantalon no tiene 'holgura': el modelo recibe el error
    monkeypatch.setattr(pipeline, "generar_patron", _pygarment_que_responde(BIEN))
    cliente = ClienteSimulado([{"holgura": 1.2}, {"largo_pantalon": 0.9}])
    destino = tmp_path / "r.jsonl"

    pipeline.generar_desde_texto("x", cliente=cliente, ruta_registro=destino,
                                 completa=True, prenda="pantalon")

    (linea,) = _lineas(destino)
    (c,) = linea["correcciones"]
    assert "holgura: este parametro no existe" in c["mensaje"]
    assert linea["patron_generado"] is True


def test_la_camiseta_no_cambia_de_prompt():
    from extraer_parametros import PROMPT, PROMPT_JSON, prompt_de
    assert prompt_de("camiseta-v2") == PROMPT
    assert prompt_de("camiseta-v3") == PROMPT_JSON
    assert prompt_de("pantalon-v1").name == "v3_extraccion_prenda_json.txt"


def test_pipeline_main_pasa_la_prenda(monkeypatch):
    pedidas = []

    def falso(descripcion, **k):
        pedidas.append(k["prenda"])
        return {"valido": False, "error": "parado en el test",
                "correcciones": []}
    monkeypatch.setattr(pipeline, "generar_desde_texto", falso)
    pipeline.main(["--simulado", "--prenda", "pantalon", "x"])
    pipeline.main(["--simulado", "x"])
    assert pedidas == ["pantalon", None]      # sin --prenda: E1
