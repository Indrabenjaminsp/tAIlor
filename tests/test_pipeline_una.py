"""Tests del pipeline con una sola llamada (K1).

Una llamada elige las piezas y rellena los parametros; la pasada se traduce a
la forma de las dos etapas y pasa la misma verificacion, con un solo
reintento. Modelo simulado y PyGarment de verdad (sin guardar PDF). No se
llama al LLM.
"""

import json

import pipeline
from modelo_simulado import RESPUESTA_UNA, ClienteSimulado

CAMISETA = {"parte_arriba": "Shirt", "parte_abajo": None, "cinturilla": None}
PANTALON = {"parte_arriba": None, "parte_abajo": "Pants",
            "cinturilla": "StraightWB"}
FALDA_VUELO_SUELTA = {"parte_arriba": None, "parte_abajo": "SkirtCircle",
                      "cinturilla": None}
VACIA = {"parte_arriba": None, "parte_abajo": None, "cinturilla": None}


def _r(prenda, **parametros):
    return {"prenda": prenda, "parametros": parametros}


def _pasada(tmp_path, respuestas):
    cliente = ClienteSimulado(respuestas)
    destino = tmp_path / "r.jsonl"
    linea = pipeline.generar_desde_texto(
        "x", cliente=cliente, ruta_registro=destino, guardar_pdf=False,
        una_llamada=True)
    lineas = destino.read_text(encoding="utf-8").splitlines()
    assert len(lineas) == 1                       # una sola linea por pasada
    assert json.loads(lineas[0]) == linea
    return linea, cliente


# --- Pasadas que salen bien ----------------------------------------------------

def test_camiseta_queda_como_una_pasada_de_dos_etapas(tmp_path):
    linea, cliente = _pasada(tmp_path, [RESPUESTA_UNA])
    assert linea["configuracion"] == "k1"
    assert linea["ficha_una"] == "una-v2"
    assert linea["prenda_detectada"] == {"upper": "Shirt", "bottom": None,
                                         "wb": None}
    assert linea["esquema"] == "camiseta-v3"     # la ficha completa de E3
    assert linea["parametros"]["holgura"] == 1.15
    assert linea["parametros"]["escote"] == "VNeckHalf"
    assert linea["valido"] and linea["patron_generado"]
    assert [i["etapa"] for i in linea["intentos"]] == ["una"]
    assert linea["correcciones"] == []
    assert len(cliente.llamadas) == 1


def test_pantalon(tmp_path):
    linea, _ = _pasada(tmp_path, [_r(PANTALON, largo_pantalon=0.5, tiro=0.9)])
    assert linea["esquema"] == "pantalon-v1-completa"
    assert linea["parametros"]["largo_pantalon"] == 0.5
    assert linea["valido"] and linea["patron_generado"]


def test_la_peticion_lleva_la_ficha_en_el_prompt_sin_salida_estructurada(
        tmp_path):
    _, cliente = _pasada(tmp_path, [RESPUESTA_UNA])
    peticion = cliente.llamadas[0]
    assert "format" not in peticion["output_config"]
    assert "PRIMERA PARTE: LA PRENDA" in peticion["system"]
    assert "largo_pantalon" in peticion["system"]
    assert peticion["messages"] == [{"role": "user", "content": "x"}]


# --- Correccion: un reintento por pasada ---------------------------------------

def test_campo_de_otra_pieza_se_reintenta_con_su_mensaje(tmp_path):
    linea, cliente = _pasada(tmp_path, [
        _r(CAMISETA, holgura=1.15, largo_pantalon=0.5),
        _r(CAMISETA, holgura=1.15)])
    c = linea["correcciones"]
    assert len(c) == 1 and c[0]["tipo"] == "campo_de_otra_pieza"
    assert c[0]["reintento"] and c[0]["etapa"] == "una"
    assert c[0]["mensaje"] == ("La prenda que elegiste no usa estos "
                               "parametros: largo_pantalon. En tu nueva "
                               "respuesta, dejalos fuera.")
    # Misma conversacion: descripcion, respuesta anterior y el error
    mensajes = cliente.llamadas[1]["messages"]
    assert [m["role"] for m in mensajes] == ["user", "assistant", "user"]
    assert c[0]["mensaje"] in mensajes[2]["content"]
    assert linea["valido"] and linea["patron_generado"]
    assert [i["etapa"] for i in linea["intentos"]] == ["una", "una"]


def test_combinacion_imposible_se_reintenta_con_la_explicacion_de_e1(tmp_path):
    linea, cliente = _pasada(tmp_path, [
        _r(FALDA_VUELO_SUELTA), _r({**FALDA_VUELO_SUELTA,
                                    "cinturilla": "StraightWB"})])
    c = linea["correcciones"]
    assert len(c) == 1 and c[0]["tipo"] == "garmentcode" and c[0]["reintento"]
    assert "necesita cinturilla" in c[0]["mensaje"]
    assert linea["prenda_detectada"]["wb"] == "StraightWB"
    assert linea["esquema"] == "falda_vuelo-v2-completa"
    assert linea["valido"] and linea["patron_generado"]


def test_fuera_de_rango_se_reintenta_con_el_rango(tmp_path):
    linea, _ = _pasada(tmp_path, [_r(CAMISETA, holgura=5.0),
                                  _r(CAMISETA, holgura=1.3)])
    c = linea["correcciones"]
    assert c[0]["tipo"] == "validacion" and c[0]["reintento"]
    assert "parametros.holgura=5.0 fuera del rango" in c[0]["mensaje"]
    assert linea["valido"] and linea["parametros"]["holgura"] == 1.3


def test_un_segundo_fallo_ya_no_se_reintenta(tmp_path):
    linea, cliente = _pasada(tmp_path, [
        _r(CAMISETA, largo_pantalon=0.5), _r(CAMISETA, largo_pantalon=0.5)])
    assert len(cliente.llamadas) == 2
    assert [c["reintento"] for c in linea["correcciones"]] == [True, False]
    assert not linea["valido"] and linea["parametros"] is None
    assert not linea["patron_generado"]
    assert "largo_pantalon" in linea["error"]


def test_respuesta_que_no_valida_dos_veces_queda_sin_prenda(tmp_path):
    linea, _ = _pasada(tmp_path, ["no es json", "tampoco"])
    assert linea["prenda_detectada"] is None and linea["esquema"] is None
    assert not linea["valido"]


def test_prenda_vacia_para_sin_reintento(tmp_path):
    linea, cliente = _pasada(tmp_path, [_r(VACIA)])
    assert len(cliente.llamadas) == 1
    c = linea["correcciones"]
    assert len(c) == 1 and c[0]["tipo"] == "prenda_vacia"
    assert not c[0]["reintento"]
    assert linea["prenda_detectada"] == {"upper": None, "bottom": None,
                                         "wb": None}
    assert not linea["valido"] and linea["error"]


# --- Linea de comandos ---------------------------------------------------------

def test_una_no_admite_prenda_fijada():
    import pytest
    with pytest.raises(SystemExit):
        pipeline.main(["--una", "--prenda", "camiseta", "x"])


def test_cada_correccion_anota_que_comprobacion_fallo(tmp_path):
    # "a la primera" la necesita para reconstruir el primer intento
    casos = [
        ([_r(CAMISETA, largo_pantalon=0.5), _r(CAMISETA)], "campos"),
        ([_r(FALDA_VUELO_SUELTA), _r({**FALDA_VUELO_SUELTA,
                                      "cinturilla": "StraightWB"})], "piezas"),
        ([_r(CAMISETA, holgura=5.0), _r(CAMISETA)], "respuesta"),
        ([_r(VACIA)], "piezas"),
    ]
    for respuestas, comprobacion in casos:
        linea, _ = _pasada(tmp_path, respuestas)
        assert linea["correcciones"][0]["comprobacion"] == comprobacion
        (tmp_path / "r.jsonl").unlink()
