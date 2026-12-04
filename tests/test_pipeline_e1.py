"""Tests del pipeline con la prenda detectada por E1.

E1 -> E2 -> E3 + verificacion en una sola linea del registro, con el modelo
simulado y PyGarment de verdad (sin guardar PDF). Una combinacion imposible
para antes de E3. No se llama al LLM.
"""

import json

import pytest

import pipeline
from modelo_simulado import ClienteSimulado


def _e1(arriba, abajo, cinturilla):
    return {"parte_arriba": arriba, "parte_abajo": abajo,
            "cinturilla": cinturilla}


def _pasada(tmp_path, respuestas):
    cliente = ClienteSimulado(respuestas)
    destino = tmp_path / "r.jsonl"
    linea = pipeline.generar_desde_texto(
        "x", cliente=cliente, ruta_registro=destino, guardar_pdf=False,
        prenda=None)
    lineas = destino.read_text(encoding="utf-8").splitlines()
    assert len(lineas) == 1                       # una sola linea por pasada
    assert json.loads(lineas[0]) == linea
    return linea, cliente


def test_e1_elige_un_tipo_del_catalogo_y_e3_rellena_su_ficha(tmp_path):
    linea, cliente = _pasada(tmp_path, [
        _e1("FittedShirt", "SkirtCircle", None), {"largo_falda_vuelo": 0.6}])

    assert linea["configuracion"] == "e1e3"
    assert linea["prenda_detectada"] == {
        "upper": "FittedShirt", "bottom": "SkirtCircle", "wb": None}
    assert [i["etapa"] for i in linea["intentos"]] == ["e1", "e3"]
    assert linea["esquema"] == "vestido_vuelo-v3-completa"
    assert linea["prompts"] == {"e1": "v3_e1_prenda.txt",
                                "e3": "v3_extraccion_prenda_json.txt"}
    # El resultado de la pasada es el de E3, no el de E1
    assert linea["valido"] is True
    assert linea["parametros"]["largo_falda_vuelo"] == 0.6
    assert "parte_arriba" not in linea["parametros"]
    assert linea["patron_generado"] is True
    assert linea["correcciones"] == []
    assert len(cliente.llamadas) == 2


def test_e1_elige_una_combinacion_sin_nombre(tmp_path):
    linea, _ = _pasada(tmp_path, [
        _e1("FittedShirt", "SkirtCircle", "StraightWB"), {}])
    assert linea["esquema"] == "auto-v3:FittedShirt+SkirtCircle+StraightWB"
    assert linea["valido"] is True and linea["patron_generado"] is True


def test_e1_elige_camiseta_y_se_usa_su_ficha_y_su_prompt(tmp_path):
    linea, _ = _pasada(tmp_path, [_e1("Shirt", None, None),
                                  {"holgura": 1.15}])
    assert linea["esquema"] == "camiseta-v3"
    assert linea["prompts"]["e3"] == "v2_extraccion_json.txt"
    assert linea["patron_generado"] is True


# --- la correccion devuelve a E1 sus errores ---------------------------

SUELTA = _e1(None, "SkirtCircle", None)                 # #57, imposible
CON_CINTURILLA = _e1(None, "SkirtCircle", "StraightWB")


@pytest.mark.parametrize("piezas, comprobacion", [
    ((None, "SkirtCircle", None), "assert_skirt_waistband"),   # #57
    ((None, "Skirt2", None), "assert_falda_sujeta"),            # #69
])
def test_combinacion_imposible_vuelve_a_e1_y_si_repite_para(tmp_path, piezas,
                                                            comprobacion):
    linea, cliente = _pasada(tmp_path, [_e1(*piezas), _e1(*piezas)])

    assert len(cliente.llamadas) == 2                 # E1 dos veces, E3 nunca
    assert [i["etapa"] for i in linea["intentos"]] == ["e1", "e1"]
    assert linea["valido"] is False and linea["parametros"] is None
    assert linea["error"].startswith("Combinacion de piezas imposible")
    (error,) = linea["verificaciones"]["configuracion_prenda"]
    assert error.startswith(comprobacion)
    primera, segunda = linea["correcciones"]
    assert (primera["etapa"], primera["reintento"]) == ("e1", True)
    assert (segunda["etapa"], segunda["reintento"]) == ("e1", False)


def test_e1_corrige_la_combinacion_y_sigue_e3(tmp_path):
    linea, cliente = _pasada(tmp_path, [
        SUELTA, CON_CINTURILLA, {"largo_falda_vuelo": 0.6}])

    assert [(i["etapa"], i["n"]) for i in linea["intentos"]] == [
        ("e1", 1), ("e1", 2), ("e3", 1)]
    assert linea["prenda_detectada"] == {
        "upper": None, "bottom": "SkirtCircle", "wb": "StraightWB"}
    assert linea["esquema"] == "falda_vuelo-v2-completa"
    assert linea["valido"] is True and linea["patron_generado"] is True
    assert linea["verificaciones"]["configuracion_prenda"] == []
    (c,) = linea["correcciones"]
    assert (c["etapa"], c["reintento"], c["tras_intento"]) == ("e1", True, 1)
    assert linea["prompts"]["correccion_e1"] == "v2_correccion_e1.txt"


def test_el_reintento_de_e1_continua_la_conversacion_con_el_error(tmp_path):
    _, cliente = _pasada(tmp_path, [SUELTA, CON_CINTURILLA, {}])

    segunda = cliente.llamadas[1]
    usuario, modelo, correccion = segunda["messages"]
    assert usuario == {"role": "user", "content": "x"}
    assert modelo["role"] == "assistant"
    assert json.loads(modelo["content"]) == SUELTA      # su respuesta tal cual
    assert correccion["role"] == "user"
    assert "necesita cinturilla" in correccion["content"]
    assert "(assert_skirt_waistband)" in correccion["content"]
    # no convertir una falda en un vestido
    assert "no anadas una parte de arriba" in correccion["content"]
    assert segunda["system"] == cliente.llamadas[0]["system"]   # prompt de E1


def test_si_e1_gasta_el_reintento_e3_no_tiene(tmp_path):
    # Un reintento por pasada en total
    linea, cliente = _pasada(tmp_path, [
        SUELTA, CON_CINTURILLA, {"largo_falda_vuelo": 5.0}])

    assert len(cliente.llamadas) == 3
    assert linea["valido"] is False
    e1, e3 = linea["correcciones"]
    assert (e1["etapa"], e1["reintento"]) == ("e1", True)
    assert (e3["etapa"], e3["reintento"]) == ("e3", False)
    assert e3["tras_intento"] == 3                    # E1, E1 y el primer E3


def test_prenda_vacia_no_representable_para_sin_reintento(tmp_path):
    # los calcetines no se convierten en un pantalon
    linea, cliente = _pasada(tmp_path, [_e1(None, None, None)])

    assert len(cliente.llamadas) == 1
    assert linea["valido"] is False
    assert "no corresponde a ninguna prenda" in linea["error"]
    (c,) = linea["correcciones"]
    assert (c["tipo"], c["imputable_modelo"], c["reintento"]) == (
        "prenda_vacia", False, False)


def test_si_e1_no_valida_se_reintenta_y_si_repite_para(tmp_path):
    mala = _e1("FittedShirt", "Dress", None)
    linea, cliente = _pasada(tmp_path, [mala, mala])
    assert len(cliente.llamadas) == 2
    assert linea["prenda_detectada"] is None
    assert linea["valido"] is False
    primera, segunda = linea["correcciones"]
    assert (primera["tipo"], primera["etapa"], primera["reintento"]) == (
        "validacion", "e1", True)
    assert "Dress" in primera["mensaje"]
    assert segunda["reintento"] is False


def test_si_e1_no_valida_y_se_corrige_sigue(tmp_path):
    linea, _ = _pasada(tmp_path, [_e1("FittedShirt", "Dress", None),
                                  _e1("FittedShirt", "SkirtCircle", None),
                                  {}])
    assert linea["esquema"] == "vestido_vuelo-v3-completa"
    assert linea["valido"] is True


def test_el_reintento_de_e3_sigue_funcionando_tras_e1(tmp_path):
    linea, _ = _pasada(tmp_path, [
        _e1("FittedShirt", "SkirtCircle", None),
        {"largo_falda_vuelo": 5.0},                  # fuera de rango
        {"largo_falda_vuelo": 0.9}])

    assert [(i["etapa"], i["n"]) for i in linea["intentos"]] == [
        ("e1", 1), ("e3", 1), ("e3", 2)]
    (c,) = linea["correcciones"]
    assert c["reintento"] is True and c["etapa"] == "e3"
    assert c["tras_intento"] == 2                     # E1 + el primer E3
    assert linea["parametros"]["largo_falda_vuelo"] == 0.9


def test_nombre_del_pdf_sin_caracteres_prohibidos():
    assert pipeline._nombre_pdf("vestido_vuelo") == "vestido_vuelo"
    assert pipeline._nombre_pdf("auto:Shirt+Pants+-") == "auto_Shirt_Pants_-"


def test_siete_sin_prenda_es_un_error():
    with pytest.raises(SystemExit):
        pipeline.main(["--simulado", "--siete", "x"])
