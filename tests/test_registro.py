"""Tests de la linea de registro v2. No llaman al LLM ni a PyGarment."""

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from metricas import filtrar_ejecucion, parametros_validos
from registro import (REGISTRO_VERSION, VERIFICACIONES, anadir_intento,
                      coste_usd, guardar, nueva_linea, nuevo_ejecucion_id,
                      registrar_patron, registrar_verificacion)

PARAMS = {"largo_cuerpo": None, "holgura": 1.02, "sin_mangas": None,
          "largo_manga": 0.3, "escote": "CircleNeckHalf",
          "profundidad_escote": None, "escote_trasero": None}


def linea(**extra):
    base = dict(descripcion="una camiseta entallada", configuracion="v0",
                modelo="claude-opus-5", effort="medium", max_tokens=2048,
                prompts={"e3": "v1_extraccion_parametros.txt"})
    return nueva_linea(**{**base, **extra})


def evaluacion(**extra):
    return linea(ejecucion_id="20261018T1030-v0", caso_id="E1",
                 repeticion=1, **extra)


# --------------------------------------------------------------------------
# Forma de la linea
# --------------------------------------------------------------------------

def test_linea_nueva_tiene_todos_los_campos_y_nada_decidido():
    li = linea()
    assert li["registro_version"] == REGISTRO_VERSION == 2
    assert li["intentos"] == []
    assert li["verificaciones"] == dict.fromkeys(VERIFICACIONES)
    assert li["valido"] is False and li["parametros"] is None
    assert li["patron_generado"] is None
    assert li["coste_usd"] == 0.0
    # pasada suelta: sin identificadores de evaluacion
    assert (li["ejecucion_id"], li["caso_id"], li["repeticion"]) == (None,) * 3


def test_la_linea_es_json_sin_perder_nada(tmp_path):
    li = anadir_intento(evaluacion(), etapa="e3", valido=True,
                        parametros=PARAMS, tokens_entrada=10, tokens_salida=5)
    ruta = tmp_path / "registro.jsonl"
    guardar(li, ruta)
    guardar(li, ruta)
    lineas = ruta.read_text(encoding="utf-8").splitlines()
    assert len(lineas) == 2                       # se anade, no se sobrescribe
    assert json.loads(lineas[0]) == li


def test_ejecucion_id_es_fecha_hora_mas_configuracion():
    momento = datetime(2026, 10, 18, 10, 30, tzinfo=timezone.utc)
    assert nuevo_ejecucion_id("v0", momento) == "20261018T1030-v0"


# --------------------------------------------------------------------------
# Datos personales y entradas incoherentes
# --------------------------------------------------------------------------

def test_de_imagen_y_cuerpo_solo_se_guarda_el_nombre():
    li = linea(modalidad="imagen",
               imagen=Path("C:/Users/x/fotos/mi_camiseta.jpg"),
               medidas=Path("C:/Users/x/privado/mi_cuerpo.yaml"))
    assert li["entrada"]["imagen"] == "mi_camiseta.jpg"
    assert li["medidas"] == "mi_cuerpo.yaml"
    assert "privado" not in json.dumps(li) and "fotos" not in json.dumps(li)


@pytest.mark.parametrize("extra", [
    {"modalidad": "audio"},
    {"modalidad": "imagen"},                       # imagen sin imagen
    {"caso_id": "E1"},                             # sin ejecucion ni repeticion
    {"caso_id": "E1", "ejecucion_id": "x"},        # sin repeticion
    {"modelo": "modelo-sin-precio"},
])
def test_entradas_incoherentes_son_error_explicito(extra):
    with pytest.raises(ValueError):
        linea(**extra)


# --------------------------------------------------------------------------
# Intentos y coste
# --------------------------------------------------------------------------

def test_coste_con_el_precio_de_opus():
    # 2153 x 5 + 69 x 25 = 12 490 USD por millon
    assert coste_usd("claude-opus-5", 2153, 69) == pytest.approx(0.01249)


def test_modelo_sin_precio_no_se_registra_a_coste_cero():
    with pytest.raises(ValueError):
        coste_usd("modelo-sin-precio", 100, 10)


def test_reintento_conserva_los_dos_intentos_y_suma_el_coste():
    li = evaluacion()
    anadir_intento(li, etapa="e3", valido=False, error="ValidationError: x",
                   tokens_entrada=2000, tokens_salida=100)
    anadir_intento(li, etapa="e3", valido=True, parametros=PARAMS,
                   salida_bruta=json.dumps(PARAMS),
                   tokens_entrada=2000, tokens_salida=100)

    primero, segundo = li["intentos"]
    assert (primero["n"], segundo["n"]) == (1, 2)
    assert primero["error"] == "ValidationError: x" and not primero["valido"]
    # el resultado final es el del ultimo intento
    assert li["valido"] is True and li["parametros"] == PARAMS
    assert li["error"] is None
    assert li["coste_usd"] == pytest.approx(2 * coste_usd("claude-opus-5", 2000, 100))


def test_intento_fallido_sin_reintento_deja_la_pasada_invalida():
    li = anadir_intento(evaluacion(), etapa="e3", valido=False,
                        error="APIError: 529", parametros=PARAMS)
    assert li["valido"] is False
    assert li["parametros"] is None            # nunca parametros de un fallo
    assert li["intentos"][0]["parametros"] is None
    assert li["error"] == "APIError: 529"


def test_cada_etapa_numera_sus_intentos():
    li = evaluacion()
    anadir_intento(li, etapa="e1", valido=True, parametros={"prenda": "Shirt"})
    anadir_intento(li, etapa="e3", valido=True, parametros=PARAMS)
    assert [(i["etapa"], i["n"]) for i in li["intentos"]] == [("e1", 1), ("e3", 1)]


# --------------------------------------------------------------------------
# Verificaciones y patron
# --------------------------------------------------------------------------

def test_verificacion_desconocida_es_error():
    li = registrar_verificacion(evaluacion(), "arbol", [])
    assert li["verificaciones"]["arbol"] == []
    with pytest.raises(ValueError):
        registrar_verificacion(li, "inventada", True)


def test_fallo_de_pygarment_queda_registrado():
    li = anadir_intento(evaluacion(), etapa="e3", valido=True, parametros=PARAMS)
    registrar_patron(li, generado=False, error="TotalLengthError: ...")
    assert li["patron_generado"] is False
    assert li["error"] == "TotalLengthError: ..."
    assert li["valido"] is True                # los parametros si eran validos


# --------------------------------------------------------------------------
# Compatibilidad con metricas.py
# --------------------------------------------------------------------------

def test_metricas_lee_la_linea_v2():
    valida = anadir_intento(evaluacion(), etapa="e3", valido=True, parametros=PARAMS)
    invalida = anadir_intento(evaluacion(), etapa="e3", valido=False, error="x")
    assert parametros_validos(valida) == PARAMS
    assert parametros_validos(invalida) is None
    assert filtrar_ejecucion([valida, invalida, linea()],
                             "20261018T1030-v0") == [valida, invalida]


def test_la_linea_guarda_la_version_del_esquema():
    """sin el campo (lineas antiguas) es None, que se lee como v1."""
    assert linea()["esquema"] is None
    assert linea(esquema="camiseta-v2")["esquema"] == "camiseta-v2"
