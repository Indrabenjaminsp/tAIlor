"""de la senal del registro al estado de la pantalla.

Un test por fila de la tabla con registros sinteticos, tres pasadas de verdad
del pipeline con el modelo simulado (para comprobar que los sinteticos tienen
la forma de los reales) y que ningun texto de la pantalla es tecnico.
"""

import re
import sys
from pathlib import Path

import anthropic
import httpx2
import pytest
from fastapi.testclient import TestClient

RAIZ_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ_REPO / "interfaz"))

import servicio  # noqa: E402
import servidor  # noqa: E402
import textos  # noqa: E402
from modelo_simulado import (  # noqa: E402
    RESPUESTA_E1, ClienteSimulado, respuesta_simulada,
)
from pipeline import generar_desde_texto  # noqa: E402

CAMISETA = {"upper": "Shirt", "bottom": None, "wb": None}


def _registro(**cambios):
    """Una pasada correcta de la camiseta, con los cambios de cada caso."""
    r = {"prenda_detectada": CAMISETA, "valido": True, "parametros": {},
         "patron_generado": True, "patron": "data/salida/camiseta__x",
         "verificaciones": {"arbol": [], "configuracion_prenda": [],
                            "autointerseccion": False},
         "correcciones": [], "error": None}
    r.update(cambios)
    return r


def _correccion(tipo, reintento=False):
    return {"tipo": tipo, "etapa": None, "imputable": False,
            "mensaje": "detalle tecnico", "reintento": reintento}


# --- Una fila de la tabla cada vez ------------------------------------------

def test_fila1_prenda_vacia():
    r = _registro(prenda_detectada={"upper": None, "bottom": None, "wb": None},
                  valido=False, parametros=None, patron_generado=None,
                  patron=None, correcciones=[_correccion("prenda_vacia")],
                  error="La descripcion no corresponde a ninguna prenda...")
    assert servicio.clasificar_resultado(r) == ("no_se_puede", "no_soportada")


def test_fila2_autointerseccion_no_se_ensena():
    r = _registro(verificaciones={"arbol": [], "configuracion_prenda": [],
                                  "autointerseccion": True},
                  correcciones=[_correccion("autointerseccion", True),
                                _correccion("autointerseccion")])
    assert servicio.clasificar_resultado(r) == (
        "no_se_puede", "autointerseccion")


def test_fila2_sin_reintento_no_dice_que_lo_intento():
    """El reintento se gasto antes (en E1 o en una validacion de E3)."""
    r = _registro(verificaciones={"arbol": [], "configuracion_prenda": [],
                                  "autointerseccion": True},
                  correcciones=[_correccion("validacion", True),
                                _correccion("autointerseccion")])
    assert servicio.clasificar_resultado(r) == (
        "no_se_puede", "autointerseccion_sin_reintento")
    assert "intentado" not in textos.MENSAJES[
        "autointerseccion_sin_reintento"]["mensaje"]
    assert "holgura" not in textos.MENSAJES["autointerseccion"]["titulo"]


def test_fila3_combinacion_imposible():
    r = _registro(prenda_detectada={"upper": None, "bottom": "SkirtCircle",
                                    "wb": None},
                  valido=False, parametros=None, patron_generado=None,
                  patron=None, correcciones=[_correccion("garmentcode", True),
                                             _correccion("garmentcode")],
                  error="Combinacion de piezas imposible: assert_skirt...")
    assert servicio.clasificar_resultado(r) == ("no_se_puede", "combinacion")


def test_fila4_error_de_api():
    r = _registro(prenda_detectada=None, valido=False, parametros=None,
                  patron_generado=None, patron=None,
                  correcciones=[_correccion("api")],
                  error="APIConnectionError: Connection error.")
    assert servicio.clasificar_resultado(r) == ("error", "api")


@pytest.mark.parametrize("prenda", [None, CAMISETA])
def test_fila5_respuesta_que_no_valida(prenda):
    r = _registro(prenda_detectada=prenda, valido=False, parametros=None,
                  patron_generado=None, patron=None,
                  correcciones=[_correccion("validacion", True),
                                _correccion("validacion")])
    assert servicio.clasificar_resultado(r) == ("no_se_puede", "no_entendida")


@pytest.mark.parametrize("tipo", sorted(servicio.PARADAS))
def test_fila6_otras_paradas(tipo):
    # Con valido falso (negativa, corte) o con valido y sin patron (PyGarment)
    for valido in (False, True):
        r = _registro(valido=valido, patron_generado=False, patron=None,
                      correcciones=[_correccion(tipo)], error="Algo: tecnico")
        assert servicio.clasificar_resultado(r) == ("error", "parada")


def test_fila7_caso_feliz():
    assert servicio.clasificar_resultado(_registro()) == ("ok", None)


def test_fila7_tras_un_reintento_que_arregla():
    r = _registro(correcciones=[_correccion("autointerseccion", True)])
    assert servicio.clasificar_resultado(r) == ("ok", None)


# --- Pasadas de verdad del pipeline (modelo simulado) -----------------------

def _pasada(respuestas, tmp_path):
    return generar_desde_texto("lo que sea", cliente=ClienteSimulado(respuestas),
                               ruta_registro=tmp_path / "r.jsonl", prenda=None)


def test_pasada_real_prenda_vacia(tmp_path):
    vacia = {"parte_arriba": None, "parte_abajo": None, "cinturilla": None}
    r = _pasada([vacia], tmp_path)
    assert servicio.clasificar_resultado(r) == ("no_se_puede", "no_soportada")


def test_pasada_real_respuesta_que_no_valida(tmp_path):
    mala = {"holgura": 99}
    r = _pasada([RESPUESTA_E1, mala, mala], tmp_path)
    assert servicio.clasificar_resultado(r) == ("no_se_puede", "no_entendida")


def test_pasada_real_error_de_api(tmp_path):
    caida = anthropic.APIConnectionError(
        request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages"))
    r = _pasada([caida], tmp_path)
    assert servicio.clasificar_resultado(r) == ("error", "api")


def test_pasada_real_correcta(tmp_path):
    r = _pasada([RESPUESTA_E1, respuesta_simulada("camiseta")], tmp_path)
    assert servicio.clasificar_resultado(r) == ("ok", None)


# --- Nada tecnico llega a la pantalla ---------------------------------------

TECNICO = re.compile(
    r"error|assert|exception|garmentcode|pygarment|json|api\b|_|"
    r"Shirt|Skirt|Pants|WB\b|null|None|\.py|/|\\\\", re.IGNORECASE)


@pytest.mark.parametrize("caso", sorted(textos.MENSAJES))
def test_ningun_texto_es_tecnico(caso):
    for clave, valor in textos.MENSAJES[caso].items():
        for texto in (valor if isinstance(valor, list) else [valor]):
            assert not TECNICO.search(texto), (caso, clave, texto)


def test_todos_los_casos_tienen_texto():
    casos = {"no_soportada", "autointerseccion",
             "autointerseccion_sin_reintento", "combinacion", "api", "sin_clave",
             "cuerpo_no_existe",
             "no_entendida", "parada"}
    assert set(textos.MENSAJES) == casos
    for caso in casos:
        assert textos.MENSAJES[caso]["titulo"] and textos.MENSAJES[caso]["mensaje"]


def test_la_api_no_devuelve_patron_ni_detalle(monkeypatch, tmp_path):
    """Un caso "no se puede" por la API: solo textos, sin piezas ni hoja."""
    r = _registro(prenda_detectada={"upper": None, "bottom": None, "wb": None},
                  valido=False, patron_generado=None, patron=None,
                  correcciones=[_correccion("prenda_vacia")],
                  error="La descripcion no corresponde a ninguna prenda")
    monkeypatch.setattr(servicio, "generar_desde_texto", lambda *a, **k: r)
    datos = TestClient(servidor.app).post(
        "/api/generar", json={"descripcion": "un abrigo"}).json()
    assert datos["estado"] == "no_se_puede"
    assert datos["titulo"] == "Esa prenda todavía no sé hacerla"
    assert "piezas" not in datos and "hoja" not in datos
    assert "descripcion no corresponde" not in str(datos)
    assert "detalle tecnico" not in str(datos)
