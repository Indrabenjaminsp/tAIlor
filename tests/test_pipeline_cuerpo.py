"""el pipeline acepta el cuerpo como entrada.

Criterio: con `mean_all.yaml` pasado explicito, el patron es
identico al de siempre (sin `cuerpo`). Se compara el CONTENIDO del
`specification.json`, no sus lineas: PyGarment escribe paneles y costuras en
distinto orden en cada pasada. Modelo simulado: sin red.
"""

import json
from pathlib import Path

import pytest

from generar_esquema import CAMISETA
from modelo_simulado import (
    RESPUESTA_E1, RESPUESTA_UNA, ClienteSimulado, respuesta_simulada,
)
from motor_pygarment import CUERPO_NEUTRO_YAML, RAIZ_CLON, RAIZ_REPO
from pipeline import generar_desde_texto, main

CUERPO_FEMENINO = RAIZ_CLON / "assets" / "bodies" / "mean_female.yaml"


def _pasada(tmp_path, **opciones):
    cliente = ClienteSimulado([RESPUESTA_E1, respuesta_simulada(CAMISETA)])
    return generar_desde_texto("una camiseta", cliente=cliente,
                               ruta_registro=tmp_path / "r.jsonl",
                               prenda=None, **opciones)


def _especificacion(r) -> dict:
    """El patron sin depender del orden en que PyGarment escribe las cosas."""
    carpeta = RAIZ_REPO / r["patron"]
    datos = json.loads((carpeta / f"{carpeta.name}_specification.json")
                       .read_text(encoding="utf-8"))
    patron = datos["pattern"]
    patron["stitches"] = sorted(
        json.dumps(sorted(json.dumps(lado, sort_keys=True) for lado in s))
        for s in patron["stitches"])
    patron["panel_order"] = sorted(patron["panel_order"])
    return datos


def test_cuerpo_medio_explicito_da_el_mismo_patron(tmp_path):
    """El criterio de arriba."""
    de_siempre = _pasada(tmp_path)
    explicito = _pasada(tmp_path, cuerpo=CUERPO_NEUTRO_YAML)
    assert de_siempre["patron_generado"] and explicito["patron_generado"]
    assert _especificacion(explicito) == _especificacion(de_siempre)
    assert explicito["medidas"] == de_siempre["medidas"] == "mean_all.yaml"


def test_otro_cuerpo_cambia_el_patron_y_solo_se_registra_su_nombre(tmp_path):
    medio = _pasada(tmp_path)
    otro = _pasada(tmp_path, cuerpo=CUERPO_FEMENINO)
    assert otro["valido"] and otro["patron_generado"]
    assert otro["medidas"] == "mean_female.yaml"
    assert _especificacion(otro)["pattern"]["panels"] != \
        _especificacion(medio)["pattern"]["panels"]
    # El registro no lleva las medidas, solo el nombre del fichero
    linea = (tmp_path / "r.jsonl").read_text(encoding="utf-8").splitlines()[-1]
    busto = str(__import__("yaml").safe_load(
        CUERPO_FEMENINO.read_text(encoding="utf-8"))["body"]["bust"])
    assert busto not in linea


def test_cuerpo_que_no_existe_falla_antes_de_llamar(tmp_path):
    cliente = ClienteSimulado([RESPUESTA_E1, respuesta_simulada(CAMISETA)])
    with pytest.raises(FileNotFoundError):
        generar_desde_texto("una camiseta", cliente=cliente,
                            ruta_registro=tmp_path / "r.jsonl", prenda=None,
                            cuerpo=tmp_path / "no_existe.yaml")
    assert cliente.llamadas == []
    assert not (tmp_path / "r.jsonl").exists()


@pytest.mark.parametrize("opciones, respuestas", [
    ({"prenda": CAMISETA}, [respuesta_simulada(CAMISETA)]),
    ({"una_llamada": True}, [RESPUESTA_UNA]),
])
def test_las_otras_configuraciones_tambien_usan_el_cuerpo(
        tmp_path, opciones, respuestas):
    r = generar_desde_texto("una camiseta", cliente=ClienteSimulado(respuestas),
                            ruta_registro=tmp_path / "r.jsonl",
                            cuerpo=CUERPO_FEMENINO, **opciones)
    assert r["patron_generado"]
    assert r["medidas"] == "mean_female.yaml"
    medidas = (RAIZ_REPO / r["patron"]) / "body_measurements.yaml"
    assert "99.8407" not in medidas.read_text(encoding="utf-8")   # no es el medio


def test_linea_de_ordenes_con_cuerpo(capsys):
    assert main(["--simulado", "--cuerpo", str(CUERPO_FEMENINO),
                 "una", "camiseta"]) == 0
    assert "cuerpo      : mean_female.yaml" in capsys.readouterr().out
