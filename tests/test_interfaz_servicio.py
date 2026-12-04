"""la capa de servicio de la interfaz (modo simulado, sin web ni red).

Comprueba que una pasada desde la interfaz escribe en su
propio registro y NO toca `data/registro_experimentos.jsonl` (la evidencia).
Genera un patron de verdad con PyGarment (la camiseta simulada).
"""

import json
import sys
from pathlib import Path

import pytest

RAIZ_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ_REPO / "interfaz"))

import servicio  # noqa: E402

REGISTRO_EXPERIMENTOS = RAIZ_REPO / "data" / "registro_experimentos.jsonl"


def _contenido(ruta: Path) -> bytes:
    return ruta.read_bytes() if ruta.exists() else b""


def test_pasada_simulada_escribe_solo_en_su_registro(tmp_path):
    registro = tmp_path / "registro_interfaz.jsonl"
    antes = _contenido(REGISTRO_EXPERIMENTOS)

    res = servicio.generar("cualquier cosa", "simulado", ruta_registro=registro)

    # La evidencia del TFM queda identica, byte a byte
    assert _contenido(REGISTRO_EXPERIMENTOS) == antes

    # Una sola linea, la misma linea de registro v2 del pipeline
    lineas = registro.read_text(encoding="utf-8").splitlines()
    assert len(lineas) == 1
    linea = json.loads(lineas[0])
    assert linea["entrada"]["descripcion"] == "cualquier cosa"
    assert linea["configuracion"] == "e1e3"

    # Caso feliz: camiseta simulada, con los ficheros que usa la interfaz
    assert res["estado"] == "ok"
    assert res["modo"] == "simulado"
    for clave in ("piezas_svg", "hoja_svg", "hoja_pdf", "especificacion",
                  "a4_pdf", "a4_mapa"):
        assert res["ficheros"][clave].is_file(), clave
    assert res["ficheros"]["carpeta"].parent == servicio.SALIDA


def test_registro_por_defecto_es_el_de_la_interfaz():
    assert servicio.REGISTRO_INTERFAZ == (
        RAIZ_REPO / "data" / "registro_interfaz.jsonl")
    assert servicio.REGISTRO_INTERFAZ != REGISTRO_EXPERIMENTOS


def test_registro_interfaz_ignorado_por_git():
    gitignore = (RAIZ_REPO / ".gitignore").read_text(encoding="utf-8")
    assert "data/registro_interfaz.jsonl" in gitignore.splitlines()


def test_modo_desconocido_no_llama_al_sistema(tmp_path):
    registro = tmp_path / "r.jsonl"
    with pytest.raises(ValueError):
        servicio.generar("una camiseta", "otro", ruta_registro=registro)
    assert not registro.exists()


# --- lo que ensena la tarjeta -----------------------------------------

def test_tarjeta_de_la_camiseta_simulada(tmp_path):
    res = servicio.generar("algo", ruta_registro=tmp_path / "r.jsonl")
    t = res["tarjeta"]
    assert t["prenda"] == "Camiseta"
    # Los parametros no nulos de la respuesta simulada de la camiseta
    assert t["detalles"] == ["Manga larga", "Holgada", "Escote en pico"]
    assert t["numero_piezas"] == 8
    assert t["nombres_piezas"] == ["delantero", "espalda", "manga"]
    hoja = t["hoja"]
    assert hoja["ancho_cm"] > 21 and hoja["alto_cm"] > 29.7
    assert hoja["viewbox"][2:] == pytest.approx(
        [hoja["ancho_cm"], hoja["alto_cm"]])


def test_medidas_svg(tmp_path):
    svg = tmp_path / "h.svg"
    svg.write_text('<?xml version="1.0"?>\n<svg xmlns="http://www.w3.org/2000/svg"'
                   ' height="131.5cm" width="84.8cm" viewBox="0.0 -10.0 84.8 131.5">'
                   '<path d="M 0,0"/></svg>', encoding="utf-8")
    assert servicio.medidas_svg(svg) == {
        "ancho_cm": 84.8, "alto_cm": 131.5, "viewbox": [0.0, -10.0, 84.8, 131.5]}
    svg.write_text('<svg width="100px" height="50px" viewBox="0 0 100 50"/>',
                   encoding="utf-8")
    with pytest.raises(ValueError):
        servicio.medidas_svg(svg)
