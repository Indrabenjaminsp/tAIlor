"""Tests de las prendas sin curar: la ficha automatica entera.

Las 10 prendas nuevas del catalogo (nombres y combinaciones del
2026-11-02) no tienen campos curados ni ficha curada: solo la completa, con
todos los campos vivos de su combinacion. Se comprueba que cada una genera su
ficha, que su diseno base pasa PyGarment con sus comprobaciones y que el
pipeline la lleva de punta a punta con el modelo simulado. No se llama al LLM.
"""

import json

import pytest

import pipeline
from catalogo import parametros
from generar_esquema import (
    aplicar, campos_completos, curados_por_ruta, diseno_base,
    esquema_completo, esquema_curado, esquema_de_version, esquema_version,
    meta, prenda_de_version, prendas, rutas, tiene_curada,
)
from modelo_simulado import ClienteSimulado, respuesta_simulada
from motor_pygarment import CUERPO_NEUTRO_YAML, generar_patron

# Prenda -> (arriba, abajo, cinturilla), como en el barrido de prendas
SIN_CURAR = {
    "top_entallado": ("FittedShirt", None, None),               # #27
    "falda_tubo": (None, "PencilSkirt", "StraightWB"),          # #73
    "falda_vuelo": (None, "SkirtCircle", "StraightWB"),         # #55
    "falda_vuelo_asimetrica": (None, "AsymmSkirtCircle", "StraightWB"),  # #58
    "falda_paneles": (None, "SkirtManyPanels", "StraightWB"),   # #70
    "falda_fruncida": (None, "Skirt2", "StraightWB"),           # #67
    "falda_sirena": (None, "GodetSkirt", "StraightWB"),         # #61
    "falda_volantes": (None, "SkirtLevels", "StraightWB"),      # #76
    "vestido_vuelo": ("FittedShirt", "SkirtCircle", None),      # #3
    "mono": ("FittedShirt", "Pants", None),                     # #12
}
CON_PARTE_DE_ARRIBA = ["top_entallado", "vestido_vuelo", "mono"]
# las que comparten parametros curados con la camiseta o el pantalon
# llevan su nombre y su descripcion, y su ficha subio a la v2. Con los
# largos y vuelos de falda y el escote entallado, las faldas suben a la v2 y
# las de cuerpo entallado a la v3.
CON_COMPARTIDOS = CON_PARTE_DE_ARRIBA


def _version(prenda: str) -> str:
    return f"{prenda}-v{3 if prenda in CON_COMPARTIDOS else 2}-completa"


def _meta(design: dict) -> tuple:
    return tuple(design["meta"][p]["v"] for p in ("upper", "bottom", "wb"))


def test_el_catalogo_tiene_las_prendas_de_p4_7():
    assert set(SIN_CURAR) <= set(prendas())
    assert {"camiseta", "pantalon"} <= set(prendas())       # siguen ahi
    assert tiene_curada("camiseta") and tiene_curada("pantalon")


@pytest.mark.parametrize("prenda", SIN_CURAR)
def test_meta_de_cada_prenda(prenda):
    arriba, abajo, cinturilla = SIN_CURAR[prenda]
    assert meta(prenda) == {"upper": arriba, "bottom": abajo, "wb": cinturilla}
    assert _meta(diseno_base(prenda)) == SIN_CURAR[prenda]


@pytest.mark.parametrize("prenda", SIN_CURAR)
def test_ficha_completa_con_todos_los_campos_vivos(prenda):
    vivos = parametros(**meta(prenda))
    completo = esquema_completo(prenda)
    assert len(completo.model_fields) == len(vivos) > 0
    # Sin curar: nombre sacado de la ruta, salvo los parametros curados en la
    # camiseta o el pantalon, que llevan ese nombre
    automatico = [p.ruta.replace(".", "_").replace("-", "_") for p in vivos]
    curados = curados_por_ruta()
    assert [c.nombre for c in campos_completos(prenda)] == [
        curados[p.ruta].nombre if p.ruta in curados else a
        for p, a in zip(vivos, automatico)]
    # La ficha anterior a los nombres curados, todo automatico
    assert [c.nombre for c in campos_completos(prenda, nivel=1)] == automatico


@pytest.mark.parametrize("prenda", SIN_CURAR)
def test_sin_ficha_curada(prenda):
    assert not tiene_curada(prenda)
    with pytest.raises(ValueError, match="sin curar"):
        esquema_curado(prenda)
    with pytest.raises(ValueError, match="sin curar"):
        esquema_version(prenda)
    with pytest.raises(ValueError, match="sin curar"):
        rutas(prenda)


@pytest.mark.parametrize("prenda", SIN_CURAR)
def test_version_de_la_ficha(prenda):
    version = esquema_version(prenda, completa=True)
    assert version == _version(prenda)
    assert prenda_de_version(version) == prenda
    assert esquema_de_version(version) is esquema_completo(prenda)


@pytest.mark.parametrize("prenda", SIN_CURAR)
def test_el_esquema_cabe_en_json(prenda):
    # Va en el prompt: tiene que poder escribirse como JSON Schema
    json.dumps(esquema_completo(prenda).model_json_schema())


@pytest.mark.parametrize("prenda", SIN_CURAR)
def test_diseno_base_pasa_pygarment(prenda):
    r = generar_patron(diseno_base(prenda), CUERPO_NEUTRO_YAML, salida=None,
                       nombre=prenda)
    assert r.configuracion_prenda == []
    assert r.autointerseccion is False


@pytest.mark.parametrize("prenda", CON_PARTE_DE_ARRIBA)
def test_mangas_por_defecto_sin_mangas_pero_se_pueden_pedir(prenda):
    # Top, vestido y mono sin mangas por defecto (el de
    # default.yaml); la descripcion puede ponerlas.
    assert diseno_base(prenda)["sleeve"]["sleeveless"]["v"] is True
    completo = esquema_completo(prenda)
    assert "sin_mangas" in completo.model_fields
    design = aplicar(completo(sin_mangas=False, largo_manga=1.0),
                     diseno_base(prenda), prenda)
    assert design["sleeve"]["sleeveless"]["v"] is False
    assert design["sleeve"]["length"]["v"] == 1.0


def test_mono_con_pantalon_largo():
    # 0.9 como el pantalon; en default.yaml 0.3 (corto)
    assert diseno_base("mono")["pants"]["length"]["v"] == 0.9
    # El largo lleva el nombre y la descripcion curados del
    # pantalon, con el defecto del mono al final
    (largo,) = [c for c in campos_completos("mono") if c.nombre == "largo_pantalon"]
    assert "por defecto 0.9" in largo.descripcion


def test_aplicar_no_puede_cambiar_la_prenda():
    base = diseno_base("falda_tubo")
    base["meta"]["upper"]["v"] = "Shirt"
    completo = esquema_completo("falda_tubo")
    design = aplicar(completo(largo_falda_tubo=0.8), base, "falda_tubo")
    assert _meta(design) == SIN_CURAR["falda_tubo"]
    assert design["pencil-skirt"]["length"]["v"] == 0.8


def test_respuesta_simulada_sin_curar_es_todo_null():
    assert respuesta_simulada("falda_sirena") == {}
    esquema_completo("falda_sirena").model_validate({})


@pytest.mark.parametrize("prenda", SIN_CURAR)
def test_pipeline_simulado_de_punta_a_punta(prenda, tmp_path):
    cliente = ClienteSimulado([respuesta_simulada(prenda)])
    linea = pipeline.generar_desde_texto(
        "x", cliente=cliente, ruta_registro=tmp_path / "r.jsonl",
        guardar_pdf=False, completa=True, prenda=prenda)
    assert linea["valido"] is True
    assert linea["esquema"] == _version(prenda)
    assert linea["prompts"]["e3"] == "v3_extraccion_prenda_json.txt"
    assert linea["verificaciones"]["configuracion_prenda"] == []
    assert linea["patron_generado"] is True
    assert linea.get("correcciones", []) == []


def test_siete_no_vale_para_una_prenda_sin_curar():
    with pytest.raises(SystemExit):
        pipeline.main(["--simulado", "--siete", "--prenda", "falda_tubo", "x"])
