"""E1 ve que es cada pieza, que se puede ajustar y que no puede hacer
(data/catalogo/piezas.yaml, seccion e1; src/detectar_prenda.py).

Sin llamadas al modelo: estructura, simetria entre piezas, versiones y que no
se ha colado ninguna frase de los conjuntos de evaluacion (seria afinar
mirando el examen)."""

import json

import pytest
import yaml

import detectar_prenda as dp
import generar_esquema as g
import una_llamada as una
from catalogo import PARTES, cargar_piezas, cargar_resumen_e1
from motor_pygarment import RAIZ_REPO

PIEZAS = [(parte, pieza) for parte in PARTES for pieza in dp.opciones(parte)]


def test_doce_piezas_con_su_resumen_y_ninguna_de_mas():
    assert len(PIEZAS) == 12
    resumen = cargar_resumen_e1()
    for parte in PARTES:
        assert sorted(resumen[parte]) == sorted(dp.opciones(parte))


@pytest.mark.parametrize("parte, pieza", PIEZAS)
def test_misma_estructura_en_todas(parte, pieza):
    r = cargar_resumen_e1()[parte][pieza]
    assert set(r) <= {"es", "puede", "no_puede"}
    assert r["puede"].strip() and r["no_puede"].strip()
    texto = dp.descripcion_pieza(parte, pieza)
    assert ". Se puede ajustar: " in texto and ". No puede: " in texto
    # Cada descripcion completa por si misma (2026-11-20)
    assert "lo mismo" not in texto.lower()


def test_simetria_de_las_dos_partes_de_arriba():
    """La palabra de honor sale en las dos: en una como posible y en la otra
    como imposible. Las dos dicen que en un vestido van con una parte de
    abajo, y comparten el bloque de mangas, escote y cuello."""
    e1 = cargar_resumen_e1()["upper"]
    entallado, suelto = e1["FittedShirt"], e1["Shirt"]
    assert "palabra de honor" in entallado["puede"]
    assert "palabra de honor" in suelto["no_puede"]
    for r in (entallado, suelto):
        assert "combinado con una parte de abajo" in r["es"]
    bloque = ("mangas, desde sin mangas hasta manga larga, con cualquier largo "
              "intermedio")
    assert bloque in " ".join(entallado["puede"].split())
    assert bloque in " ".join(suelto["puede"].split())


def test_las_faldas_dicen_el_largo_y_la_cintura_con_las_mismas_palabras():
    for pieza, r in cargar_resumen_e1()["bottom"].items():
        if pieza == "Pants":
            continue
        puede = " ".join(r["puede"].split())
        assert "largo, desde corta hasta larga, con cualquier largo intermedio" in puede
        assert "altura de la cintura, desde la cadera hasta la cintura" in puede


def test_la_ficha_de_e1_lleva_el_resumen():
    ficha = json.dumps(dp.esquema_e1().model_json_schema(), ensure_ascii=False)
    for parte, pieza in PIEZAS:
        assert dp.descripcion_pieza(parte, pieza) in ficha
    assert dp.ESQUEMA_E1_VERSION == "e1-v2"
    assert dp.PROMPT_E1.name == "v3_e1_prenda.txt"


def test_la_llamada_unica_usa_la_misma_ficha_de_e1():
    assert una.ESQUEMA_UNA_VERSION == "una-v2"
    assert una.PROMPT_UNA.name == "v3_una_llamada.txt"
    assert dp.descripcion_pieza("upper", "Shirt") in una.sistema()


def test_la_ficha_de_e3_no_cambia():
    """Las descripciones de `piezas` (que tambien ve E3 en las combinaciones
    sin nombre) siguen como estaban: el resumen solo lo lee E1."""
    texto = g.esquema_completo("auto:Shirt+Pants+StraightWB").__doc__
    assert cargar_piezas()["upper"]["Shirt"] in texto
    assert "Se puede ajustar" not in texto


def _frases_de_evaluacion():
    frases = []
    for ruta in (RAIZ_REPO / "data" / "entrada").glob("ground_truth*.yaml"):
        datos = yaml.safe_load(ruta.read_text(encoding="utf-8"))
        frases += [c["descripcion"].lower() for c in datos.get("casos", [])
                   if c.get("descripcion")]
    return frases


def test_ninguna_frase_de_evaluacion_en_el_prompt_ni_en_el_resumen():
    frases = _frases_de_evaluacion()
    assert len(frases) > 50
    textos = [dp.PROMPT_E1.read_text(encoding="utf-8").lower(),
              una.PROMPT_UNA.read_text(encoding="utf-8").lower()]
    textos += [dp.descripcion_pieza(p, q).lower() for p, q in PIEZAS]
    for frase in frases:
        for texto in textos:
            assert frase not in texto, frase
