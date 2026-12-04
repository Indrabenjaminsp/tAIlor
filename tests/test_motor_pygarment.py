"""Tests de las comprobaciones de GarmentCode, con PyGarment real.

Construyen la prenda en memoria (`MetaGarment`) y ejecutan las comprobaciones
de la libreria; no ensamblan ni escriben ningun patron en disco.
"""

from copy import deepcopy

import pytest
import yaml

from motor_pygarment import (CAMISETA_YAML, CUERPO_NEUTRO_YAML,
                             BodyParameters, IncorrectElementConfiguration,
                             MetaGarment, TotalLengthError,
                             comprobar_configuracion)


@pytest.fixture
def design():
    with open(CAMISETA_YAML, "r") as f:
        return yaml.safe_load(f)["design"]


@pytest.fixture
def cuerpo():
    return BodyParameters(str(CUERPO_NEUTRO_YAML))


def test_los_errores_de_garmentcode_no_son_exception():
    """El motivo de capturarlos por nombre: un `except Exception` no los ve."""
    assert not issubclass(TotalLengthError, Exception)
    assert not issubclass(IncorrectElementConfiguration, Exception)


def test_la_camiseta_por_defecto_pasa_las_comprobaciones(design, cuerpo):
    assert comprobar_configuracion(MetaGarment("camiseta", cuerpo, design)) == []


def test_prenda_vacia_es_configuracion_incorrecta(design, cuerpo):
    vacia = deepcopy(design)
    vacia["meta"]["upper"]["v"] = None          # ni arriba, ni abajo, ni cinturilla
    errores = comprobar_configuracion(MetaGarment("vacia", cuerpo, vacia))
    assert errores == ["assert_non_empty: IncorrectElementConfiguration"]


def test_prenda_mas_larga_que_el_cuerpo_es_error_de_largo(design, cuerpo):
    """Una persona de 60 cm de alto: la camiseta por defecto llega al suelo."""
    prenda = MetaGarment("camiseta", cuerpo, design)
    prenda.body["height"] = 60
    (error,) = comprobar_configuracion(prenda)
    assert error.startswith("assert_total_length: TotalLengthError")
