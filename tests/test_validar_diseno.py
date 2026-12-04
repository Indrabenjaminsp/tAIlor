"""Tests del validador a posteriori y de la consistencia esquema <-> GarmentCode.

Dos cosas distintas:

  - Que `validar_arbol()` detecta de verdad lo que dice detectar.
  - Que el esquema Pydantic sigue coincidiendo con la especificacion real de
    GarmentCode. Si algun dia se mueve el submodulo a otro commit y un rango
    cambia, esto lo detecta aqui y no cosiendo un prototipo mal.
"""

import copy
from typing import get_args

import pytest
from annotated_types import Ge, Le

from generar_esquema import RUTAS, ParametrosCamiseta, aplicar
from validar_diseno import cargar_espec, validar_arbol


@pytest.fixture(scope="module")
def espec():
    return cargar_espec()


@pytest.fixture
def arbol(espec):
    return copy.deepcopy(espec)


# --------------------------------------------------------------------------
# El validador detecta lo que dice detectar
# --------------------------------------------------------------------------

def test_el_arbol_por_defecto_es_valido(arbol, espec):
    """`t-shirt.yaml` tal cual tiene que pasar su propia especificacion."""
    assert validar_arbol(arbol, espec) == []


def test_el_arbol_que_produce_aplicar_es_valido(arbol, espec):
    """La salida real del sistema pasa la validacion a posteriori."""
    params = ParametrosCamiseta(largo_cuerpo=1.6, holgura=1.25, sin_mangas=False,
                                largo_manga=1.0, escote="VNeckHalf",
                                profundidad_escote=0.8)
    assert validar_arbol(aplicar(params, arbol), espec) == []


def test_detecta_numero_fuera_de_rango(arbol, espec):
    arbol["shirt"]["width"]["v"] = 2.0
    errores = validar_arbol(arbol, espec)
    assert len(errores) == 1
    assert "shirt.width" in errores[0] and "fuera del rango" in errores[0]


def test_detecta_opcion_inventada(arbol, espec):
    arbol["collar"]["f_collar"]["v"] = "Corazon"
    errores = validar_arbol(arbol, espec)
    assert len(errores) == 1
    assert "collar.f_collar" in errores[0]


def test_detecta_prenda_cambiada_a_una_opcion_inexistente(arbol, espec):
    arbol["meta"]["bottom"]["v"] = "Vaqueros"
    assert any("meta.bottom" in e for e in validar_arbol(arbol, espec))


def test_acepta_null_donde_la_especificacion_lo_permite(arbol, espec):
    """`select_null`: None es un valor legitimo (camiseta sin parte de abajo)."""
    arbol["meta"]["bottom"]["v"] = None
    assert validar_arbol(arbol, espec) == []


def test_detecta_parametro_desconocido(arbol, espec):
    arbol["shirt"]["bolsillo"] = {"v": True, "type": "bool", "range": [True, False]}
    assert any("desconocido" in e for e in validar_arbol(arbol, espec))


def test_detecta_parametro_que_falta(arbol, espec):
    del arbol["shirt"]["width"]
    assert any("falta" in e and "width" in e for e in validar_arbol(arbol, espec))


def test_detecta_tipo_equivocado(arbol, espec):
    arbol["sleeve"]["sleeveless"]["v"] = 1.0     # deberia ser booleano
    arbol["shirt"]["length"]["v"] = "larga"      # deberia ser numero
    errores = validar_arbol(arbol, espec)
    assert any("booleano" in e for e in errores)
    assert any("numero" in e for e in errores)


def test_devuelve_todos_los_errores_no_solo_el_primero(arbol, espec):
    arbol["shirt"]["width"]["v"] = 2.0
    arbol["shirt"]["length"]["v"] = 9.0
    arbol["collar"]["f_collar"]["v"] = "Corazon"
    assert len(validar_arbol(arbol, espec)) == 3


# --------------------------------------------------------------------------
# Consistencia: el esquema Pydantic vs. la especificacion real de GarmentCode
# --------------------------------------------------------------------------

def limites_del_esquema(campo: str):
    """Los limites (ge, le) declarados en el modelo Pydantic para un campo."""
    minimo = maximo = None
    for restriccion in ParametrosCamiseta.model_fields[campo].metadata:
        if isinstance(restriccion, Ge):
            minimo = restriccion.ge
        elif isinstance(restriccion, Le):
            maximo = restriccion.le
    return minimo, maximo


def test_todas_las_rutas_existen_en_la_especificacion(espec):
    for campo, (seccion, clave) in RUTAS.items():
        assert seccion in espec, f"{campo}: la seccion '{seccion}' no existe"
        assert clave in espec[seccion], f"{campo}: '{seccion}.{clave}' no existe"


@pytest.mark.parametrize("campo", [
    "largo_cuerpo", "holgura", "largo_manga", "profundidad_escote",
])
def test_los_rangos_del_esquema_coinciden_con_garmentcode(espec, campo):
    """Si GarmentCode mueve un rango, el esquema deja de ser fiel y hay que
    actualizarlo. Este test es la alarma."""
    seccion, clave = RUTAS[campo]
    assert limites_del_esquema(campo) == tuple(espec[seccion][clave]["range"])


@pytest.mark.parametrize("campo", ["escote", "escote_trasero"])
def test_las_opciones_de_escote_coinciden_con_garmentcode(espec, campo):
    seccion, clave = RUTAS[campo]
    # Optional[Literal[...]] -> las opciones del Literal
    (opciones, _) = get_args(ParametrosCamiseta.model_fields[campo].annotation)
    assert set(get_args(opciones)) == set(espec[seccion][clave]["range"])


@pytest.mark.parametrize("campo", ["sin_mangas"])
def test_los_campos_booleanos_lo_son_tambien_en_garmentcode(espec, campo):
    seccion, clave = RUTAS[campo]
    assert espec[seccion][clave]["type"] == "bool"
