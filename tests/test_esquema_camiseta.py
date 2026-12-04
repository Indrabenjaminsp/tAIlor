"""Tests de la frontera de seguridad entre el LLM y PyGarment.

La ficha de la camiseta (generada desde el catalogo en `generar_esquema.py`
; antes `esquema_camiseta.py`, escrita a mano) es lo unico que
impide que una salida del LLM llegue a PyGarment con valores imposibles o
convierta la camiseta en otra prenda. Estos tests comprueban ese blindaje con diccionarios a mano: **no se llama al LLM**.

Dos familias:

  - **A. Frontera de entrada**: que el esquema rechaza lo que no es valido.
  - **B. Frontera de escritura**: que `aplicar()` escribe donde debe, solo lo
    que debe, y no toca nada mas.
"""

import copy

import pytest
from pydantic import ValidationError

from generar_esquema import META_CAMISETA, RUTAS, ParametrosCamiseta, aplicar
from validar_diseno import cargar_espec


@pytest.fixture(scope="module")
def espec():
    """La especificacion real de GarmentCode, leida del submodulo."""
    return cargar_espec()


@pytest.fixture
def base(espec):
    """Arbol de diseno base: los defectos de `t-shirt.yaml`."""
    return copy.deepcopy(espec)


def diferencias(antes: dict, despues: dict, ruta=()) -> dict:
    """Rutas cuyo valor 'v' cambio entre dos arboles: {ruta: (antes, despues)}."""
    cambios = {}
    for clave in antes:
        a, d = antes[clave], despues[clave]
        if isinstance(a, dict) and "v" in a:
            if a["v"] != d["v"]:
                cambios[".".join(ruta + (clave,))] = (a["v"], d["v"])
        elif isinstance(a, dict):
            cambios.update(diferencias(a, d, ruta + (clave,)))
    return cambios


# --------------------------------------------------------------------------
# Familia A - frontera de entrada: que rechaza el esquema
# --------------------------------------------------------------------------

@pytest.mark.parametrize("campo, valor", [
    ("holgura", 2.0),            # rango real 1.0-1.3: el doble de contorno de pecho
    ("holgura", 0.9),            # por debajo del minimo
    ("largo_cuerpo", 4.0),       # rango real 0.5-3.5
    ("largo_cuerpo", 0.2),
    ("largo_manga", 1.5),        # rango real 0.1-1.15
    ("profundidad_escote", 2.5),  # rango real 0.3-2.0
])
def test_valor_fuera_de_rango_es_rechazado(campo, valor):
    """Un valor plausible pero fuera de rango tiene que fallar, no recortarse."""
    with pytest.raises(ValidationError):
        ParametrosCamiseta(**{campo: valor})


@pytest.mark.parametrize("campo", ["escote", "escote_trasero"])
def test_escote_inventado_es_rechazado(campo):
    """Un escote que no existe reventaria dentro de PyGarment.

    `collars.py` resuelve el nombre con `globals()[...]`, asi que un nombre
    inexistente da un error incomprensible dentro de la libreria. Tiene que
    pararse aqui.
    """
    with pytest.raises(ValidationError):
        ParametrosCamiseta(**{campo: "Corazon"})


def test_campo_que_no_existe_es_rechazado():
    """`extra='forbid'`: nada de aceptar en silencio algo que luego se ignora."""
    with pytest.raises(ValidationError):
        ParametrosCamiseta(bolsillo=True)


def test_el_llm_no_puede_escribir_meta():
    """La prenda no es un campo del esquema: intentarlo es un error explicito."""
    with pytest.raises(ValidationError):
        ParametrosCamiseta(meta={"bottom": "Pants"})


def test_los_limites_del_rango_si_se_aceptan():
    """Los extremos son validos: el rechazo es fuera del rango, no en el borde."""
    p = ParametrosCamiseta(holgura=1.0, largo_cuerpo=3.5, largo_manga=0.1,
                           profundidad_escote=2.0)
    assert p.holgura == 1.0 and p.largo_cuerpo == 3.5


def test_todos_los_campos_son_opcionales():
    """Nada obligatorio: 'si no lo menciona, se queda el defecto'."""
    p = ParametrosCamiseta()
    assert all(getattr(p, c) is None for c in ParametrosCamiseta.model_fields)


# --------------------------------------------------------------------------
# Familia B - frontera de escritura: que hace aplicar()
# --------------------------------------------------------------------------

def test_sin_parametros_el_arbol_no_cambia(base):
    """Con todo a None sobre `t-shirt.yaml`, el arbol sale identico al base.

    Es la promesa central del esquema. Vale como igualdad exacta porque ya ningun
    parametro se fuerza: el escote trasero dejo de ser una excepcion.
    """
    resultado = aplicar(ParametrosCamiseta(), base)
    assert diferencias(base, resultado) == {}


def test_aplicar_no_muta_el_arbol_que_recibe(base):
    """Sin el deepcopy, el arbol base quedaria contaminado entre llamadas."""
    copia_intacta = copy.deepcopy(base)
    aplicar(ParametrosCamiseta(holgura=1.25, escote="VNeckHalf"), base)
    assert base == copia_intacta


@pytest.mark.parametrize("campo, valor", [
    ("largo_cuerpo", 1.6),
    ("holgura", 1.25),
    ("sin_mangas", True),
    ("largo_manga", 1.0),
    ("escote", "VNeckHalf"),
    ("profundidad_escote", 0.8),
    ("escote_trasero", "SquareNeckHalf"),
])
def test_cada_campo_escribe_en_su_sitio_y_solo_ahi(base, campo, valor):
    """Un campo cambia exactamente un parametro del arbol: el suyo."""
    resultado = aplicar(ParametrosCamiseta(**{campo: valor}), base)
    seccion, clave = RUTAS[campo]
    assert diferencias(base, resultado) == {
        f"{seccion}.{clave}": (base[seccion][clave]["v"], valor)
    }


def test_meta_queda_fijado_a_camiseta_aunque_llegue_contaminado(base):
    """El blindaje anti 'vestido con pantalones'.

    Se parte de un arbol con `meta` alterado (como el `default.yaml` de
    GarmentCode, que trae `upper: null`) y se comprueba que `aplicar()` lo
    devuelve a camiseta pase lo que pase.
    """
    base["meta"]["upper"]["v"] = None
    base["meta"]["bottom"]["v"] = "Pants"
    base["meta"]["wb"]["v"] = "StraightWB"

    resultado = aplicar(ParametrosCamiseta(escote="VNeckHalf"), base)

    for clave, esperado in META_CAMISETA.items():
        assert resultado["meta"][clave]["v"] == esperado


def test_el_escote_trasero_es_un_parametro_normal(base):
    """Ya no se fuerza: si no se menciona se queda el defecto, y si se
    menciona se escribe. Igual que los demas."""
    defecto = base["collar"]["b_collar"]["v"]

    sin_mencionar = aplicar(ParametrosCamiseta(escote="VNeckHalf"), base)
    assert sin_mencionar["collar"]["b_collar"]["v"] == defecto

    mencionado = aplicar(ParametrosCamiseta(escote_trasero="VNeckHalf"), base)
    assert mencionado["collar"]["b_collar"]["v"] == "VNeckHalf"
