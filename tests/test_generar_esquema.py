"""Tests del generador de esquemas, etapa E2 (`src/generar_esquema.py`).

Criterio: la ficha de la camiseta generada desde el catalogo es
equivalente campo a campo a la escrita a mano. Se comprueba en lo que importa:
el esquema JSON que recibe la API es el mismo texto. La ficha escrita a mano
se retiro; antes se guardo su foto (`tests/datos/esquema_camiseta_v2.json`:
esquema JSON, rutas, prenda y version) y se compara con ella. No se llama al LLM.
"""

import json
from pathlib import Path

import pytest
import yaml
from anthropic.lib._parse._transform import transform_schema
from pydantic import ValidationError

from catalogo import parametros
from generar_esquema import (
    CAMISETA, ESQUEMA_VERSION, META_CAMISETA, RUTAS, aplicar,
    campos_completos, diseno_base, esquema_completo, esquema_curado,
    esquema_version, rutas,
)
from motor_pygarment import CAMISETA_YAML

FOTO = Path(__file__).resolve().parent / "datos" / "esquema_camiseta_v2.json"


@pytest.fixture(scope="module")
def generado():
    return esquema_curado("camiseta")


@pytest.fixture(scope="module")
def foto():
    with open(FOTO, "r", encoding="utf-8") as f:
        return json.load(f)


def _texto(esquema: dict) -> str:
    return json.dumps(esquema, ensure_ascii=False)


def test_mismo_esquema_json_que_el_escrito_a_mano(generado, foto):
    # Texto exacto: 2 frente a 2.0 ya seria otra peticion
    assert _texto(generado.model_json_schema()) == _texto(foto["esquema"])


def test_misma_peticion_a_la_api(generado, foto):
    # Lo que de verdad se envia (extraer_parametros.FORMATO_SALIDA)
    assert (_texto(transform_schema(generado.model_json_schema()))
            == _texto(transform_schema(foto["esquema"])))


def test_mismas_rutas_prenda_y_version_que_el_escrito_a_mano(foto):
    assert RUTAS == {k: tuple(v) for k, v in foto["rutas"].items()}
    assert META_CAMISETA == foto["meta"]
    assert ESQUEMA_VERSION == foto["version"]


VALIDAS = [
    {},
    {"holgura": 1.15, "largo_manga": 1.0, "escote": "VNeckHalf"},
    {"largo_cuerpo": 3.5, "holgura": 1.0, "sin_mangas": True,
     "profundidad_escote": 2.0, "escote_trasero": "Bezier2NeckHalf"},
    {"largo_cuerpo": None, "escote": None},
]

INVALIDAS = [
    {"holgura": 2.0},                    # fuera de rango
    {"largo_manga": 0.05},
    {"profundidad_escote": 2.01},
    {"escote": "Turtle"},                # no es una forma de escote
    {"meta": {"upper": "Pants"}},        # campo extra: no se puede cambiar la prenda
    {"sleeve": {"length": 0.5}},
]


@pytest.mark.parametrize("datos", VALIDAS)
def test_acepta(generado, datos):
    generado.model_validate(datos)


@pytest.mark.parametrize("datos", INVALIDAS)
def test_rechaza(generado, datos):
    with pytest.raises(ValidationError):
        generado.model_validate(datos)


# --- Lo demas que el pipeline toma de la prenda ------------------------

def test_diseno_base_de_la_camiseta_igual_a_t_shirt_yaml():
    # default.yaml + meta + sleeve.sleeveless: false
    with open(CAMISETA_YAML, "r", encoding="utf-8") as f:
        t_shirt = yaml.safe_load(f)["design"]
    assert diseno_base(CAMISETA) == t_shirt


def test_diseno_base_no_comparte_estado():
    a = diseno_base(CAMISETA)
    a["shirt"]["width"]["v"] = 9.9
    assert diseno_base(CAMISETA)["shirt"]["width"]["v"] != 9.9


@pytest.mark.parametrize("datos", VALIDAS)
def test_aplicar_escribe_solo_lo_mencionado(generado, datos):
    # Lo que hacia el aplicar escrito a mano (comprobado igual al retirarlo)
    base = diseno_base(CAMISETA)
    design = aplicar(generado.model_validate(datos), base)
    esperado = json.loads(json.dumps(base))
    for campo, valor in datos.items():
        if valor is not None:
            seccion, clave = RUTAS[campo]
            esperado[seccion][clave]["v"] = valor
    assert design == esperado


def test_aplicar_fija_la_prenda_aunque_la_base_diga_otra(generado):
    base = diseno_base(CAMISETA)
    base["meta"]["bottom"]["v"] = "Pants"
    design = aplicar(generado(), base)
    assert design["meta"]["bottom"]["v"] is None
    assert base["meta"]["bottom"]["v"] == "Pants"   # no modifica la base


# --- ficha completa de la camiseta ---------------------------------------

@pytest.fixture(scope="module")
def completo():
    return esquema_completo(CAMISETA)


def test_completa_tiene_todos_los_campos_vivos_de_shirt(completo):
    vivos = {p.ruta for p in parametros(upper="Shirt")}
    assert len(completo.model_fields) == len(vivos) == 38
    r = rutas(CAMISETA, completa=True)
    assert {".".join(x) for x in r.values()} == vivos


def test_completa_empieza_por_los_curados_identicos(completo, generado):
    curados = list(generado.model_fields)
    assert list(completo.model_fields)[:7] == curados
    for c in curados:
        assert (completo.model_fields[c].description
                == generado.model_fields[c].description)
    # Mismo tipo y rango en el JSON
    a = completo.model_json_schema()["properties"]
    b = generado.model_json_schema()["properties"]
    assert all(a[c] == b[c] for c in curados)


def test_completa_nombres_automaticos_desde_la_ruta(completo):
    r = rutas(CAMISETA, completa=True)
    assert r["collar_component_style"] == ("collar", "component", "style")
    assert r["sleeve_cuff_type"] == ("sleeve", "cuff", "type")
    assert "shirt_strapless" not in r                     # Shirt no lo lee
    assert not any(n.startswith("left") for n in r)       # excluido


def test_completa_describe_el_defecto_de_la_camiseta():
    # El defecto que se cuenta es el del diseno base, no el de default.yaml
    base = diseno_base(CAMISETA)
    for p in campos_completos(CAMISETA)[7:]:
        n = base
        for clave in p.ruta.split("."):
            n = n[clave]
        assert p.defecto == n["v"], p.ruta


def test_completa_valida_tipos_y_rangos(completo):
    completo.model_validate({"collar_component_style": "Hood2Panels",
                             "collar_fc_angle": 90, "shirt_flare": 1.4})
    malos = ({"collar_fc_angle": 200}, {"collar_component_style": "Capucha"},
             {"sleeve_cuff_type": "SIGGRAPH_logo"}, {"left_enable_asym": True})
    for malo in malos:
        with pytest.raises(ValidationError):
            completo.model_validate(malo)


def test_completa_aplicar_escribe_rutas_anidadas(completo):
    base = diseno_base(CAMISETA)
    design = aplicar(completo(collar_component_style="Turtle", holgura=1.2),
                     base)
    assert design["collar"]["component"]["style"]["v"] == "Turtle"
    assert design["shirt"]["width"]["v"] == 1.2


def test_completa_tiene_su_version():
    assert esquema_version(CAMISETA, completa=True) == "camiseta-v3"
    assert esquema_version(CAMISETA) == ESQUEMA_VERSION == "camiseta-v2"


# --- pantalon (curado, con cinturilla recta) ------------------------------

PANTALON = "pantalon"


def test_pantalon_curado_cinco_campos_vivos():
    curado = esquema_curado(PANTALON)
    assert list(curado.model_fields) == [
        "largo_pantalon", "ancho_pernera", "vuelo_bajo", "tiro", "remate_bajo"]
    assert rutas(PANTALON)["remate_bajo"] == ("pants", "cuff", "type")


def test_pantalon_completo_incluye_la_cinturilla():
    vivos = {p.ruta for p in parametros(bottom="Pants", wb="StraightWB")}
    completo = esquema_completo(PANTALON)
    assert len(completo.model_fields) == len(vivos) == 12
    assert list(completo.model_fields)[:5] == list(
        esquema_curado(PANTALON).model_fields)
    assert {"waistband_waist", "waistband_width"} <= set(completo.model_fields)


def test_pantalon_diseno_base_largo_y_tiro_con_cinturilla():
    base = diseno_base(PANTALON)
    assert (base["meta"]["upper"]["v"], base["meta"]["bottom"]["v"],
            base["meta"]["wb"]["v"]) == (None, "Pants", "StraightWB")
    assert base["pants"]["length"]["v"] == 0.9      # largo (default.yaml: 0.3)
    assert base["pants"]["rise"]["v"] == 0.8        # con cinturilla, a la cintura


def test_pantalon_describe_sus_defectos_en_los_campos_automaticos():
    # waistband_width: defecto del diseno base del pantalon
    (ancho,) = [p for p in campos_completos(PANTALON)
                if p.nombre == "waistband_width"]
    assert "por defecto 0.2" in ancho.descripcion


def test_pantalon_aplicar_no_puede_cambiar_la_prenda():
    completo = esquema_completo(PANTALON)
    base = diseno_base(PANTALON)
    base["meta"]["upper"]["v"] = "Shirt"
    design = aplicar(completo(largo_pantalon=0.45, tiro=0.5), base, PANTALON)
    assert design["meta"]["upper"]["v"] is None
    assert design["pants"]["length"]["v"] == 0.45
    assert design["pants"]["rise"]["v"] == 0.5


def test_versiones_de_las_fichas():
    assert esquema_version(PANTALON) == "pantalon-v1"
    assert esquema_version(PANTALON, completa=True) == "pantalon-v1-completa"


def test_cada_version_sabe_de_que_prenda_es():
    from generar_esquema import esquema_de_version, prenda_de_version
    assert prenda_de_version("pantalon-v1-completa") == PANTALON
    assert prenda_de_version("camiseta-v2") == CAMISETA
    assert esquema_de_version("pantalon-v1") is esquema_curado(PANTALON)
    with pytest.raises(ValueError):
        esquema_de_version("falda-v9")
