"""largos y vuelos de falda curados por parametro y escote propio del
cuerpo entallado (data/catalogo/curado.yaml: `parametros` y `variantes`).

Lo que se fija:
  - la camiseta y el pantalon ven la misma ficha en los tres niveles (sus
    evaluaciones siguen siendo comparables) y no cambian de version;
  - cambian, y suben de version, las siete faldas, el top, el vestido y el
    mono; su ficha anterior se sigue leyendo con los nombres de entonces;
  - cada parametro curado llega a toda ficha que lo tenga, con el defecto de
    esa prenda al final;
  - el escote del cuerpo entallado lleva su variante; el de la camiseta, no.
"""

import pytest

import generar_esquema as g
from catalogo import cargar_curado

FALDAS = ["falda_tubo", "falda_vuelo", "falda_vuelo_asimetrica",
          "falda_paneles", "falda_fruncida", "falda_sirena", "falda_volantes"]
ENTALLADAS = ["top_entallado", "vestido_vuelo", "mono"]
PARAMETROS = {c["ruta"]: c for c in cargar_curado()["parametros"]}
ESCOTE_ENTALLADO = cargar_curado()["variantes"][0]["descripcion"]


def _esquema(prenda, nivel):
    return g.esquema_completo(prenda, nivel).model_json_schema()


@pytest.mark.parametrize("prenda", [g.CAMISETA, "pantalon"])
def test_camiseta_y_pantalon_iguales_en_los_tres_niveles(prenda):
    assert _esquema(prenda, 1) == _esquema(prenda, 2) == _esquema(prenda, 3)
    assert g.esquema_version(prenda, completa=True) in (
        "camiseta-v3", "pantalon-v1-completa")
    # La curada tampoco cambia
    assert g.esquema_version(prenda) in ("camiseta-v2", "pantalon-v1")


@pytest.mark.parametrize("prenda", g.prendas())
def test_cambian_y_suben_de_version_las_faldas_y_las_entalladas(prenda):
    cambia = _esquema(prenda, 3) != _esquema(prenda, 2)
    version = g.esquema_version(prenda, completa=True)
    if prenda in FALDAS:
        assert cambia and version == f"{prenda}-v2-completa"
    elif prenda in ENTALLADAS:
        assert cambia and version == f"{prenda}-v3-completa"
    else:
        assert not cambia


@pytest.mark.parametrize("version, prenda, nivel, nombre", [
    ("falda_tubo-v1-completa", "falda_tubo", 1, "pencil_skirt_length"),
    ("falda_tubo-v2-completa", "falda_tubo", 3, "largo_falda_tubo"),
    ("vestido_vuelo-v2-completa", "vestido_vuelo", 2, "flare_skirt_length"),
    ("vestido_vuelo-v3-completa", "vestido_vuelo", 3, "largo_falda_vuelo"),
    ("mono-v2-completa", "mono", 2, "largo_pantalon"),
    ("mono-v3-completa", "mono", 3, "largo_pantalon"),
    ("auto-v2:FittedShirt+SkirtCircle+StraightWB",
     "auto:FittedShirt+SkirtCircle+StraightWB", 2, "flare_skirt_length"),
    ("auto-v3:FittedShirt+SkirtCircle+StraightWB",
     "auto:FittedShirt+SkirtCircle+StraightWB", 3, "largo_falda_vuelo"),
])
def test_cada_version_con_su_nivel_y_sus_nombres(version, prenda, nivel,
                                                  nombre):
    assert g._ficha(version) == (prenda, True, nivel)
    assert nombre in g.esquema_de_version(version).model_fields
    assert nombre in g.rutas_de_version(version)


def test_las_versiones_anteriores_conservan_su_descripcion():
    assert "Cada campo lleva" in g.esquema_de_version(
        "falda_tubo-v1-completa").__doc__
    assert g.CAMPOS_COMPARTIDOS in " ".join(g.esquema_de_version(
        "mono-v2-completa").__doc__.split())
    assert g.CAMPOS_CURADOS in " ".join(g.esquema_de_version(
        "mono-v3-completa").__doc__.split())


@pytest.mark.parametrize("prenda", FALDAS + ENTALLADAS)
def test_cada_parametro_curado_con_su_texto_y_el_defecto_de_la_prenda(
        prenda):
    base = g.diseno_base(prenda)
    campos = g.campos_completos(prenda)
    for c in campos:
        curado = PARAMETROS.get(c.ruta)
        if curado is None:
            continue
        defecto = g._nodo(base, c.ruta.split("."))["v"]
        assert c.nombre == curado["nombre"]
        assert c.descripcion == (f"{curado['descripcion']} En esta prenda, "
                                 f"por defecto {defecto}.")
    # Las faldas y el vestido tienen al menos su largo curado
    if prenda != "top_entallado" and prenda != "mono":
        assert any(c.ruta in PARAMETROS and "largo" in c.nombre
                   for c in campos)


def test_la_sirena_lleva_sus_dos_largos_con_nombres_distintos():
    nombres = g.rutas("falda_sirena", completa=True)
    assert nombres["largo_falda_tubo"] == ("pencil-skirt", "length")
    assert nombres["largo_falda_fruncida"] == ("skirt", "length")


@pytest.mark.parametrize("prenda", ENTALLADAS
                         + ["auto:FittedShirt+Pants+StraightWB"])
def test_escote_del_cuerpo_entallado_con_su_variante(prenda):
    escote = {c.ruta: c for c in g.campos_completos(prenda)}["collar.fc_depth"]
    assert escote.nombre == "profundidad_escote"
    assert escote.descripcion.startswith(ESCOTE_ENTALLADO)
    # En la ficha de nivel 2, la descripcion de la camiseta
    antes = {c.ruta: c for c in g.campos_completos(prenda, 2)}
    assert not antes["collar.fc_depth"].descripcion.startswith(
        ESCOTE_ENTALLADO)


def test_el_escote_de_la_camiseta_no_lleva_la_variante():
    escote = {c.ruta: c for c in g.campos_completos(g.CAMISETA)}
    assert ESCOTE_ENTALLADO not in escote["collar.fc_depth"].descripcion


def test_aplicar_acepta_los_nombres_de_los_tres_niveles():
    base = g.diseno_base("vestido_vuelo")
    for version, nombre in (("vestido_vuelo-v1-completa", "flare_skirt_length"),
                            ("vestido_vuelo-v2-completa", "flare_skirt_length"),
                            ("vestido_vuelo-v3-completa", "largo_falda_vuelo")):
        params = g.esquema_de_version(version)(**{nombre: 0.45})
        design = g.aplicar(params, base, "vestido_vuelo")
        assert design["flare-skirt"]["length"]["v"] == 0.45


def test_nivel_desconocido_o_booleano_falla():
    for malo in (True, False, 0, 4):
        with pytest.raises(ValueError, match="nivel"):
            g.campos_completos("mono", malo)
