"""la ficha sin curar (nivel 0) de la camiseta y el pantalon.

Sirve solo para medir cuanto aporta curar (`evaluar.py --ficha automatica`).
Tiene que ser la MISMA ficha que la curada salvo los nombres y las
descripciones de los campos curados, no cambiar nada por defecto, llevar el
mismo prompt y puntuarse con el mismo conjunto de referencia (por la ruta de
cada campo).
"""

import pytest

import evaluar
import extraer_parametros as ep
import generar_esquema as ge
import metricas as m
import pipeline
from catalogo import descripcion_automatica

PRENDAS = ("camiseta", "pantalon")
VERSION_AUTO = {"camiseta": "camiseta-v3-auto", "pantalon": "pantalon-v1-auto"}
VERIFICADO = {"arbol": [], "configuracion_prenda": [], "autointerseccion": False}


@pytest.mark.parametrize("prenda", PRENDAS)
def test_mismos_campos_orden_y_defectos_que_la_curada(prenda):
    curada = ge.campos_completos(prenda)
    auto = ge.campos_completos(prenda, ge.SIN_CURAR)
    assert [c.ruta for c in auto] == [c.ruta for c in curada]
    assert [(c.tipo, c.rango) for c in auto] == [(c.tipo, c.rango)
                                                  for c in curada]
    base = ge.diseno_base(prenda)
    for c in auto:
        assert c.defecto == ge._nodo(base, c.ruta.split("."))["v"]


@pytest.mark.parametrize("prenda", PRENDAS)
def test_ningun_nombre_ni_descripcion_curados(prenda):
    curados = {c.ruta: c for c in ge.campos_curados(prenda)}
    for c in ge.campos_completos(prenda, ge.SIN_CURAR):
        assert c.nombre == ge.nombre_automatico(c.ruta)
        assert c.descripcion == descripcion_automatica(c.ruta, c.tipo,
                                                       c.rango, c.defecto)
        if c.ruta in curados:
            assert c.nombre != curados[c.ruta].nombre
            assert c.descripcion != curados[c.ruta].descripcion


def test_los_defectos_de_la_prenda_salen_en_la_descripcion():
    """El pantalon parte de 0.9 (largo) y 0.8 (tiro), no de default.yaml."""
    auto = {c.ruta: c for c in ge.campos_completos("pantalon", ge.SIN_CURAR)}
    assert auto["pants.length"].descripcion.endswith("por defecto 0.9")
    assert auto["pants.rise"].descripcion.endswith("por defecto 0.8")
    camiseta = {c.ruta: c for c in ge.campos_completos("camiseta",
                                                       ge.SIN_CURAR)}
    assert camiseta["sleeve.sleeveless"].descripcion.endswith(
        "por defecto False")


@pytest.mark.parametrize("prenda", PRENDAS)
def test_la_descripcion_de_la_ficha_no_promete_referencias(prenda):
    esquema = ge.esquema_completo(prenda, ge.SIN_CURAR).model_json_schema()
    assert "explicacion detallada" not in esquema["description"]
    assert "Cada campo lleva su tipo, su rango y su valor por defecto" in (
        esquema["description"].replace("\n", " ").replace("  ", " "))


@pytest.mark.parametrize("prenda", PRENDAS)
def test_por_defecto_nada_cambia(prenda):
    """La version, el esquema y las rutas de siempre."""
    assert ge.esquema_version(prenda, completa=True) == {
        "camiseta": "camiseta-v3", "pantalon": "pantalon-v1-completa"}[prenda]
    assert ge.esquema_completo(prenda) is ge.esquema_completo(prenda, ge.NIVEL)
    assert ge.esquema_completo(prenda) is not ge.esquema_completo(
        prenda, ge.SIN_CURAR)
    assert not ge.es_automatica(ge.esquema_version(prenda, completa=True))


@pytest.mark.parametrize("prenda", PRENDAS)
def test_la_version_se_resuelve(prenda):
    version = ge.esquema_version(prenda, completa=True, automatica=True)
    assert version == VERSION_AUTO[prenda]
    assert ge.es_automatica(version)
    assert ge.prenda_de_version(version) == prenda
    assert ge.esquema_de_version(version) is ge.esquema_completo(
        prenda, ge.SIN_CURAR)
    assert set(ge.rutas_de_version(version)) == {
        ge.nombre_automatico(c.ruta)
        for c in ge.campos_completos(prenda, ge.SIN_CURAR)}


def test_solo_la_camiseta_y_el_pantalon_tienen_ficha_sin_curar():
    assert {p for p in ge.prendas() if ge.tiene_automatica(p)} == set(PRENDAS)
    with pytest.raises(ValueError):
        ge.esquema_version("falda_vuelo", completa=True, automatica=True)
    with pytest.raises(ValueError):
        ge.esquema_version("camiseta", completa=False, automatica=True)
    with pytest.raises(ValueError):
        ge.campos_completos("falda_vuelo", ge.SIN_CURAR)


def test_mismo_prompt_que_la_curada():
    assert ep.prompt_de("camiseta-v3-auto") == ep.prompt_de("camiseta-v3") \
        == ep.PROMPT_JSON
    assert ep.prompt_de("pantalon-v1-auto") == ep.prompt_de(
        "pantalon-v1-completa") == ep.PROMPT_PRENDA


@pytest.mark.parametrize("prenda", PRENDAS)
def test_aplicar_da_el_mismo_arbol_con_los_dos_nombres(prenda):
    base = ge.diseno_base(prenda)
    curados = ge.campos_curados(prenda)
    valores = {}
    for c in curados:
        if c.tipo == "float":
            valores[c.ruta] = round((c.rango[0] + c.rango[1]) / 2, 2)
        elif c.tipo == "bool":
            valores[c.ruta] = not c.defecto
        else:
            valores[c.ruta] = [o for o in c.rango if o != c.defecto][0]
    con_curados = ge.esquema_completo(prenda)(
        **{c.nombre: valores[c.ruta] for c in curados})
    sin_curar = ge.esquema_completo(prenda, ge.SIN_CURAR)(
        **{ge.nombre_automatico(r): v for r, v in valores.items()})
    assert ge.aplicar(con_curados, base, prenda) == ge.aplicar(
        sin_curar, base, prenda)


def _pasada(version, parametros, caso="PA1"):
    return {"caso_id": caso, "ejecucion_id": "prueba", "valido": True,
            "esquema": version, "parametros": parametros,
            "patron_generado": True, "verificaciones": dict(VERIFICADO),
            "coste_usd": 0.01}


def test_se_puntua_igual_que_la_curada_con_los_mismos_valores():
    """Pantalon PA1 del conjunto real: misma respuesta con los dos nombres."""
    gt = m.cargar_ground_truth(m.GROUND_TRUTH_POR_PRENDA["pantalon"])
    ruta_de = ge.rutas("pantalon", completa=True)
    curados = {"largo_pantalon": 0.5, "ancho_pernera": 1.25, "tiro": None}
    automaticos = {ge.nombre_automatico(".".join(ruta_de[n])): v
                   for n, v in curados.items()}
    a = m.evaluar(gt, [_pasada("pantalon-v1-completa", curados)])
    b = m.evaluar(gt, [_pasada("pantalon-v1-auto", automaticos)])
    assert a["resultado"] == b["resultado"]


@pytest.mark.parametrize("prenda", PRENDAS)
def test_la_linea_base_es_la_misma_con_las_dos_fichas(prenda):
    gt = m.cargar_ground_truth(m.GROUND_TRUTH_POR_PRENDA[prenda])
    assert m.ficha({"esquema": VERSION_AUTO[prenda]}) == (prenda, True)
    a = m.linea_base_todo_null(gt, esquema=ge.esquema_version(prenda, True))
    b = m.linea_base_todo_null(gt, esquema=VERSION_AUTO[prenda])
    assert a["resultado"] == b["resultado"]


def test_traducir_a_nombres_curados():
    r = _pasada("camiseta-v3-auto", {"shirt_width": 1.15,
                                     "sleeve_sleeveless": None,
                                     "collar_component_style": None})
    t = m.a_nombres_curados(r)
    assert t["esquema"] == "camiseta-v3"
    assert t["esquema_sin_curar"] == "camiseta-v3-auto"
    assert t["parametros"] == {"holgura": 1.15, "sin_mangas": None,
                               "collar_component_style": None}
    curada = _pasada("camiseta-v3", {"holgura": 1.15})
    assert m.a_nombres_curados(curada) is curada
    invalida = {**r, "valido": False, "parametros": None}
    assert m.a_nombres_curados(invalida)["parametros"] is None


def test_evaluar_modo_y_opcion():
    assert evaluar.modo("camiseta", False, automatica=True)["nombre"] == \
        "v0c-completa-auto"
    assert evaluar.modo("pantalon", False, automatica=True)["nombre"] == \
        "v0c-completa-pantalon-auto"
    assert "automatica" not in evaluar.modo("camiseta", False)
    for args in (dict(e1=True), dict(una=True), dict(completa=False)):
        with pytest.raises(ValueError):
            evaluar.modo("camiseta", args.pop("e1", False), automatica=True,
                         **args)
    with pytest.raises(SystemExit):
        evaluar.main(["--simular", "--conjunto", "camiseta", "--e1",
                      "--ficha", "automatica"])
    with pytest.raises(SystemExit):
        evaluar.main(["--simular", "--conjunto", "prendas",
                      "--ficha", "automatica"])


def test_la_respuesta_simulada_lleva_los_nombres_sin_curar():
    r = evaluar.a_nombres_automaticos({"holgura": 1.15, "largo_manga": 1.0},
                                      "camiseta")
    assert r == {"shirt_width": 1.15, "sleeve_length": 1.0}


def test_el_pipeline_rechaza_la_ficha_sin_curar_sin_prenda_fijada():
    for opciones in (dict(prenda=None, completa=True),
                     dict(prenda="camiseta", completa=False),
                     dict(prenda="camiseta", completa=True, una_llamada=True)):
        with pytest.raises(ValueError):
            pipeline.generar_desde_texto("una camiseta", automatica=True,
                                         **opciones)
