"""el nombre y la descripcion curados van con el parametro, no con la
prenda (src/generar_esquema.py).

Lo que se fija:
  - la camiseta y el pantalon ven exactamente la misma ficha que antes (sus
    evaluaciones siguen siendo comparables);
  - el top, el vestido, el mono y las combinaciones sin nombre llevan los
    parametros compartidos con el nombre y la descripcion curados, con el
    defecto de su propio diseno base;
  - las versiones anteriores siguen resolviendose con los nombres automaticos
    (para leer las pasadas ya registradas).
"""

import itertools
import json

import pytest

import generar_esquema as g
from catalogo import especificacion
from motor_pygarment import RAIZ_REPO

PANTALON = "pantalon"
PANTALON_ENTALLADO = "auto:-+Pants+FittedWB"


def _esquema(prenda, nivel):
    return g.esquema_completo(prenda, nivel).model_json_schema()


# Que la camiseta y el pantalon no cambian entre niveles lo comprueba
# test_curado_faldas.py::test_camiseta_y_pantalon_iguales_en_los_tres_niveles
# (niveles 1, 2 y 3), que incluye lo que se comprobaba aqui (1 y 2).


@pytest.mark.parametrize("prenda", g.prendas())
def test_las_faldas_no_cambian_y_las_demas_suben_de_version(prenda):
    cambia = _esquema(prenda, 2) != _esquema(prenda, 1)
    version = g._version_de_nivel(prenda, 2)["esquema"]   # la ficha con nombres curados
    if cambia:
        assert prenda in ("top_entallado", "vestido_vuelo", "mono")
        assert version == f"{prenda}-v2-completa"
    else:
        assert "-v2-" not in version


def test_el_mono_lleva_el_largo_curado_con_su_defecto():
    campos = {c.ruta: c for c in g.campos_completos("mono")}
    curado = g.curados_por_ruta()["pants.length"]
    largo = campos["pants.length"]
    assert largo.nombre == "largo_pantalon"
    assert largo.descripcion == (curado.descripcion
                                 + " En esta prenda, por defecto 0.9.")
    assert largo.defecto == 0.9                     # defecto del mono
    assert "pants_length" not in g.rutas("mono", completa=True)


def test_pantalon_entallado_tiene_los_nombres_del_pantalon():
    """La combinacion de "pantalones ajustados arriba" (elegida por E1) lleva
    los cinco campos curados del pantalon con los mismos nombres."""
    del_pantalon = set(g.rutas(PANTALON))
    assert del_pantalon <= set(g.rutas(PANTALON_ENTALLADO, completa=True))
    assert g.esquema_version(PANTALON_ENTALLADO, completa=True) == \
        g.AUTO_VERSION + "-+Pants+FittedWB"
    # Sin defectos propios: el de default.yaml (0.3)
    campos = {c.nombre: c for c in g.campos_completos(PANTALON_ENTALLADO)}
    assert campos["largo_pantalon"].defecto == 0.3
    assert campos["largo_pantalon"].descripcion.endswith(
        "En esta prenda, por defecto 0.3.")


@pytest.mark.parametrize("version, prenda, nombre", [
    ("mono-v1-completa", "mono", "pants_length"),
    ("mono-v2-completa", "mono", "largo_pantalon"),
    ("auto-v1:-+Pants+FittedWB", PANTALON_ENTALLADO, "pants_length"),
    ("auto-v2:-+Pants+FittedWB", PANTALON_ENTALLADO, "largo_pantalon"),
    ("top_entallado-v1-completa", "top_entallado", "sleeve_length"),
    ("top_entallado-v2-completa", "top_entallado", "largo_manga"),
])
def test_cada_version_con_sus_nombres(version, prenda, nombre):
    assert g.prenda_de_version(version) == prenda
    assert nombre in g.esquema_de_version(version).model_fields
    assert nombre in g.rutas_de_version(version)


def test_la_ficha_anterior_conserva_su_descripcion():
    antes = g.esquema_de_version("mono-v1-completa").__doc__
    ahora = g.esquema_de_version("mono-v2-completa").__doc__
    assert "Cada campo lleva" in antes and g.CAMPOS_COMPARTIDOS[:30] not in antes
    assert "comparte con la camiseta o el pantalon" in ahora


def test_aplicar_acepta_los_nombres_de_antes_y_de_despues():
    base = g.diseno_base("mono")
    for version, nombre in (("mono-v1-completa", "pants_length"),
                            ("mono-v2-completa", "largo_pantalon")):
        params = g.esquema_de_version(version)(**{nombre: 0.45})
        design = g.aplicar(params, base, "mono")
        assert design["pants"]["length"]["v"] == 0.45


def test_combinacion_sin_compartidos_igual_que_antes():
    prenda = "auto:-+SkirtCircle+StraightWB"
    assert _esquema(prenda, 2) == _esquema(prenda, 1)


def test_todas_las_combinaciones_sin_nombres_repetidos():
    """campos_completos falla si dos campos se llaman igual: se prueban todas
    las combinaciones de piezas de la especificacion."""
    meta = especificacion()["meta"]
    opciones = [meta[p]["range"] for p in g.PARTES]
    for piezas in itertools.product(*opciones):
        if not any(piezas):
            continue
        prenda = g.AUTO + "+".join(p or "-" for p in piezas)
        g.campos_completos(prenda)
        for nivel in g.NIVELES:
            g.campos_completos(prenda, nivel)


def test_todas_las_versiones_del_registro_se_siguen_leyendo():
    registro = RAIZ_REPO / "data" / "registro_experimentos.jsonl"
    if not registro.exists():
        pytest.skip("sin registro de evidencia")
    """Cada pasada registrada con parametros validos se sigue validando con la
    ficha de su version (los nombres de entonces)."""
    leidas = 0
    for linea in registro.read_text(encoding="utf-8").splitlines():
        if not linea.strip():
            continue
        r = json.loads(linea)
        if not r.get("esquema") or not r.get("valido") or not r.get("parametros"):
            continue
        g.esquema_de_version(r["esquema"])(**r["parametros"])
        leidas += 1
    assert leidas > 0
