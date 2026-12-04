"""paginacion A4 (src/paginar.py).

La escala se comprueba dibujando las paginas como imagen con la misma
funcion que el PDF, a 100 pixeles por centimetro, y midiendo en pixeles."""

import re

import numpy as np
import pytest
from svgpathtools import Line, Path as Trazo

import colocar_patron as cp
import paginar as pg
import piezas_patron as pp
from modelo_simulado import ClienteSimulado, respuesta_simulada
from motor_pygarment import RAIZ_REPO
from pipeline import generar_desde_texto

PX_POR_CM = 100
PPP = round(PX_POR_CM * 2.54)


@pytest.fixture(scope="module")
def camiseta(tmp_path_factory):
    registro = tmp_path_factory.mktemp("registro") / "r.jsonl"
    r = generar_desde_texto(
        "camiseta", cliente=ClienteSimulado([respuesta_simulada("camiseta")]),
        ruta_registro=registro, prenda="camiseta", completa=True)
    return cp.colocar(pp.piezas_de_carpeta(RAIZ_REPO / r["patron"]))


def _imagen(colocacion, indice, tmp_path):
    ruta = tmp_path / f"p{indice}.png"
    pg.imagen_de_pagina(colocacion, indice, ruta, ppp=PPP)
    import matplotlib.image as mpimg
    return mpimg.imread(str(ruta))[:, :, :3].mean(axis=2)   # 0 negro, 1 blanco


# --- Etiquetas -------------------------------------------------------------------

@pytest.mark.parametrize("fila, columna, texto", [
    (0, 0, "A1"), (1, 2, "B3"), (25, 0, "Z1"), (26, 4, "AA5"),
])
def test_etiqueta(fila, columna, texto):
    assert pg.etiqueta(fila, columna) == texto


# --- Folios que se imprimen --------------------------------------------------------

def _colocacion_en_L():
    """Una pieza en L que ocupa 3 de 4 folios: su caja toca los 4, pero el
    folio de abajo a la derecha queda vacio."""
    w, h = pg.UTIL_ANCHO, pg.UTIL_ALTO
    puntos = [(1, 1), (2 * w - 1, 1), (2 * w - 1, h - 1), (w - 1, h - 1),
              (w - 1, 2 * h - 1), (1, 2 * h - 1)]
    tramos = [Line(complex(*a), complex(*b))
              for a, b in zip(puntos, puntos[1:] + puntos[:1])]
    contorno = Trazo(*tramos)
    pieza = pp.Pieza("left_ftorso", "Delantero", contorno, 0.0, "Delantero")
    colocada = cp.Colocada(pp.Grupo([pieza]), False, 1, 1, contorno, 0.0,
                           (w / 2, h / 2))
    return cp.Colocacion([colocada], 2 * w, 2 * h, 2, 2)


def test_folio_vacio_dentro_de_la_caja_no_se_imprime():
    folios = pg.folios_impresos(_colocacion_en_L())
    assert [f.etiqueta for f in folios] == ["A1", "A2", "B1"]


def test_folios_de_la_camiseta(camiseta):
    folios = pg.folios_impresos(camiseta)
    assert 0 < len(folios) <= camiseta.folios
    etiquetas = [f.etiqueta for f in folios]
    assert len(set(etiquetas)) == len(etiquetas)


# --- El PDF ------------------------------------------------------------------------

def test_pdf_a4_con_portada_e_instrucciones(camiseta, tmp_path):
    ruta = tmp_path / "patron_a4.pdf"
    etiquetas = pg.paginar(camiseta, ruta, pg.Datos("Camiseta", "Lucia"))
    datos = ruta.read_bytes()
    assert datos.startswith(b"%PDF")
    paginas = len(re.findall(rb"/Type\s*/Page[^s]", datos))
    assert paginas == len(etiquetas) + 2      # portada + instrucciones
    cajas = re.findall(rb"/MediaBox\s*\[\s*0 0 ([\d.]+) ([\d.]+)\s*\]", datos)
    assert cajas and all(
        (float(w), float(h)) == pytest.approx((595.276, 841.89), abs=0.01)
        for w, h in cajas)


# --- Escala ------------------------------------------------------------------------

def _borde_oscuro(fila_px):
    """Indices de los pixeles oscuros de una linea de la imagen."""
    return np.where(fila_px < 0.5)[0]


def test_cuadrado_de_5_cm(camiseta, tmp_path):
    img = _imagen(camiseta, 0, tmp_path)
    # Linea horizontal por el cuadrado, 1 cm bajo su lado de arriba (lejos
    # del texto "5 cm"); se miden sus dos lados verticales
    y = round((pg.CUADRADO_Y + 1.0) * PX_POR_CM)
    x0 = round((pg.CUADRADO_X - 0.5) * PX_POR_CM)
    x1 = round((pg.CUADRADO_X + pg.CUADRADO + 0.5) * PX_POR_CM)
    oscuros = _borde_oscuro(img[y, x0:x1]) + x0
    assert oscuros.max() - oscuros.min() == pytest.approx(5 * PX_POR_CM, abs=4)


def test_el_folio_pone_la_pieza_en_su_sitio(camiseta, tmp_path):
    """Un punto del contorno de una pieza cae, en su folio, donde debe:
    a (x - x_folio + borde) cm del borde del papel."""
    folios = pg.folios_impresos(camiseta)
    c = camiseta.piezas[0]
    p = c.contorno.point(0.37)
    for i, f in enumerate(folios, start=2):       # 0 portada, 1 instrucciones
        if f.x <= p.real < f.x + pg.UTIL_ANCHO and f.y <= p.imag < f.y + pg.UTIL_ALTO:
            break
    img = _imagen(camiseta, i, tmp_path)
    px = round((p.real - f.x + pg.BORDE) * PX_POR_CM)
    py = round((p.imag - f.y + pg.BORDE) * PX_POR_CM)
    entorno = img[py - 3:py + 4, px - 3:px + 4]
    assert entorno.min() < 0.5          # hay linea oscura en ese punto


def test_pdf_desde_la_carpeta(tmp_path_factory):
    registro = tmp_path_factory.mktemp("r") / "r.jsonl"
    r = generar_desde_texto(
        "falda", cliente=ClienteSimulado([respuesta_simulada("falda_vuelo")]),
        ruta_registro=registro, prenda="falda_vuelo", completa=True)
    ruta = pg.pdf_a4_de_carpeta(RAIZ_REPO / r["patron"], "Falda de vuelo",
                                "Lucia", "17/11/2026")
    assert ruta.name.endswith("_a4.pdf") and ruta.read_bytes().startswith(b"%PDF")


def test_instrucciones_basicas():
    texto = " ".join(pg.PASOS)
    for clave in ("100 %", "5 cm", "línea discontinua", "A1", "rombo",
                  "línea de hilo", "margen de costura"):
        assert clave in texto, clave


def test_paginas_de_portada_e_instrucciones_se_dibujan(camiseta, tmp_path):
    for i in (0, 1):
        img = _imagen(camiseta, i, tmp_path)
        assert img.min() < 0.5          # hay algo dibujado


def test_generar_a4_escribe_pdf_y_mapa(tmp_path_factory):
    registro = tmp_path_factory.mktemp("r2") / "r.jsonl"
    r = generar_desde_texto(
        "camiseta", cliente=ClienteSimulado([respuesta_simulada("camiseta")]),
        ruta_registro=registro, prenda="camiseta", completa=True)
    a4 = pg.generar_a4(RAIZ_REPO / r["patron"], "Camiseta", "Lucia", "17/11/2026")
    assert a4["pdf"].read_bytes().startswith(b"%PDF")
    mapa = a4["mapa"].read_text(encoding="utf-8")
    assert mapa.count("<text") == a4["hojas"]          # una etiqueta por hoja
    # La hoja completa de PyGarment no se toca
    carpeta = RAIZ_REPO / r["patron"]
    assert (carpeta / f"{carpeta.name}_print_pattern.pdf").is_file()


def test_la_linea_de_ordenes_genera_el_a4(capsys):
    from pipeline import main
    assert main(["--simulado", "una", "camiseta"]) == 0
    salida = capsys.readouterr().out
    assert "PDF A4:" in salida and "_a4.pdf" in salida
