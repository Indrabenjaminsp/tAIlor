"""El patron en folios A4 para imprimir en casa.

Toma la colocacion compacta (`colocar_patron`) y la reparte en una
cuadricula de folios A4 verticales:

  - cada folio lleva 1 cm de borde blanco (las impresoras de casa no
    imprimen al borde) y, dentro, su trozo de la colocacion a escala real;
  - etiqueta de la cuadricula completa: filas A, B, C... y columnas 1, 2,
    3... ("B3"); los folios sin piezas no se imprimen, pero los demas
    conservan su etiqueta;
  - en cada borde, la etiqueta del folio vecino (si se imprime) y, en el
    centro de cada lado de union, medio rombo: al unir bien dos folios se
    forma el rombo entero;
  - en cada pieza, los piquetes numerados de sus costuras
    (`piquetes.py`): una raya que cruza el borde y el numero dentro;
  - delante, una portada (titulo, para quien, dibujo de las piezas y
    un cuadrado de 5 x 5 cm para medir con una regla) y una pagina de
    instrucciones (pasos, piezas que cortar y mapa de montaje).

Se monta recortando el borde blanco y uniendo los folios a tope por la linea
discontinua. El patron va neto, sin margen de costura.

Las paginas se dibujan con cairo (la misma libreria que usa PyGarment para
su PDF), con una sola funcion para el PDF y para una imagen PNG de cada
pagina (para verla y para los tests).
"""

import math
import string
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.path import Path as Poligono
from matplotlib.transforms import Bbox
from svgpathtools import Arc, CubicBezier, Line, QuadraticBezier

import colocar_patron as cp
import piezas_patron as pp      # noqa: F401  (carga cairo: DLL en Windows)
import cairocffi as cairo

PT_POR_CM = 72 / 2.54
A4_ANCHO_CM, A4_ALTO_CM = 21.0, 29.7
BORDE = 1.0                         # cm de borde blanco
UTIL_ANCHO, UTIL_ALTO = cp.UTIL_ANCHO, cp.UTIL_ALTO
CUADRADO = 5.0                      # cm del cuadrado de comprobacion
FUENTE = "Arial"

TINTA = (0.2, 0.2, 0.2)
GRIS = (0.55, 0.55, 0.55)
GRIS_CLARO = (0.85, 0.85, 0.85)


@dataclass
class Folio:
    fila: int
    columna: int

    @property
    def etiqueta(self) -> str:
        return etiqueta(self.fila, self.columna)

    @property
    def x(self) -> float:           # esquina de su trozo en la colocacion
        return self.columna * UTIL_ANCHO

    @property
    def y(self) -> float:
        return self.fila * UTIL_ALTO


def etiqueta(fila: int, columna: int) -> str:
    """Fila en letras (A..Z, AA..) y columna desde 1: (1, 2) -> "B3"."""
    letras = ""
    n = fila
    while True:
        letras = string.ascii_uppercase[n % 26] + letras
        n = n // 26 - 1
        if n < 0:
            break
    return f"{letras}{columna + 1}"


def _poligono(contorno) -> Poligono:
    pts = np.array([contorno.point(t) for t in np.linspace(0, 1, 800)])
    return Poligono(np.column_stack([pts.real, pts.imag]))


def folios_impresos(colocacion: cp.Colocacion) -> list:
    """Los folios que tocan alguna pieza de verdad (no solo su caja: un arco
    deja su caja casi vacia), en orden de lectura."""
    poligonos = [_poligono(c.contorno) for c in colocacion.piezas]
    folios = []
    for fila in range(colocacion.filas):
        for columna in range(colocacion.columnas):
            f = Folio(fila, columna)
            caja = Bbox.from_bounds(f.x, f.y, UTIL_ANCHO, UTIL_ALTO)
            if any(p.intersects_bbox(caja, filled=True) for p in poligonos):
                folios.append(f)
    return folios


# --- Dibujo con cairo (unidades: cm) ------------------------------------------

def _trazar(ctx, contorno):
    """Un contorno de svgpathtools en el contexto de cairo."""
    primero = True
    for seg in contorno:
        if primero:
            ctx.move_to(seg.start.real, seg.start.imag)
            primero = False
        if isinstance(seg, Line):
            ctx.line_to(seg.end.real, seg.end.imag)
        elif isinstance(seg, CubicBezier):
            ctx.curve_to(seg.control1.real, seg.control1.imag,
                         seg.control2.real, seg.control2.imag,
                         seg.end.real, seg.end.imag)
        elif isinstance(seg, QuadraticBezier):
            p0, c, p1 = seg.start, seg.control, seg.end
            c1, c2 = p0 + 2 / 3 * (c - p0), p1 + 2 / 3 * (c - p1)
            ctx.curve_to(c1.real, c1.imag, c2.real, c2.imag, p1.real, p1.imag)
        else:                                   # Arc u otro: por puntos
            for t in np.linspace(0, 1, 48)[1:]:
                p = seg.point(t)
                ctx.line_to(p.real, p.imag)
    ctx.close_path()


def _texto(ctx, texto, x, y, tam, negrita=False, centrado=True, color=TINTA):
    ctx.select_font_face(FUENTE, cairo.FONT_SLANT_NORMAL,
                         cairo.FONT_WEIGHT_BOLD if negrita
                         else cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(tam)
    x_bearing, _, ancho, _, _, _ = ctx.text_extents(texto)
    ctx.set_source_rgb(*color)
    ctx.move_to(x - (ancho / 2 + x_bearing if centrado else 0), y)
    ctx.show_text(texto)


def _dibujar_piezas(ctx, colocacion):
    """Toda la colocacion (el recorte al folio lo pone quien llama)."""
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    for c in colocacion.piezas:
        _trazar(ctx, c.contorno)
        ctx.set_source_rgb(*TINTA)
        ctx.set_line_width(0.06)
        ctx.stroke()
        # Linea de hilo con flecha en los dos extremos
        a, b = cp._linea_de_hilo(c)
        ctx.set_line_width(0.04)
        ctx.move_to(*a)
        ctx.line_to(*b)
        for punta, cola in ((a, b), (b, a)):
            v = (punta - cola) / max(np.linalg.norm(punta - cola), 1e-9)
            perp = np.array([-v[1], v[0]])
            ctx.move_to(*(punta - 0.6 * v + 0.3 * perp))
            ctx.line_to(*punta)
            ctx.line_to(*(punta - 0.6 * v - 0.3 * perp))
        ctx.stroke()
        _dibujar_piquetes(ctx, c)
        x, y = c.interior
        if c.hilo % 180 == 0:
            _texto(ctx, c.grupo.pieza.nombre, x + 0.4, y - 0.3, 0.9, True, False)
            _texto(ctx, c.grupo.rotulo, x + 0.4, y + 0.7, 0.7, centrado=False)
        else:
            _texto(ctx, c.grupo.pieza.nombre, x, y - 1.3, 0.9, True)
            _texto(ctx, c.grupo.rotulo, x, y - 0.5, 0.7)


PIQUETE = 0.5           # cm a cada lado del borde
PIQUETE_TEXTO = 0.5     # alto del numero


def _dibujar_piquetes(ctx, c):
    """Piquetes de una pieza: una raya que cruza el borde y, dentro
    de la pieza, el numero de la costura."""
    ctx.set_source_rgb(*TINTA)
    ctx.set_line_width(0.05)
    for numero, punto, normal in c.piquetes:
        p, n = np.array(punto), np.array(normal)
        ctx.move_to(*(p - PIQUETE * n))
        ctx.line_to(*(p + PIQUETE * n))
        ctx.stroke()
        tx, ty = p + (PIQUETE + 0.55) * n
        _texto(ctx, str(numero), tx, ty + PIQUETE_TEXTO * 0.36, PIQUETE_TEXTO,
               True)


def _rombos_de_union(ctx, colocacion):
    """Rombos centrados en el punto medio de cada lado interior de la
    cuadricula: al recortar, medio rombo queda en cada folio."""
    ctx.set_source_rgb(*GRIS)
    r = 0.5
    puntos = []
    for fila in range(colocacion.filas):
        for col in range(colocacion.columnas):
            x, y = col * UTIL_ANCHO, fila * UTIL_ALTO
            if col > 0:
                puntos.append((x, y + UTIL_ALTO / 2))
            if fila > 0:
                puntos.append((x + UTIL_ANCHO / 2, y))
    for px, py in puntos:
        ctx.move_to(px, py - r)
        ctx.line_to(px + r, py)
        ctx.line_to(px, py + r)
        ctx.line_to(px - r, py)
        ctx.close_path()
        ctx.fill()


def dibujar_folio(ctx, colocacion, folio: Folio, impresos: set):
    """Un folio A4 (unidades: cm, origen en la esquina del papel)."""
    ctx.set_source_rgb(1, 1, 1)
    ctx.paint()
    # Trozo de la colocacion, recortado al area util
    ctx.save()
    ctx.rectangle(BORDE, BORDE, UTIL_ANCHO, UTIL_ALTO)
    ctx.clip()
    ctx.translate(BORDE - folio.x, BORDE - folio.y)
    _dibujar_piezas(ctx, colocacion)
    _rombos_de_union(ctx, colocacion)
    ctx.restore()
    # Linea de union (por donde se recorta)
    ctx.set_source_rgb(*GRIS)
    ctx.set_line_width(0.02)
    ctx.set_dash([0.3, 0.2])
    ctx.rectangle(BORDE, BORDE, UTIL_ANCHO, UTIL_ALTO)
    ctx.stroke()
    ctx.set_dash([])
    # Etiqueta del folio y de sus vecinos impresos, en el borde blanco
    _texto(ctx, folio.etiqueta, A4_ANCHO_CM - 1.6, 0.8, 0.5, True)
    vecinos = {
        "arriba": (folio.fila - 1, folio.columna),
        "abajo": (folio.fila + 1, folio.columna),
        "izquierda": (folio.fila, folio.columna - 1),
        "derecha": (folio.fila, folio.columna + 1),
    }
    for lado, (f, c) in vecinos.items():
        if (f, c) not in impresos:
            continue
        nombre = etiqueta(f, c)
        if lado == "arriba":
            _texto(ctx, f"↑ {nombre}", A4_ANCHO_CM / 2, 0.75, 0.4, color=GRIS)
        elif lado == "abajo":
            _texto(ctx, f"↓ {nombre}", A4_ANCHO_CM / 2, A4_ALTO_CM - 0.4, 0.4,
                   color=GRIS)
        else:
            ctx.save()
            x = 0.65 if lado == "izquierda" else A4_ANCHO_CM - 0.35
            ctx.translate(x, A4_ALTO_CM / 2)
            ctx.rotate(-math.pi / 2)
            flecha = "←" if lado == "izquierda" else "→"
            _texto(ctx, f"{flecha} {nombre}", 0, 0, 0.4, color=GRIS)
            ctx.restore()


@dataclass
class Datos:
    """Lo que va en la portada."""
    titulo: str = "Tu patrón"           # nombre de la prenda
    para: str = ""                      # persona; vacio = cuerpo medio
    fecha: str = ""                     # p. ej. "17/11/2026"
    dibujo: Path = None                 # el _pattern.svg de PyGarment


PALO_ROSA = (0xA8 / 255, 0x50 / 255, 0x5F / 255)
SERIF = "Georgia"

# Portada: donde va el cuadrado (lo usan los tests de escala)
CUADRADO_X, CUADRADO_Y = 2.5, 21.3

# Instrucciones de la portada
PASOS = [
    "Imprime todas las hojas al 100 % (“tamaño real”). No elijas "
    "“ajustar a la página”.",
    "Comprueba la escala: el cuadrado de la portada tiene que medir 5 cm por "
    "lado. Si no, revisa la impresión antes de seguir.",
    "Recorta el borde blanco de cada hoja por la línea discontinua.",
    "Une las hojas a tope, con celo, siguiendo el mapa: A1, A2, A3… de "
    "izquierda a derecha y A, B, C… de arriba abajo. Si están bien colocadas, "
    "los medios rombos de los bordes forman un rombo entero.",
    "Recorta cada pieza por su contorno.",
    "Las rayas numeradas del borde son los piquetes: une los bordes que "
    "llevan el mismo número haciendo coincidir sus rayas. Un número que solo "
    "está en una pieza une sus dos copias (la costura del centro). Al cortar "
    "la tela, márcalos con un pequeño corte en el margen de costura.",
    "Coloca cada pieza sobre la tela con la flecha (la línea de hilo) "
    "paralela al orillo, y córtala las veces que indica. “En espejo”: "
    "con la tela doblada, o dando la vuelta a la pieza para la segunda.",
    "El patrón no incluye margen de costura: añádelo al cortar, el que "
    "prefieras según la tela y la costura.",
]


def _parrafo(ctx, texto, x, y, ancho, tam, color=TINTA, negrita=False,
             interlinea=1.35):
    """Texto con salto de linea automatico. Devuelve la y de debajo."""
    ctx.select_font_face(FUENTE, cairo.FONT_SLANT_NORMAL,
                         cairo.FONT_WEIGHT_BOLD if negrita
                         else cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(tam)
    linea = ""
    for palabra in texto.split():
        prueba = (linea + " " + palabra).strip()
        if ctx.text_extents(prueba)[4] > ancho and linea:
            _texto(ctx, linea, x, y, tam, negrita, False, color)
            y += tam * interlinea
            linea = palabra
        else:
            linea = prueba
    if linea:
        _texto(ctx, linea, x, y, tam, negrita, False, color)
        y += tam * interlinea
    return y


def _texto_serif(ctx, texto, x, y, tam, color=TINTA):
    ctx.select_font_face(SERIF, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    ctx.set_font_size(tam)
    x_bearing, _, ancho, _, _, _ = ctx.text_extents(texto)
    ctx.set_source_rgb(*color)
    ctx.move_to(x - ancho / 2 - x_bearing, y)
    ctx.show_text(texto)


def _dibujo_de_piezas(ctx, ruta_svg, x, y, ancho, alto):
    """El dibujo de las piezas de PyGarment (delantero y espalda, como en la
    interfaz), escalado para caber en la caja."""
    from svgpathtools import svg2paths2
    trazos, atributos, _ = svg2paths2(str(ruta_svg))
    if not trazos:
        return
    cajas = np.array([t.bbox() for t in trazos])
    x0, x1 = cajas[:, 0].min(), cajas[:, 1].max()
    y0, y1 = cajas[:, 2].min(), cajas[:, 3].max()
    escala = min(ancho / (x1 - x0), alto / (y1 - y0))
    ctx.save()
    ctx.translate(x + (ancho - (x1 - x0) * escala) / 2 - x0 * escala,
                  y + (alto - (y1 - y0) * escala) / 2 - y0 * escala)
    ctx.scale(escala, escala)
    for trazo in trazos:
        _trazar(ctx, trazo)
        ctx.set_source_rgb(0xF0 / 255, 0xCF / 255, 0xCF / 255)   # rosa polvo
        ctx.fill_preserve()
        ctx.set_source_rgb(*TINTA)
        ctx.set_line_width(0.6 / escala * 0.05)
        ctx.stroke()
    ctx.restore()


def dibujar_portada(ctx, colocacion, impresos: set, datos: Datos):
    """Pagina 1: marca, titulo, para quien, dibujo de las piezas y cuadrado
    de comprobacion de 5 x 5 cm."""
    ctx.set_source_rgb(1, 1, 1)
    ctx.paint()
    _texto_serif(ctx, "tAIlor", A4_ANCHO_CM / 2, 2.2, 0.7, PALO_ROSA)
    _texto_serif(ctx, datos.titulo or "Tu patrón", A4_ANCHO_CM / 2, 3.9, 1.2)
    detalle = "Para: " + (datos.para or "cuerpo medio de referencia")
    if datos.fecha:
        detalle += "  ·  " + datos.fecha
    _texto(ctx, detalle, A4_ANCHO_CM / 2, 4.9, 0.45, color=GRIS)
    # Filete
    ctx.set_source_rgb(0xB0 / 255, 0x8D / 255, 0x57 / 255)
    ctx.set_line_width(0.02)
    for dy in (0, 0.08):
        ctx.move_to(3, 5.6 + dy)
        ctx.line_to(A4_ANCHO_CM - 3, 5.6 + dy)
        ctx.stroke()
    if datos.dibujo and Path(datos.dibujo).is_file():
        _texto(ctx, "Así quedan las piezas", A4_ANCHO_CM / 2, 6.7, 0.5, True)
        _dibujo_de_piezas(ctx, datos.dibujo, 2.0, 7.3, A4_ANCHO_CM - 4, 11.5)
    _texto(ctx, f"{len(impresos)} hojas para imprimir, más estas dos de "
           "portada e instrucciones.", A4_ANCHO_CM / 2, 19.6, 0.42, color=GRIS)
    # Cuadrado de comprobacion, con su explicacion al lado
    ctx.set_source_rgb(*TINTA)
    ctx.set_line_width(0.03)
    ctx.rectangle(CUADRADO_X, CUADRADO_Y, CUADRADO, CUADRADO)
    ctx.stroke()
    _texto(ctx, "5 cm", CUADRADO_X + CUADRADO / 2, CUADRADO_Y + CUADRADO / 2 + 0.2,
           0.5, True)
    tx = CUADRADO_X + CUADRADO + 1.0
    y = _parrafo(ctx, "Comprueba la escala antes de cortar", tx,
                 CUADRADO_Y + 0.6, A4_ANCHO_CM - tx - 1.5, 0.55, negrita=True)
    _parrafo(ctx, "Mide el cuadrado con una regla: tiene que medir 5 cm por "
             "lado. Si no, imprime de nuevo al 100 % (tamaño real, sin ajustar "
             "a la página).", tx, y + 0.2, A4_ANCHO_CM - tx - 1.5, 0.45)
    _texto(ctx, "El patrón no incluye margen de costura: añádelo al cortar.",
           A4_ANCHO_CM / 2, A4_ALTO_CM - 1.3, 0.45, True)


def _mapa(ctx, colocacion, impresos, x, y, ancho, alto):
    """Mapa de montaje: la colocacion en pequeno con su cuadricula."""
    escala = min(ancho / colocacion.ancho, alto / colocacion.alto)
    mx = x + (ancho - colocacion.ancho * escala) / 2
    ctx.save()
    ctx.translate(mx, y)
    ctx.scale(escala, escala)
    for c in colocacion.piezas:
        _trazar(ctx, c.contorno)
        ctx.set_source_rgb(*GRIS_CLARO)
        ctx.fill()
    ctx.restore()
    for fila in range(colocacion.filas):
        for col in range(colocacion.columnas):
            cx = mx + col * UTIL_ANCHO * escala
            cy = y + fila * UTIL_ALTO * escala
            w, h = UTIL_ANCHO * escala, UTIL_ALTO * escala
            ctx.set_source_rgb(*(TINTA if (fila, col) in impresos else GRIS_CLARO))
            ctx.set_line_width(0.02)
            ctx.rectangle(cx, cy, w, h)
            ctx.stroke()
            if (fila, col) in impresos:
                _texto(ctx, etiqueta(fila, col), cx + w / 2, cy + h / 2 + 0.15,
                       min(0.45, w / 3), True)
    return y + colocacion.alto * escala


def dibujar_instrucciones(ctx, colocacion, impresos: set, datos: Datos):
    """Pagina 2: pasos, piezas que hay que cortar y mapa de montaje."""
    ctx.set_source_rgb(1, 1, 1)
    ctx.paint()
    x, ancho = 2.0, A4_ANCHO_CM - 4.0
    _texto_serif(ctx, "Cómo montar el patrón", A4_ANCHO_CM / 2, 2.4, 0.8)
    y = 3.6
    for i, paso in enumerate(PASOS, start=1):
        _texto(ctx, f"{i}.", x, y, 0.42, True, False, PALO_ROSA)
        y = _parrafo(ctx, paso, x + 0.7, y, ancho - 0.7, 0.42) + 0.15
    y += 0.4
    _texto(ctx, "Piezas que hay que cortar", x, y, 0.5, True, False)
    y += 0.75
    for c in sorted(colocacion.piezas, key=lambda c: c.grupo.pieza.nombre):
        _texto(ctx, f"·  {c.grupo.pieza.nombre}: {c.grupo.rotulo.lower()}",
               x + 0.3, y, 0.42, centrado=False)
        y += 0.6
    y += 0.5
    _texto(ctx, "Mapa de montaje", x, y, 0.5, True, False)
    _texto(ctx, "Las casillas en gris no se imprimen (no tienen piezas).",
           x, y + 0.65, 0.38, centrado=False, color=GRIS)
    alto_libre = A4_ALTO_CM - 1.5 - (y + 1.2)
    if alto_libre > 3:
        _mapa(ctx, colocacion, impresos, x, y + 1.2, ancho, alto_libre)


def paginar(colocacion: cp.Colocacion, ruta_pdf: Path, datos: Datos = None) -> list:
    """Escribe el PDF A4: portada, instrucciones y folios con piezas.
    Devuelve las etiquetas de los folios impresos, en orden."""
    datos = datos or Datos()
    folios = folios_impresos(colocacion)
    impresos = {(f.fila, f.columna) for f in folios}
    ancho, alto = A4_ANCHO_CM * PT_POR_CM, A4_ALTO_CM * PT_POR_CM
    superficie = cairo.PDFSurface(str(ruta_pdf), ancho, alto)
    # PDF 1.4: sin flujos de objetos, mas compatible con visores e impresoras
    superficie.restrict_to_version(cairo.PDF_VERSION_1_4)
    superficie.set_metadata(cairo.PDF_METADATA_TITLE,
                            f"{datos.titulo} - patrón para imprimir en A4")
    superficie.set_metadata(cairo.PDF_METADATA_CREATOR, "tAIlor")
    ctx = cairo.Context(superficie)
    ctx.scale(PT_POR_CM, PT_POR_CM)
    dibujar_portada(ctx, colocacion, impresos, datos)
    superficie.show_page()
    dibujar_instrucciones(ctx, colocacion, impresos, datos)
    superficie.show_page()
    for f in folios:
        dibujar_folio(ctx, colocacion, f, impresos)
        superficie.show_page()
    superficie.finish()
    return [f.etiqueta for f in folios]


def imagen_de_pagina(colocacion, indice: int, ruta_png: Path,
                     ppp: int = 60, datos: Datos = None) -> None:
    """Una pagina del PDF como PNG (0 = portada, 1 = instrucciones, 2 en
    adelante = folios)."""
    datos = datos or Datos()
    folios = folios_impresos(colocacion)
    impresos = {(f.fila, f.columna) for f in folios}
    escala = ppp / 2.54
    superficie = cairo.ImageSurface(
        cairo.FORMAT_RGB24, round(A4_ANCHO_CM * escala),
        round(A4_ALTO_CM * escala))
    ctx = cairo.Context(superficie)
    ctx.scale(escala, escala)
    if indice == 0:
        dibujar_portada(ctx, colocacion, impresos, datos)
    elif indice == 1:
        dibujar_instrucciones(ctx, colocacion, impresos, datos)
    else:
        dibujar_folio(ctx, colocacion, folios[indice - 2], impresos)
    superficie.write_to_png(str(ruta_png))


def mapa_svg(colocacion: cp.Colocacion, impresos: set) -> str:
    """Vista previa para la interfaz: las piezas en gris con la cuadricula
    real de folios y sus etiquetas (las casillas sin piezas, en claro)."""
    w, h = colocacion.ancho, colocacion.alto
    partes = [
        '<?xml version="1.0" encoding="utf-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w:.2f}cm" '
        f'height="{h:.2f}cm" viewBox="0 0 {w:.3f} {h:.3f}">',
        f'<rect width="{w:.3f}" height="{h:.3f}" fill="#FFFFFF"/>',
        '<g fill="#F0CFCF" stroke="#3B2A2E" stroke-width="0.12">']
    partes += [f'<path d="{c.contorno.d()}"/>' for c in colocacion.piezas]
    partes.append('</g><g fill="none" stroke-width="0.12" stroke-dasharray="0.6 0.4">')
    for fila in range(colocacion.filas):
        for col in range(colocacion.columnas):
            color = "#B08D57" if (fila, col) in impresos else "#E5D2CA"
            partes.append(
                f'<rect x="{col * UTIL_ANCHO:.3f}" y="{fila * UTIL_ALTO:.3f}" '
                f'width="{UTIL_ANCHO:.3f}" height="{UTIL_ALTO:.3f}" '
                f'stroke="{color}"/>')
    partes.append('</g><g font-family="Arial, sans-serif" font-size="3.2" '
                  'font-weight="600" fill="#A8505F" text-anchor="middle">')
    for fila in range(colocacion.filas):
        for col in range(colocacion.columnas):
            if (fila, col) in impresos:
                partes.append(
                    f'<text x="{(col + 0.5) * UTIL_ANCHO:.3f}" '
                    f'y="{(fila + 0.5) * UTIL_ALTO + 1.1:.3f}">'
                    f'{etiqueta(fila, col)}</text>')
    partes.append("</g></svg>")
    return "\n".join(partes)


def generar_a4(carpeta: Path, titulo: str = "", para: str = "",
               fecha: str = "") -> dict:
    """Escribe, junto a los ficheros de PyGarment, el `_a4.pdf` y su mapa
    (`_a4_mapa.svg`). Devuelve sus rutas y el numero de folios impresos."""
    carpeta = Path(carpeta)
    colocacion = cp.colocar(pp.piezas_de_carpeta(carpeta))
    ruta = carpeta / f"{carpeta.name}_a4.pdf"
    datos = Datos(titulo or "Tu patrón", para, fecha,
                  carpeta / f"{carpeta.name}_pattern.svg")
    etiquetas = paginar(colocacion, ruta, datos)
    impresos = {(f.fila, f.columna) for f in folios_impresos(colocacion)}
    mapa = carpeta / f"{carpeta.name}_a4_mapa.svg"
    mapa.write_text(mapa_svg(colocacion, impresos), encoding="utf-8")
    return {"pdf": ruta, "mapa": mapa, "hojas": len(etiquetas)}


def pdf_a4_de_carpeta(carpeta: Path, titulo: str = "", para: str = "",
                      fecha: str = "") -> Path:
    """El `_a4.pdf` del patron guardado en `carpeta`, junto a los demas."""
    return generar_a4(carpeta, titulo, para, fecha)["pdf"]


if __name__ == "__main__":
    import sys
    for carpeta in map(Path, sys.argv[1:]):
        ruta = pdf_a4_de_carpeta(carpeta)
        print(f"{carpeta.name} -> {ruta.name}")
