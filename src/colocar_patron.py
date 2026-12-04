"""Colocacion compacta de las piezas para imprimir en A4.

Cada forma se coloca una sola vez (los grupos de `piezas_patron`), junta a
las demas y girada 90 grados si asi ocupa menos, con su nombre, su rotulo de
corte y su linea de hilo dibujados encima. La hoja completa de PyGarment no
se toca: esto es solo para el PDF A4.

Colocacion por "estanterias": las piezas, de mayor a menor, van llenando
filas de un ancho fijo; cada pieza se gira si cabe y queda mas baja. Se
prueba con anchos de 1 a 12 folios utiles y se queda el que da menos folios
(contando la cuadricula entera). No es la colocacion optima de formas
irregulares (trabajo futuro): es por cajas.

Unidades: centimetros, con el eje y hacia abajo (como el SVG de PyGarment).
"""

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from matplotlib.path import Path as Poligono
from scipy.spatial import cKDTree

import piezas_patron as pp

# Folio A4 vertical menos el borde blanco de 1 cm por lado
UTIL_ANCHO, UTIL_ALTO = 19.0, 27.7
SEPARACION = 1.5        # cm entre piezas
MARGEN = 1.0            # cm alrededor de toda la colocacion
MAX_COLUMNAS = 12

TEXTO_NOMBRE = 0.9      # alto de letra en cm
TEXTO_ROTULO = 0.7


@dataclass
class Colocada:
    grupo: object           # pp.Grupo
    girada: bool
    x: float                # esquina superior izquierda de su caja (cm)
    y: float
    contorno: object        # svgpathtools.Path ya girado y colocado
    hilo: float             # grados respecto a la vertical de la hoja
    interior: tuple         # punto bien dentro de la pieza (x, y)
    # (numero, punto en el borde, normal hacia dentro)
    piquetes: list = field(default_factory=list)

    @property
    def caja(self):
        x0, x1, y0, y1 = self.contorno.bbox()
        return x0, y0, x1, y1


@dataclass
class Colocacion:
    piezas: list            # [Colocada]
    ancho: float            # cm, multiplo del folio util
    alto: float
    columnas: int
    filas: int

    @property
    def folios(self) -> int:
        """Folios de la cuadricula entera (los vacios incluidos)."""
        return self.columnas * self.filas


def _a_origen(contorno, girar: bool):
    """El contorno con la esquina de su caja en (0, 0), girado 90 grados
    (sentido horario en pantalla) si se pide."""
    if girar:
        contorno = contorno.rotated(90, origin=0j)
    x0, _, y0, _ = contorno.bbox()
    return contorno.translated(complex(-x0, -y0))


def _caja(contorno):
    x0, x1, y0, y1 = contorno.bbox()
    return x1 - x0, y1 - y0


def _estanterias(medidas: list, ancho: float):
    """Coloca cajas (w, h) por filas. Devuelve [(i, girada, x, y)] y el alto."""
    orden = sorted(range(len(medidas)), key=lambda i: -max(medidas[i]))
    x = y = alto_fila = 0.0
    sitios = []
    for i in orden:
        w, h = medidas[i]
        opciones = [(w, h, False), (h, w, True)]
        caben = [o for o in opciones if o[0] <= ancho]
        w, h, girada = min(caben or opciones, key=lambda o: (o[1], o[0]))
        if x > 0 and x + w > ancho:
            y += alto_fila + SEPARACION
            x = alto_fila = 0.0
        sitios.append((i, girada, x, y))
        x += w + SEPARACION
        alto_fila = max(alto_fila, h)
    return sitios, y + alto_fila


def _punto_interior(contorno, paso: float = 0.5):
    """El punto de la pieza mas alejado de su borde (aproximado en una
    rejilla): ahi van el texto y la linea de hilo."""
    pts = np.array([contorno.point(t) for t in np.linspace(0, 1, 600)])
    xy = np.column_stack([pts.real, pts.imag])
    x0, y0 = xy.min(axis=0)
    x1, y1 = xy.max(axis=0)
    gx, gy = np.meshgrid(np.arange(x0, x1, paso), np.arange(y0, y1, paso))
    rejilla = np.column_stack([gx.ravel(), gy.ravel()])
    dentro = rejilla[Poligono(xy).contains_points(rejilla)]
    if len(dentro) == 0:
        return (x0 + x1) / 2, (y0 + y1) / 2
    distancia, _ = cKDTree(xy).query(dentro)
    mejor = dentro[np.argmax(distancia)]
    return float(mejor[0]), float(mejor[1])


def _piquetes_colocados(contorno, piquetes: list, sonda: float = 0.3) -> list:
    """Los piquetes del grupo en la pieza ya girada y colocada: el punto del
    borde y la normal unitaria que apunta hacia dentro de la pieza."""
    if not piquetes:
        return []
    pts = np.array([contorno.point(t) for t in np.linspace(0, 1, 800)])
    poligono = Poligono(np.column_stack([pts.real, pts.imag]))
    salida = []
    for numero, tramo, t in piquetes:
        z = contorno[tramo].point(t)
        try:
            d = contorno[tramo].unit_tangent(t)
        except (ValueError, ZeroDivisionError):
            d = contorno[tramo].end - contorno[tramo].start
            d = d / abs(d) if abs(d) else 1
        punto = np.array([z.real, z.imag])
        normal = np.array([-d.imag, d.real])
        if not poligono.contains_point(punto + sonda * normal):
            normal = -normal
        salida.append((numero, (float(punto[0]), float(punto[1])),
                       (float(normal[0]), float(normal[1]))))
    return salida


def colocar(grupos: list) -> Colocacion:
    """La colocacion con menos folios entre anchos de 1 a 12 folios."""
    medidas = [_caja(_a_origen(g.pieza.contorno, False)) for g in grupos]
    mejor = None
    for columnas in range(1, MAX_COLUMNAS + 1):
        util = columnas * UTIL_ANCHO - 2 * MARGEN
        if util <= 0:
            continue
        sitios, alto = _estanterias(medidas, util)
        ancho_usado = max(x + (medidas[i][1] if g else medidas[i][0])
                          for i, g, x, _ in sitios)
        if ancho_usado > util + 1e-6:
            continue                    # alguna pieza no cabe ni girada
        filas = math.ceil((alto + 2 * MARGEN) / UTIL_ALTO)
        clave = (columnas * filas, columnas)
        if mejor is None or clave < mejor[0]:
            mejor = (clave, columnas, filas, sitios)
    if mejor is None:
        raise ValueError("Hay una pieza mas ancha que la hoja maxima.")
    _, columnas, filas, sitios = mejor

    colocadas = []
    for i, girada, x, y in sitios:
        g = grupos[i]
        contorno = _a_origen(g.pieza.contorno, girada).translated(
            complex(MARGEN + x, MARGEN + y))
        colocadas.append(Colocada(
            grupo=g, girada=girada, x=MARGEN + x, y=MARGEN + y,
            contorno=contorno, hilo=(g.pieza.hilo + (90 if girada else 0)) % 180,
            interior=_punto_interior(contorno),
            piquetes=_piquetes_colocados(contorno, g.piquetes)))
    colocadas.sort(key=lambda c: (c.y, c.x))
    return Colocacion(colocadas, columnas * UTIL_ANCHO, filas * UTIL_ALTO,
                      columnas, filas)


# --- Dibujo ----------------------------------------------------------------------

def _linea_de_hilo(c: Colocada, largo_max: float = 30.0):
    """Extremos de la linea de hilo: por el punto interior, en la direccion
    del hilo, sin salirse de la pieza (80 % del tramo interior)."""
    ang = math.radians(c.hilo)
    d = np.array([math.sin(ang), math.cos(ang)])     # 0 grados = vertical
    pts = np.array([c.contorno.point(t) for t in np.linspace(0, 1, 600)])
    poligono = Poligono(np.column_stack([pts.real, pts.imag]))
    centro = np.array(c.interior)
    extremos = []
    for signo in (1, -1):
        paso, recorrido = 0.25, 0.0
        while recorrido < largo_max / 2 and poligono.contains_point(
                centro + signo * (recorrido + paso) * d):
            recorrido += paso
        extremos.append(centro + signo * recorrido * 0.8 * d)
    return extremos[0], extremos[1]


def _flecha(punta, cola, tam=0.6):
    """Las dos rayitas de la punta de flecha en `punta`."""
    v = punta - cola
    n = np.linalg.norm(v)
    if n == 0:
        return ""
    v = v / n
    perp = np.array([-v[1], v[0]])
    a = punta - tam * v + tam * 0.5 * perp
    b = punta - tam * v - tam * 0.5 * perp
    return (f"M {a[0]:.3f},{a[1]:.3f} L {punta[0]:.3f},{punta[1]:.3f} "
            f"L {b[0]:.3f},{b[1]:.3f}")


def a_svg(colocacion: Colocacion) -> str:
    """La colocacion como SVG en cm (sin cuadricula: esa la pone la
    paginacion)."""
    w, h = colocacion.ancho, colocacion.alto
    partes = [
        '<?xml version="1.0" encoding="utf-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w:.3f}cm" '
        f'height="{h:.3f}cm" viewBox="0 0 {w:.3f} {h:.3f}">',
        '<g fill="none" stroke="#333333" stroke-width="0.08">']
    for c in colocacion.piezas:
        partes.append(f'<path d="{c.contorno.d()}"/>')
    partes.append('</g><g fill="none" stroke="#333333" stroke-width="0.05">')
    for c in colocacion.piezas:
        a, b = _linea_de_hilo(c)
        partes.append(f'<path d="M {a[0]:.3f},{a[1]:.3f} L {b[0]:.3f},{b[1]:.3f} '
                      f'{_flecha(a, b)} {_flecha(b, a)}"/>')
    partes.append('</g><g font-family="Figtree, Arial, sans-serif" '
                  'fill="#333333" text-anchor="middle">')
    for c in colocacion.piezas:
        x, y = c.interior
        # El texto, al lado de la linea de hilo si es vertical; encima si no
        if c.hilo % 180 == 0:
            tx, ty = x + 0.4, y - 0.3
            anchor = ' text-anchor="start"'
        else:
            # Las dos lineas de texto por encima de la linea de hilo
            tx, ty = x, y - 0.5 - TEXTO_ROTULO * 1.1
            anchor = ""
        partes.append(
            f'<text x="{tx:.3f}" y="{ty:.3f}" font-size="{TEXTO_NOMBRE}"'
            f' font-weight="600"{anchor}>{c.grupo.pieza.nombre}</text>')
        partes.append(
            f'<text x="{tx:.3f}" y="{ty + TEXTO_NOMBRE * 1.1:.3f}" '
            f'font-size="{TEXTO_ROTULO}"{anchor}>{c.grupo.rotulo}</text>')
    partes.append("</g></svg>")
    return "\n".join(partes)


def folios_con_piezas(colocacion: Colocacion) -> set:
    """(fila, columna) de los folios que toca alguna pieza (por su caja)."""
    tocados = set()
    for c in colocacion.piezas:
        x0, y0, x1, y1 = c.caja
        for fila in range(int(y0 // UTIL_ALTO), int(y1 // UTIL_ALTO) + 1):
            for col in range(int(x0 // UTIL_ANCHO), int(x1 // UTIL_ANCHO) + 1):
                tocados.add((fila, col))
    return tocados


if __name__ == "__main__":
    import sys
    for carpeta in map(Path, sys.argv[1:]):
        col = colocar(pp.piezas_de_carpeta(carpeta))
        destino = carpeta / f"{carpeta.name}_colocado.svg"
        destino.write_text(a_svg(col), encoding="utf-8")
        print(f"{carpeta.name}: {col.columnas} x {col.filas} folios "
              f"({len(folios_con_piezas(col))} con piezas) -> {destino.name}")
