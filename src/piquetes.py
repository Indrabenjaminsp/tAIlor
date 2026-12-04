"""Piquetes numerados entre bordes que se cosen.

Un piquete es una marca en el borde de una pieza que dice con que borde de
otra pieza se cose y donde deben coincidir. Salen de la lista `stitches` del
`specification.json` de PyGarment: cada costura es un par de bordes
({panel, edge}), y el borde `edge` de un panel es el tramo `edge` de su
contorno (`VisPattern._draw_a_panel` dibuja un tramo por borde, en orden).

Reglas (2026-11-18):

  - un piquete por borde cosido, en su punto medio segun su longitud: si un
    lado frunce (la falda fruncida a la cinturilla), el punto medio sigue
    coincidiendo con el frunce repartido por igual, y no importa en que
    sentido recorra PyGarment cada borde;
  - el mismo numero en los dos lados de la costura;
  - las pinzas (un panel cosido consigo mismo) no llevan numero: la V ya se
    ve en el contorno;
  - como cada forma se imprime una sola vez (izquierda y derecha juntas), los
    bordes de las piezas que no se imprimen se llevan a su borde
    correspondiente en la pieza impresa. Los bordes que quedan unidos, directa
    o indirectamente, comparten numero: asi el lado izquierdo y el derecho de
    una costura simetrica llevan el mismo numero, y una cinturilla trasera de
    una pieza cosida a las dos mitades del pantalon lleva ese numero en sus
    dos bordes.

Lo que se guarda en cada grupo es (numero, tramo, t): el tramo de la pieza
impresa y el parametro del piquete en el (su punto medio, salvo en la falda
de paneles; ver `_a_impresa`). Como girar y mover un contorno no
cambia el orden de sus tramos, la colocacion calcula el punto en la pieza ya
colocada (colocar_patron).
"""

import json
from pathlib import Path

import numpy as np
from svgpathtools import Line

# Distancia maxima (cm) para dar por correspondientes dos bordes de piezas
# iguales o en espejo (sus puntos medios, con las piezas superpuestas)
TOLERANCIA_BORDE = 0.5


def punto_medio(tramo) -> float:
    """Parametro t del punto medio del tramo segun su longitud."""
    if isinstance(tramo, Line):
        return 0.5
    try:
        return float(tramo.ilength(tramo.length() / 2))
    except Exception:           # tramo degenerado: el punto medio en t
        return 0.5


def _xy(z: complex) -> np.ndarray:
    return np.array([z.real, z.imag])


def _a_impresa(grupo, pieza, borde: int):
    """Donde cae en la pieza impresa del grupo el piquete del `borde` de
    `pieza` (una del mismo grupo): (tramo, t), o None si no se encuentra.

    Lo normal es que el borde coincida con un borde entero de la impresa y
    el piquete vaya a su punto medio. Si no (la falda de paneles: el panel que
    queda entre la cinturilla delantera y la trasera tiene la cintura partida
    en dos bordes), va al punto del contorno mas cercano."""
    impresa = grupo.pieza
    if pieza is impresa:
        return borde, punto_medio(impresa.contorno[borde])
    x0, x1, y0, _ = pieza.contorno.bbox()
    m = _xy(pieza.contorno[borde].point(punto_medio(pieza.contorno[borde])))
    if pieza.interno in grupo.en_espejo:
        m = np.array([x1 - m[0], m[1] - y0])
    else:
        m = np.array([m[0] - x0, m[1] - y0])
    px0, _, py0, _ = impresa.contorno.bbox()
    m = m + (px0, py0)
    medios = [punto_medio(t) for t in impresa.contorno]
    distancias = np.array([np.linalg.norm(_xy(tr.point(t)) - m)
                           for tr, t in zip(impresa.contorno, medios)])
    j = int(np.argmin(distancias))
    if distancias[j] <= TOLERANCIA_BORDE:
        return j, medios[j]
    # Punto mas cercano del contorno (muestreado cada ~1 mm)
    mejor = None
    for j, tramo in enumerate(impresa.contorno):
        ts = np.linspace(0, 1, max(20, int(tramo.length() * 10)))
        pts = np.array([_xy(tramo.point(t)) for t in ts])
        d = np.linalg.norm(pts - m, axis=1)
        k = int(np.argmin(d))
        if mejor is None or d[k] < mejor[0]:
            mejor = (d[k], j, float(ts[k]))
    if mejor[0] > TOLERANCIA_BORDE:
        return None
    return mejor[1], round(mejor[2], 4)


def calcular(grupos: list, costuras: list) -> dict:
    """Los piquetes de cada grupo: {indice del grupo: [(numero, tramo, t)]}.

    `costuras` es la lista `stitches` del `specification.json`."""
    donde = {}                  # panel -> (indice del grupo, pieza)
    for i, g in enumerate(grupos):
        for p in g.piezas:
            donde[p.interno] = (i, p)

    # Union de sitios (grupo, tramo, t) de las piezas impresas (union-find)
    padre = {}

    def raiz(a):
        padre.setdefault(a, a)
        while padre[a] != a:
            padre[a] = padre[padre[a]]
            a = padre[a]
        return a

    for costura in costuras:
        if len(costura) != 2:
            continue
        a, b = costura
        if a["panel"] == b["panel"]:
            continue                            # pinza
        extremos = []
        for lado in (a, b):
            if lado["panel"] not in donde:
                break
            i, pieza = donde[lado["panel"]]
            sitio = _a_impresa(grupos[i], pieza, lado["edge"])
            if sitio is None:
                break
            extremos.append((i, *sitio))
        if len(extremos) != 2:
            continue                            # no se puede situar: sin marca
        padre[raiz(extremos[0])] = raiz(extremos[1])

    componentes = {}
    for borde in list(padre):
        componentes.setdefault(raiz(borde), []).append(borde)
    # Numeros en el orden de las piezas y de sus bordes
    ordenados = sorted((sorted(c) for c in componentes.values()),
                       key=lambda c: c[0])
    salida = {}
    for numero, componente in enumerate(ordenados, start=1):
        for i, tramo, t in componente:
            salida.setdefault(i, []).append((numero, tramo, t))
    return salida


def anadir(grupos: list, especificacion: Path) -> list:
    """Pone en cada grupo sus piquetes (`grupo.piquetes`) y devuelve los
    grupos."""
    datos = json.loads(Path(especificacion).read_text(encoding="utf-8"))
    costuras = datos.get("pattern", {}).get("stitches", [])
    por_grupo = calcular(grupos, costuras)
    for i, g in enumerate(grupos):
        g.piquetes = sorted(por_grupo.get(i, []))
    return grupos
