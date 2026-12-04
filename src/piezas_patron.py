"""Las piezas de un patron, con nombre y agrupadas.

A partir del `specification.json` que PyGarment guarda en cada pasada:

  - cada pieza (panel) con su contorno en cm, dibujado por el propio
    PyGarment (`VisPattern._draw_a_panel`, sin la colocacion 3D);
  - su nombre en castellano, traducido por partes del nombre interno
    (`left_ftorso` -> "Delantero"); si no se reconoce, "Pieza N", nunca el
    nombre tecnico;
  - su linea de hilo (angulo en grados respecto a la vertical de la pieza);
  - y los grupos de piezas iguales o en espejo, para imprimir cada forma una
    sola vez con su rotulo de corte ("Cortar 2 en espejo"). Solo se agrupan
    piezas del MISMO PAPEL (mismo nombre sin el lado: izquierda y derecha,
    los paneles de una falda de paneles, las cunas delanteras); delantera y
    trasera, o volante 1 y volante 2, nunca, aunque tengan la misma forma:
    se cosen a piezas distintas y llevaran piquetes distintos. Dentro del
    mismo papel, la forma se comprueba geometricamente (igual o en espejo).

Linea de hilo (comprobado en los datos: GarmentCode no
gira cuerpos, pantalones ni faldas, asi que su vertical es la del cuerpo):
  - por defecto, vertical (paralela al centro delantero o trasero), tambien
    en volantes (lo mas citado para faldas fruncidas; el bies, que da mas
    caida, queda como alternativa) y en las cunas de la falda sirena;
  - mangas: a lo largo del brazo, horizontal en la pieza (deducido: la manga
    esta girada la postura del brazo, ~45 grados, y su lado largo coincide
    con el largo de brazo);
  - cinturillas y punos (tiras): a lo largo de la tira.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import motor_pygarment  # noqa: F401  (ruta del submodulo y DLL de cairo)
from pygarment.pattern.wrappers import VisPattern

# Distancia maxima (cm) entre contornos para considerarlos la misma forma
TOLERANCIA = 0.1
MUESTRAS = 400


@dataclass
class Pieza:
    interno: str            # nombre de GarmentCode (left_ftorso)
    nombre: str             # en castellano (Delantero)
    contorno: object        # svgpathtools.Path en cm, coordenadas SVG
    hilo: float             # grados respecto a la vertical de la pieza
    papel: str = ""         # lo que se agrupa: el nombre, o el interno sin lado

    @property
    def caja(self):
        """(ancho, alto) en cm."""
        x0, x1, y0, y1 = self.contorno.bbox()
        return x1 - x0, y1 - y0


@dataclass
class Grupo:
    piezas: list            # la primera es la que se imprime
    en_espejo: list = field(default_factory=list)   # internos en espejo
    piquetes: list = field(default_factory=list)    # [(numero, tramo, t)]

    @property
    def pieza(self) -> Pieza:
        return self.piezas[0]

    @property
    def cortar(self) -> int:
        return len(self.piezas)

    @property
    def rotulo(self) -> str:
        """Lo que se escribe en la pieza para cortar."""
        n, espejo = len(self.piezas), len(self.en_espejo)
        if espejo == 0:
            return f"Cortar {n}"
        if n == 2:
            return "Cortar 2 en espejo"
        return f"Cortar {n} ({n - espejo} + {espejo} en espejo)"


# --- Nombres -------------------------------------------------------------------

# (expresion sobre el nombre sin lado, nombre). El orden importa: lo mas
# concreto primero. {n} es el numero de pieza dentro de su tipo (empieza en 1).
_NOMBRES = [
    (r"^ftorso$", "Delantero"),
    (r"^btorso$", "Espalda"),
    (r"^sleeve_f$", "Manga, mitad delantera"),
    (r"^sleeve_b$", "Manga, mitad trasera"),
    (r"cuff.*_f|cuff_front", "Puño, mitad delantera"),
    (r"cuff.*_b|cuff_back", "Puño, mitad trasera"),
    (r"cuff", "Puño"),
    (r"^pant_f$", "Pantalón delantero"),
    (r"^pant_b$", "Pantalón trasero"),
    (r"^wb_front$", "Cinturilla delantera"),
    (r"^wb_back$", "Cinturilla trasera"),
    (r"^wb", "Cinturilla"),
    (r"^ins_skirt_front_\d+$", "Cuña delantera"),
    (r"^ins_skirt_back_\d+$", "Cuña trasera"),
    (r"^skirt_panel_\d+$", "Panel de falda"),
    (r"^skirt_front_(\d+)$", "Volante delantero {n}"),
    (r"^skirt_back_(\d+)$", "Volante trasero {n}"),
    (r"^skirt_front$", "Falda delantera"),
    (r"^skirt_back$", "Falda trasera"),
    (r"hood", "Capucha"),
    (r"lapel|collar", "Cuello"),
]

_LADO = re.compile(r"^(left|right)_|_(l|r)$")


def _sin_lado(interno: str) -> str:
    return _LADO.sub("", interno)


def _lado(interno: str):
    m = _LADO.search(interno)
    if not m:
        return None
    return "izquierdo" if (m.group(1) == "left" or m.group(2) == "l") else "derecho"


def nombre_pieza(interno: str):
    """Nombre en castellano, o None si no se reconoce."""
    base = _sin_lado(interno)
    for patron, nombre in _NOMBRES:
        m = re.search(patron, base)
        if m:
            numero = int(m.group(1)) + 1 if m.groups() and m.group(1) else None
            return nombre.format(n=numero) if numero else nombre
    return None


def hilo_de(interno: str, ancho: float, alto: float) -> float:
    """Angulo de la linea de hilo (0 = vertical de la pieza, 90 = horizontal)."""
    base = _sin_lado(interno)
    if base.startswith("wb") or "cuff" in base:
        return 0.0 if alto >= ancho else 90.0     # a lo largo de la tira
    if "sleeve" in base:
        return 90.0                               # a lo largo del brazo
    return 0.0


# --- Piezas ----------------------------------------------------------------------

def cargar_piezas(especificacion: Path) -> list:
    """Las piezas de un `specification.json`, en el orden de PyGarment."""
    vp = VisPattern(str(especificacion))
    piezas, desconocidas = [], 0
    for interno in vp.panel_order():
        if interno is None:
            continue
        contorno, _, _ = vp._draw_a_panel(interno, apply_transform=False,
                                          fill=False)
        x0, x1, y0, y1 = contorno.bbox()
        nombre = nombre_pieza(interno)
        papel = nombre
        if nombre is None:
            desconocidas += 1
            nombre = f"Pieza {desconocidas}"
            papel = _sin_lado(interno)
        piezas.append(Pieza(interno, nombre, contorno,
                            hilo_de(interno, x1 - x0, y1 - y0), papel))
    return piezas


def _muestras(contorno, espejo: bool = False) -> np.ndarray:
    """Puntos del contorno, con la esquina de su caja en el origen."""
    pts = np.array([contorno.point(t) for t in
                    np.linspace(0, 1, MUESTRAS, endpoint=False)])
    xy = np.column_stack([pts.real, pts.imag])
    if espejo:
        xy[:, 0] = -xy[:, 0]
    return xy - xy.min(axis=0)


def _misma_forma(a: np.ndarray, b: np.ndarray) -> bool:
    """Las dos nubes de puntos describen el mismo contorno (en ambos
    sentidos: cada punto de una cerca de la otra)."""
    if np.abs(a.max(axis=0) - b.max(axis=0)).max() > TOLERANCIA * 5:
        return False
    da, _ = cKDTree(b).query(a)
    db, _ = cKDTree(a).query(b)
    # Muestras por parametro, no por longitud: el paso entre puntos puede
    # ser mayor que la tolerancia; se compara con el paso tipico.
    paso = np.median(np.linalg.norm(np.diff(a, axis=0), axis=1))
    return max(da.max(), db.max()) <= TOLERANCIA + paso


def agrupar(piezas: list) -> list:
    """Grupos de piezas con la misma forma, o en espejo. Cada pieza esta en
    un solo grupo; los grupos salen en el orden de su primera pieza."""
    grupos, usadas = [], set()
    muestras = {p.interno: _muestras(p.contorno) for p in piezas}
    for i, p in enumerate(piezas):
        if p.interno in usadas:
            continue
        grupo = Grupo([p])
        usadas.add(p.interno)
        espejo_de_p = _muestras(p.contorno, espejo=True)
        for q in piezas[i + 1:]:
            if q.interno in usadas or q.papel != p.papel:
                continue
            if _misma_forma(muestras[p.interno], muestras[q.interno]):
                grupo.piezas.append(q)
            elif _misma_forma(espejo_de_p, muestras[q.interno]):
                grupo.piezas.append(q)
                grupo.en_espejo.append(q.interno)
            else:
                continue
            usadas.add(q.interno)
        grupos.append(grupo)
    _distinguir_lados(grupos)
    return grupos


def _distinguir_lados(grupos: list) -> None:
    """Si un papel queda en varios grupos (izquierda y derecha con formas
    distintas), se dice el lado en el nombre para no confundirlas."""
    por_papel = {}
    for g in grupos:
        por_papel.setdefault(g.pieza.papel, []).append(g)
    for lista in por_papel.values():
        if len(lista) < 2:
            continue
        for g in lista:
            lado = _lado(g.pieza.interno)
            if lado and len(g.piezas) == 1:
                g.pieza.nombre = f"{g.pieza.nombre} (lado {lado})"


def piezas_de_carpeta(carpeta: Path) -> list:
    """Los grupos de piezas del patron guardado en `carpeta`, con sus
    piquetes."""
    import piquetes
    carpeta = Path(carpeta)
    especificacion = carpeta / f"{carpeta.name}_specification.json"
    return piquetes.anadir(agrupar(cargar_piezas(especificacion)), especificacion)


def resumen(grupos: list) -> list:
    """Una linea por grupo: nombre, rotulo y caja (para revisar a mano)."""
    return [f"{g.pieza.nombre} · {g.rotulo} · {g.pieza.caja[0]:.0f}×"
            f"{g.pieza.caja[1]:.0f} cm · hilo {g.pieza.hilo:.0f}°"
            f" · ({', '.join(p.interno for p in g.piezas)})" for g in grupos]


if __name__ == "__main__":
    import sys
    for carpeta in sys.argv[1:]:
        print(Path(carpeta).name)
        for linea in resumen(piezas_de_carpeta(Path(carpeta))):
            print("  " + linea)
