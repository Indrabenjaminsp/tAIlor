"""Traducciones a lenguaje de costurera para la interfaz.

Solo los usa la interfaz: no modifican el catalogo, los prompts ni el sistema.

- Nombres de prenda: los tipos de `data/catalogo/curado.yaml`; las
  combinaciones automaticas (`auto:...`) se nombran con sus piezas
  (`data/catalogo/piezas.yaml`).
- Detalles (chips): solo los campos curados de la camiseta (7) y el pantalon
  (5). Cada valor numerico se pasa a palabras con el punto de referencia MAS
  CERCANO de los que ya escribe la descripcion del campo en `curado.yaml`
  (p. ej. holgura 1.15 = holgada). No hay umbrales nuevos: solo esos puntos
  y, si la descripcion no lo dice, el extremo del rango de GarmentCode (el
  escote minimo, 0.3: sin el, la tarjeta decia "normal").
  `None` (valor por defecto) no se ensena; un campo o valor sin traduccion se
  omite sin romper.
- Formas de escote: leidas de `external/GarmentCode/assets/garment_programs/
  collars.py` (pico = una recta; cuadrado y trapecio = lados rectos y fondo
  plano; redondo = arco de circulo). Las tres curvas sin nombre de costura
  (Curvy, CircleArc, Bezier2) se dicen "curvo".
- Paneles del patron: los de la camiseta, vistos en su `specification.json`.
"""

import sys
from pathlib import Path

RAIZ_REPO = Path(__file__).resolve().parent.parent
if str(RAIZ_REPO / "src") not in sys.path:
    sys.path.insert(0, str(RAIZ_REPO / "src"))

from generar_esquema import AUTO, prenda_de_meta  # noqa: E402

# --- Prendas -----------------------------------------------------------------

PRENDAS = {
    "camiseta": "Camiseta",
    "top_entallado": "Top entallado",
    "pantalon": "Pantalón",
    "falda_tubo": "Falda tubo",
    "falda_vuelo": "Falda de vuelo",
    "falda_vuelo_asimetrica": "Falda de vuelo asimétrica",
    "falda_paneles": "Falda de paneles",
    "falda_fruncida": "Falda fruncida",
    "falda_sirena": "Falda sirena",
    "falda_volantes": "Falda de volantes",
    "vestido_vuelo": "Vestido de vuelo",
    "mono": "Mono",
}

# Nombres cortos de las piezas (de las descripciones de piezas.yaml)
PIEZAS = {
    "upper": {"FittedShirt": "cuerpo entallado", "Shirt": "cuerpo suelto"},
    "bottom": {
        "SkirtCircle": "falda de vuelo",
        "AsymmSkirtCircle": "falda de vuelo asimétrica",
        "GodetSkirt": "falda sirena",
        "Pants": "pantalón",
        "Skirt2": "falda fruncida",
        "SkirtManyPanels": "falda de paneles",
        "PencilSkirt": "falda tubo",
        "SkirtLevels": "falda de volantes",
    },
    "wb": {"StraightWB": "cinturilla recta", "FittedWB": "cinturilla entallada"},
}


def nombre_prenda(prenda_detectada: dict):
    """`{upper, bottom, wb}` (lo que elige E1) -> nombre para la tarjeta, o
    None si no hay prenda o alguna pieza no tiene traduccion."""
    if not prenda_detectada:
        return None
    prenda = prenda_de_meta(prenda_detectada)
    if not prenda.startswith(AUTO):
        return PRENDAS.get(prenda)
    partes = []
    for parte in ("upper", "bottom", "wb"):
        pieza = prenda_detectada.get(parte)
        if pieza is None:
            continue
        nombre = PIEZAS[parte].get(pieza)
        if nombre is None:
            return None
        partes.append(nombre)
    if not partes:
        return None
    if len(partes) == 1:
        texto = partes[0]
    else:
        texto = ", ".join(partes[:-1]) + " y " + partes[-1]
    return texto[0].upper() + texto[1:]


# --- Detalles (chips) --------------------------------------------------------
# Puntos de referencia copiados de las descripciones de curado.yaml. Un rango
# ("0.7 a 0.85 es estrecho") se escribe como sus dos extremos.

NUMERICOS = {
    "camiseta": {
        "largo_cuerpo": [
            (0.5, "Largo bajo el pecho"),
            (0.73, "Largo a la cintura"),
            (1.0, "Largo un poco por debajo de la cintura"),
            (1.2, "Largo a la cadera alta"),
            (1.5, "Largo por debajo de la cadera"),
            (1.7, "Largo a medio muslo"),
            (2.2, "Largo cerca de la rodilla"),
            (3.5, "Largo hasta el tobillo"),
        ],
        "holgura": [
            (1.0, "Ajustada al cuerpo"),
            (1.05, "Ajuste normal"),
            (1.15, "Holgada"),
            (1.3, "Muy oversize"),
        ],
        "largo_manga": [
            (0.15, "Manga muy corta"),
            (0.3, "Manga corta"),
            (0.6, "Manga hasta el codo"),
            (1.0, "Manga larga"),
            (1.15, "Manga larga, pasada la muñeca"),
        ],
        "profundidad_escote": [
            # 0.3 es el minimo de GarmentCode (collar.fc_depth). Sin este punto
            # caia en el de 0.4 y la tarjeta decia "normal" (2026-11-22).
            # Es el tope, no un cuello cerrado (el minimo de la camiseta
            # ya resulta pronunciado).
            (0.3, "Escote lo más cerrado posible"),
            (0.4, "Escote de profundidad normal"),
            (0.6, "Escote bajo"),
            (0.65, "Escote hasta la línea del pecho"),
            (1.0, "Escote muy pronunciado"),
        ],
    },
    "pantalon": {
        "largo_pantalon": [
            (0.2, "Muy corto, al muslo"),
            (0.3, "Corto, por encima de la rodilla"),
            (0.45, "Bermuda, a la rodilla"),
            (0.65, "Pirata, a media pantorrilla"),
            (0.8, "Tobillero"),
            (0.9, "Largo, hasta el tobillo"),
        ],
        "ancho_pernera": [
            (1.0, "Pernera normal"),
            (1.25, "Pernera ancha"),
            (1.5, "Pernera muy ancha"),
        ],
        "vuelo_bajo": [
            (0.5, "Bajo pitillo"),
            (0.7, "Bajo estrecho"),
            (0.85, "Bajo estrecho"),
            (1.0, "Bajo recto"),
            (1.1, "Bajo de campana"),
            (1.2, "Bajo de campana"),
        ],
        "tiro": [
            (0.5, "Tiro bajo, a la cadera"),
            (0.8, "Tiro normal, a la cintura"),
            (1.0, "Talle alto"),
        ],
    },
}

FORMAS_ESCOTE = {
    "CircleNeckHalf": "redondo",
    "VNeckHalf": "en pico",
    "SquareNeckHalf": "cuadrado",
    "TrapezoidNeckHalf": "trapecio",
    "CurvyNeckHalf": "curvo",
    "CircleArcNeckHalf": "curvo",
    "Bezier2NeckHalf": "curvo",
}

OPCIONES = {
    "camiseta": {
        "escote": {k: f"Escote {v}" for k, v in FORMAS_ESCOTE.items()},
        "escote_trasero": {k: f"Espalda con escote {v}"
                           for k, v in FORMAS_ESCOTE.items()},
        "sin_mangas": {True: "Sin mangas"},   # False: con mangas, no se dice
    },
    "pantalon": {
        "remate_bajo": {
            "CuffBand": "Puño recto en el bajo",
            "CuffSkirt": "Volante en el bajo",
            "CuffBandSkirt": "Tira con volante en el bajo",
        },
    },
}

# Orden de los chips: como en el diseno de la interfaz (mangas,
# holgura, largo, escote); el pantalon, en el orden de curado.yaml
ORDEN = {
    "camiseta": ["sin_mangas", "largo_manga", "holgura", "largo_cuerpo",
                 "escote", "profundidad_escote", "escote_trasero"],
    "pantalon": ["largo_pantalon", "ancho_pernera", "vuelo_bajo", "tiro",
                 "remate_bajo"],
}


def palabra(prenda: str, campo: str, valor):
    """Un valor de un campo curado -> texto del chip, o None si no se ensena."""
    if valor is None:
        return None
    opciones = OPCIONES.get(prenda, {}).get(campo)
    if opciones is not None:
        return opciones.get(valor) if isinstance(valor, (str, bool)) else None
    puntos = NUMERICOS.get(prenda, {}).get(campo)
    if puntos is None or isinstance(valor, bool) \
            or not isinstance(valor, (int, float)):
        return None
    return min(puntos, key=lambda p: abs(p[0] - valor))[1]


def detalles(prenda_detectada: dict, parametros: dict) -> list:
    """Los chips de la tarjeta. Solo camiseta y pantalon; el resto, []."""
    if not prenda_detectada or not parametros:
        return []
    prenda = prenda_de_meta(prenda_detectada)
    if prenda not in ORDEN:
        return []
    chips = []
    for campo in ORDEN[prenda]:
        valor = parametros.get(campo)
        if (prenda == "camiseta" and campo == "largo_manga"
                and parametros.get("sin_mangas") is True):
            continue   # sin mangas: el largo de manga se ignora (curado.yaml)
        texto = palabra(prenda, campo, valor)
        if texto and texto not in chips:
            chips.append(texto)
    return chips


# --- Piezas del patron -------------------------------------------------------

PANELES = {
    "ftorso": "delantero",
    "btorso": "espalda",
    "sleeve_f": "manga",
    "sleeve_b": "manga",
}


def nombres_piezas(paneles: list):
    """Paneles de `specification.json` (`left_ftorso`...) -> nombres sin
    repetir, en orden; None si alguno no se conoce (la linea se omite)."""
    if not paneles:
        return None
    nombres = []
    for panel in paneles:
        base = panel.removeprefix("left_").removeprefix("right_")
        nombre = PANELES.get(base)
        if nombre is None:
            return None
        if nombre not in nombres:
            nombres.append(nombre)
    orden = ["delantero", "espalda", "manga"]
    return sorted(nombres, key=orden.index)


# --- Cuando no se puede generar ---------------
# Textos amables, sin nada tecnico.

PRENDAS_POSIBLES = [
    "Camiseta", "Top entallado", "Pantalón",
    "Faldas: tubo, de vuelo, de vuelo asimétrica, de paneles, fruncida, "
    "sirena y de volantes",
    "Vestido de vuelo", "Mono",
]

MENSAJES = {
    # 1. La descripcion no es una prenda que se pueda hacer
    "no_soportada": {
        "titulo": "Esa prenda todavía no sé hacerla",
        "mensaje": "Lo que me pides aún no está en mi costurero. "
                   "Esto sí puedo dibujarlo:",
        "lista": PRENDAS_POSIBLES,
        "prefijo": "Prueba con",
        "sugerencia": "Una falda de vuelo hasta la rodilla",
    },
    # 2. El patron se cruza consigo mismo (no se ensena). El sistema ya
    # reintenta una vez (clasificar_autointerseccion): esto sale si tras el
    # reintento se sigue cruzando, o si el reintento ya se habia gastado.
    # El titulo no culpa a ningun campo: el sistema no dice cual fue.
    "autointerseccion": {
        "titulo": "Así las piezas se cruzarían",
        "mensaje": "Lo he intentado ajustar, pero las piezas del patrón se "
                   "seguirían solapando y no se podrían coser. Prueba a "
                   "pedirla un poco menos holgada o con la manga más corta.",
        "prefijo": "Por ejemplo",
        "sugerencia": "Una camiseta holgada de manga larga",
    },
    # 2b. Lo mismo, pero sin reintento (ya gastado en otra cosa)
    "autointerseccion_sin_reintento": {
        "titulo": "Así las piezas se cruzarían",
        "mensaje": "Las piezas del patrón se solaparían y no se podrían "
                   "coser. Prueba a pedirla un poco menos holgada o con la "
                   "manga más corta.",
        "prefijo": "Por ejemplo",
        "sugerencia": "Una camiseta holgada de manga larga",
    },
    # 3. Piezas que no se pueden combinar
    "combinacion": {
        "titulo": "Esa combinación de piezas no se puede coser",
        "mensaje": "Hay piezas que no encajan juntas: por ejemplo, una falda "
                   "de vuelo necesita una cinturilla que la sujete. Prueba a "
                   "contármela de otra forma.",
        "prefijo": "Prueba con",
        "sugerencia": "Una falda de vuelo hasta la rodilla",
    },
    # 4. Red, saturacion o clave
    "api": {
        "titulo": "No consigo hablar con el modelo",
        "mensaje": "Ahora mismo no me llega su respuesta. Revisa la conexión "
                   "o usa el modo simulado.",
    },
    # 5. Respuesta que no valida tras el reintento
    "no_entendida": {
        "titulo": "No he conseguido entender la descripción",
        "mensaje": "Cuéntamela con otras palabras: qué prenda es y, si "
                   "quieres, el largo, la holgura, las mangas o el escote.",
        "prefijo": "Por ejemplo",
        "sugerencia": "Una camiseta holgada de manga larga con escote en pico",
    },
    # Modo real sin clave en .env: el servidor lo dice antes de llamar
    "sin_clave": {
        "titulo": "El modo real no está preparado",
        "mensaje": "Falta la clave del modelo en este ordenador. Mientras "
                   "tanto, puedes usar el modo simulado.",
    },
    # La persona elegida ya no existe
    "cuerpo_no_existe": {
        "titulo": "No encuentro esas medidas",
        "mensaje": "Puede que se hayan borrado. Elige otra persona en el "
                   "panel o el cuerpo medio.",
    },
    # 6. Otras paradas del sistema
    "parada": {
        "titulo": "Algo ha fallado por mi parte",
        "mensaje": "Prueba otra vez o con otra descripción.",
    },
}
