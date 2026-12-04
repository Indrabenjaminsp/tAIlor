"""Perfiles de cuerpo con nombre.

Cada persona es un YAML en `data/cuerpos/` (fuera de git: son datos
personales) con la misma forma que los cuerpos de GarmentCode, que solo leen
la clave `body:` (`pygarment/garmentcode/params.py`), mas su nombre:

    nombre: Lucia
    body:
      arm_length: 55.0
      ...            # las 26 medidas, ninguna se deduce de las demas

Antes de guardar un perfil se valida (2026-11-13, opciones A y B):

  - estan las 26, son numeros positivos y los angulos estan entre 0 y 90;
  - AVISO (no bloquea, se guarda si se confirma): una medida en cm por debajo
    de la mitad o por encima del doble del cuerpo medio. Ese margen es un
    criterio propio, no sale de ninguna fuente;
    sirve para cazar errores de tecleo o de unidades;
  - con ese cuerpo, la camiseta base y el pantalon base se generan sin
    errores de GarmentCode ni autointerseccion. Cada uno en un proceso aparte
    con limite de tiempo: con medidas absurdas PyGarment puede quedarse
    calculando sin fin (un muslo de 5 cm: mas de 60 s, comprobado).

Las definiciones salen de `external/GarmentCode/docs/Body Measurements
GarmentCode.pdf` (traducidas), revisadas una a una el 2026-11-21.
Lo que no sale del PDF: la pista del tiro, que la nuca es la vertebra que
sobresale y los avisos de los angulos ("deja el valor por defecto que se
indica"). Numeradas en el orden de ese documento: el
maniqui de la interfaz usa estos numeros.

El formulario de la interfaz no pide exactamente las 26: pide el
tiro en lugar de "de cadera a entrepierna" y no pide la postura del brazo.
`CAMPOS`, `del_formulario` y `al_formulario` hacen la conversion; el perfil
guardado tiene siempre las 26.
"""

import json
import re
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

import yaml

from generar_esquema import CAMISETA, diseno_base
from motor_pygarment import CUERPO_NEUTRO_YAML, RAIZ_REPO, generar_patron

CARPETA = RAIZ_REPO / "data" / "cuerpos"

# (clave de GarmentCode, grupo, nombre, unidad, explicacion)
MEDIDAS = [
    # --- Contornos ---
    ("waist", "Contornos", "Cintura", "cm",
     "Contorno de la cintura, en la parte más estrecha del tronco, entre las "
     "costillas y la cadera."),
    ("bust", "Contornos", "Pecho", "cm",
     "Contorno completo del pecho (por delante y por detrás), paralelo al "
     "suelo y a la altura de la parte más saliente del pecho."),
    ("underbust", "Contornos", "Bajo pecho", "cm",
     "Contorno completo justo por debajo del pecho, paralelo al suelo."),
    ("hips", "Contornos", "Cadera", "cm",
     "Contorno completo de la cadera, paralelo al suelo y a la altura de la "
     "parte más saliente de los glúteos."),
    ("leg_circ", "Contornos", "Muslo", "cm",
     "Contorno de la parte más ancha de un muslo."),
    ("wrist", "Contornos", "Muñeca", "cm",
     "Contorno de la parte más estrecha del brazo, donde empieza la mano."),
    # --- Anchos de espalda ---
    ("waist_back_width", "Anchos de espalda", "Espalda a la cintura", "cm",
     "La parte de atrás del contorno de cintura: de costado a costado, "
     "medida por la espalda. El costado es la línea vertical que divide el "
     "cuerpo en delante y detrás."),
    ("back_width", "Anchos de espalda", "Espalda al pecho", "cm",
     "Como la anterior, a la altura del pecho: de costado a costado por la "
     "espalda."),
    ("hip_back_width", "Anchos de espalda", "Espalda a la cadera", "cm",
     "Como la anterior, a la altura de la cadera: de costado a costado por "
     "detrás."),
    # --- Distancias ---
    ("neck_w", "Distancias", "Ancho de cuello", "cm",
     "Ancho aproximado de la base del cuello, medido por detrás de un "
     "costado del cuello al otro."),
    ("waist_line", "Distancias", "Talle de espalda", "cm",
     "De la nuca (la vértebra que sobresale en la base del cuello, por detrás) a la "
     "cintura, por la espalda y siguiendo el cuerpo."),
    ("waist_over_bust_line", "Distancias", "Talle delantero", "cm",
     "Del costado del cuello hasta la cintura, por delante, pasando por la "
     "parte más saliente del pecho y siguiendo su curva."),
    ("bust_line", "Distancias", "Altura de pecho", "cm",
     "Del hombro al pecho, siguiendo el cuerpo."),
    ("arm_length", "Distancias", "Largo de brazo", "cm",
     "Del hombro a la muñeca."),
    ("height", "Distancias", "Altura", "cm",
     "Estatura: de los pies a lo alto de la cabeza."),
    ("head_l", "Distancias", "Alto de cabeza", "cm",
     "De la nuca (la vértebra que sobresale en la base del cuello, por detrás) "
     "a lo alto de la cabeza, en línea recta."),
    ("shoulder_w", "Distancias", "Ancho de hombros", "cm",
     "De la punta de una clavícula a la punta de la otra (donde acaba el "
     "hombro)."),
    ("armscye_depth", "Distancias", "Profundidad de sisa", "cm",
     "Del hombro al fondo de la axila, medido por la espalda."),
    ("bust_points", "Distancias", "Separación de pecho", "cm",
     "Distancia entre las partes más salientes de los dos pechos."),
    ("hips_line", "Distancias", "Altura de cadera", "cm",
     "Distancia vertical de la cintura a la línea donde se mide la cadera."),
    ("bum_points", "Distancias", "Separación de glúteos", "cm",
     "Distancia entre las dos partes más salientes de los glúteos."),
    ("crotch_hip_diff", "Distancias", "De cadera a entrepierna", "cm",
     "Distancia vertical de la línea de cadera a la entrepierna."),
    ("vert_bust_line", "Distancias", "Altura de pecho en vertical", "cm",
     "Distancia vertical desde la nuca (la vértebra que sobresale en la base del cuello, por detrás) "
     "hasta la línea donde se mide el pecho."),
    # --- Angulos ---
    ("hip_inclination", "Ángulos", "Inclinación de cadera", "grados",
     "Ángulo del costado entre la cintura y la cadera: 0 es un costado "
     "completamente recto; cuanto más se abre la cadera, mayor. Si no lo "
     "sabes medir, deja el valor por defecto que se indica."),
    ("shoulder_incl", "Ángulos", "Caída de hombro", "grados",
     "Inclinación del hombro: el ángulo entre la línea que va de la base del "
     "cuello a la punta del hombro y la horizontal. Hombros caídos, más "
     "grados. Si no lo sabes medir, deja el valor por defecto que se "
     "indica."),
    ("arm_pose_angle", "Ángulos", "Postura del brazo", "grados",
     "No es una medida del cuerpo: es la postura del brazo del maniquí "
     "digital, que usa GarmentCode para colocar las mangas en 3D. No se "
     "pide en el formulario: vale siempre lo del cuerpo medio."),
]
CLAVES = [m[0] for m in MEDIDAS]
ANGULOS = {m[0] for m in MEDIDAS if m[3] == "grados"}

# --- Lo que pide el formulario ---------------------------------------
# El perfil guarda siempre las 26 de GarmentCode, pero el formulario pide dos
# de otra forma (2026-11-21):
#   - en lugar de "de cadera a entrepierna", el tiro (sentada, de la cintura
#     al asiento), que se mide mejor: crotch_hip_diff = tiro - hips_line
#     (resta exacta: las dos son distancias verticales desde la cintura);
#   - la postura del brazo no se pide: solo coloca las mangas en 3D y vale
#     siempre lo del cuerpo medio.
TIRO = "tiro"
FIJAS = ("arm_pose_angle",)
CAMPOS = [
    (TIRO, "Distancias", "Tiro", "cm",
     "Sentada en una silla dura, mide de lado de la cintura al asiento.")
    if m[0] == "crotch_hip_diff" else m
    for m in MEDIDAS if m[0] not in FIJAS
]
CLAVES_CAMPOS = [c[0] for c in CAMPOS]

# Prendas base con las que se prueba un cuerpo, y tiempo maximo de cada una
PRENDAS_DE_PRUEBA = (CAMISETA, "pantalon")
TIEMPO_MAXIMO = 30   # segundos

# Aviso: fuera de [mitad, doble] del cuerpo medio (criterio propio)
FACTOR_AVISO = 2.0

LARGO_NOMBRE = 40
_NOMBRE_VALIDO = re.compile(r"^[^\W_](?:[\w \-]*[^\W_])?$")


class PerfilInvalido(ValueError):
    """Un perfil que no se puede guardar; `errores` dice por que, en
    lenguaje de la usuaria."""

    def __init__(self, errores: list):
        super().__init__("; ".join(errores))
        self.errores = errores


class PerfilConAvisos(ValueError):
    """Medidas muy distintas del cuerpo medio: se guarda si se confirma.
    `avisos` es `{clave: texto}`."""

    def __init__(self, avisos: dict):
        super().__init__("; ".join(avisos.values()))
        self.avisos = avisos


def medidas_por_defecto() -> dict:
    """Las 26 medidas del cuerpo medio (`mean_all.yaml`)."""
    datos = yaml.safe_load(CUERPO_NEUTRO_YAML.read_text(encoding="utf-8"))
    return {k: float(datos["body"][k]) for k in CLAVES}


def al_formulario(medidas: dict) -> dict:
    """Las 26 de GarmentCode -> los campos del formulario."""
    campos = {k: medidas[k] for k in CLAVES_CAMPOS if k in medidas}
    campos[TIRO] = medidas["hips_line"] + medidas["crotch_hip_diff"]
    return campos


def campos_por_defecto() -> dict:
    """Los campos del formulario con el cuerpo medio."""
    return al_formulario(medidas_por_defecto())


def _numero(valor):
    """El valor como numero finito, o None."""
    if valor is None or isinstance(valor, bool):
        return None
    try:
        valor = float(valor)
    except (TypeError, ValueError):
        return None
    return valor if valor == valor and abs(valor) != float("inf") else None


def del_formulario(campos: dict) -> dict:
    """Los campos del formulario -> las 26 de GarmentCode. Lanza
    `PerfilInvalido` si el tiro no deja calcular de cadera a entrepierna."""
    sobran = set(campos) - set(CLAVES_CAMPOS)
    if sobran:
        raise PerfilInvalido(["Hay medidas que no se conocen: "
                              + ", ".join(sorted(sobran)) + "."])
    medio = medidas_por_defecto()
    medidas = {k: v for k, v in campos.items() if k != TIRO}
    tiro = _numero(campos.get(TIRO))
    cadera = _numero(campos.get("hips_line"))
    if campos.get(TIRO) is None:
        # Tiro en blanco: de cadera a entrepierna del cuerpo medio (si no,
        # cambiar la altura de cadera moveria la entrepierna sin pedirlo)
        medidas["crotch_hip_diff"] = medio["crotch_hip_diff"]
    elif tiro is None:
        raise PerfilInvalido(["«Tiro» tiene que ser un número."])
    elif cadera is None:
        # La altura de cadera ya da su propio error en `validar_medidas`; no
        # se anade un "falta de cadera a entrepierna" que confunde
        medidas["crotch_hip_diff"] = tiro
    else:
        if tiro <= cadera:
            raise PerfilInvalido([
                "«Tiro» tiene que ser mayor que «Altura de cadera»: el tiro "
                "va de la cintura al asiento y la altura de cadera, de la "
                "cintura a la cadera."])
        medidas["crotch_hip_diff"] = tiro - cadera
    for clave in FIJAS:
        medidas[clave] = medio[clave]
    return medidas


def avisos_formulario(campos: dict, medidas: dict) -> dict:
    """Como `avisos`, pero por campos del formulario: el tiro avisa por si
    mismo y tambien si deja de cadera a entrepierna fuera de [mitad, doble]
    del cuerpo medio."""
    medio = campos_por_defecto()
    salida = {}
    for clave, _, nombre, unidad, _ in CAMPOS:
        if unidad != "cm" or campos.get(clave) is None:    # tiro en blanco
            continue
        valor = float(campos[clave])
        if not medio[clave] / FACTOR_AVISO <= valor <= medio[clave] * FACTOR_AVISO:
            salida[clave] = (f"«{nombre}» es muy distinta de la del cuerpo "
                             f"medio ({_coma(medio[clave])} cm). ¿Seguro que "
                             f"está bien y en centímetros?")
    entrepierna = avisos(medidas).get("crotch_hip_diff")
    if entrepierna and TIRO not in salida:
        valor = medidas["crotch_hip_diff"]
        referencia = medidas_por_defecto()["crotch_hip_diff"]
        salida[TIRO] = (f"Con este tiro y esta altura de cadera, de la cadera "
                        f"a la entrepierna quedan {_coma(valor)} cm (en el "
                        f"cuerpo medio, {_coma(referencia)} cm). ¿Seguro que "
                        f"las dos están bien?")
    return salida


def _coma(valor: float) -> str:
    return f"{valor:.1f}".replace(".", ",")


def guardar_formulario(nombre: str, campos: dict, *, sobrescribir: str = None,
                       confirmar_avisos: bool = False,
                       carpeta: Path = None) -> Path:
    """`guardar` desde los campos del formulario (la interfaz)."""
    errores = validar_nombre(nombre)
    try:
        medidas = del_formulario(campos)
    except PerfilInvalido as e:
        raise PerfilInvalido(errores + e.errores)
    errores += validar_medidas(medidas)
    if errores:
        raise PerfilInvalido(errores)
    if not confirmar_avisos:
        pendientes = avisos_formulario(campos, medidas)
        if pendientes:
            raise PerfilConAvisos(pendientes)
    return guardar(nombre, medidas, sobrescribir=sobrescribir,
                   confirmar_avisos=True, carpeta=carpeta)


def fichero_de(nombre: str) -> str:
    """Nombre -> fichero: sin tildes, en minusculas, con guiones bajos."""
    sin_tildes = unicodedata.normalize("NFKD", nombre)
    sin_tildes = "".join(c for c in sin_tildes if not unicodedata.combining(c))
    base = re.sub(r"[^a-z0-9]+", "_", sin_tildes.lower()).strip("_")
    return f"{base}.yaml"


def validar_nombre(nombre: str) -> list:
    nombre = (nombre or "").strip()
    if not nombre:
        return ["Ponle un nombre a la persona."]
    if len(nombre) > LARGO_NOMBRE:
        return [f"El nombre es demasiado largo (máximo {LARGO_NOMBRE} "
                f"caracteres)."]
    if not _NOMBRE_VALIDO.match(nombre) or fichero_de(nombre) == ".yaml":
        return ["El nombre solo puede llevar letras, números, espacios y "
                "guiones."]
    if fichero_de(nombre) == CUERPO_NEUTRO_YAML.name:
        return ["Ese nombre está reservado para el cuerpo medio."]
    return []


def validar_medidas(medidas: dict) -> list:
    """Las 26, numericas, positivas; los angulos entre 0 y 90 grados."""
    errores = []
    nombres = {m[0]: m[2] for m in MEDIDAS}
    sobran = set(medidas) - set(CLAVES)
    if sobran:
        errores.append("Hay medidas que no se conocen: "
                       + ", ".join(sorted(sobran)) + ".")
    for clave in CLAVES:
        valor = medidas.get(clave)
        if valor is None or isinstance(valor, bool):
            errores.append(f"Falta la medida «{nombres[clave]}».")
            continue
        try:
            valor = float(valor)
        except (TypeError, ValueError):
            errores.append(f"«{nombres[clave]}» tiene que ser un número.")
            continue
        if valor != valor or valor in (float("inf"), float("-inf")):
            errores.append(f"«{nombres[clave]}» tiene que ser un número.")
        elif clave in ANGULOS and not 0 <= valor <= 90:
            errores.append(f"«{nombres[clave]}» tiene que estar entre 0 y "
                           f"90 grados.")
        elif clave not in ANGULOS and valor <= 0:
            errores.append(f"«{nombres[clave]}» tiene que ser mayor que 0.")
    return errores


def avisos(medidas: dict) -> dict:
    """`{clave: texto}` de las medidas en cm por debajo de la mitad o por
    encima del doble del cuerpo medio. Supone medidas ya validadas."""
    medio = medidas_por_defecto()
    salida = {}
    for clave, _, nombre, unidad, _ in MEDIDAS:
        if unidad != "cm":
            continue
        valor = float(medidas[clave])
        if not medio[clave] / FACTOR_AVISO <= valor <= medio[clave] * FACTOR_AVISO:
            referencia = f"{medio[clave]:.1f}".replace(".", ",")
            salida[clave] = (f"«{nombre}» es muy distinta de la del cuerpo "
                             f"medio ({referencia} cm). ¿Seguro que está bien "
                             f"y en centímetros?")
    return salida


_REVISA = " Revisa que estén en centímetros y que no haya ninguna cambiada."
_PRENDA_TEXTO = {CAMISETA: "una camiseta básica",
                 "pantalon": "un pantalón básico"}


def _probar(prenda: str, ruta: Path) -> str:
    """Una prenda base con este cuerpo, sin escribir nada: "ok", "config",
    "autointerseccion" o "excepcion". Lo ejecuta el proceso aparte."""
    try:
        resultado = generar_patron(diseno_base(prenda), ruta, None)
    except Exception:
        return "excepcion"
    if resultado.configuracion_prenda:
        return "config"
    return "autointerseccion" if resultado.autointerseccion else "ok"


def comprobar_con_patron(ruta: Path, tiempo_maximo: float = None) -> list:
    """Genera la camiseta y el pantalon base con este cuerpo, cada uno en un
    proceso aparte con limite de tiempo. Devuelve los problemas (vacio si
    todo va bien)."""
    tiempo_maximo = TIEMPO_MAXIMO if tiempo_maximo is None else tiempo_maximo
    for prenda in PRENDAS_DE_PRUEBA:
        try:
            proceso = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--probar",
                 prenda, str(ruta)],
                capture_output=True, text=True, timeout=tiempo_maximo)
            ultima = (proceso.stdout.strip().splitlines() or [""])[-1]
            resultado = json.loads(ultima)["resultado"]
        except subprocess.TimeoutExpired:
            return ["No he podido comprobar estas medidas: el patrón tarda "
                    "demasiado en salir." + _REVISA]
        except (ValueError, KeyError):
            resultado = "excepcion"
        que = _PRENDA_TEXTO[prenda]
        if resultado == "excepcion":
            return [f"Con estas medidas no se puede construir {que}." + _REVISA]
        if resultado == "config":
            return [f"Con estas medidas {que} no sale bien." + _REVISA]
        if resultado == "autointerseccion":
            return [f"Con estas medidas las piezas de {que} se cruzan."
                    + _REVISA]
    return []


def _contenido(nombre: str, medidas: dict) -> str:
    cuerpo = {"nombre": nombre.strip(),
              "body": {k: float(medidas[k]) for k in CLAVES}}
    return yaml.safe_dump(cuerpo, allow_unicode=True, sort_keys=False)


def guardar(nombre: str, medidas: dict, *, sobrescribir: str = None,
            confirmar_avisos: bool = False, carpeta: Path = None) -> Path:
    """Valida y guarda un perfil. `sobrescribir` es el fichero de un perfil
    que se esta editando (puede cambiar de nombre). Lanza `PerfilInvalido`
    con los motivos si no se puede guardar, y `PerfilConAvisos` si hay
    medidas muy distintas del cuerpo medio y no se han confirmado."""
    carpeta = carpeta or CARPETA
    errores = validar_nombre(nombre) + validar_medidas(medidas)
    if errores:
        raise PerfilInvalido(errores)
    destino = carpeta / fichero_de(nombre)
    if destino.exists() and destino.name != sobrescribir:
        raise PerfilInvalido(["Ya hay una persona con ese nombre."])
    pendientes = avisos(medidas)
    if pendientes and not confirmar_avisos:
        raise PerfilConAvisos(pendientes)

    contenido = _contenido(nombre, medidas)
    with tempfile.TemporaryDirectory() as tmp:
        prueba = Path(tmp) / "cuerpo.yaml"
        prueba.write_text(contenido, encoding="utf-8")
        errores = comprobar_con_patron(prueba)
    if errores:
        raise PerfilInvalido(errores)

    carpeta.mkdir(parents=True, exist_ok=True)
    destino.write_text(contenido, encoding="utf-8")
    if sobrescribir and sobrescribir != destino.name:
        borrar(sobrescribir, carpeta=carpeta)
    return destino


def ruta(fichero: str, carpeta: Path = None) -> Path:
    """La ruta de un perfil, sin salir de la carpeta. Error si no existe."""
    carpeta = (carpeta or CARPETA).resolve()
    destino = (carpeta / fichero).resolve()
    if destino.parent != carpeta or destino.suffix != ".yaml" \
            or not destino.is_file():
        raise FileNotFoundError(f"No existe el perfil: {fichero}")
    return destino


def leer(fichero: str, carpeta: Path = None) -> dict:
    datos = yaml.safe_load(ruta(fichero, carpeta).read_text(encoding="utf-8"))
    return {"fichero": fichero, "nombre": datos.get("nombre", fichero),
            "medidas": {k: datos["body"][k] for k in CLAVES}}


def listar(carpeta: Path = None) -> list:
    """Los perfiles guardados, por nombre."""
    carpeta = carpeta or CARPETA
    if not carpeta.is_dir():
        return []
    perfiles = []
    for f in carpeta.glob("*.yaml"):
        try:
            datos = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
            perfiles.append({"fichero": f.name,
                             "nombre": datos.get("nombre", f.stem)})
        except yaml.YAMLError:
            continue
    return sorted(perfiles, key=lambda p: p["nombre"].lower())


def borrar(fichero: str, carpeta: Path = None) -> None:
    ruta(fichero, carpeta).unlink()


if __name__ == "__main__":
    # Proceso aparte de `comprobar_con_patron`: una prenda base con un cuerpo
    import warnings
    warnings.filterwarnings("ignore")
    if len(sys.argv) == 4 and sys.argv[1] == "--probar":
        print(json.dumps({"resultado": _probar(sys.argv[2],
                                               Path(sys.argv[3]))}))
