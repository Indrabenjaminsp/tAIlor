"""Pipeline end-to-end minimo: descripcion en lenguaje natural -> patron PDF.

Une las dos mitades que hasta ahora estaban sueltas:

    descripcion  --(LLM)-->  parametros  --(validacion)-->  PyGarment  -->  patron

Lleva el bucle de correccion: si un fallo es del
modelo en E3, se le devuelve el error una sola vez (`correccion.py`).

Lo que esta ejecucion comprueba y no estaba comprobado: que una **combinacion**
de parametros producida por el LLM genere un patron valido. Los rangos de
`t-shirt.yaml` garantizan que cada parametro es valido por separado, no que
cualquier combinacion lo sea (p. ej. una manga larga con mucha holgura puede
auto-intersectarse).

Uso:

    python src/pipeline.py "una camiseta holgada de manga larga con escote en pico"
    python src/pipeline.py --simulado "una camiseta holgada de manga larga"

Sin `--prenda`, la prenda la detecta el modelo (etapa E1):

    descripcion --E1--> piezas --E2--> ficha --E3--> parametros --> patron

`--prenda` la fija a mano y se salta E1.

`--una` es la configuracion de comparacion de K1: una sola
llamada elige las piezas y rellena los parametros de todas a la vez
(`una_llamada.py`), con la misma verificacion y un reintento:

    python src/pipeline.py --una --simulado "una camiseta de manga larga"

`--simulado` usa un modelo falso con una respuesta fija (`modelo_simulado.py`):
genera el PDF sin red y sin coste, y registra en `data/registro_simulado.jsonl`,
no en el registro de evidencia. El modelo falso no lee la descripcion.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from generar_esquema import (  # noqa: E402
    AUTO, CAMISETA, aplicar, diseno_base, esquema_de_version, esquema_version,
    prenda_de_meta, prenda_de_version, prendas, tiene_curada,
)
from extraer_parametros import (  # noqa: E402
    EFFORT, MAX_TOKENS, MODELO, REGISTRO, guardar_registro,
)
from detectar_prenda import (  # noqa: E402
    detectar, esquema_e1, reintentar as reintentar_e1,
)
import registro as reg  # noqa: E402
from clasificar_errores import (  # noqa: E402
    E1, Clasificacion, clasificar_arbol, clasificar_autointerseccion,
    clasificar_excepcion_pygarment, clasificar_extraccion,
    clasificar_garmentcode,
)
from correccion import REINTENTOS, extraer_con_correccion  # noqa: E402
import una_llamada as una  # noqa: E402
from registro import registrar_patron, registrar_verificacion  # noqa: E402
from validar_diseno import validar_arbol  # noqa: E402
from modelo_simulado import (  # noqa: E402
    RESPUESTA_E1, RESPUESTA_UNA, ClienteSimulado, respuesta_simulada,
)
from motor_pygarment import (  # noqa: E402
    CUERPO_NEUTRO_YAML, RAIZ_REPO, comprobar_piezas, generar_patron,
)


REGISTRO_SIMULADO = RAIZ_REPO / "data" / "registro_simulado.jsonl"

# v0 + correccion: las pasadas con bucle no se mezclan con las
# de la Fase 2 (`v0`, sin correccion). Va tambien en el ejecucion_id.
CONFIGURACION = "v0c"
# v0c con la ficha completa de la camiseta (esquema camiseta-v3)
CONFIGURACION_COMPLETA = "v0c-completa"
# Dos etapas: E1 detecta la prenda y E3 rellena su ficha completa. Las
# pasadas con la prenda fijada a mano no se mezclan con estas.
CONFIGURACION_E1 = "e1e3"
# Solo E1: para medir la deteccion de prenda no hace falta pagar E3
CONFIGURACION_SOLO_E1 = "e1"
# Una sola llamada para K1: prenda y parametros a la vez
CONFIGURACION_UNA = "k1"


def _cuerpo(cuerpo) -> Path:
    """El YAML del cuerpo; `None`, el cuerpo medio. Si no existe, error
    explicito antes de llamar al modelo (no se paga una pasada imposible)."""
    if cuerpo is None:
        return CUERPO_NEUTRO_YAML
    ruta = Path(cuerpo)
    if not ruta.is_file():
        raise FileNotFoundError(f"No existe el fichero del cuerpo: {ruta}")
    return ruta


def generar_desde_texto(descripcion: str, cliente=None,
                        ruta_registro: Path = REGISTRO, *,
                        ejecucion_id: str = None, caso_id: str = None,
                        repeticion: int = None, guardar_pdf: bool = True,
                        completa: bool = False,
                        prenda: str = CAMISETA, solo_e1: bool = False,
                        una_llamada: bool = False, cuerpo=None,
                        modelo: str = MODELO,
                        automatica: bool = False) -> dict:
    """Descripcion -> patron, con correccion. Devuelve el registro completo.

    `cliente=None` llama al modelo real; ver `extraer()`. Los identificadores
    los pasa `evaluar.py`; con `guardar_pdf=False` se ejecuta todo igual
    (PyGarment y sus comprobaciones incluidos) pero no se escribe el PDF.

    La extraccion va dentro del bucle de `correccion.py`: si un
    fallo es del modelo en E3, se le devuelve el error una vez y se
    vuelve a verificar. Todo queda en UNA linea del registro.

    `completa=True`: ficha completa, configuracion `v0c-completa`.
    `prenda`: una de las del catalogo curado; queda en la version de
    la ficha (`esquema`) de la linea. `prenda=None`: la detecta E1.
    `solo_e1` (con `prenda=None`): para tras elegir la prenda (con su
    correccion y la comprobacion de piezas), sin E3 ni patron.
    `una_llamada` (K1): prenda y parametros en una sola llamada, sin
    E1 ni E3 separados; la prenda no se fija (`prenda` se ignora).
    `cuerpo`: el YAML de medidas del cuerpo; `None` es el
    cuerpo medio de siempre (`mean_all.yaml`). El modelo no lo ve: solo lo
    usa PyGarment. El registro guarda su nombre, no las medidas.
    `modelo`: el de todas las llamadas de la pasada; queda en la
    linea (`modelo.pedido`) y tiene que tener precio en `registro.PRECIOS`.
    `automatica`: la ficha completa SIN CURAR de la prenda fijada,
    solo para medir cuanto aporta curar; exige `prenda` y `completa`.
    """
    if automatica and (prenda is None or una_llamada or not completa):
        raise ValueError("la ficha sin curar solo va con la prenda fijada y "
                         "la ficha completa")
    cuerpo = _cuerpo(cuerpo)
    if una_llamada:
        return _con_una_llamada(descripcion, cliente, ruta_registro,
                                ejecucion_id=ejecucion_id, caso_id=caso_id,
                                repeticion=repeticion,
                                guardar_pdf=guardar_pdf, cuerpo=cuerpo,
                                modelo=modelo)
    if prenda is None:
        return _con_deteccion(descripcion, cliente, ruta_registro,
                              ejecucion_id=ejecucion_id, caso_id=caso_id,
                              repeticion=repeticion, guardar_pdf=guardar_pdf,
                              solo_e1=solo_e1, cuerpo=cuerpo, modelo=modelo)
    registro = extraer_con_correccion(
        descripcion, cliente=cliente,
        verificar=lambda linea: verificar(linea, guardar_pdf, cuerpo),
        medidas=cuerpo,
        configuracion=CONFIGURACION_COMPLETA if completa else CONFIGURACION,
        ejecucion_id=ejecucion_id, caso_id=caso_id, repeticion=repeticion,
        completa=completa, prenda=prenda, modelo=modelo,
        automatica=automatica)
    guardar_registro(registro, ruta_registro)
    return registro


def _con_deteccion(descripcion, cliente, ruta_registro, *, ejecucion_id,
                   caso_id, repeticion, guardar_pdf, solo_e1=False,
                   cuerpo=CUERPO_NEUTRO_YAML, modelo: str = MODELO) -> dict:
    """E1 -> E2 -> E3 + verificacion, en UNA linea del registro.

    E1 elige las piezas, y se comprueban en seguida (las asserts de
    GarmentCode que solo miran las piezas, y la #69). Si E1 falla la
    validacion o la combinacion es imposible, el error vuelve a E1 una vez
    (`detectar_prenda.reintentar`); si vuelve a fallar, o si la prenda
    esta vacia (no representable: se para siempre), la pasada se para con su
    error y E3 no se llama: no se paga una llamada que no sirve.

    Un solo reintento por pasada en total: si
    lo gasta E1, E3 ya no tiene.

    Si no, E3 rellena la ficha completa de esa combinacion (la del catalogo si
    la tiene, la automatica si no), con el bucle de correccion de
    siempre. La linea final es la de E3 con los intentos de E1 delante y las
    piezas en `prenda_detectada`.
    """
    linea_e1 = reg.nueva_linea(
        descripcion=descripcion,
        configuracion=CONFIGURACION_SOLO_E1 if solo_e1 else CONFIGURACION_E1,
        modelo=modelo, effort=EFFORT, max_tokens=MAX_TOKENS, prompts={},
        medidas=cuerpo, ejecucion_id=ejecucion_id,
        caso_id=caso_id, repeticion=repeticion)
    linea_e1["correcciones"] = []
    restantes = REINTENTOS
    piezas, error = detectar(linea_e1, cliente=cliente)

    while True:
        fallo, errores = _fallo_e1(linea_e1, piezas, error, cuerpo)
        if fallo is None:
            break
        reintento = (fallo.imputable_modelo and fallo.etapa == E1
                     and restantes > 0)
        reg.registrar_correccion(
            linea_e1, tipo=fallo.tipo, etapa=fallo.etapa,
            imputable=fallo.imputable_modelo, mensaje=fallo.mensaje,
            reintento=reintento)
        if not reintento:
            linea_e1["prenda_detectada"] = piezas
            linea_e1["valido"], linea_e1["parametros"] = False, None
            if fallo.tipo == "prenda_vacia":
                linea_e1["error"] = fallo.mensaje
            elif errores:
                linea_e1["error"] = ("Combinacion de piezas imposible: "
                                     + "; ".join(errores))
            guardar_registro(linea_e1, ruta_registro)
            return linea_e1
        restantes -= 1
        reg.reiniciar_resultado(linea_e1)
        piezas, error = reintentar_e1(linea_e1, fallo.mensaje, cliente=cliente)

    linea_e1["prenda_detectada"] = piezas
    if solo_e1:
        guardar_registro(linea_e1, ruta_registro)
        return linea_e1
    linea = extraer_con_correccion(
        descripcion, cliente=cliente,
        verificar=lambda l: verificar(l, guardar_pdf, cuerpo),
        reintentos=restantes, medidas=cuerpo, configuracion=CONFIGURACION_E1,
        ejecucion_id=ejecucion_id, caso_id=caso_id, repeticion=repeticion,
        completa=True, prenda=prenda_de_meta(piezas), modelo=modelo)
    _juntar(linea_e1, linea)
    guardar_registro(linea, ruta_registro)
    return linea


def _con_una_llamada(descripcion, cliente, ruta_registro, *, ejecucion_id,
                     caso_id, repeticion, guardar_pdf,
                     cuerpo=CUERPO_NEUTRO_YAML, modelo: str = MODELO) -> dict:
    """Una sola llamada + verificacion, en UNA linea del registro.

    La respuesta (piezas y parametros de la ficha unica, `una_llamada.py`) se
    traduce a la forma de las dos etapas: `prenda_detectada`, el `esquema` de
    la ficha completa de la prenda elegida y sus `parametros`. Despues, las
    mismas comprobaciones que en dos etapas, en el mismo orden: prenda vacia
    (para siempre), combinacion imposible, parametros de piezas no elegidas
    y la verificacion de siempre (arbol, PyGarment).

    Cualquier fallo del modelo vuelve a la misma llamada con su error: un
    solo reintento por pasada en total. Lo no imputable para.
    """
    linea = reg.nueva_linea(
        descripcion=descripcion, configuracion=CONFIGURACION_UNA,
        modelo=modelo, effort=EFFORT, max_tokens=MAX_TOKENS, prompts={},
        medidas=cuerpo, ejecucion_id=ejecucion_id,
        caso_id=caso_id, repeticion=repeticion)
    linea["ficha_una"] = una.ESQUEMA_UNA_VERSION
    # Siempre presente, como en dos etapas: None = no hay prenda (respuesta
    # que no valida); lo leen las metricas de deteccion
    linea["prenda_detectada"] = None
    linea["correcciones"] = []
    restantes = REINTENTOS
    respuesta, error = una.llamar(linea, cliente=cliente)

    while True:
        fallo, comprobacion = _fallo_una(linea, respuesta, error, guardar_pdf,
                                         cuerpo)
        if fallo is None:
            break
        reintento = fallo.imputable_modelo and restantes > 0
        reg.registrar_correccion(
            linea, tipo=fallo.tipo, etapa=una.ETAPA,
            imputable=fallo.imputable_modelo, mensaje=fallo.mensaje,
            reintento=reintento)
        # Que comprobacion fallo: la necesita "a la primera" para
        # reconstruir el primer intento sin volver a llamar a PyGarment
        linea["correcciones"][-1]["comprobacion"] = comprobacion
        if not reintento:
            break
        restantes -= 1
        reg.reiniciar_resultado(linea)
        # La prenda y su ficha son las del ultimo intento
        linea["prenda_detectada"], linea["esquema"] = None, None
        respuesta, error = una.reintentar(linea, fallo.mensaje,
                                          cliente=cliente)

    guardar_registro(linea, ruta_registro)
    return linea


def _fallo_una(linea: dict, respuesta, error, guardar_pdf: bool,
               cuerpo=CUERPO_NEUTRO_YAML):
    """`(clasificacion, comprobacion)` del primer fallo del ultimo intento de
    la llamada unica, o `(None, None)` si la pasada acabo bien. Anota en
    `linea` lo que va viendo. `comprobacion`: `respuesta` (no valida),
    `piezas` (prenda vacia o combinacion imposible), `campos` (de piezas no
    elegidas) o `verificacion` (arbol, PyGarment)."""
    if respuesta is None:
        intento = linea["intentos"][-1]
        return clasificar_extraccion(
            error=error, stop_reason=intento["stop_reason"],
            esquema=una.esquema_una_llamada(), etapa=una.ETAPA), "respuesta"

    piezas, prenda, params, fuera = una.traducir(respuesta)
    linea["prenda_detectada"] = piezas
    linea["esquema"] = esquema_version(prenda, completa=True)
    linea["parametros"] = params

    # Prenda vacia o combinacion imposible: como E1
    errores = comprobar_piezas(diseno_base(prenda), cuerpo)
    if errores:
        registrar_verificacion(linea, "configuracion_prenda", errores)
        fallo = clasificar_garmentcode(errores)
        linea["valido"], linea["parametros"] = False, None
        linea["error"] = (fallo.mensaje if fallo.tipo == "prenda_vacia"
                          else "Combinacion de piezas imposible: "
                          + "; ".join(errores))
        return fallo, "piezas"

    # Parametros de piezas que la prenda no lleva
    if fuera:
        mensaje = una.mensaje_fuera(fuera)
        linea["valido"], linea["parametros"] = False, None
        linea["error"] = mensaje
        return (Clasificacion(True, una.ETAPA, "campo_de_otra_pieza", mensaje),
                "campos")

    fallo = verificar(linea, guardar_pdf, cuerpo)
    return fallo, (None if fallo is None else "verificacion")


def _fallo_e1(linea_e1: dict, piezas, error, cuerpo=CUERPO_NEUTRO_YAML):
    """`(clasificacion, errores de las piezas)` del ultimo intento de E1, o
    `(None, [])` si eligio una combinacion posible."""
    if piezas is None:
        intento = linea_e1["intentos"][-1]
        return clasificar_extraccion(
            error=error, stop_reason=intento["stop_reason"],
            esquema=esquema_e1(), etapa=E1), []
    errores = comprobar_piezas(diseno_base(prenda_de_meta(piezas)), cuerpo)
    if not errores:
        return None, []
    registrar_verificacion(linea_e1, "configuracion_prenda", errores)
    return clasificar_garmentcode(errores), errores


def _juntar(linea_e1: dict, linea: dict) -> None:
    """Pone delante de la linea de E3 lo que paso en E1.

    El resultado de la pasada (`valido`, `parametros`, verificaciones) es el
    de E3. `tras_intento` de cada correccion de E3 pasa a contar tambien las
    llamadas de E1 (numero de llamadas hechas cuando aparecio el fallo), y
    las correcciones de E1 van delante; el coste suma las dos etapas.
    """
    n_e1 = len(linea_e1["intentos"])
    linea["momento"] = linea_e1["momento"]
    linea["intentos"] = linea_e1["intentos"] + linea["intentos"]
    linea["prompts"] = {**linea_e1["prompts"], **linea["prompts"]}
    linea["prenda_detectada"] = linea_e1["prenda_detectada"]
    for c in linea.get("correcciones", []):
        c["tras_intento"] += n_e1
    linea["correcciones"] = (linea_e1["correcciones"]
                             + linea.get("correcciones", []))
    linea["coste_usd"] = round(sum(
        reg.coste_usd(linea["modelo"]["pedido"], i["tokens_entrada"],
                      i["tokens_salida"]) for i in linea["intentos"]), 6)


def _nombre_pdf(prenda: str) -> str:
    """Nombre de la carpeta del patron: el de la prenda, sin los caracteres
    de una prenda automatica (`auto:A+B+-`) que no valen en Windows."""
    return prenda.replace(":", "_").replace("+", "_")


def verificar(registro: dict, guardar_pdf: bool = True,
              cuerpo=CUERPO_NEUTRO_YAML):
    """Todo lo que se comprueba despues de E3, en orden. Anota cada resultado
    en `registro` y devuelve la clasificacion del primer fallo, o None.
    """
    # 1. Validacion determinista + inyeccion en el arbol de 122 parametros.
    params = esquema_de_version(registro["esquema"])(**registro["parametros"])
    prenda = prenda_de_version(registro["esquema"])
    # Diseno base: default.yaml + diferencias declaradas; el de la
    # camiseta, igual a t-shirt.yaml (test_generar_esquema.py).
    design = aplicar(params, diseno_base(prenda), prenda)

    # 2. Nada llega a PyGarment sin verificar el arbol entero contra la
    #    especificacion de GarmentCode. Si falla, el fallo es nuestro (los
    #    parametros del LLM ya eran validos): error explicito, sin reintento,
    #    y PyGarment no se llama (patron_generado se queda en None).
    errores = validar_arbol(design)
    registrar_verificacion(registro, "arbol", errores)
    if errores:
        registro["error"] = (f"Arbol invalido ({len(errores)} errores): "
                             + "; ".join(errores))
        return clasificar_arbol(errores)

    # 3. Parametros -> patron, con las comprobaciones de GarmentCode. Si una
    #    falla no hay PDF. Si se autointersecta, el PDF se guarda (para ver
    #    donde se cruza) pero queda registrado: no es apto para coser.
    try:
        resultado = generar_patron(
            design, cuerpo,
            RAIZ_REPO / "data" / "salida" if guardar_pdf else None,
            nombre=_nombre_pdf(prenda))
    except Exception as e:
        registrar_patron(registro, generado=False,
                         error=f"{type(e).__name__}: {e}")
        return clasificar_excepcion_pygarment(e)

    registrar_verificacion(registro, "configuracion_prenda",
                           resultado.configuracion_prenda)
    registrar_verificacion(registro, "autointerseccion",
                           resultado.autointerseccion)
    if resultado.configuracion_prenda:
        registrar_patron(
            registro, generado=False,
            error="Comprobacion de GarmentCode: "
                  + "; ".join(resultado.configuracion_prenda))
        return clasificar_garmentcode(resultado.configuracion_prenda)

    # Sin PDF guardado (evaluar.py) el patron se genero igual: ruta None.
    ruta = (resultado.carpeta.relative_to(RAIZ_REPO)
            if resultado.carpeta is not None else None)
    registrar_patron(registro, generado=True, ruta=ruta)
    if resultado.autointerseccion:
        return clasificar_autointerseccion()
    return None


def _modelo(texto: str) -> str:
    """`--modelo`: uno con precio (o local de Ollama)."""
    try:
        return reg.modelo_conocido(texto)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e))


def main(argv: list = None) -> int:
    ap = argparse.ArgumentParser(description="Descripcion -> patron de costura.")
    ap.add_argument("descripcion", nargs="+")
    ap.add_argument("--simulado", action="store_true",
                    help="modelo falso con respuesta fija: sin red y sin coste")
    ap.add_argument("--prenda", choices=prendas(), default=None,
                    help="fija la prenda del catalogo y se salta E1; sin "
                         "ella, la detecta el modelo (P4.8b)")
    ap.add_argument("--siete", action="store_true",
                    help="solo los campos curados (7 en la camiseta, la "
                         "ficha de la v0c; 5 en el pantalon); por defecto, "
                         "la ficha completa (P4.5c)")
    ap.add_argument("--una", action="store_true",
                    help="una sola llamada: prenda y parametros a la vez "
                         "(configuracion k1 para la comparacion K1, P4.12b)")
    ap.add_argument("--cuerpo", type=Path, default=None,
                    help="YAML con las medidas del cuerpo (P5.3a, D-018); "
                         "por defecto, el cuerpo medio mean_all.yaml")
    ap.add_argument("--modelo", type=_modelo, default=MODELO,
                    help=f"modelo de todas las llamadas (D-032): uno de "
                         f"{', '.join(sorted(reg.PRECIOS))} u ollama/<modelo> "
                         f"(local); por defecto, {MODELO}")
    args = ap.parse_args(argv)
    if args.una and (args.prenda or args.siete):
        ap.error("--una elige la prenda: no admite --prenda ni --siete")
    completa = not args.siete
    if args.siete and args.prenda is None:
        ap.error("--siete necesita --prenda (con E1, ficha completa)")
    if args.siete and not tiene_curada(args.prenda):
        ap.error(f"--siete: {args.prenda} no tiene ficha curada (P4.7), "
                 f"solo la completa")

    descripcion = " ".join(args.descripcion)
    print(f'descripcion : "{descripcion}"')
    print(f"cuerpo      : {(args.cuerpo or CUERPO_NEUTRO_YAML).name}")
    print(f"modelo      : {args.modelo}")
    if args.simulado:
        print("MODO SIMULADO: respuesta fija, no se llama al modelo.")
    print()

    if args.simulado:
        # Sin --prenda, E1 simulado responde "camiseta" (RESPUESTA_E1)
        if args.una:
            respuestas = [RESPUESTA_UNA]
        elif args.prenda:
            respuestas = [respuesta_simulada(args.prenda)]
        else:
            respuestas = [RESPUESTA_E1, respuesta_simulada(CAMISETA)]
        cliente = ClienteSimulado(respuestas)
        r = generar_desde_texto(descripcion, cliente=cliente,
                                ruta_registro=REGISTRO_SIMULADO,
                                completa=completa, prenda=args.prenda,
                                una_llamada=args.una, cuerpo=args.cuerpo,
                                modelo=args.modelo)
    else:
        r = generar_desde_texto(descripcion, completa=completa,
                                prenda=args.prenda, una_llamada=args.una,
                                cuerpo=args.cuerpo, modelo=args.modelo)

    if "prenda_detectada" in r:
        piezas = r["prenda_detectada"]
        quien = "una llamada" if args.una else "E1"
        if piezas is None:
            for c in r.get("correcciones", []):
                print(f"CORRECCION tras el intento {c['tras_intento']} "
                      f"({c['tipo']}): {c['mensaje']}")
            print(f"FALLO en {quien}: no se pudo detectar la prenda: "
                  f"{r.get('error')}")
            return 1
        print(f"prenda ({quien}) : arriba {piezas['upper']}, abajo "
              f"{piezas['bottom']}, cinturilla {piezas['wb']} -> "
              f"{prenda_de_meta(piezas)}")
        print()

    for c in r.get("correcciones", []):
        accion = "reintento" if c["reintento"] else "sin reintento"
        print(f"CORRECCION tras el intento {c['tras_intento']} ({c['tipo']}, "
              f"{accion}): {c['mensaje']}")

    if any(c["tipo"] == "prenda_vacia" for c in r.get("correcciones", [])):
        print(f"NO SE PUEDE GENERAR: {r.get('error')}")
        return 1

    if not r["valido"]:
        print(f"FALLO en el LLM: {r.get('error')}")
        return 1

    print("--- Parametros de la respuesta simulada ---" if args.simulado
          else "--- Parametros que decidio el LLM ---")
    for k, v in r["parametros"].items():
        marca = "  (defecto)" if v is None else ""
        print(f"  {k:20s} {str(v):18s}{marca}")
    print()

    if r["verificaciones"]["arbol"]:
        print(f"FALLO en la verificacion del arbol: {r.get('error')}")
        return 1

    if not r.get("patron_generado"):
        print(f"FALLO en PyGarment: {r.get('error')}")
        return 1

    carpeta = RAIZ_REPO / r["patron"]
    print("--- Patron generado ---")
    for fichero in sorted(carpeta.iterdir()):
        print(f"  {fichero.name:45s} {fichero.stat().st_size:>8d} B")
    print()
    print(f"PDF: {carpeta / (carpeta.name + '_print_pattern.pdf')}")

    if r["verificaciones"]["autointerseccion"]:
        print("FALLO: patron generado, pero se autointersecta: no apto para coser.")
        return 1

    # el PDF en folios A4, junto a la hoja completa. Solo en la
    # linea de ordenes: generar_desde_texto (y la evaluacion) no cambia.
    import paginar
    prenda = prenda_de_version(r["esquema"])
    titulo = ("Tu patrón" if prenda.startswith(AUTO)
              else prenda.replace("_", " ").capitalize())
    a4 = paginar.generar_a4(carpeta, titulo,
                            args.cuerpo.stem if args.cuerpo else "")
    print(f"PDF A4: {a4['pdf']} ({a4['hojas']} hojas + portada e instrucciones)")

    print("OK: descripcion en lenguaje natural -> patron de costura.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
