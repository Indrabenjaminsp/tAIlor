"""Evaluacion: recorre los casos del ground truth con el sistema completo.

Cada caso se ejecuta R veces (`repeticiones_por_caso` del ground truth) con
`pipeline.generar_desde_texto`, es decir, el sistema entero: modelo,
verificacion del arbol y PyGarment con sus comprobaciones. Cada pasada escribe
su linea v2 con `ejecucion_id`, `caso_id` y `repeticion`, que es lo que lee
`metricas.py`. No se guarda el PDF de cada pasada.

Antes de nada imprime la **estimacion de coste**, sin llamar al modelo: tokens
medianos de las llamadas reales de solo texto con el mismo prompt y modelo que
ya hay en el registro de evidencia, por el numero de pasadas y el precio. Es
una estimacion: el esquema pudo crecer despues de esas llamadas.

Hay que elegir el modo; sin ninguno no se ejecuta nada:

  --simular  modelo falso con respuesta fija, sin red ni coste, registro en
             `data/registro_simulado.jsonl`. Prueba la cadena evaluar ->
             registrar -> puntuar; nunca sirve para medir.
  --real     llama al modelo (cuesta dinero) y
             registra en el registro de evidencia.

Por defecto se usa la ficha completa de la camiseta
(configuracion `v0c-completa`), con la ficha en el prompt.
`--siete` usa la de 7 campos (configuracion `v0c`, para reproducir la v0c). Mientras no haya llamadas
reales con ella, la estimacion escala las de la ficha de 7: la entrada por el
tamano de lo enviado, la salida por el numero de campos (cota alta: el modelo
puede omitir los que deja a null). Es una estimacion deducida, no medida.

Conjuntos y modos:

  --conjunto camiseta   (por defecto) parametros de la camiseta
  --conjunto pantalon   parametros del pantalon (`--prenda pantalon`)
  --conjunto prendas    deteccion de prenda: SOLO E1 (con su correccion y la
                        comprobacion de piezas), sin E3: la metrica de
                        deteccion solo mira la prenda
  --e1                  con camiseta o pantalon: la prenda la detecta E1
                        (configuracion e1e3), en vez de fijarla
  --una                 con cualquier conjunto: una sola llamada elige la
                        prenda y rellena los parametros (configuracion k1);
                        en deteccion no se puede pagar solo la
                        prenda: cada llamada lleva la ficha entera

Uso:

    python src/evaluar.py --simular
    python src/evaluar.py --real --casos E1 --repeticiones 1
    python src/metricas.py --ejecucion <id>
    python src/metricas.py --registro data/registro_simulado.jsonl --ejecucion <id>
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline  # noqa: E402
from detectar_prenda import PROMPT_E1  # noqa: E402
from extraer_parametros import (  # noqa: E402
    MODELO, PROMPT, PROMPT_JSON, REGISTRO, formato_salida, prompt_de,
    sistema_por_prompt,
)
from generar_esquema import (  # noqa: E402
    CAMISETA, ParametrosCamiseta, ParametrosCamisetaCompleta, esquema_version,
    nombre_automatico, rutas,
)
from metricas import (  # noqa: E402
    GROUND_TRUTH_POR_PRENDA, cargar_ground_truth, leer_registros,
)
from modelo_simulado import (  # noqa: E402
    RESPUESTA_E1, RESPUESTA_UNA, ClienteSimulado, respuesta_simulada,
)
import una_llamada  # noqa: E402
from registro import PRECIOS, nuevo_ejecucion_id, precio  # noqa: E402

CONFIGURACION = pipeline.CONFIGURACION   # "v0c": con correccion
ESQUEMA_COMPLETO = esquema_version(CAMISETA, completa=True)
GT_PRENDAS = pipeline.RAIZ_REPO / "data" / "entrada" / "ground_truth_prendas.yaml"
CONJUNTOS = ("camiseta", "pantalon", "prendas")


def ruta_conjunto(conjunto: str) -> Path:
    return GT_PRENDAS if conjunto == "prendas" else GROUND_TRUTH_POR_PRENDA[conjunto]


def modo(conjunto: str, e1: bool, completa: bool = True,
         una: bool = False, automatica: bool = False) -> dict:
    """Como se ejecuta cada pasada y como se llama la ejecucion.
    `una`: la configuracion de una sola llamada, con cualquier
    conjunto. `automatica`: camiseta o pantalon con la prenda fijada
    y la ficha completa sin curar; la ejecucion lleva `-auto`."""
    if automatica:
        if una or e1 or not completa or conjunto == "prendas":
            raise ValueError("la ficha sin curar solo va con la camiseta o el "
                             "pantalon, la prenda fijada y la ficha completa")
        m = modo(conjunto, e1, completa)
        return {**m, "automatica": True, "nombre": m["nombre"] + "-auto"}
    if una:
        return {"prenda": None, "solo_e1": False, "una": True,
                "nombre": f"{pipeline.CONFIGURACION_UNA}-{conjunto}"}
    if conjunto == "prendas":
        return {"prenda": None, "solo_e1": True, "nombre": "e1-prendas"}
    if e1:
        return {"prenda": None, "solo_e1": False, "nombre": f"e1e3-{conjunto}"}
    if conjunto == "pantalon":
        return {"prenda": "pantalon", "solo_e1": False,
                "nombre": f"{pipeline.CONFIGURACION_COMPLETA}-pantalon"}
    return {"prenda": CAMISETA, "solo_e1": False,
            "nombre": (pipeline.CONFIGURACION_COMPLETA if completa
                       else CONFIGURACION)}


def nombre_con_modelo(nombre: str, modelo: str = MODELO) -> str:
    """El nombre de la ejecucion con el modelo al final si no es el de
    referencia (comparacion de modelos): asi el `ejecucion_id` dice que
    modelo es y dos ejecuciones lanzadas el mismo minuto con modelos
    distintos no se mezclan. Con el de referencia, el nombre de siempre. Solo
    cambia el nombre, no lo que se ejecuta."""
    if modelo == MODELO:
        return nombre
    return f"{nombre}-{modelo.replace('/', '-').replace(':', '-')}"


def cliente_simulado(m: dict):
    """El cliente falso de cada pasada: con E1, primero su respuesta fija
    (camiseta) y, si sigue, la de E3. Con una sola llamada, su respuesta fija
    (la misma camiseta)."""
    if m.get("una"):
        respuestas = [RESPUESTA_UNA]
    elif m["prenda"] is None:
        respuestas = [RESPUESTA_E1] + ([] if m["solo_e1"]
                                       else [respuesta_simulada(CAMISETA)])
    elif m.get("automatica"):
        respuestas = [a_nombres_automaticos(respuesta_simulada(m["prenda"]),
                                            m["prenda"])]
    else:
        respuestas = [respuesta_simulada(m["prenda"])]
    return lambda: ClienteSimulado(list(respuestas))


def a_nombres_automaticos(respuesta: dict, prenda: str) -> dict:
    """La respuesta simulada con los nombres de la ficha sin curar:
    cada campo curado pasa al nombre que sale de su ruta."""
    ruta_de = rutas(prenda, completa=True)
    return {nombre_automatico(".".join(ruta_de[c])): v
            for c, v in respuesta.items()}


# --------------------------------------------------------------------------
# Estimacion de coste (sin llamadas)
# --------------------------------------------------------------------------

def tokens_del_historial(registros: list, prompt: str = PROMPT.name,
                         modelo: str = MODELO, esquema: str = None) -> list:
    """(entrada, salida) de cada llamada real de solo texto con ese prompt.

    Lee las dos formas del registro: v1 (tokens en el nivel superior, sin
    imagen) y v2 (un intento por llamada, modalidad texto). Las llamadas sin
    tokens (fallos de la API, modelo simulado) no cuentan. Con `esquema`, solo
    las lineas con esa version de la ficha.
    """
    llamadas = []
    for r in registros:
        if r.get("registro_version") == 2:
            if (r.get("modalidad") != "texto"
                    or r["modelo"]["pedido"] != modelo
                    or r["prompts"].get("e3") != prompt
                    or (esquema is not None and r.get("esquema") != esquema)):
                continue
            # Solo E3: en las pasadas con E1, sus intentos van aparte
            llamadas += [(i["tokens_entrada"], i["tokens_salida"])
                         for i in r["intentos"]
                         if i["tokens_entrada"] and i.get("etapa", "e3") == "e3"]
        elif (esquema is None and r.get("prompt") == prompt
              and not r.get("imagen")
              and r.get("modelo_pedido") == modelo and r.get("tokens_entrada")):
            llamadas.append((r["tokens_entrada"], r["tokens_salida"]))
    return llamadas


def llamadas_e1(registros: list, modelo: str = MODELO,
                prompt: str = PROMPT_E1.name) -> list:
    """(entrada, salida) de cada llamada real a E1 con el prompt de
    E1 dado (por defecto, el actual). Sin este filtro se mezclaban
    las del prompt anterior (`v2_e1_prenda.txt`, ~1.780 tokens de entrada)
    con las del actual (`v3_e1_prenda.txt`, con el resumen de
    piezas, ~3.340) y la estimacion de E1 salia a la mitad."""
    return [(i["tokens_entrada"], i["tokens_salida"])
            for r in registros
            if r.get("registro_version") == 2 and r["modelo"]["pedido"] == modelo
            and (r.get("prompts") or {}).get("e1") == prompt
            for i in r["intentos"]
            if i.get("etapa") == "e1" and i["tokens_entrada"]]


def escalar_a_completa(llamadas: list) -> list:
    """Tokens de llamadas con la ficha de 7, llevados a la ficha completa.

    Deducido, no medido: la entrada crece como lo enviado (caracteres: con la
    de 7, prompt + esquema por salida estructurada; con la completa, el prompt
    con la ficha dentro) y la salida como el numero de campos.
    """
    siete = (len(PROMPT.read_text(encoding="utf-8"))
             + len(json.dumps(formato_salida(ParametrosCamiseta)["schema"])))
    entrada = len(sistema_por_prompt(ParametrosCamisetaCompleta)) / siete
    salida = (len(ParametrosCamisetaCompleta.model_fields)
              / len(ParametrosCamiseta.model_fields))
    return [(e * entrada, s * salida) for e, s in llamadas]


def escalar_a_una(llamadas_e3: list, llamadas_e1_: list) -> list:
    """Tokens de una sola llamada, sacados de las llamadas reales de E3 con la
    ficha completa de la camiseta.

    Deducido, no medido: la entrada crece como el prompt de sistema
    (caracteres: el de una sola llamada frente al de E3 de la camiseta; con
    el contador de la API, 18.551 frente a 7.296 tokens); la salida
    es la de E3 mas la mediana de E1 (las piezas van en la misma respuesta).
    """
    if not llamadas_e1_:
        raise ValueError("No hay llamadas reales de E1 en el registro.")
    entrada = (len(una_llamada.sistema())
               / len(sistema_por_prompt(ParametrosCamisetaCompleta)))
    salida_e1 = statistics.median(s for _, s in llamadas_e1_)
    return [(e * entrada, s + salida_e1) for e, s in llamadas_e3]


def estimar_coste(llamadas: list, pasadas: int, modelo: str = MODELO) -> dict:
    """Coste estimado de `pasadas` llamadas, con los tokens medianos."""
    if not llamadas:
        raise ValueError("No hay llamadas reales de solo texto en el registro "
                         "con este prompt y modelo: no se puede estimar.")
    entrada = statistics.median(e for e, _ in llamadas)
    salida = statistics.median(s for _, s in llamadas)
    precio_entrada, precio_salida = precio(modelo)
    por_pasada = (entrada * precio_entrada + salida * precio_salida) / 1_000_000
    return {"llamadas_historial": len(llamadas), "tokens_entrada": entrada,
            "tokens_salida": salida, "por_pasada": por_pasada,
            "pasadas": pasadas, "total": por_pasada * pasadas}


# --------------------------------------------------------------------------
# Evaluacion
# --------------------------------------------------------------------------

def seleccionar_casos(ground_truth: dict, ids: list = None) -> list:
    casos = ground_truth["casos"]
    if not ids:
        return casos
    desconocidos = set(ids) - {c["id"] for c in casos}
    if desconocidos:
        raise ValueError(f"Casos desconocidos: {sorted(desconocidos)}.")
    return [c for c in casos if c["id"] in ids]


def ejecutar_pasadas(casos: list, repeticiones: int, ruta_registro: Path,
                     ejecucion_id: str, nuevo_cliente=lambda: None,
                     informar=print, completa: bool = False,
                     prenda: str = CAMISETA, solo_e1: bool = False,
                     una: bool = False, modelo: str = MODELO,
                     automatica: bool = False) -> list:
    """Una pasada del sistema completo por caso y repeticion.

    `nuevo_cliente()` da el cliente de cada pasada: None es el modelo real
    (ver `extraer()`); el simulado se crea de nuevo en cada pasada porque
    consume sus respuestas preparadas.
    """
    lineas = []
    for caso in casos:
        for r in range(1, repeticiones + 1):
            linea = pipeline.generar_desde_texto(
                caso["descripcion"], cliente=nuevo_cliente(),
                ruta_registro=ruta_registro, ejecucion_id=ejecucion_id,
                caso_id=caso["id"], repeticion=r, guardar_pdf=False,
                completa=completa, prenda=prenda, solo_e1=solo_e1,
                una_llamada=una, modelo=modelo, automatica=automatica)
            lineas.append(linea)
            informar(f"  {caso['id']:3s} rep {r}  {_estado(linea)}")
    return lineas


def evaluar_simulado(casos: list, repeticiones: int, ruta_registro: Path,
                     ejecucion_id: str, informar=print) -> list:
    """Modelo falso con respuesta fija: sin red y sin coste."""
    return ejecutar_pasadas(casos, repeticiones, ruta_registro, ejecucion_id,
                            nuevo_cliente=ClienteSimulado, informar=informar)


def _estado(linea: dict) -> str:
    if linea.get("configuracion") == pipeline.CONFIGURACION_SOLO_E1:
        return (f"prenda {linea['prenda_detectada']}" if linea["valido"]
                else f"sin prenda: {linea['error']}")
    if not linea["valido"]:
        return f"INVALIDA: {linea['error']}"
    if linea["verificaciones"]["arbol"]:
        return "arbol con errores"
    if not linea["patron_generado"]:
        return f"sin patron: {linea['error']}"
    if linea["verificaciones"]["autointerseccion"]:
        return "patron con autointerseccion"
    return "ok"


def _con_historial(historial: list, modelo: str) -> str:
    """El modelo cuyos tokens reales se usan para estimar: el pedido si ya
    tiene llamadas en el registro y, si no, el de referencia (Sonnet). Los
    tokens de otro modelo son una aproximacion (cada proveedor cuenta a su
    manera): el coste se calcula con el precio del modelo pedido."""
    for r in historial:
        if (r.get("registro_version") == 2
                and r["modelo"]["pedido"] == modelo
                and any(i.get("tokens_entrada") for i in r["intentos"])):
            return modelo
    return MODELO


def _estimacion(historial: list, conjunto: str, m: dict, completa: bool,
                pasadas: int, modelo: str = MODELO) -> list:
    """[(etapa, estimacion)] de la ejecucion. Con E1: su parte y, si sigue,
    la de E3 con la ficha completa de la prenda del conjunto. Con una sola
    llamada, la de E3 de la camiseta escalada (`escalar_a_una`). Tokens del
    historial de `_con_historial(modelo)`; precio de `modelo`.

    Si el modelo tiene historial pero no de esa parte (p. ej. E1 solo
    con el prompt anterior, o E3 con otra ficha), esa parte usa los tokens
    del modelo de referencia, como aproximacion, y lo dice (`tokens_de`)."""
    fuente = _con_historial(historial, modelo)
    respaldo = []

    def _con_respaldo(leer):
        llamadas = leer(fuente)
        if not llamadas and fuente != MODELO:
            llamadas = leer(MODELO)
            respaldo.append(True)
        return llamadas

    def tokens(**filtro):
        return _con_respaldo(lambda mo: tokens_del_historial(
            historial, modelo=mo, **filtro))

    def e1():
        return _con_respaldo(lambda mo: llamadas_e1(historial, mo))

    def coste(llamadas):
        e = estimar_coste(llamadas, pasadas, modelo)
        if respaldo:
            e["tokens_de"] = MODELO
            respaldo.clear()
        return e

    if m.get("una"):
        return [("una llamada", coste(escalar_a_una(
            tokens(prompt=PROMPT_JSON.name, esquema=ESQUEMA_COMPLETO),
            e1())))]
    if m["prenda"] is None:
        partes = [("E1", coste(e1()))]
        if not m["solo_e1"]:
            esquema = esquema_version(conjunto, completa=True)
            partes.append(("E3", coste(tokens(
                prompt=prompt_de(esquema).name, esquema=esquema))))
        return partes
    if m["prenda"] != CAMISETA:
        esquema = esquema_version(m["prenda"], completa=True)
        return [("E3", coste(tokens(prompt=prompt_de(esquema).name,
                                    esquema=esquema)))]
    llamadas = (tokens(prompt=PROMPT_JSON.name, esquema=ESQUEMA_COMPLETO)
                if completa else tokens())
    if completa and not llamadas:
        # Sin llamadas reales con la ficha completa: se escalan las de 7
        llamadas = escalar_a_completa(tokens())
    return [("E3", coste(llamadas))]


def main(argv: list = None) -> int:
    ap = argparse.ArgumentParser(description="Evalua el sistema sobre el ground truth.")
    modo_ = ap.add_mutually_exclusive_group()
    modo_.add_argument("--simular", action="store_true",
                       help="modelo falso con respuesta fija: sin red y sin coste")
    modo_.add_argument("--real", action="store_true",
                       help="llama al modelo (CUESTA DINERO) y registra en el "
                            "registro de evidencia")
    ap.add_argument("--conjunto", choices=CONJUNTOS, default="camiseta",
                    help="conjunto de referencia (por defecto, camiseta)")
    ap.add_argument("--e1", action="store_true",
                    help="camiseta o pantalon con la prenda detectada por E1")
    ap.add_argument("--una", action="store_true",
                    help="una sola llamada: prenda y parametros a la vez "
                         "(configuracion k1, P4.13b), con cualquier conjunto")
    ap.add_argument("--casos", help="ids separados por comas (por defecto, todos)")
    ap.add_argument("--repeticiones", type=int,
                    help="por caso (por defecto, las del ground truth)")
    ap.add_argument("--siete", action="store_true",
                    help="ficha de 7 campos (la de la v0c); por defecto, la "
                         "completa de 38 (P4.5c). Solo camiseta sin --e1")
    ap.add_argument("--modelo", type=pipeline._modelo, default=MODELO,
                    help=f"modelo de todas las llamadas (D-032): uno de "
                         f"{', '.join(sorted(PRECIOS))} u ollama/<modelo> "
                         f"(local); por defecto, {MODELO}")
    ap.add_argument("--ficha", choices=("curada", "automatica"),
                    default="curada",
                    help="automatica (P4.19b): la ficha completa sin curar, "
                         "para medir cuanto aporta curar. Solo camiseta o "
                         "pantalon con la prenda fija (sin --e1, --una ni "
                         "--siete); por defecto, la curada")
    args = ap.parse_args(argv)
    if args.siete and (args.conjunto != "camiseta" or args.e1):
        ap.error("--siete solo vale con la camiseta y la prenda fija")
    if args.una and (args.e1 or args.siete):
        ap.error("--una elige la prenda: no admite --e1 ni --siete")
    automatica = args.ficha == "automatica"
    if automatica and (args.conjunto == "prendas" or args.e1 or args.una
                       or args.siete):
        ap.error("--ficha automatica solo vale con la camiseta o el pantalon "
                 "y la prenda fija (sin --e1, --una ni --siete)")
    completa = not args.siete
    m = modo(args.conjunto, args.e1, completa, una=args.una,
             automatica=automatica)

    gt = cargar_ground_truth(ruta_conjunto(args.conjunto))
    try:
        casos = seleccionar_casos(gt, args.casos.split(",") if args.casos else None)
    except ValueError as e:
        print(f"ERROR: {e}")
        return 2
    repeticiones = args.repeticiones or gt["repeticiones_por_caso"]
    pasadas = len(casos) * repeticiones

    print(f"conjunto {args.conjunto} ({gt['version']}): {len(casos)} casos x "
          f"{repeticiones} repeticiones = {pasadas} pasadas, ejecucion "
          f"{m['nombre']}")
    try:
        partes = _estimacion(leer_registros(REGISTRO), args.conjunto, m,
                             completa, pasadas, args.modelo)
    except ValueError as error:
        print(f"Estimacion de coste: no disponible ({error})")
    else:
        fuente = _con_historial(leer_registros(REGISTRO), args.modelo)
        if fuente != args.modelo:
            print(f"Sin llamadas reales de {args.modelo} en el registro: "
                  f"tokens de {fuente} (aproximacion) con el precio de "
                  f"{args.modelo}.")
        total = sum(e["total"] for _, e in partes)
        for etapa, e in partes:
            print(f"Estimacion {etapa} ({e['llamadas_historial']} llamadas reales "
                  f"en el registro): {e['tokens_entrada']:.0f} tokens de entrada "
                  f"y {e['tokens_salida']:.0f} de salida (medianas), "
                  f"{e['por_pasada']:.4f} USD por pasada")
            if e.get("tokens_de"):
                print(f"  ({etapa}: sin llamadas de {args.modelo} con este "
                      f"prompt y esta ficha; tokens de {e['tokens_de']}, "
                      "aproximacion)")
        print(f"  total {total:.2f} USD (estimacion); maximo si todas "
              f"reintentan: ~{2 * total:.2f} USD")
    print()

    if not (args.simular or args.real):
        print("Elige el modo: --simular (sin coste) o --real (llama al modelo).")
        return 2

    nombre = nombre_con_modelo(m["nombre"], args.modelo)
    if args.simular:
        ejecucion_id = nuevo_ejecucion_id(nombre) + "-simulado"
        destino = pipeline.REGISTRO_SIMULADO
        print("MODO SIMULADO: respuesta fija, no se llama al modelo.")
    else:
        ejecucion_id = nuevo_ejecucion_id(nombre)
        destino = REGISTRO
        print(f"MODO REAL: {pasadas} pasadas con el modelo {args.modelo}. "
              "Registro de evidencia.")
    print(f"ejecucion_id: {ejecucion_id}\n")
    lineas = ejecutar_pasadas(
        casos, repeticiones, destino, ejecucion_id,
        nuevo_cliente=cliente_simulado(m) if args.simular else (lambda: None),
        completa=completa, prenda=m["prenda"], solo_e1=m["solo_e1"],
        una=m.get("una", False), modelo=args.modelo,
        automatica=m.get("automatica", False))

    if m["solo_e1"]:
        con_prenda = sum(l["valido"] for l in lineas)
        print(f"\n{con_prenda} de {len(lineas)} pasadas con prenda. "
              f"Registradas en {destino.relative_to(pipeline.RAIZ_REPO)}")
    else:
        ok = sum(_estado(l) == "ok" for l in lineas)
        print(f"\n{ok} de {len(lineas)} pasadas con patron apto. "
              f"Registradas en {destino.relative_to(pipeline.RAIZ_REPO)}")
    if args.real:
        coste = sum(l["coste_usd"] for l in lineas)
        print(f"Coste real: {coste:.4f} USD ({coste / len(lineas):.4f} por pasada)")
    print("Para puntuarlas:")
    registro = ("" if args.real else " --registro "
                + destino.relative_to(pipeline.RAIZ_REPO).as_posix())
    programa = ("metricas_prenda.py" if args.conjunto == "prendas"
                else "metricas.py")
    print(f"  python src/{programa}{registro} --ejecucion {ejecucion_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
