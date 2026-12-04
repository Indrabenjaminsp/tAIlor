"""Cliente falso del LLM: respuestas preparadas, sin red y sin coste.

Imita la parte del cliente de `anthropic` que usa el sistema
(`cliente.messages.create(...)`), para poder probar todo lo que no es el modelo
sin pagar: el pipeline de punta a punta (`pipeline.py --simulado`), los fallos
de validacion y, mas adelante, el reintento y las etapas.

**No entiende la descripcion.** Devuelve, por orden, las respuestas que se le
preparan. Sirve para probar el sistema, nunca para medirlo.

Como el cliente real, **no valida**: devuelve la respuesta preparada como texto
JSON en el primer bloque, y la validacion la hace `extraer_parametros.py` a mano.
Asi una respuesta fuera de rango recorre el mismo camino que una real.
Una respuesta preparada que sea una excepcion se lanza tal cual (p. ej. un
error de la API); una que sea texto se devuelve tal cual, sin pasarla a JSON
(p. ej. un JSON envuelto en un bloque de codigo, o roto).
"""

import json
from types import SimpleNamespace

MODELO_SIMULADO = "simulado"

# Respuesta fija de `pipeline.py --simulado`. Es la primera salida real del
# registro (2026-09-03, "una camiseta holgada de manga larga con escote en
# pico"), con `escote_trasero` a null porque entonces no existia el campo.
RESPUESTA_POR_DEFECTO = {
    "largo_cuerpo": None, "holgura": 1.15, "sin_mangas": None,
    "largo_manga": 1.0, "escote": "VNeckHalf", "profundidad_escote": None,
    "escote_trasero": None,
}


# Respuesta fija de `pipeline.py --simulado --prenda pantalon`: un
# pantalon pirata ancho de tiro bajo, para ver que cada campo llega al patron.
RESPUESTA_PANTALON = {"largo_pantalon": 0.65, "ancho_pernera": 1.25,
                      "tiro": 0.5}


# Respuesta fija de E1 en `pipeline.py --simulado` sin `--prenda`:
# una camiseta, para que la prueba de humo de siempre siga dando lo mismo.
RESPUESTA_E1 = {"parte_arriba": "Shirt", "parte_abajo": None,
                "cinturilla": None}


# Respuesta fija de `pipeline.py --una --simulado`: la misma camiseta
# de siempre, en la forma de la ficha de una sola llamada (prenda + parametros;
# los campos curados de la camiseta se llaman igual en las dos fichas).
RESPUESTA_UNA = {
    "prenda": RESPUESTA_E1,
    "parametros": {k: v for k, v in RESPUESTA_POR_DEFECTO.items()
                   if v is not None},
}


# Respuesta fija para las prendas sin curar: todo null, el diseno base
# de la prenda. Comprueba que la prenda llega entera a PyGarment.
RESPUESTA_SIN_CURAR = {}


def respuesta_simulada(prenda: str) -> dict:
    """La respuesta fija del modo simulado para cada prenda."""
    if prenda == "camiseta":
        return RESPUESTA_POR_DEFECTO
    if prenda == "pantalon":
        return RESPUESTA_PANTALON
    return RESPUESTA_SIN_CURAR


class ClienteSimulado:
    """Cliente con la forma de `anthropic.Anthropic()` para `messages.create`."""

    def __init__(self, respuestas=None):
        self.respuestas = list(respuestas if respuestas is not None
                               else [RESPUESTA_POR_DEFECTO])
        self.llamadas = []          # argumentos de cada llamada, para los tests
        self.messages = self        # cliente.messages.create(...)

    def create(self, **argumentos):
        self.llamadas.append(argumentos)
        if not self.respuestas:
            raise RuntimeError("ClienteSimulado: no quedan respuestas preparadas.")

        respuesta = self.respuestas.pop(0)
        if isinstance(respuesta, BaseException):
            raise respuesta

        return SimpleNamespace(
            model=MODELO_SIMULADO,
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=0, output_tokens=0),
            content=[SimpleNamespace(
                type="text", text=respuesta if isinstance(respuesta, str)
                else json.dumps(respuesta))],
        )
