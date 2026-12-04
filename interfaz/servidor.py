"""Servidor web local de la interfaz: FastAPI + uvicorn.

Arranque, desde la raiz del repo y con el .venv activo:

    python interfaz/servidor.py

y abrir http://127.0.0.1:8000. Solo escucha en 127.0.0.1 (no se expone a la
red). Es una capa fina: toda la logica esta en `servicio.py`.

Rutas:
    GET  /                          la pagina
    GET  /estatico/...              CSS, JS, fuentes e imagenes
    POST /api/generar               {descripcion, modo} -> resultado (JSON)
    GET  /api/modos                 que modos hay (el real, si hay clave)
    GET  /api/medidas               los 25 campos del formulario: nombre,
                                    explicacion, medio (pide el tiro
                                    en lugar de cadera-entrepierna y no pide
                                    la postura del brazo, que se queda en su
                                    valor por defecto; el perfil guarda las 26)
    GET  /api/cuerpos               las personas guardadas
    GET  /api/cuerpos/<fichero>     las medidas de una persona
    POST /api/cuerpos               guardar (crear o editar) una persona
    DELETE /api/cuerpos/<fichero>   borrar una persona
    GET  /archivos/<carpeta>/<fich> ficheros del patron, solo de data/salida/
"""

import asyncio
import sys
import threading
import traceback
from pathlib import Path

from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent))
import servicio  # noqa: E402
cuerpos = servicio.cuerpos

ESTATICO = Path(__file__).resolve().parent / "estatico"
HOST, PUERTO = "127.0.0.1", 8000

# Limite de la interfaz, no del sistema
LONGITUD_MAXIMA = 500

# Lo unico que se sirve de data/salida/ (con su tipo)
TIPOS = {".svg": "image/svg+xml", ".pdf": "application/pdf",
         ".png": "image/png"}

# Un solo envio a la vez: no se ha comprobado que PyGarment aguante dos
# pasadas simultaneas, asi que se impide. Si llega otra peticion mientras hay
# una en marcha, 409. Lock de hilos (no de asyncio): no depende del bucle.
EN_MARCHA = threading.Lock()

app = FastAPI(title="tAIlor", docs_url=None, redoc_url=None,
              openapi_url=None)
app.mount("/estatico", StaticFiles(directory=ESTATICO), name="estatico")


@app.middleware("http")
async def sin_cache_vieja(request, call_next):
    """La pagina y sus ficheros (JS, CSS) se revalidan siempre: sin esto el
    navegador seguia usando un app.js antiguo tras actualizar la interfaz
    (2026-11-17). Con la etiqueta ETag, si no ha cambiado no se descarga."""
    respuesta = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/estatico/"):
        respuesta.headers["Cache-Control"] = "no-cache"
    return respuesta


class Peticion(BaseModel):
    descripcion: str = Field(min_length=1, max_length=LONGITUD_MAXIMA)
    modo: str = "simulado"
    cuerpo: Optional[str] = None      # fichero de data/cuerpos/; None, medio


class PeticionCuerpo(BaseModel):
    nombre: str = Field(max_length=200)
    medidas: dict
    sobrescribir: Optional[str] = None
    confirmar_avisos: bool = False


def url_archivo(ruta: Path) -> str:
    return f"/archivos/{ruta.parent.name}/{ruta.name}"


def respuesta(res: dict) -> dict:
    """El resultado de `servicio.generar` en la forma de la API."""
    salida = {"estado": res["estado"], "modo": res["modo"],
              "cuerpo": res.get("cuerpo")}
    if res["estado"] != "ok":
        # Solo textos amables (textos.MENSAJES): nada tecnico, ni patron
        salida.update(servicio.textos.MENSAJES[res.get("caso") or "parada"])
        return salida
    if res["estado"] == "ok":
        f, t = res["ficheros"], res["tarjeta"]
        salida["prenda"] = {"nombre": t["prenda"], "detalles": t["detalles"]}
        salida["piezas"] = {"svg": url_archivo(f["piezas_svg"]),
                            "numero": t["numero_piezas"],
                            "nombres": t["nombres_piezas"]}
        salida["hoja"] = {"svg": url_archivo(f["hoja_svg"]),
                          "pdf": url_archivo(f["hoja_pdf"]), **t["hoja"]}
        # el PDF A4 (descarga principal) y su mapa de hojas
        salida["a4"] = {"pdf": url_archivo(f["a4_pdf"]),
                        "mapa": url_archivo(f["a4_mapa"]),
                        "hojas": t["hojas_a4"]}
    return salida


@app.get("/")
def pagina():
    return FileResponse(ESTATICO / "index.html")


@app.get("/api/modos")
def api_modos():
    return {"simulado": True, "real": servicio.clave_disponible()}


@app.post("/api/generar")
async def api_generar(peticion: Peticion):
    descripcion = peticion.descripcion.strip()
    if not descripcion:
        raise HTTPException(422, "La descripcion esta vacia.")
    if peticion.modo not in servicio.MODOS:
        raise HTTPException(422, "Modo no disponible.")
    if peticion.modo == "real" and not servicio.clave_disponible():
        # Mensaje claro antes de llamar al sistema
        return respuesta({"estado": "error", "caso": "sin_clave",
                          "modo": peticion.modo})
    if peticion.cuerpo:
        try:
            cuerpos.ruta(peticion.cuerpo)
        except FileNotFoundError:
            return respuesta({"estado": "error", "caso": "cuerpo_no_existe",
                              "modo": peticion.modo})
    if not EN_MARCHA.acquire(blocking=False):
        raise HTTPException(409, "Ya hay un patron en marcha.")
    try:
        # Generar es de CPU y sincrono: fuera del bucle de la web
        res = await asyncio.to_thread(servicio.generar, descripcion,
                                      peticion.modo, cuerpo=peticion.cuerpo)
    except Exception:
        # El detalle tecnico se queda en la consola, nunca en la pantalla
        traceback.print_exc()
        return respuesta({"estado": "error", "caso": "parada",
                          "modo": peticion.modo})
    finally:
        EN_MARCHA.release()
    return respuesta(res)


# --- Personas y sus medidas ----------------------------------------

@app.get("/api/medidas")
def api_medidas():
    """Los campos del formulario (el tiro en lugar de "de cadera a
    entrepierna"; la postura del brazo no se pide)."""
    medio = cuerpos.campos_por_defecto()
    return [{"numero": i, "clave": clave, "grupo": grupo, "nombre": nombre,
             "unidad": unidad, "explicacion": explicacion,
             "medio": round(medio[clave], 1)}
            for i, (clave, grupo, nombre, unidad, explicacion)
            in enumerate(cuerpos.CAMPOS, start=1)]


@app.get("/api/cuerpos")
def api_cuerpos():
    return cuerpos.listar()


@app.get("/api/cuerpos/{fichero}")
def api_cuerpo(fichero: str):
    try:
        perfil = cuerpos.leer(fichero)
    except FileNotFoundError:
        raise HTTPException(404)
    return {**perfil, "medidas": cuerpos.al_formulario(perfil["medidas"])}


@app.post("/api/cuerpos")
async def api_guardar_cuerpo(peticion: PeticionCuerpo):
    """Guarda una persona. Tarda unos segundos: prueba la camiseta y el
    pantalon base con esas medidas. Responde con el estado: "guardado",
    "avisos" (se guarda si se confirma) o "errores"."""
    if peticion.sobrescribir:
        try:
            cuerpos.ruta(peticion.sobrescribir)
        except FileNotFoundError:
            raise HTTPException(404)
    try:
        ruta = await asyncio.to_thread(
            cuerpos.guardar_formulario, peticion.nombre, peticion.medidas,
            sobrescribir=peticion.sobrescribir,
            confirmar_avisos=peticion.confirmar_avisos)
    except cuerpos.PerfilConAvisos as e:
        return {"estado": "avisos", "avisos": e.avisos}
    except cuerpos.PerfilInvalido as e:
        return {"estado": "errores", "errores": e.errores}
    return {"estado": "guardado", "fichero": ruta.name,
            "nombre": peticion.nombre.strip()}


@app.delete("/api/cuerpos/{fichero}")
def api_borrar_cuerpo(fichero: str):
    try:
        cuerpos.borrar(fichero)
    except FileNotFoundError:
        raise HTTPException(404)
    return {"estado": "borrado"}


@app.get("/archivos/{carpeta}/{fichero}")
def archivo(carpeta: str, fichero: str):
    """Sirve solo ficheros de data/salida/<carpeta>/ con extension conocida."""
    ruta = (servicio.SALIDA / carpeta / fichero).resolve()
    salida = servicio.SALIDA.resolve()
    if (ruta.parent.parent != salida or ruta.suffix.lower() not in TIPOS
            or not ruta.is_file()):
        raise HTTPException(404)
    return FileResponse(ruta, media_type=TIPOS[ruta.suffix.lower()])


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=HOST, port=PUERTO)
