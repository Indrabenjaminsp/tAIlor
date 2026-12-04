"""la API de la interfaz con el TestClient de FastAPI (modo simulado).

Genera un patron de verdad con PyGarment (la camiseta simulada); el registro
se desvia a una carpeta temporal.
"""

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

RAIZ_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ_REPO / "interfaz"))

import servicio  # noqa: E402
import servidor  # noqa: E402

REGISTRO_EXPERIMENTOS = RAIZ_REPO / "data" / "registro_experimentos.jsonl"


@pytest.fixture
def cliente(tmp_path, monkeypatch):
    monkeypatch.setattr(servicio, "REGISTRO_INTERFAZ",
                        tmp_path / "registro_interfaz.jsonl")
    return TestClient(servidor.app)


def test_pagina(cliente):
    r = cliente.get("/")
    assert r.status_code == 200
    assert "tAIlor" in r.text
    assert cliente.get("/estatico/app.js").status_code == 200


def test_generar_de_punta_a_punta(cliente, tmp_path):
    antes = REGISTRO_EXPERIMENTOS.read_bytes()
    r = cliente.post("/api/generar",
                     json={"descripcion": "lo que sea", "modo": "simulado"})
    assert r.status_code == 200
    datos = r.json()
    assert datos["estado"] == "ok" and datos["modo"] == "simulado"
    assert datos["prenda"] == {"nombre": "Camiseta", "detalles": [
        "Manga larga", "Holgada", "Escote en pico"]}
    assert datos["piezas"]["numero"] == 8
    assert datos["piezas"]["nombres"] == ["delantero", "espalda", "manga"]
    assert len(datos["hoja"]["viewbox"]) == 4
    assert datos["hoja"]["ancho_cm"] > 0 and datos["hoja"]["alto_cm"] > 0

    # Los tres ficheros se sirven, con su tipo
    for url, tipo in ((datos["piezas"]["svg"], "image/svg+xml"),
                      (datos["hoja"]["svg"], "image/svg+xml"),
                      (datos["hoja"]["pdf"], "application/pdf")):
        f = cliente.get(url)
        assert f.status_code == 200, url
        assert f.headers["content-type"].startswith(tipo)
    assert cliente.get(datos["hoja"]["pdf"]).content.startswith(b"%PDF")

    # el PDF A4 (descarga principal) y su mapa
    assert datos["a4"]["hojas"] > 0
    a4 = cliente.get(datos["a4"]["pdf"])
    assert a4.status_code == 200 and a4.content.startswith(b"%PDF")
    assert a4.headers["content-type"].startswith("application/pdf")
    mapa = cliente.get(datos["a4"]["mapa"])
    assert mapa.status_code == 200
    assert mapa.headers["content-type"].startswith("image/svg+xml")
    assert "A1" in mapa.text

    # Registro de la interfaz (desviado), nunca el de experimentos
    assert (tmp_path / "registro_interfaz.jsonl").is_file()
    assert REGISTRO_EXPERIMENTOS.read_bytes() == antes


@pytest.mark.parametrize("cuerpo", [
    {"descripcion": ""},
    {"descripcion": "   "},
    {"descripcion": "x" * 501},
    {"descripcion": "una camiseta", "modo": "otro"},
    {},
])
def test_peticiones_invalidas(cliente, tmp_path, cuerpo):
    assert cliente.post("/api/generar", json=cuerpo).status_code == 422
    assert not (tmp_path / "registro_interfaz.jsonl").exists()


@pytest.mark.parametrize("url", [
    "/archivos/../registro_experimentos.jsonl",
    "/archivos/..%2F..%2Fdata/registro_experimentos.jsonl",
    "/archivos/%2E%2E/registro_experimentos.jsonl",
    "/archivos/..%5C..%5Cdata/registro_experimentos.jsonl",
    "/archivos/x/..%2F..%2F..%2F.env",
    "/archivos/x/..%5C..%5C..%5C.env",
    "/archivos/no_existe/no_existe.svg",
    "/archivos/.gitkeep",
    "/archivos/a/b/c.svg",
])
def test_archivos_no_sale_de_data_salida(cliente, url):
    assert cliente.get(url).status_code == 404


def test_archivos_rechaza_extensiones_no_previstas(cliente):
    # Una carpeta real de data/salida con un fichero que no se sirve
    cliente.post("/api/generar", json={"descripcion": "algo"})
    carpetas = [c for c in servicio.SALIDA.iterdir() if c.is_dir()]
    assert carpetas
    carpeta = max(carpetas, key=lambda c: c.stat().st_mtime)
    assert (carpeta / f"{carpeta.name}_specification.json").is_file()
    url = f"/archivos/{carpeta.name}/{carpeta.name}_specification.json"
    assert cliente.get(url).status_code == 404


# --- un solo envio a la vez -------------------------------------------

def test_dos_peticiones_a_la_vez_la_segunda_da_409(cliente, monkeypatch):
    import threading

    dentro, soltar = threading.Event(), threading.Event()
    llamadas = []

    def generar_lento(descripcion, modo="simulado", **_):
        llamadas.append(descripcion)
        dentro.set()
        assert soltar.wait(10)
        return {"estado": "error", "modo": modo}

    monkeypatch.setattr(servicio, "generar", generar_lento)
    resultados = {}

    def primera():
        resultados["primera"] = cliente.post(
            "/api/generar", json={"descripcion": "uno"})

    hilo = threading.Thread(target=primera)
    hilo.start()
    try:
        assert dentro.wait(10)            # la primera esta generando
        segunda = cliente.post("/api/generar", json={"descripcion": "dos"})
        assert segunda.status_code == 409
    finally:
        soltar.set()
        hilo.join(10)
    assert resultados["primera"].status_code == 200
    assert llamadas == ["uno"]            # la segunda no llego al sistema

    # Terminada la primera, se puede volver a pedir
    soltar.set()
    assert cliente.post("/api/generar",
                        json={"descripcion": "tres"}).status_code == 200


def test_un_fallo_libera_el_bloqueo(cliente, monkeypatch):
    def revienta(*_, **__):
        raise RuntimeError("fallo interno")

    monkeypatch.setattr(servicio, "generar", revienta)
    r = cliente.post("/api/generar", json={"descripcion": "uno"})
    assert r.status_code == 200 and r.json()["estado"] == "error"
    assert "fallo interno" not in r.text   # nada tecnico en la respuesta
    assert not servidor.EN_MARCHA.locked()
