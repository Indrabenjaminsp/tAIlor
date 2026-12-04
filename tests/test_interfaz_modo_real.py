"""el modo real de la interfaz, SIN llamar al modelo.

En todos los tests la funcion del pipeline queda sustituida: ninguna llamada
sale a la API, aunque haya clave en .env.
"""

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

RAIZ_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ_REPO / "interfaz"))

import servicio  # noqa: E402
import servidor  # noqa: E402


@pytest.fixture
def llamadas(monkeypatch, tmp_path):
    """Sustituye generar_desde_texto: apunta los argumentos y devuelve una
    pasada sin prenda (no hace falta PyGarment)."""
    vistas = []

    def falsa(descripcion, **kwargs):
        vistas.append(kwargs)
        return {"prenda_detectada": None, "valido": False, "parametros": None,
                "patron_generado": None, "patron": None, "verificaciones": {},
                "correcciones": [{"tipo": "validacion", "reintento": False}],
                "error": "x"}

    monkeypatch.setattr(servicio, "generar_desde_texto", falsa)
    monkeypatch.setattr(servicio, "REGISTRO_INTERFAZ",
                        tmp_path / "registro_interfaz.jsonl")
    return vistas


def test_real_sin_cliente_y_al_registro_de_la_interfaz(llamadas):
    servicio.generar("una camiseta", "real")
    (kwargs,) = llamadas
    assert kwargs.get("cliente") is None        # el sistema crea el real
    assert kwargs["prenda"] is None              # dos etapas
    assert kwargs["ruta_registro"] == servicio.REGISTRO_INTERFAZ


def test_simulado_con_cliente_simulado(llamadas):
    servicio.generar("una camiseta", "simulado")
    (kwargs,) = llamadas
    assert type(kwargs["cliente"]).__name__ == "ClienteSimulado"


def test_api_modos(monkeypatch):
    cliente = TestClient(servidor.app)
    monkeypatch.setattr(servicio, "clave_disponible", lambda: True)
    assert cliente.get("/api/modos").json() == {"simulado": True, "real": True}
    monkeypatch.setattr(servicio, "clave_disponible", lambda: False)
    assert cliente.get("/api/modos").json() == {"simulado": True, "real": False}


def test_real_sin_clave_avisa_antes_de_llamar(monkeypatch, llamadas):
    monkeypatch.setattr(servicio, "clave_disponible", lambda: False)
    datos = TestClient(servidor.app).post(
        "/api/generar", json={"descripcion": "una camiseta",
                              "modo": "real"}).json()
    assert llamadas == []                        # no se llamo al sistema
    assert datos["estado"] == "error"
    assert datos["titulo"] == "El modo real no está preparado"
    assert "simulado" in datos["mensaje"]


def test_real_con_clave_llama_al_sistema(monkeypatch, llamadas):
    monkeypatch.setattr(servicio, "clave_disponible", lambda: True)
    datos = TestClient(servidor.app).post(
        "/api/generar", json={"descripcion": "una camiseta",
                              "modo": "real"}).json()
    assert len(llamadas) == 1 and llamadas[0].get("cliente") is None
    assert datos["modo"] == "real"


def test_clave_disponible_lee_el_entorno(monkeypatch, tmp_path):
    monkeypatch.setattr(servicio, "ENV", tmp_path / "no_existe.env")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "   ")
    assert servicio.clave_disponible() is False
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-prueba")
    assert servicio.clave_disponible() is True


def test_la_clave_no_llega_a_la_pagina(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secreta-de-prueba")
    cliente = TestClient(servidor.app)
    for url in ("/", "/api/modos", "/estatico/app.js"):
        assert "sk-secreta-de-prueba" not in cliente.get(url).text
