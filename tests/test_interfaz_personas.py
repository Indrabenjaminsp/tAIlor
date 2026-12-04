"""personas y medidas en la interfaz (rutas de la API y la pasada con
un cuerpo). Las personas se guardan en una carpeta temporal: ninguna llega
a data/cuerpos/. Modelo simulado: sin red ni coste."""

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

RAIZ_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ_REPO / "interfaz"))

import servicio  # noqa: E402
import servidor  # noqa: E402
import cuerpos  # noqa: E402


@pytest.fixture
def cliente(tmp_path, monkeypatch):
    monkeypatch.setattr(cuerpos, "CARPETA", tmp_path / "cuerpos")
    monkeypatch.setattr(servicio, "REGISTRO_INTERFAZ", tmp_path / "r.jsonl")
    return TestClient(servidor.app)


def _medidas(**cambios):
    m = cuerpos.campos_por_defecto()      # lo que envia el formulario
    m.update(cambios)
    return m


def test_definiciones_del_formulario(cliente):
    datos = cliente.get("/api/medidas").json()
    assert [d["numero"] for d in datos] == list(range(1, 26))
    assert [d["clave"] for d in datos] == cuerpos.CLAVES_CAMPOS
    tiro = next(d for d in datos if d["clave"] == "tiro")
    assert tiro["numero"] == 22 and tiro["medio"] == 32.3
    pecho = next(d for d in datos if d["clave"] == "bust")
    assert pecho["nombre"] == "Pecho" and pecho["medio"] == 99.8


def test_crear_listar_leer_y_borrar(cliente, tmp_path):
    assert cliente.get("/api/cuerpos").json() == []
    r = cliente.post("/api/cuerpos", json={"nombre": "Lucia",
                                          "medidas": _medidas(bust=92)}).json()
    assert r == {"estado": "guardado", "fichero": "lucia.yaml",
                 "nombre": "Lucia"}
    assert (tmp_path / "cuerpos" / "lucia.yaml").is_file()
    assert cliente.get("/api/cuerpos").json() == [
        {"fichero": "lucia.yaml", "nombre": "Lucia"}]
    assert cliente.get("/api/cuerpos/lucia.yaml").json()["medidas"]["bust"] == 92
    assert cliente.delete("/api/cuerpos/lucia.yaml").json() == {
        "estado": "borrado"}
    assert cliente.get("/api/cuerpos").json() == []


def test_errores_y_avisos(cliente):
    r = cliente.post("/api/cuerpos", json={"nombre": "",
                                          "medidas": _medidas()}).json()
    assert r["estado"] == "errores"
    r = cliente.post("/api/cuerpos", json={"nombre": "Ana",
                                          "medidas": _medidas(hips=20)}).json()
    assert r["estado"] == "avisos" and set(r["avisos"]) == {"hips"}
    r = cliente.post("/api/cuerpos", json={"nombre": "Ana", "confirmar_avisos": True,
                                          "medidas": _medidas(hips=20)}).json()
    assert r["estado"] == "guardado"


@pytest.mark.parametrize("url", ["/api/cuerpos/no.yaml",
                                 "/api/cuerpos/..%2F..%2F.env",
                                 "/api/cuerpos/..%5Cr.jsonl"])
def test_rutas_fuera_o_inexistentes(cliente, url):
    assert cliente.get(url).status_code == 404
    assert cliente.delete(url).status_code == 404


def test_editar_un_perfil_que_no_existe(cliente):
    r = cliente.post("/api/cuerpos", json={"nombre": "Ana", "medidas": _medidas(),
                                          "sobrescribir": "no_existe.yaml"})
    assert r.status_code == 404


def test_pasada_con_una_persona(cliente, tmp_path):
    cliente.post("/api/cuerpos", json={"nombre": "Lucia",
                                      "medidas": _medidas(bust=92)})
    datos = cliente.post("/api/generar", json={
        "descripcion": "una camiseta", "cuerpo": "lucia.yaml"}).json()
    assert datos["estado"] == "ok" and datos["cuerpo"] == "Lucia"
    linea = (tmp_path / "r.jsonl").read_text(encoding="utf-8")
    assert '"medidas": "lucia.yaml"' in linea      # el nombre, no las medidas


def test_pasada_con_el_cuerpo_medio(cliente):
    datos = cliente.post("/api/generar", json={"descripcion": "algo"}).json()
    assert datos["estado"] == "ok" and datos["cuerpo"] is None


def test_persona_borrada_da_mensaje_amable(cliente, monkeypatch):
    def no_llamar(*a, **k):
        raise AssertionError("no se debe llamar al sistema")
    monkeypatch.setattr(servicio, "generar_desde_texto", no_llamar)
    datos = cliente.post("/api/generar", json={
        "descripcion": "una camiseta", "cuerpo": "nadie.yaml"}).json()
    assert datos["estado"] == "error"
    assert datos["titulo"] == "No encuentro esas medidas"


def test_la_pagina_carga_el_panel(cliente):
    html = cliente.get("/").text
    for id_ in ("personas", "lista-personas", "anadir-persona", "para",
                "dialogo-cuerpo", "ficha-campos"):
        assert f'id="{id_}"' in html
    for js in ("maniqui_medidas.js", "personas.js"):
        assert cliente.get(f"/estatico/{js}").status_code == 200


def test_el_dibujo_tiene_las_del_formulario():
    js = (RAIZ_REPO / "interfaz" / "estatico" / "maniqui_medidas.js").read_text(
        encoding="utf-8")
    for clave in cuerpos.CLAVES_CAMPOS:
        assert f"  {clave}: {{d:" in js, clave
    for clave in ("crotch_hip_diff", "arm_pose_angle"):
        assert f"  {clave}: {{d:" not in js, clave


def test_leer_devuelve_el_tiro_y_guarda_las_26(cliente, tmp_path):
    r = cliente.post("/api/cuerpos", json={
        "nombre": "Lucia", "medidas": _medidas(tiro=30, hips_line=21)}).json()
    assert r["estado"] == "guardado"
    medidas = cliente.get("/api/cuerpos/lucia.yaml").json()["medidas"]
    assert medidas["tiro"] == pytest.approx(30)
    assert set(medidas) == set(cuerpos.CLAVES_CAMPOS)
    assert cuerpos.leer("lucia.yaml")["medidas"]["crotch_hip_diff"] ==         pytest.approx(9)
