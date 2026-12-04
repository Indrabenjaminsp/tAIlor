"""la pagina se ve igual sin conexion.

Nada de lo que carga la pagina sale de 127.0.0.1: ni fuentes de Google ni
scripts de terceros. Y todo lo que referencia existe y se sirve.
"""

import re
import sys
from pathlib import Path

from fastapi.testclient import TestClient

RAIZ_REPO = Path(__file__).resolve().parent.parent
ESTATICO = RAIZ_REPO / "interfaz" / "estatico"
sys.path.insert(0, str(RAIZ_REPO / "interfaz"))

import servidor  # noqa: E402

TEXTOS = [ESTATICO / "index.html", ESTATICO / "estilos.css",
          ESTATICO / "app.js"]


# El espacio de nombres SVG es un identificador: el navegador no lo descarga
ESPACIO_SVG = "http://www.w3.org/2000/svg"


def test_nada_se_carga_de_internet():
    for f in TEXTOS:
        texto = f.read_text(encoding="utf-8").replace(ESPACIO_SVG, "")
        assert not re.search(r"(https?:)?//[a-z0-9.-]+\.[a-z]{2,}", texto,
                             re.IGNORECASE), f.name


def test_fuentes_locales_con_su_licencia():
    fuentes = ESTATICO / "fuentes"
    for nombre in ("CormorantGaramond-wght.ttf",
                   "CormorantGaramond-Italic-wght.ttf", "Figtree-wght.ttf"):
        assert (fuentes / nombre).read_bytes()[:4] == b"\x00\x01\x00\x00"
    for licencia in ("OFL-CormorantGaramond.txt", "OFL-Figtree.txt"):
        assert "SIL Open Font License, Version 1.1" in (
            fuentes / licencia).read_text(encoding="utf-8")


def test_todo_lo_referenciado_se_sirve():
    cliente = TestClient(servidor.app)
    html = (ESTATICO / "index.html").read_text(encoding="utf-8")
    css = (ESTATICO / "estilos.css").read_text(encoding="utf-8")
    urls = set(re.findall(r'(?:src|href)="(/estatico/[^"]+)"', html))
    urls |= {"/estatico/" + u for u in re.findall(r'url\("([^"]+)"\)', css)}
    assert len(urls) >= 8
    for url in urls:
        assert cliente.get(url).status_code == 200, url


def test_paleta_del_diseno():
    css = (ESTATICO / "estilos.css").read_text(encoding="utf-8")
    for color in ("#FBF3EE", "#FFFAF7", "#EFE3D3", "#F0CFCF", "#CFDCCB",
                  "#A8505F", "#7E3743", "#3B2A2E", "#7A646A", "#B08D57"):
        assert color in css, color


def test_hay_forma_de_volver_al_inicio():
    """Parada 1: el logotipo y un boton "Inicio" vuelven a la
    pantalla principal."""
    html = (ESTATICO / "index.html").read_text(encoding="utf-8")
    js = (ESTATICO / "app.js").read_text(encoding="utf-8")
    assert 'id="logo"' in html and 'href="/"' in html
    assert 'id="inicio"' in html and "Volver al inicio" in html
    assert "function volverAlInicio" in js


def test_la_pagina_y_sus_ficheros_se_revalidan():
    """Que el navegador no se quede con un app.js antiguo (2026-11-17)."""
    cliente = TestClient(servidor.app)
    for url in ("/", "/estatico/app.js", "/estatico/estilos.css"):
        assert cliente.get(url).headers.get("cache-control") == "no-cache", url
