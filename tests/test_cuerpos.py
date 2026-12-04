"""perfiles de cuerpo con nombre (src/cuerpos.py).

Todo en carpetas temporales: ningun perfil de prueba llega a data/cuerpos/.
"""

import yaml
import pytest

import cuerpos
from cuerpos import PerfilConAvisos, PerfilInvalido
from generar_esquema import CAMISETA
from modelo_simulado import RESPUESTA_E1, ClienteSimulado, respuesta_simulada
from motor_pygarment import CUERPO_NEUTRO_YAML, RAIZ_REPO
from pipeline import generar_desde_texto

MEDIO = yaml.safe_load(CUERPO_NEUTRO_YAML.read_text(encoding="utf-8"))["body"]


# --- Las 26 medidas -----------------------------------------------------------

def test_son_las_26_de_garmentcode():
    assert len(cuerpos.MEDIDAS) == 26
    assert len(set(cuerpos.CLAVES)) == 26
    assert set(cuerpos.CLAVES) == set(MEDIO)


def test_cada_medida_tiene_nombre_y_explicacion():
    for clave, grupo, nombre, unidad, explicacion in cuerpos.MEDIDAS:
        assert grupo in ("Contornos", "Anchos de espalda", "Distancias",
                         "Ángulos")
        assert nombre and len(explicacion) > 20, clave
        assert unidad == ("grados" if grupo == "Ángulos" else "cm"), clave


def test_por_defecto_es_el_cuerpo_medio():
    assert cuerpos.medidas_por_defecto() == {
        k: float(v) for k, v in MEDIO.items()}


# --- Nombres ------------------------------------------------------------------

@pytest.mark.parametrize("nombre, fichero", [
    ("Lucia", "lucia.yaml"),
    ("María José", "maria_jose.yaml"),
    ("Ana-Belén 2", "ana_belen_2.yaml"),
    ("  Íñigo  ", "inigo.yaml"),
])
def test_fichero_de(nombre, fichero):
    assert cuerpos.fichero_de(nombre) == fichero
    assert cuerpos.validar_nombre(nombre) == []


@pytest.mark.parametrize("nombre", [
    "", "   ", "a" * 41, "Lucia!", "../etc", "_x", "x_", "a/b", "mean all",
])
def test_nombres_no_validos(nombre):
    assert cuerpos.validar_nombre(nombre)


# --- Medidas ------------------------------------------------------------------

def _con(**cambios):
    m = cuerpos.medidas_por_defecto()
    m.update(cambios)
    return m


def test_medidas_del_cuerpo_medio_validas():
    assert cuerpos.validar_medidas(cuerpos.medidas_por_defecto()) == []


@pytest.mark.parametrize("cambios", [
    {"bust": None}, {"bust": "mucho"}, {"bust": -3}, {"bust": 0},
    {"bust": float("nan")}, {"bust": True}, {"shoulder_incl": 120},
    {"hip_inclination": -1}, {"inventada": 3},
])
def test_medidas_no_validas(cambios):
    errores = cuerpos.validar_medidas(_con(**cambios))
    assert len(errores) == 1
    assert "_" not in errores[0] or "inventada" in errores[0]


def test_falta_una_medida():
    m = cuerpos.medidas_por_defecto()
    del m["wrist"]
    assert cuerpos.validar_medidas(m) == ["Falta la medida «Muñeca»."]


def test_texto_numerico_se_acepta():
    assert cuerpos.validar_medidas(_con(bust="95.5")) == []


# --- Guardar, leer, listar, borrar -------------------------------------------

def test_guardar_y_leer(tmp_path):
    ruta = cuerpos.guardar("Lucia", _con(bust=92.0), carpeta=tmp_path)
    assert ruta == tmp_path / "lucia.yaml"
    datos = yaml.safe_load(ruta.read_text(encoding="utf-8"))
    assert datos["nombre"] == "Lucia" and set(datos["body"]) == set(MEDIO)
    perfil = cuerpos.leer("lucia.yaml", carpeta=tmp_path)
    assert perfil["nombre"] == "Lucia" and perfil["medidas"]["bust"] == 92.0
    assert cuerpos.listar(carpeta=tmp_path) == [
        {"fichero": "lucia.yaml", "nombre": "Lucia"}]


def test_el_perfil_guardado_sirve_al_pipeline(tmp_path):
    ruta = cuerpos.guardar("Lucia", _con(bust=92.0), carpeta=tmp_path)
    cliente = ClienteSimulado([RESPUESTA_E1, respuesta_simulada(CAMISETA)])
    r = generar_desde_texto("una camiseta", cliente=cliente,
                            ruta_registro=tmp_path / "r.jsonl", prenda=None,
                            cuerpo=ruta)
    assert r["patron_generado"] and r["medidas"] == "lucia.yaml"


def test_no_se_guarda_si_no_valida(tmp_path):
    with pytest.raises(PerfilInvalido) as e:
        cuerpos.guardar("Lucia", _con(bust=-1), carpeta=tmp_path)
    assert e.value.errores == ["«Pecho» tiene que ser mayor que 0."]
    assert not (tmp_path / "lucia.yaml").exists()


def test_no_se_guarda_si_el_patron_no_sale(tmp_path):
    """Pecho de 5 cm: PyGarment no puede construir la camiseta (comprobado
    a mano el 2026-11-13)."""
    with pytest.raises(PerfilInvalido) as e:
        cuerpos.guardar("Lucia", _con(bust=5.0), confirmar_avisos=True,
                        carpeta=tmp_path)
    assert "camiseta" in e.value.errores[0]
    assert "centímetros" in e.value.errores[0]
    assert not (tmp_path / "lucia.yaml").exists()


def test_nombre_repetido(tmp_path):
    cuerpos.guardar("Lucia", _con(), carpeta=tmp_path)
    with pytest.raises(PerfilInvalido) as e:
        cuerpos.guardar("LUCIA", _con(), carpeta=tmp_path)
    assert e.value.errores == ["Ya hay una persona con ese nombre."]


def test_editar_y_renombrar(tmp_path):
    cuerpos.guardar("Lucia", _con(), carpeta=tmp_path)
    cuerpos.guardar("Lucia", _con(bust=90.0), sobrescribir="lucia.yaml",
                    carpeta=tmp_path)
    assert cuerpos.leer("lucia.yaml", tmp_path)["medidas"]["bust"] == 90.0
    cuerpos.guardar("Lucia B", _con(bust=91.0), sobrescribir="lucia.yaml",
                    carpeta=tmp_path)
    assert [p["fichero"] for p in cuerpos.listar(tmp_path)] == ["lucia_b.yaml"]


def test_borrar_y_rutas_fuera_de_la_carpeta(tmp_path):
    cuerpos.guardar("Lucia", _con(), carpeta=tmp_path)
    cuerpos.borrar("lucia.yaml", carpeta=tmp_path)
    assert cuerpos.listar(tmp_path) == []
    for malo in ("lucia.yaml", "../r.jsonl", "..\\x.yaml", "x.txt"):
        with pytest.raises(FileNotFoundError):
            cuerpos.ruta(malo, carpeta=tmp_path)


def test_listar_ignora_ficheros_rotos(tmp_path):
    (tmp_path / "roto.yaml").write_text("nombre: [sin cerrar", encoding="utf-8")
    cuerpos.guardar("Ana", _con(), carpeta=tmp_path)
    assert [p["nombre"] for p in cuerpos.listar(tmp_path)] == ["Ana"]


def test_carpeta_de_perfiles_fuera_de_git():
    gitignore = (RAIZ_REPO / ".gitignore").read_text(encoding="utf-8")
    assert "data/cuerpos/" in gitignore.splitlines()
    assert cuerpos.CARPETA == RAIZ_REPO / "data" / "cuerpos"


# --- A y B (2026-11-13): pantalon base, limite de tiempo y avisos -----

def test_avisos_fuera_de_la_mitad_o_el_doble():
    assert cuerpos.avisos(cuerpos.medidas_por_defecto()) == {}
    a = cuerpos.avisos(_con(hips=20.0, waist=300.0, bust=60.0))
    assert set(a) == {"hips", "waist"}           # 60 > 99,8 / 2: sin aviso
    assert "103,5 cm" in a["hips"] and "centímetros" in a["hips"]


def test_los_angulos_no_avisan():
    assert cuerpos.avisos(_con(hip_inclination=40.0, shoulder_incl=1.0)) == {}


def test_aviso_sin_confirmar_no_guarda(tmp_path):
    with pytest.raises(PerfilConAvisos) as e:
        cuerpos.guardar("Lucia", _con(hips=20.0), carpeta=tmp_path)
    assert set(e.value.avisos) == {"hips"}
    assert not (tmp_path / "lucia.yaml").exists()


def test_aviso_confirmado_guarda_si_el_patron_sale(tmp_path):
    """Cadera de 20 cm: el pantalon base sale igual (comprobado a mano el
    2026-11-13). Con el aviso confirmado, se guarda."""
    ruta = cuerpos.guardar("Lucia", _con(hips=20.0), confirmar_avisos=True,
                           carpeta=tmp_path)
    assert ruta.is_file()


def test_el_pantalon_base_tambien_se_comprueba(tmp_path):
    """Cintura de 300 cm: la camiseta sale, el pantalon se autointersecta
    (comprobado a mano el 2026-11-13)."""
    with pytest.raises(PerfilInvalido) as e:
        cuerpos.guardar("Lucia", _con(waist=300.0), confirmar_avisos=True,
                        carpeta=tmp_path)
    assert "pantalón" in e.value.errores[0] and "cruzan" in e.value.errores[0]


def test_muslo_absurdo_no_se_guarda_ni_cuelga(tmp_path, monkeypatch):
    """Muslo de 5 cm con el pantalon: PyGarment no es determinista aqui
    (comprobado 2026-11-13 y 2026-11-16): unas veces calcula sin fin y otras
    dice en 0,2 s que se cruza. En los dos casos se rechaza, a tiempo."""
    import time
    monkeypatch.setattr(cuerpos, "TIEMPO_MAXIMO", 10)
    inicio = time.monotonic()
    with pytest.raises(PerfilInvalido) as e:
        cuerpos.guardar("Lucia", _con(leg_circ=5.0), confirmar_avisos=True,
                        carpeta=tmp_path)
    assert time.monotonic() - inicio < 2 * 10 + 15     # dos prendas como mucho
    assert ("tarda demasiado" in e.value.errores[0]
            or "cruzan" in e.value.errores[0])
    assert not (tmp_path / "lucia.yaml").exists()


def test_limite_de_tiempo(tmp_path):
    """Determinista: con un limite minusculo, cualquier cuerpo se corta."""
    from motor_pygarment import CUERPO_NEUTRO_YAML
    errores = cuerpos.comprobar_con_patron(CUERPO_NEUTRO_YAML,
                                           tiempo_maximo=0.01)
    assert errores and "tarda demasiado" in errores[0]


# --- Lo que pide el formulario ---------------------

def test_el_formulario_pide_el_tiro_y_no_la_postura_del_brazo():
    claves = cuerpos.CLAVES_CAMPOS
    assert len(claves) == 25
    assert "tiro" in claves and "arm_pose_angle" not in claves
    assert "crotch_hip_diff" not in claves
    # El tiro ocupa el sitio de "de cadera a entrepierna": mismo numero (22)
    assert claves.index("tiro") == cuerpos.CLAVES.index("crotch_hip_diff")


def test_tiro_es_altura_de_cadera_mas_entrepierna():
    campos = cuerpos.campos_por_defecto()
    assert campos["tiro"] == pytest.approx(
        MEDIO["hips_line"] + MEDIO["crotch_hip_diff"])
    # Ida y vuelta: del formulario salen las 26 del cuerpo medio
    assert cuerpos.del_formulario(campos) == pytest.approx(
        cuerpos.medidas_por_defecto())


def test_del_formulario_calcula_la_entrepierna_y_fija_el_brazo():
    campos = cuerpos.campos_por_defecto()
    campos.update(tiro=30.0, hips_line=20.0)
    medidas = cuerpos.del_formulario(campos)
    assert medidas["crotch_hip_diff"] == pytest.approx(10.0)
    assert medidas["arm_pose_angle"] == MEDIO["arm_pose_angle"]
    assert set(medidas) == set(cuerpos.CLAVES)


def test_tiro_en_blanco_deja_la_entrepierna_del_cuerpo_medio():
    campos = cuerpos.campos_por_defecto()
    campos.update(tiro=None, hips_line=20.0)
    medidas = cuerpos.del_formulario(campos)
    assert medidas["crotch_hip_diff"] == MEDIO["crotch_hip_diff"]


@pytest.mark.parametrize("tiro", [20.0, 15.0])
def test_tiro_no_mayor_que_la_altura_de_cadera(tiro):
    campos = cuerpos.campos_por_defecto()
    campos.update(tiro=tiro, hips_line=20.0)
    with pytest.raises(PerfilInvalido) as e:
        cuerpos.del_formulario(campos)
    assert "«Tiro» tiene que ser mayor que «Altura de cadera»" in e.value.errores[0]


def test_tiro_que_no_es_numero():
    campos = cuerpos.campos_por_defecto()
    campos["tiro"] = "mucho"
    with pytest.raises(PerfilInvalido) as e:
        cuerpos.del_formulario(campos)
    assert e.value.errores == ["«Tiro» tiene que ser un número."]


def test_la_postura_del_brazo_no_se_acepta_en_el_formulario():
    campos = cuerpos.campos_por_defecto()
    campos["arm_pose_angle"] = 30.0
    with pytest.raises(PerfilInvalido):
        cuerpos.del_formulario(campos)


def test_aviso_si_la_entrepierna_queda_rara():
    """Tiro y altura de cadera normales por separado, pero de cadera a
    entrepierna queda en 1 cm (menos de la mitad de 8,8): avisa en el tiro."""
    campos = cuerpos.campos_por_defecto()
    campos.update(tiro=25.0, hips_line=24.0)
    a = cuerpos.avisos_formulario(campos, cuerpos.del_formulario(campos))
    assert set(a) == {"tiro"} and "1,0 cm" in a["tiro"]


def test_guardar_desde_el_formulario(tmp_path):
    campos = cuerpos.campos_por_defecto()
    campos.update(tiro=30.0, hips_line=21.0)
    ruta = cuerpos.guardar_formulario("Lucia", campos, carpeta=tmp_path)
    body = yaml.safe_load(ruta.read_text(encoding="utf-8"))["body"]
    assert set(body) == set(MEDIO)
    assert body["crotch_hip_diff"] == pytest.approx(9.0)
    assert body["arm_pose_angle"] == MEDIO["arm_pose_angle"]
    leido = cuerpos.al_formulario(cuerpos.leer("lucia.yaml", tmp_path)["medidas"])
    assert leido["tiro"] == pytest.approx(30.0)


def test_la_postura_del_brazo_no_cambia_el_patron_2d(tmp_path):
    """Por eso no se pide: solo coloca las mangas en 3D. Comprobado
    el 2026-11-21 con 30 y 60 grados: mismas piezas, misma forma."""
    from generar_esquema import diseno_base
    from motor_pygarment import BodyParameters, MetaGarment

    def piezas(angulo):
        datos = yaml.safe_load(CUERPO_NEUTRO_YAML.read_text(encoding="utf-8"))
        datos["body"]["arm_pose_angle"] = angulo
        ruta = tmp_path / f"c{angulo:.0f}.yaml"
        ruta.write_text(yaml.safe_dump(datos), encoding="utf-8")
        return MetaGarment("x", BodyParameters(str(ruta)),
                           diseno_base(CAMISETA)).assembly().pattern["panels"]

    a, b = piezas(30.0), piezas(60.0)
    assert sorted(a) == sorted(b)
    for k in a:
        assert a[k]["vertices"] == b[k]["vertices"], k
        assert a[k]["edges"] == b[k]["edges"], k
