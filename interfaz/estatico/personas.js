// Panel "Para quién" y ficha de medidas de cada persona.
// El cuerpo medio va siempre primero y es el elegido por defecto. Las medidas
// se guardan en data/cuerpos/ de este ordenador (fuera de git).

const personas = {
  lista: document.getElementById("lista-personas"),
  panel: document.getElementById("personas"),
  botonPara: document.getElementById("para"),
  dialogo: document.getElementById("dialogo-cuerpo"),
  medidas: [],                    // definiciones de /api/medidas
  elegida: {fichero: null, nombre: "Cuerpo medio"},
  editando: null,                 // fichero que se edita, o null si es nueva
  svg: null,
};

const MEDIO = {fichero: null, nombre: "Cuerpo medio"};
const CLAVE_ELEGIDA = "tailor.persona";

function textoNumero(v) {
  return String(v).replace(".", ",");
}

function leerNumero(texto) {
  return Number(String(texto).trim().replace(",", "."));
}

function guardarEleccion() {
  try { localStorage.setItem(CLAVE_ELEGIDA, personas.elegida.fichero || ""); } catch {}
}

function elegirPersona(p) {
  personas.elegida = p;
  guardarEleccion();
  personas.lista.querySelectorAll(".persona").forEach((b) =>
    b.setAttribute("aria-pressed", String((b.dataset.fichero || null) === p.fichero)));
  personas.botonPara.replaceChildren("Para: ", Object.assign(
    document.createElement("strong"), {textContent: p.fichero ? p.nombre : "Cuerpo medio de referencia"}));
  document.body.classList.remove("panel-abierto");
}

function filaPersona(p) {
  const li = document.createElement("li");
  const b = document.createElement("button");
  b.type = "button";
  b.className = "persona";
  b.dataset.fichero = p.fichero || "";
  b.textContent = p.nombre;
  b.addEventListener("click", () => elegirPersona(p));
  li.append(b);
  if (p.fichero) {
    const e = document.createElement("button");
    e.type = "button";
    e.className = "editar";
    e.setAttribute("aria-label", `Editar las medidas de ${p.nombre}`);
    e.title = "Editar medidas";
    e.innerHTML = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 20h9"/><path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4Z"/></svg>';
    e.addEventListener("click", () => abrirFicha(p));
    li.append(e);
  } else {
    const nota = document.createElement("span");
    nota.className = "persona-nota";
    nota.textContent = "de referencia";
    b.append(nota);
  }
  return li;
}

async function cargarPersonas(elegirFichero) {
  let lista = [];
  try {
    const r = await fetch("/api/cuerpos");
    if (r.ok) lista = await r.json();
  } catch {}
  personas.lista.replaceChildren(filaPersona(MEDIO), ...lista.map(filaPersona));
  let fichero = elegirFichero;
  if (fichero === undefined) {
    try { fichero = localStorage.getItem(CLAVE_ELEGIDA) || null; } catch { fichero = null; }
  }
  elegirPersona(lista.find((p) => p.fichero === fichero) || MEDIO);
}

// --- Ficha de medidas -------------------------------------------------------

const ficha = {
  form: document.getElementById("ficha-cuerpo"),
  titulo: document.getElementById("ficha-titulo"),
  nombre: document.getElementById("ficha-nombre"),
  dibujo: document.getElementById("ficha-dibujo"),
  campos: document.getElementById("ficha-campos"),
  mensajes: document.getElementById("ficha-mensajes"),
  guardar: document.getElementById("ficha-guardar"),
  borrar: document.getElementById("ficha-borrar"),
};

function activarCampo(clave) {
  ficha.campos.querySelectorAll(".campo-medida").forEach((c) =>
    c.classList.toggle("activa", c.dataset.clave === clave));
  if (personas.svg) resaltarMedida(personas.svg, clave);
}

function construirCampos() {
  ficha.campos.replaceChildren();
  let grupo = null, fieldset = null;
  for (const m of personas.medidas) {
    if (m.grupo !== grupo) {
      grupo = m.grupo;
      fieldset = document.createElement("fieldset");
      const legend = document.createElement("legend");
      legend.textContent = grupo;
      fieldset.append(legend);
      ficha.campos.append(fieldset);
    }
    const c = document.createElement("div");
    c.className = "campo-medida";
    c.dataset.clave = m.clave;
    c.innerHTML = `
      <label for="m-${m.clave}"><span class="num">${m.numero}</span><span class="nombre-medida"></span></label>
      <span class="entrada"><input id="m-${m.clave}" name="${m.clave}" inputmode="decimal"
        autocomplete="off" placeholder="${textoNumero(m.medio)}"><span class="unidad">${m.unidad === "grados" ? "°" : "cm"}</span></span>
      <p class="ayuda"></p><p class="aviso-campo"></p>`;
    c.querySelector(".nombre-medida").textContent = m.nombre;
    c.querySelector(".ayuda").textContent = m.explicacion;
    const input = c.querySelector("input");
    input.addEventListener("focus", () => activarCampo(m.clave));
    input.addEventListener("input", () => c.classList.remove("con-aviso"));
    fieldset.append(c);
  }
  personas.svg = dibujarManiqui(personas.medidas, (clave) => {
    const input = document.getElementById(`m-${clave}`);
    input.focus();
    input.scrollIntoView({block: "center", behavior: "smooth"});
  });
  ficha.dibujo.replaceChildren(personas.svg);
}

function mostrarMensajes(lista, clase, extra) {
  ficha.mensajes.replaceChildren();
  ficha.mensajes.className = "ficha-mensajes " + (clase || "");
  if (!lista.length) return;
  const ul = document.createElement("ul");
  for (const t of lista) ul.append(Object.assign(document.createElement("li"), {textContent: t}));
  ficha.mensajes.append(ul);
  if (extra) ficha.mensajes.append(extra);
}

async function abrirFicha(p) {
  if (!personas.medidas.length) return;
  personas.editando = p ? p.fichero : null;
  ficha.titulo.textContent = p ? `Medidas de ${p.nombre}` : "Nueva persona";
  ficha.nombre.value = p ? p.nombre : "";
  ficha.borrar.hidden = !p;
  mostrarMensajes([]);
  ficha.campos.querySelectorAll("input").forEach((i) => { i.value = ""; });
  ficha.campos.querySelectorAll(".con-aviso").forEach((c) => c.classList.remove("con-aviso"));
  if (p) {
    try {
      const datos = await (await fetch(`/api/cuerpos/${encodeURIComponent(p.fichero)}`)).json();
      for (const m of personas.medidas) {
        const v = datos.medidas[m.clave];
        // Lo que coincide con el cuerpo medio se queda en gris (sin tocar)
        if (Math.abs(v - m.medio) > 0.05) document.getElementById(`m-${m.clave}`).value = textoNumero(v);
      }
    } catch {
      mostrarMensajes(["No he podido leer sus medidas."], "error");
    }
  }
  activarCampo(null);
  personas.dialogo.showModal();
  ficha.nombre.focus();
}

function recogerMedidas() {
  // Un campo sin tocar vale lo del cuerpo medio (lo que se ve en gris)
  const medidas = {}, malas = [];
  for (const m of personas.medidas) {
    const texto = document.getElementById(`m-${m.clave}`).value.trim();
    const v = texto === "" ? m.medio : leerNumero(texto);
    if (texto !== "" && !Number.isFinite(v)) malas.push(`«${m.nombre}» tiene que ser un número.`);
    // Tiro en blanco: el servidor usa de cadera a entrepierna del cuerpo
    // medio, aunque se haya cambiado la altura de cadera
    medidas[m.clave] = texto === "" && m.clave === "tiro" ? null : v;
  }
  return {medidas, malas};
}

async function enviarFicha(confirmar) {
  const {medidas, malas} = recogerMedidas();
  if (malas.length) return mostrarMensajes(malas, "error");
  ficha.guardar.disabled = true;
  ficha.guardar.textContent = "Comprobando las medidas…";
  mostrarMensajes(["Estoy probando una camiseta y un pantalón con estas medidas. Tarda unos segundos."], "info");
  let datos = null;
  try {
    const r = await fetch("/api/cuerpos", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({nombre: ficha.nombre.value, medidas,
        sobrescribir: personas.editando, confirmar_avisos: confirmar}),
    });
    datos = r.ok ? await r.json() : null;
  } catch {}
  ficha.guardar.disabled = false;
  ficha.guardar.textContent = "Guardar";
  if (!datos) return mostrarMensajes(["No he podido guardar. Prueba otra vez."], "error");
  if (datos.estado === "errores") return mostrarMensajes(datos.errores, "error");
  if (datos.estado === "avisos") {
    for (const clave of Object.keys(datos.avisos)) {
      const c = ficha.campos.querySelector(`[data-clave="${clave}"]`);
      c.classList.add("con-aviso");
      c.querySelector(".aviso-campo").textContent = datos.avisos[clave];
    }
    const igual = document.createElement("button");
    igual.type = "button";
    igual.className = "boton-secundario";
    igual.textContent = "Guardar igualmente";
    igual.addEventListener("click", () => enviarFicha(true));
    return mostrarMensajes(Object.values(datos.avisos), "aviso", igual);
  }
  personas.dialogo.close();
  await cargarPersonas(datos.fichero);
}

ficha.form.addEventListener("submit", (e) => {
  e.preventDefault();
  enviarFicha(false);
});

document.getElementById("ficha-cerrar").addEventListener("click", () => personas.dialogo.close());
document.getElementById("ficha-cancelar").addEventListener("click", () => personas.dialogo.close());

ficha.borrar.addEventListener("click", async () => {
  const nombre = ficha.nombre.value || "esta persona";
  if (!confirm(`¿Borrar a ${nombre} y sus medidas? No se puede deshacer.`)) return;
  try {
    await fetch(`/api/cuerpos/${encodeURIComponent(personas.editando)}`, {method: "DELETE"});
  } catch {}
  personas.dialogo.close();
  const sigue = personas.elegida.fichero !== personas.editando;
  await cargarPersonas(sigue ? personas.elegida.fichero : null);
});

document.getElementById("anadir-persona").addEventListener("click", () => abrirFicha(null));

// En movil el panel es un cajon: "Para: ..." lo abre
personas.botonPara.addEventListener("click", () => {
  document.body.classList.toggle("panel-abierto");
  const primera = personas.lista.querySelector('.persona[aria-pressed="true"]');
  if (primera) primera.focus();
});
document.getElementById("cerrar-panel").addEventListener("click", () =>
  document.body.classList.remove("panel-abierto"));

async function iniciarPersonas() {
  try {
    const r = await fetch("/api/medidas");
    if (r.ok) personas.medidas = await r.json();
  } catch {}
  if (personas.medidas.length) construirCampos();
  await cargarPersonas();
}

iniciarPersonas();
