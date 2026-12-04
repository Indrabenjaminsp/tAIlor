// Interfaz de tAIlor. Cada mensaje es una peticion nueva e independiente.
// selector de modo (simulado por defecto; real solo si hay clave).

const formulario = document.getElementById("formulario");
const campo = document.getElementById("descripcion");
const boton = document.getElementById("enviar");
const vacio = document.getElementById("vacio");
const chat = document.getElementById("chat");
const ejemplos = document.querySelectorAll(".ejemplo");
const logo = document.getElementById("logo");
const inicio = document.getElementById("inicio");

let modo = "simulado";
let realDisponible = false;
const botonesModo = document.querySelectorAll(".modo-selector button");

function elegirModo(nuevo) {
  modo = nuevo;
  botonesModo.forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.modo === modo)));
}

botonesModo.forEach((b) => b.addEventListener("click", () => {
  if (!b.disabled) elegirModo(b.dataset.modo);
}));

// El modo real exige pulsarlo y que haya clave en .env
async function comprobarModos() {
  const real = document.querySelector('.modo-selector [data-modo="real"]');
  try {
    const r = await fetch("/api/modos");
    realDisponible = r.ok && (await r.json()).real === true;
  } catch {
    realDisponible = false;
  }
  real.disabled = !realDisponible || enMarcha;
  real.title = realDisponible
    ? "Llama al modelo de verdad (tiene coste)"
    : "Falta la clave del modelo en este ordenador";
}

function crear(etiqueta, clase, texto) {
  const el = document.createElement(etiqueta);
  if (clase) el.className = clase;
  if (texto !== undefined) el.textContent = texto;
  return el;
}

function bloquear(si) {
  campo.disabled = si;
  boton.disabled = si;
  ejemplos.forEach((b) => { b.disabled = si; });
  inicio.disabled = si;
  enMarcha = si;
  // El modo no se cambia a mitad de una pasada
  botonesModo.forEach((b) => {
    b.disabled = si || (b.dataset.modo === "real" && !realDisponible);
  });
}

let enMarcha = false;

// Volver a la pantalla principal (sin recargar). Mientras se cose un patron
// no se hace nada: la pasada sigue y su respuesta debe verse.
function volverAlInicio() {
  if (enMarcha) return;
  chat.replaceChildren();
  vacio.hidden = false;
  inicio.hidden = true;
  campo.value = "";
  campo.placeholder = "Describe la prenda que quieres coser…";
  window.scrollTo({top: 0});
  campo.focus();
}

function respuestaDeTailor() {
  const fila = crear("div", "respuesta");
  const avatar = crear("div", "avatar");
  const img = crear("img");
  img.src = "/estatico/img/maniqui.svg";
  img.alt = "";
  avatar.append(img);
  const cuerpo = crear("div", "respuesta-cuerpo");
  fila.append(avatar, cuerpo);
  chat.append(fila);
  return cuerpo;
}

const SVG = "http://www.w3.org/2000/svg";

function crearSvg(etiqueta, atributos) {
  const el = document.createElementNS(SVG, etiqueta);
  for (const [k, v] of Object.entries(atributos)) el.setAttribute(k, v);
  return el;
}

function seccion(texto) {
  return crear("div", "seccion", texto);
}

function separador() {
  const s = crear("div", "separador");
  s.setAttribute("aria-hidden", "true");
  s.append(crear("span"));
  return s;
}

function cm(valor) {
  return Math.round(valor).toLocaleString("es-ES");
}

function lineaPiezas(piezas) {
  if (!piezas.nombres || !piezas.nombres.length) return null;
  const n = piezas.nombres;
  const lista = n.length === 1 ? n[0] : n.slice(0, -1).join(", ") + " y " + n[n.length - 1];
  return crear("p", "nota", `${piezas.numero} piezas: ${lista}.`);
}

function tarjetaOk(datos) {
  const tarjeta = crear("div", "tarjeta tarjeta-resultado");

  // Columna izquierda: como te he entendido y como queda el patron
  const izquierda = crear("div", "columna-principal");
  izquierda.append(seccion("Así te he entendido"));
  const prenda = crear("div", "prenda");
  prenda.append(crear("span", "prenda-nombre", datos.prenda.nombre || "Tu prenda"));
  for (const d of datos.prenda.detalles) prenda.append(crear("span", "chip", d));
  izquierda.append(prenda);
  // Para quien
  izquierda.append(crear("p", "nota para-quien",
    "Para: " + (datos.cuerpo || "cuerpo medio de referencia")));
  izquierda.append(separador(), seccion("Así queda el patrón"));
  const marco = crear("div", "marco-piezas");
  const img = crear("img");
  img.src = datos.piezas.svg;
  img.alt = "Piezas del patrón";
  marco.append(img);
  izquierda.append(marco);
  const linea = lineaPiezas(datos.piezas);
  if (linea) izquierda.append(linea);
  if (datos.modo === "simulado") {
    izquierda.append(crear("p", "aviso-simulado", "Respuesta de ejemplo (modo simulado)"));
  }

  // Columna derecha: hoja de impresion
  // Para imprimir: el PDF en folios A4 es la descarga
  // principal; la hoja completa de PyGarment, la segunda opcion
  const derecha = crear("div", "columna-hoja");
  derecha.append(seccion("Para imprimir"));
  const mapa = crear("img", "hoja-vista");
  mapa.src = datos.a4.mapa;
  mapa.alt = `Mapa de las ${datos.a4.hojas} hojas A4 del patrón`;
  derecha.append(mapa);
  derecha.append(crear("p", "nota",
    `${datos.a4.hojas} hojas A4, más portada e instrucciones. ` +
    "Imprime al 100 % (tamaño real)."));
  const enlace = crear("a", "boton-principal", "Descargar PDF (A4)");
  enlace.href = datos.a4.pdf;
  enlace.download = "";
  derecha.append(enlace);
  const grande = crear("a", "enlace-secundario",
    `o la hoja completa de ${cm(datos.hoja.ancho_cm)} × ${cm(datos.hoja.alto_cm)} cm, para imprimir en plóter`);
  grande.href = datos.hoja.pdf;
  grande.download = "";
  derecha.append(grande);

  tarjeta.append(izquierda, derecha);
  return tarjeta;
}

// Tarjeta de espera: sin fases inventadas, el sistema no las da
function tarjetaEspera() {
  const tarjeta = crear("div", "tarjeta espera");
  tarjeta.setAttribute("role", "status");
  const titulo = crear("div", "espera-titulo", "Cosiendo tu patrón");
  const puntos = crear("span", "puntos");
  puntos.setAttribute("aria-hidden", "true");
  puntos.append(crear("span"), crear("span"), crear("span"));
  titulo.append(puntos);
  const hilo = crearSvg("svg", {class: "hilo", viewBox: "0 0 400 10",
    preserveAspectRatio: "none", "aria-hidden": "true"});
  hilo.append(crearSvg("line", {x1: 0, y1: 5, x2: 400, y2: 5}));
  tarjeta.append(titulo, hilo, crear("p", "nota",
    "Tarda unos segundos, sobre todo la primera vez. No cierres esta pantalla."));
  return tarjeta;
}

// Cuando no se puede generar: titulo, explicacion, la lista de lo
// que si se sabe hacer (si toca) y un ejemplo para pulsar. Sin patron.
function tarjetaNoSePuede(datos) {
  const tarjeta = crear("div", "tarjeta no-se-puede");
  tarjeta.append(crear("div", "aviso-titulo", datos.titulo));
  tarjeta.append(crear("p", "aviso-texto", datos.mensaje));
  if (datos.lista && datos.lista.length) {
    const lista = crear("div", "aviso-lista");
    for (const p of datos.lista) lista.append(crear("span", "chip", p));
    tarjeta.append(lista);
  }
  if (datos.sugerencia) {
    if (datos.lista) tarjeta.append(separador());
    const fila = crear("div", "aviso-sugerencia", (datos.prefijo || "Prueba con") + " ");
    const ejemplo = crear("button", "ejemplo", datos.sugerencia);
    ejemplo.type = "button";
    ejemplo.addEventListener("click", () => enviar(datos.sugerencia));
    fila.append(ejemplo);
    tarjeta.append(fila);
  }
  return tarjeta;
}

// Si ni siquiera llega la respuesta del servidor
const SIN_RESPUESTA = {
  titulo: "Algo ha fallado por mi parte",
  mensaje: "No consigo hablar con el servidor. Prueba otra vez en un momento.",
};

function pintarResultado(cuerpo, datos) {
  cuerpo.replaceChildren();
  if (datos && datos.estado === "ok") {
    cuerpo.append(crear("p", null, "¡Listo! Así te he entendido y así sale el patrón."));
    cuerpo.append(tarjetaOk(datos));
  } else {
    cuerpo.append(tarjetaNoSePuede(datos && datos.titulo ? datos : SIN_RESPUESTA));
  }
}

async function enviar(descripcion) {
  descripcion = descripcion.trim();
  if (!descripcion || boton.disabled) return;

  vacio.hidden = true;
  inicio.hidden = false;
  chat.append(crear("div", "globo-usuaria", descripcion));
  const cuerpo = respuestaDeTailor();
  cuerpo.append(tarjetaEspera());
  campo.value = "";
  campo.placeholder = "Describe otra prenda…";
  bloquear(true);

  try {
    const r = await fetch("/api/generar", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({descripcion, modo,
        cuerpo: (typeof personas !== "undefined" && personas.elegida.fichero) || null}),
    });
    if (r.status === 409) {
      // Segunda barrera: el servidor ya tiene una pasada en marcha
      cuerpo.replaceChildren(crear("p", null,
        "Ya estoy cosiendo otro patrón. Espera a que termine y vuelve a pedírmelo."));
    } else {
      pintarResultado(cuerpo, r.ok ? await r.json() : null);
    }
  } catch {
    pintarResultado(cuerpo, null);
  } finally {
    bloquear(false);
    campo.focus();
    cuerpo.scrollIntoView({behavior: "smooth", block: "start"});
  }
}

logo.addEventListener("click", (evento) => {
  evento.preventDefault();
  volverAlInicio();
});
inicio.addEventListener("click", volverAlInicio);

formulario.addEventListener("submit", (evento) => {
  evento.preventDefault();
  enviar(campo.value);
});

// Los ejemplos rellenan el campo y lo envian
ejemplos.forEach((b) => b.addEventListener("click", () => {
  campo.value = b.textContent;
  enviar(b.textContent);
}));

comprobarModos();
