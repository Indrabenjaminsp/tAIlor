// Maniqui con las medidas del formulario numeradas (el tiro en
// lugar de "de cadera a entrepierna", sin la postura del brazo). Dibujo ORIENTATIVO hecho a
// partir de las definiciones de "Body Measurements GarmentCode.pdf": no es
// una ficha tecnica. Delante a la izquierda (x ~ 100), detras a la derecha
// (x ~ 300). Cada medida: su linea (`d`) y donde va su numero (`n`).

const SILUETA = (dx) => `
  <ellipse cx="${100 + dx}" cy="38" rx="16" ry="20"/>
  <rect x="${93 + dx}" y="56" width="14" height="18" rx="3"/>
  <path d="M ${64 + dx} 80 Q ${100 + dx} 72 ${136 + dx} 80 L ${134 + dx} 112
           Q ${138 + dx} 128 ${132 + dx} 142 Q ${126 + dx} 158 ${128 + dx} 170
           Q ${140 + dx} 192 ${138 + dx} 212 L ${136 + dx} 240 L ${100 + dx} 248
           L ${64 + dx} 240 L ${62 + dx} 212 Q ${60 + dx} 192 ${72 + dx} 170
           Q ${74 + dx} 158 ${68 + dx} 142 Q ${62 + dx} 128 ${66 + dx} 112 Z"/>
  <path d="M ${64 + dx} 236 L ${100 + dx} 246 L ${98 + dx} 262 L ${94 + dx} 400
           L ${92 + dx} 492 L ${80 + dx} 492 L ${76 + dx} 400 L ${66 + dx} 262 Z"/>
  <path d="M ${136 + dx} 236 L ${100 + dx} 246 L ${102 + dx} 262 L ${106 + dx} 400
           L ${108 + dx} 492 L ${120 + dx} 492 L ${124 + dx} 400 L ${134 + dx} 262 Z"/>
  <path d="M ${64 + dx} 82 L ${50 + dx} 92 L ${30 + dx} 200 L ${40 + dx} 204 L ${60 + dx} 114 Z"/>
  <path d="M ${136 + dx} 82 L ${150 + dx} 92 L ${170 + dx} 200 L ${160 + dx} 204 L ${140 + dx} 114 Z"/>`;

// clave -> {d, n: [x, y]}
const LINEAS = {
  // --- Delante ---
  waist: {d: "M 72 170 Q 100 178 128 170", n: [140, 168]},
  bust: {d: "M 66 125 Q 100 133 134 125", n: [146, 122]},
  underbust: {d: "M 68 142 Q 100 149 132 142", n: [143, 143]},
  hips: {d: "M 62 212 Q 100 221 138 212", n: [150, 214]},
  leg_circ: {d: "M 66 262 Q 82 268 98 262", n: [56, 268]},
  wrist: {d: "M 29 199 L 41 204", n: [20, 194]},
  waist_over_bust_line: {d: "M 93 73 Q 84 100 86 125 L 88 170", n: [78, 98]},
  bust_line: {d: "M 114 80 L 114 125", n: [122, 102]},
  arm_length: {d: "M 141 84 L 167 200", n: [178, 146]},
  height: {d: "M 4 18 L 4 492 M 0 18 L 8 18 M 0 492 L 8 492", n: [4, 300]},
  shoulder_w: {d: "M 64 80 L 136 80", n: [100, 91]},
  bust_points: {d: "M 86 121 L 114 121", n: [100, 112]},
  hips_line: {d: "M 69 172 L 63 212", n: [52, 190]},
  tiro: {d: "M 100 176 L 100 246", n: [109, 232]},
  hip_inclination: {d: "M 128 170 L 138 212 M 128 170 L 128 200", n: [152, 190]},
  shoulder_incl: {d: "M 107 72 L 136 80 M 107 72 L 138 72", n: [130, 62]},
  // --- Detras ---
  waist_back_width: {d: "M 272 170 Q 300 163 328 170", n: [340, 168]},
  back_width: {d: "M 266 125 Q 300 118 334 125", n: [346, 122]},
  hip_back_width: {d: "M 262 212 Q 300 205 338 212", n: [350, 214]},
  neck_w: {d: "M 293 66 L 307 66", n: [322, 60]},
  waist_line: {d: "M 300 64 L 300 170", n: [291, 150]},
  head_l: {d: "M 282 64 L 282 18", n: [270, 40]},
  armscye_depth: {d: "M 331 81 L 331 112", n: [343, 96]},
  bum_points: {d: "M 286 228 L 314 228", n: [300, 238]},
  vert_bust_line: {d: "M 312 64 L 312 125", n: [321, 104]},
};

function dibujarManiqui(medidas, alPinchar) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "-14 0 428 515");
  svg.setAttribute("class", "maniqui-medidas");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", "Maniquí de frente y de espalda con las medidas numeradas");
  let html = `<g class="silueta">${SILUETA(0)}${SILUETA(200)}</g>
    <text class="rotulo" x="100" y="510">Delante</text>
    <text class="rotulo" x="300" y="510">Detrás</text>`;
  for (const m of medidas) {
    const l = LINEAS[m.clave];
    if (!l) continue;
    html += `<g class="medida" data-clave="${m.clave}" tabindex="-1">
      <path class="trazo" d="${l.d}"/>
      <g class="numero" data-clave="${m.clave}" role="button"
         aria-label="${m.numero}. ${m.nombre}">
        <circle cx="${l.n[0]}" cy="${l.n[1]}" r="7"/>
        <text x="${l.n[0]}" y="${l.n[1] + 3}">${m.numero}</text>
      </g></g>`;
  }
  svg.innerHTML = html;
  svg.querySelectorAll(".numero").forEach((n) =>
    n.addEventListener("click", () => alPinchar(n.dataset.clave)));
  return svg;
}

function resaltarMedida(svg, clave) {
  svg.querySelectorAll(".medida").forEach((g) =>
    g.classList.toggle("activa", g.dataset.clave === clave));
}
