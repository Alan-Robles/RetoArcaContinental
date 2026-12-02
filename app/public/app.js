/* Optimizador de precios por escenario: lógica del front (sin dependencias). */
"use strict";

const $ = (s, r = document) => r.querySelector(s);
const NF = (d) => new Intl.NumberFormat("es-MX", { minimumFractionDigits: d, maximumFractionDigits: d });
const f0 = NF(0), f1 = NF(1), f2 = NF(2), f3 = NF(3), f4 = NF(4);
const signo = (v, f) => (v > 0 ? "+" : v < 0 ? "−" : "±") + f.format(Math.abs(v));
const clase = (v, eps = 1e-9) => (v > eps ? "sube" : v < -eps ? "baja" : "neutro");
const SVGNS = "http://www.w3.org/2000/svg";

const COL = { rojo: "#e4002b", gris: "#8a909a", tinta: "#16181d", azul: "#2f6fb0" };
const RAMPA = ["#fbd3da", "#f59aaa", "#ec5a76", "#d1153d", "#8f0a26"];  // secuencial (un solo tono)

const estado = { info: null, rec: null, frentes: null, metrica: "R", ultimoRiesgo: null };

const NOMBRE_OBJ = {
  R: "Máximo Revenue", V: "Máximo Volume", VS: "Máximo Value Share",
  equilibrio: "Equilibrio Revenue-Volume", P5: "Menor riesgo (máximo percentil 5)", pareto: "Punto del frente de Pareto",
};
const AYUDA_OBJ = {
  R: "Maximiza el Revenue total del portafolio.",
  V: "Maximiza el volumen vendido (UC) cumpliendo el incremento de precio.",
  VS: "Maximiza la participación de mercado en valor (Dinkelbach).",
  equilibrio: "Busca el mejor balance entre Revenue y Volume según el peso elegido.",
  P5: "Maximiza el Revenue que se alcanza con 95 % de probabilidad ante incertidumbre en la demanda.",
};

/* ---------------- utilidades ---------------- */
async function api(cuerpo) {
  const r = await fetch("/api/calcular", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(cuerpo),
  });
  let d;
  try { d = await r.json(); } catch { throw new Error(`Error del servidor (${r.status})`); }
  if (!r.ok) throw new Error(d.error || `Error ${r.status}`);
  return d;
}

function el(tag, attrs = {}, ...hijos) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v;
    else if (k === "html") e.innerHTML = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (v !== false && v != null) e.setAttribute(k, v);
  }
  for (const h of hijos.flat()) if (h != null) e.append(h.nodeType ? h : document.createTextNode(h));
  return e;
}

function s(tag, attrs = {}, texto) {
  const e = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v != null) e.setAttribute(k, v);
  if (texto != null) e.textContent = texto;
  return e;
}

const cargando = (msg) => el("div", { class: "cargando" }, el("span", { class: "giro" }), msg);
const errorBox = (e) => el("div", { class: "error" }, "No se pudo calcular: " + e.message);

const tip = $("#tooltip");
function mostrarTip(ev, filas, titulo) {
  tip.replaceChildren();
  if (titulo) tip.append(el("div", {}, el("b", {}, titulo)));
  for (const [etq, val] of filas) tip.append(el("div", { class: "t-fila" }, el("span", { class: "t-etq" }, etq), el("b", {}, val)));
  tip.hidden = false;
  const w = tip.offsetWidth, h = tip.offsetHeight;
  let x = ev.clientX + 14, y = ev.clientY + 14;
  if (x + w > innerWidth - 8) x = ev.clientX - w - 14;
  if (y + h > innerHeight - 8) y = ev.clientY - h - 14;
  tip.style.left = x + "px"; tip.style.top = y + "px";
}
const ocultarTip = () => { tip.hidden = true; };

function escala(d0, d1, r0, r1) {
  const k = (r1 - r0) / ((d1 - d0) || 1);
  const f = (v) => r0 + (v - d0) * k;
  f.inv = (p) => d0 + (p - r0) / k;
  return f;
}

function marcas(lo, hi, n = 5) {
  const paso0 = (hi - lo) / n || 1;
  const mag = Math.pow(10, Math.floor(Math.log10(paso0)));
  const paso = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((p) => p >= paso0) || paso0;
  const out = [];
  for (let v = Math.ceil(lo / paso) * paso; v <= hi + 1e-9; v += paso) out.push(+v.toFixed(10));
  return { valores: out, paso };
}

function decimales(paso) {
  let d = 0;
  while (d < 6 && Math.abs(Math.round(paso * 10 ** d) - paso * 10 ** d) > 1e-7) d++;
  return d;
}

/* Lienzo SVG con ejes y rejilla; devuelve {svg, x, y, g, ancho, alto} */
function lienzo(cont, { xDom, yDom, alto = 320, xTitulo, yTitulo, xFmt, yFmt, margen }) {
  const W = Math.max(cont.clientWidth || 600, 320);
  const m = Object.assign({ izq: 64, der: 16, sup: 12, inf: 44 }, margen);
  const svg = s("svg", { width: W, height: alto, viewBox: `0 0 ${W} ${alto}`, role: "img" });
  const x = escala(xDom[0], xDom[1], m.izq, W - m.der);
  const y = escala(yDom[0], yDom[1], alto - m.inf, m.sup);
  const mx = marcas(xDom[0], xDom[1], Math.max(3, Math.floor((W - m.izq) / 110)));
  const my = marcas(yDom[0], yDom[1], 5);
  const fx = xFmt || ((v) => NF(decimales(mx.paso)).format(v));
  const fy = yFmt || ((v) => NF(decimales(my.paso)).format(v));
  for (const v of my.valores) {
    svg.append(s("line", { x1: m.izq, x2: W - m.der, y1: y(v), y2: y(v), class: "rejilla" }));
    svg.append(s("text", { x: m.izq - 8, y: y(v) + 4, "text-anchor": "end", class: "eje-txt" }, fy(v)));
  }
  for (const v of mx.valores) svg.append(s("text", { x: x(v), y: alto - m.inf + 18, "text-anchor": "middle", class: "eje-txt" }, fx(v)));
  svg.append(s("line", { x1: m.izq, x2: W - m.der, y1: alto - m.inf, y2: alto - m.inf, stroke: "#c9cdd4" }));
  if (xTitulo) svg.append(s("text", { x: (m.izq + W - m.der) / 2, y: alto - 6, "text-anchor": "middle", class: "eje-titulo" }, xTitulo));
  if (yTitulo) svg.append(s("text", { x: 14, y: (m.sup + alto - m.inf) / 2, transform: `rotate(-90 14 ${(m.sup + alto - m.inf) / 2})`, "text-anchor": "middle", class: "eje-titulo" }, yTitulo));
  const g = s("g");
  svg.append(g);
  cont.replaceChildren(svg);
  return { svg, x, y, g, ancho: W, alto, m };
}

function leyenda(items) {
  return el("div", { class: "leyenda" }, items.map(([txt, color, tipo]) =>
    el("span", {}, el("i", { class: tipo || "", style: `background:${color}` }), txt)));
}

function descargar(nombre, texto) {
  const a = el("a", { href: URL.createObjectURL(new Blob([texto], { type: "text/csv;charset=utf-8" })), download: nombre });
  document.body.append(a); a.click(); a.remove();
}

/* ---------------- simulador ---------------- */
const form = $("#form-sim");
function leerParams() {
  const obj = form.querySelector("input[name=obj]:checked").value;
  return {
    wpi: +$("#wpi").value, delta: +$("#delta").value, objetivo: obj,
    peso_r: +$("#peso").value, lamC: +$("#lam").value,
    perdida_vol: $("#usa-vol").checked ? +$("#perdida").value : null,
    vs_min_base: $("#vs-base").checked,
  };
}

function actualizarControles() {
  const p = leerParams();
  $("#wpi-out").textContent = f2.format(p.wpi) + " %";
  $("#delta-out").textContent = f2.format(p.delta) + " pp";
  $("#ventana-txt").textContent = `El WPI obtenido debe quedar entre ${f2.format(p.wpi)} % y ${f2.format(p.wpi + p.delta)} %.`;
  $("#obj-ayuda").textContent = AYUDA_OBJ[p.objetivo];
  $("#campo-peso").hidden = p.objetivo !== "equilibrio";
  $("#peso-out").textContent = `${Math.round(p.peso_r * 100)} / ${Math.round((1 - p.peso_r) * 100)}`;
  $("#lam-out").textContent = f1.format(p.lamC);
}
form.addEventListener("input", actualizarControles);

form.addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const p = leerParams();
  const btn = $("#btn-sim"), cont = $("#res-sim");
  btn.disabled = true;
  cont.replaceChildren(cargando("Resolviendo el modelo exacto…"));
  try {
    const r = await api({ accion: "optimizar", ...p });
    r.params = p;
    pintarRecomendacion(r);
  } catch (e) {
    cont.replaceChildren(errorBox(e));
  } finally {
    btn.disabled = false;
  }
});

function kpi(nombre, valor, unidad, delta, txtDelta) {
  return el("div", { class: "kpi" },
    el("div", { class: "n" }, nombre),
    el("div", { class: "v" }, valor, unidad ? el("small", {}, " " + unidad) : null),
    el("div", { class: "d " + clase(delta) }, txtDelta));
}

function pintarRecomendacion(r) {
  const cont = $("#res-sim");
  const base = estado.info.base;
  if (!r.factible) {
    estado.rec = null;
    const d = r.diagnostico;
    const causa = [];
    if (d.por_volumen) causa.push(`la pérdida de volumen limitada a ${f1.format(r.params.perdida_vol)} %`);
    if (d.por_vs) causa.push("conservar el Value Share actual");
    const txtCausa = causa.length ? ` con ${causa.join(" y ")}` : "";
    const lado = d.falta > 0 ? `faltan ${f2.format(d.falta)} pp para llegar al mínimo de la ventana` : `sobran ${f2.format(d.sobra)} pp sobre el máximo de la ventana`;
    cont.replaceChildren(
      el("div", { class: "estado alerta" }, el("span", { class: "ico" }, "!"),
        `No existe un portafolio con WPI entre ${f2.format(r.wpi_obj)} % y ${f2.format(r.wpi_obj + r.delta)} %${txtCausa}.`),
      el("div", { class: "tarjeta diag" },
        el("h3", {}, "Diagnóstico del modelo elástico"),
        el("p", {}, `La herramienta no se queda sin respuesta: el modelo elástico encuentra el portafolio más cercano a la ventana; ${lado}.`),
        el("div", { class: "n" }, "WPI alcanzable más cercano"),
        el("div", { class: "grande-num" }, f2.format(d.wpi_cercano) + " %"),
        el("div", { class: "acciones" },
          el("button", { class: "boton primario", onclick: () => { $("#wpi").value = d.wpi_sugerido; actualizarControles(); form.requestSubmit(); } },
            `Usar WPI objetivo de ${f2.format(d.wpi_sugerido)} %`),
          (d.por_volumen || d.por_vs) ? el("button", { class: "boton secundario", onclick: () => { $("#usa-vol").checked = false; $("#vs-base").checked = false; form.requestSubmit(); } }, "Quitar restricciones de negocio") : null)));
    $("#tabla-detalle").replaceChildren(el("div", { class: "vacio" }, "Sin recomendación factible para mostrar."));
    $("#res-riesgo").replaceChildren(el("div", { class: "panel" }, el("div", { class: "vacio" }, "Sin recomendación factible para simular.")));
    return;
  }
  estado.rec = r;
  const i = r.indicadores;
  const cambian = r.detalle.filter((g) => Math.abs(g.wpi) > 1e-9).length;
  const kpis = el("div", { class: "kpis" },
    kpi("Revenue", f2.format(i.R), "M MXN", i.dR_pct, `${signo(i.dR_pct, f2)} % · ${signo(i.R - base.R, f2)} M`),
    kpi("Volume", f3.format(i.V / 1e6), "M UC", i.dV_pct, `${signo(i.dV_pct, f2)} % vs actual`),
    kpi("Value Share", f2.format(100 * i.VS), "%", i.dVS_pb, `${signo(i.dVS_pb, f1)} pb vs actual`),
    kpi("WPI obtenido", f2.format(i.WPI), "%", 0, `${cambian} de 22 grupos con cambio de precio`));

  const riesgo = el("div", { class: "tarjeta" }, el("h3", {}, "Riesgo de la recomendación (σ = 0.30)"),
    el("dl", { class: "lista-dl" },
      el("dt", {}, "Revenue esperado"), el("dd", {}, f2.format(i.R) + " M"),
      el("dt", {}, "Desviación estándar"), el("dd", {}, f2.format(i.sd_R) + " M"),
      el("dt", {}, "Percentil 5 (95 % de confianza)"), el("dd", {}, f2.format(i.P5_R) + " M"),
      el("dt", {}, "CVaR 5 % (promedio del peor 5 %)"), el("dd", {}, f2.format(i.CVaR_R) + " M")));

  let contra;
  const ref = r.ref_max_R;
  if (ref && r.objetivo !== "R") {
    contra = el("div", { class: "tarjeta" }, el("h3", {}, "Contra el máximo Revenue en la misma ventana"),
      el("dl", { class: "lista-dl" },
        el("dt", {}, "Revenue"), el("dd", { class: clase(i.R - ref.R, 1e-6) }, `${signo(i.R - ref.R, f2)} M`),
        el("dt", {}, "Volume"), el("dd", { class: clase(i.V - ref.V, 0.5) }, `${signo((i.V - ref.V) / 1e3, f1)} mil UC`),
        el("dt", {}, "Value Share"), el("dd", { class: clase(i.VS - ref.VS, 1e-9) }, `${signo(1e4 * (i.VS - ref.VS), f1)} pb`),
        el("dt", {}, "Percentil 5 de Revenue"), el("dd", { class: clase(i.P5_R - ref.P5_R, 1e-6) }, `${signo(i.P5_R - ref.P5_R, f2)} M`)));
  } else {
    contra = el("div", { class: "tarjeta" }, el("h3", {}, "Contra la situación actual"),
      el("dl", { class: "lista-dl" },
        el("dt", {}, "Revenue adicional"), el("dd", { class: clase(i.R - base.R) }, `${signo(i.R - base.R, f2)} M MXN`),
        el("dt", {}, "Volume"), el("dd", { class: clase(i.V - base.V) }, `${signo((i.V - base.V) / 1e3, f1)} mil UC`),
        el("dt", {}, "Value Share"), el("dd", { class: clase(i.dVS_pb) }, `${signo(i.dVS_pb, f1)} pb`),
        el("dt", {}, "Canibalización estimada"), el("dd", {}, f3.format(i.CC) + " M MXN")));
  }

  const grupos = estado.info.grupos;
  const vec = el("div", { class: "tarjeta" }, el("h3", {}, "Vector de escenarios (entregable)"),
    el("div", { class: "vector" }, "[" + r.vector.join(", ") + "]"),
    el("div", { class: "acciones" },
      el("button", { class: "boton fantasma", onclick: (e) => { navigator.clipboard.writeText("[" + r.vector.join(", ") + "]"); e.target.textContent = "Copiado ✓"; } }, "Copiar vector"),
      el("button", { class: "boton fantasma", onclick: () => descargar(`recomendacion_wpi_${r.wpi_obj}.csv`,
        "territorio,categoria,escenario\n" + r.vector.map((v, k) => `${grupos[k].territorio},${grupos[k].categoria},${v}`).join("\n")) }, "Descargar CSV"),
      el("a", { class: "boton fantasma", href: "#detalle" }, "Ver detalle por grupo"),
      el("a", { class: "boton fantasma", href: "#riesgo" }, "Ver riesgo")));

  const metodo = r.objetivo === "pareto" ? "Solución del frente de Pareto" : `Óptimo exacto · ${f1.format(r.tiempo)} s · ${r.modelos_resueltos} modelo${r.modelos_resueltos === 1 ? "" : "s"}`;
  cont.replaceChildren(
    el("div", { class: "estado " + (i.cumple ? "ok" : "alerta") }, el("span", { class: "ico" }, i.cumple ? "✓" : "!"),
      `${NOMBRE_OBJ[r.objetivo]}: WPI de ${f2.format(i.WPI)} % ${i.cumple ? "dentro" : "fuera"} de la ventana [${f2.format(r.wpi_obj)} %, ${f2.format(r.wpi_obj + r.delta)} %]`,
      el("span", { class: "der" }, metodo)),
    kpis, el("div", { class: "fila-2" }, riesgo, contra), vec);
  pintarDetalle(r);
  correrRiesgo();
}

/* ---------------- detalle por grupo ---------------- */
let ordenDetalle = { col: "grupo", dir: 1 };
function pintarDetalle(r) {
  const cont = $("#tabla-detalle");
  const filas = [...r.detalle];
  const cols = [
    ["grupo", "#", (g) => g.grupo, true],
    ["territorio", "Territorio", (g) => g.territorio],
    ["categoria", "Categoría", (g) => g.categoria],
    ["escenario", "Escenario", (g) => `${g.escenario}`, true],
    ["wpi", "Aporte al WPI", (g) => f3.format(g.wpi) + " pp", true],
    ["dR", "Δ Revenue", null, true],
    ["dR_pct", "Δ Revenue %", (g) => signo(g.dR_pct, f2) + " %", true],
    ["dV_pct", "Δ Volume %", (g) => signo(g.dV_pct, f2) + " %", true],
    ["VS", "Value Share", (g) => f2.format(100 * g.VS) + " %", true],
  ];
  const { col, dir } = ordenDetalle;
  filas.sort((a, b) => (a[col] > b[col] ? 1 : a[col] < b[col] ? -1 : 0) * dir);
  const maxAbs = Math.max(...filas.map((g) => Math.abs(g.dR)), 1e-9);
  const thead = el("tr", {}, cols.map(([k, t, , num]) => el("th", {
    class: num ? "num" : "", "aria-sort": col === k ? (dir > 0 ? "ascending" : "descending") : "none", tabindex: 0,
    onclick: () => { ordenDetalle = { col: k, dir: col === k ? -dir : (k === "grupo" ? 1 : -1) }; pintarDetalle(r); },
    onkeydown: (e) => { if (e.key === "Enter") e.target.click(); },
  }, t)));
  const cuerpo = filas.map((g) => {
    const sin = Math.abs(g.wpi) < 1e-9;
    const w = (Math.abs(g.dR) / maxAbs) * 50;
    const barra = el("div", { class: "barra-div" }, el("span", { class: "eje" }),
      el("span", { class: "b", style: `background:${g.dR >= 0 ? COL.azul : COL.rojo};width:${w}%;${g.dR >= 0 ? "left:50%" : `left:${50 - w}%`}` }));
    return el("tr", {
      class: sin ? "sin-cambio-fila" : "",
      onmousemove: (e) => mostrarTip(e, [["Escenario", `${g.escenario} de ${g.n_esc}`], ["Aporte al WPI", f3.format(g.wpi) + " pp"],
        ["Δ Revenue", signo(g.dR, f3) + " M MXN"], ["Δ Volume", signo(g.dV, f0) + " UC"], ["Value Share", `${f2.format(100 * g.VSb)} % → ${f2.format(100 * g.VS)} %`],
        ["Peso en el WPI", f1.format(100 * g.peso) + " %"]], `${g.territorio} · ${g.categoria}`),
      onmouseleave: ocultarTip,
    }, cols.map(([k, , fmt, num]) => k === "dR"
      ? el("td", { class: "num" }, el("div", { style: "display:flex;align-items:center;gap:10px;justify-content:flex-end" }, el("span", {}, signo(g.dR, f2) + " M"), barra))
      : el("td", { class: (num ? "num " : "") + (sin && k !== "territorio" && k !== "categoria" && k !== "grupo" ? "sin-cambio" : "") }, fmt(g))));
  });
  const nCambio = filas.filter((g) => Math.abs(g.wpi) > 1e-9).length;
  cont.replaceChildren(
    el("div", { class: "leyenda-tabla" },
      el("span", {}, `${NOMBRE_OBJ[r.objetivo]} · WPI ${f2.format(r.indicadores.WPI)} % · ${nCambio} de 22 grupos cambian de precio (en gris, los que conservan el precio actual).`),
      leyenda([["Δ Revenue positivo", COL.azul], ["Δ Revenue negativo", COL.rojo]])),
    el("div", { class: "tabla-env" }, el("table", {}, el("thead", {}, thead), el("tbody", {}, cuerpo))));
}

/* ---------------- comparación base vs propuesta ---------------- */
$("#btn-cmp").addEventListener("click", async () => {
  const btn = $("#btn-cmp"), cont = $("#res-cmp");
  btn.disabled = true;
  const n = +$("#cmp-corridas").value;
  cont.replaceChildren(el("div", { class: "panel" }, cargando(`Corriendo ${n} veces cada algoritmo genético y el modelo exacto…`)));
  try {
    const r = await api({ accion: "comparar", wpi: +$("#cmp-wpi").value, corridas: n });
    pintarComparacion(r);
  } catch (e) {
    cont.replaceChildren(errorBox(e));
  } finally { btn.disabled = false; }
});

function resumenAG(filas) {
  const f = filas.filter((x) => x.factible);
  const media = (a) => a.reduce((s, v) => s + v, 0) / a.length;
  return {
    n: filas.length, nf: f.length,
    mejor: f.length ? Math.max(...f.map((x) => x.R)) : null,
    brecha: f.length ? media(f.map((x) => x.brecha_pct)) : null,
    tiempo: media(filas.map((x) => x.tiempo)),
  };
}

function pintarComparacion(r) {
  const cont = $("#res-cmp");
  const b = resumenAG(r.ag.base), p = resumenAG(r.ag.propuesto);
  const tarjetaAG = (titulo, sub, x, color) => el("div", { class: "cmp-card", style: `--c:${color}` },
    el("h3", {}, titulo), el("div", { class: "sub2" }, sub),
    el("span", { class: "chip " + (x.nf === x.n ? "ok" : "mal") }, `${x.nf} de ${x.n} corridas factibles`),
    el("dl", { class: "lista-dl", style: "margin-top:12px" },
      el("dt", {}, "Mejor Revenue"), el("dd", {}, x.mejor == null ? "sin solución" : f2.format(x.mejor) + " M"),
      el("dt", {}, "Brecha media vs óptimo"), el("dd", {}, x.brecha == null ? "—" : f3.format(x.brecha) + " %"),
      el("dt", {}, "Tiempo medio"), el("dd", {}, f1.format(x.tiempo) + " s")));
  const ex = r.exacto;
  const cards = el("div", { class: "cmp-cards" },
    tarjetaAG("AG base", "Penalización binaria (descarta lo que sale de la ventana)", b, COL.gris),
    tarjetaAG("AG propuesto", "Penalización adaptativa + reparación + búsqueda local", p, COL.rojo),
    el("div", { class: "cmp-card", style: `--c:${COL.tinta}` }, el("h3", {}, "Modelo exacto"), el("div", { class: "sub2" }, "Programa entero binario (HiGHS)"),
      el("span", { class: "chip ok" }, ex ? "Óptimo garantizado" : "Sin solución"),
      el("dl", { class: "lista-dl", style: "margin-top:12px" },
        el("dt", {}, "Revenue"), el("dd", {}, ex ? f2.format(ex.R) + " M" : "—"),
        el("dt", {}, "Brecha"), el("dd", {}, ex ? "0 %" : "—"),
        el("dt", {}, "Tiempo"), el("dd", {}, ex ? f1.format(ex.tiempo) + " s" : "—"))));

  let mensaje;
  if (b.nf === 0 && p.nf > 0) mensaje = `Con WPI de ${r.wpi_obj} %, la penalización binaria nunca encontró una solución dentro de la ventana: todas sus soluciones valen lo mismo y la búsqueda no tiene dirección. Nuestra versión encontró solución en ${p.nf} de ${p.n} corridas, a ${f3.format(p.brecha)} % del óptimo.`;
  else if (b.nf > 0 && p.nf > 0) mensaje = `Ambos encuentran soluciones; la propuesta queda en promedio a ${f3.format(p.brecha)} % del óptimo contra ${f3.format(b.brecha)} % de la base (${signo((b.brecha - p.brecha) / 100 * ex.R, f2)} M de Revenue por corrida).`;
  else mensaje = "Ningún algoritmo genético encontró solución factible.";

  const graf = el("div", { class: "panel grafica" });
  graf.append(el("div", { class: "graf-titulo" }, el("h3", {}, `Convergencia (semilla 0): mejor Revenue factible por generación · WPI ${r.wpi_obj} %`),
    leyenda([["AG base", COL.gris], ["AG propuesto", COL.rojo], ["Óptimo exacto", COL.tinta, "discontinua"]])));
  const area = el("div");
  graf.append(area, el("p", { class: "ayuda", style: "margin-top:8px" }, mensaje));

  const tabla = el("div", { class: "panel", style: "margin-top:18px" }, el("div", { class: "tabla-env" }, el("table", { class: "tabla-mini" },
    el("thead", {}, el("tr", {}, ["Semilla", "AG base: Revenue", "Brecha", "AG propuesto: Revenue", "Brecha"].map((t, k) => el("th", { class: k ? "num" : "" }, t)))),
    el("tbody", {}, r.ag.base.map((fb, k) => {
      const fp = r.ag.propuesto[k];
      return el("tr", {}, el("td", {}, fb.semilla),
        el("td", { class: "num" }, fb.factible ? f2.format(fb.R) + " M" : "infactible"),
        el("td", { class: "num" }, fb.factible ? f3.format(fb.brecha_pct) + " %" : "—"),
        el("td", { class: "num" }, fp.factible ? f2.format(fp.R) + " M" : "infactible"),
        el("td", { class: "num" }, fp.factible ? f3.format(fp.brecha_pct) + " %" : "—"));
    })))));
  cont.replaceChildren(cards, graf, tabla);
  dibujarConvergencia(area, r);
}

function dibujarConvergencia(area, r) {
  const cb = r.ag.base[0].curva, cp = r.ag.propuesto[0].curva, ex = r.exacto ? r.exacto.R : null;
  const vals = [...cb, ...cp].filter((v) => v != null);
  if (ex != null) vals.push(ex);
  if (!vals.length) { area.replaceChildren(el("div", { class: "vacio" }, "Sin datos factibles.")); return; }
  // eje desde un valor representativo (evita que las primeras generaciones aplasten la curva)
  const orden = [...vals].sort((a, b) => a - b);
  let lo = orden[Math.floor(orden.length * 0.1)], hi = Math.max(...vals);
  const pad = Math.max((hi - lo) * 0.08, 0.05); lo -= pad; hi += pad;
  const n = Math.max(cb.length, cp.length) - 1;
  const L = lienzo(area, { xDom: [0, n], yDom: [lo, hi], xTitulo: "Generación", yTitulo: "Revenue (M MXN)", xFmt: (v) => f0.format(v) });
  const linea = (c, color) => {
    let d = "", abierto = false;
    c.forEach((v, k) => {
      if (v == null || v < lo) { abierto = false; return; }
      d += (abierto ? "L" : "M") + L.x(k).toFixed(1) + "," + L.y(v).toFixed(1); abierto = true;
    });
    if (d) L.g.append(s("path", { d, fill: "none", stroke: color, "stroke-width": 2, "stroke-linejoin": "round" }));
  };
  if (ex != null) L.g.append(s("line", { x1: L.m.izq, x2: L.ancho - L.m.der, y1: L.y(ex), y2: L.y(ex), stroke: COL.tinta, "stroke-width": 1.5, "stroke-dasharray": "5 4" }));
  linea(cb, COL.gris); linea(cp, COL.rojo);
  if (cb.every((v) => v == null)) {
    L.g.append(s("text", { x: L.x(n * 0.5), y: L.y(lo + (hi - lo) * 0.12), "text-anchor": "middle", class: "etq-dir", fill: COL.gris }, "AG base: ninguna solución factible en 300 generaciones"));
  }
  // crosshair
  const cruz = s("line", { y1: L.m.sup, y2: L.alto - L.m.inf, stroke: "#9aa0a8", "stroke-width": 1, visibility: "hidden" });
  const pts = [COL.gris, COL.rojo].map((c) => s("circle", { r: 4.5, fill: c, stroke: "#fff", "stroke-width": 2, visibility: "hidden" }));
  L.svg.append(cruz, ...pts);
  const hit = s("rect", { x: L.m.izq, y: L.m.sup, width: L.ancho - L.m.izq - L.m.der, height: L.alto - L.m.sup - L.m.inf, fill: "transparent" });
  L.svg.append(hit);
  hit.addEventListener("mousemove", (e) => {
    const bx = L.svg.getBoundingClientRect();
    const k = Math.round(Math.min(Math.max(L.x.inv(e.clientX - bx.left), 0), n));
    cruz.setAttribute("x1", L.x(k)); cruz.setAttribute("x2", L.x(k)); cruz.setAttribute("visibility", "visible");
    [cb, cp].forEach((c, j) => {
      const v = c[k];
      if (v != null && v >= lo) { pts[j].setAttribute("cx", L.x(k)); pts[j].setAttribute("cy", L.y(v)); pts[j].setAttribute("visibility", "visible"); }
      else pts[j].setAttribute("visibility", "hidden");
    });
    mostrarTip(e, [["AG propuesto", cp[k] == null ? "sin factibles" : f2.format(cp[k]) + " M"], ["AG base", cb[k] == null ? "sin factibles" : f2.format(cb[k]) + " M"],
      ["Óptimo exacto", ex == null ? "—" : f2.format(ex) + " M"]], `Generación ${k}`);
  });
  hit.addEventListener("mouseleave", () => { cruz.setAttribute("visibility", "hidden"); pts.forEach((p) => p.setAttribute("visibility", "hidden")); ocultarTip(); });
}

/* ---------------- riesgo ---------------- */
$("#sigma").addEventListener("input", () => { $("#sigma-out").textContent = f2.format(+$("#sigma").value); });
$("#btn-riesgo").addEventListener("click", () => correrRiesgo());

async function correrRiesgo() {
  const cont = $("#res-riesgo");
  const r = estado.rec;
  if (!r) { cont.replaceChildren(el("div", { class: "panel" }, el("div", { class: "vacio" }, "Primero calcula una recomendación."))); return; }
  const vectores = [r.vector];
  const nombres = ["Recomendación"];
  const igual = r.ref_vector && r.ref_vector.every((v, k) => v === r.vector[k]);
  if ($("#riesgo-vs").value === "maxR" && r.ref_vector && !igual) { vectores.push(r.ref_vector); nombres.push("Máximo Revenue"); }
  cont.replaceChildren(el("div", { class: "panel" }, cargando("Simulando 10,000 escenarios de demanda…")));
  try {
    const d = await api({ accion: "riesgo", vectores, sigma: +$("#sigma").value });
    estado.ultimoRiesgo = { d, nombres, igual };
    pintarRiesgo();
  } catch (e) { cont.replaceChildren(errorBox(e)); }
}

function pintarRiesgo() {
  const { d, nombres, igual } = estado.ultimoRiesgo;
  const cont = $("#res-riesgo");
  const met = estado.metrica;
  const colores = [COL.rojo, COL.gris];
  const toggle = el("div", { class: "segmentos" }, [["R", "Revenue"], ["VS", "Value Share"]].map(([k, t]) =>
    el("label", {}, el("input", { type: "radio", name: "met-riesgo", value: k, checked: met === k ? "" : null, onchange: () => { estado.metrica = k; pintarRiesgo(); } }), el("span", {}, t))));
  const graf = el("div", { class: "panel grafica" },
    el("div", { class: "graf-titulo" }, el("h3", {}, `Distribución simulada de ${met === "R" ? "Revenue" : "Value Share"} (σ = ${f2.format(d.sigma)})`), toggle),
    leyenda([...nombres.map((nm, k) => [nm, colores[k]]), ["Situación actual", COL.tinta, "discontinua"]]));
  const area = el("div", { style: "margin-top:8px" });
  graf.append(area);
  if (igual && $("#riesgo-vs").value === "maxR") graf.append(el("p", { class: "ayuda" }, "La recomendación coincide con la solución de máximo Revenue, así que no hay una segunda curva."));

  const S = d.soluciones;
  const fila = (etq, fn) => el("tr", {}, el("td", {}, etq), S.map((x) => el("td", { class: "num" }, fn(x))));
  const tabla = el("div", { class: "panel" }, el("h3", { style: "font-size:15px;margin-bottom:10px" }, "Indicadores de riesgo"),
    el("div", { class: "tabla-env" }, el("table", { class: "tabla-mini" },
      el("thead", {}, el("tr", {}, el("th", {}, ""), nombres.map((n) => el("th", { class: "num" }, n)))),
      el("tbody", {},
        fila("Revenue esperado", (x) => f2.format(x.R.media) + " M"),
        fila("Desviación estándar", (x) => f2.format(x.R.sd) + " M"),
        fila("Percentil 5", (x) => f2.format(x.R.p5) + " M"),
        fila("CVaR 5 %", (x) => f2.format(x.R.cvar) + " M"),
        fila("P(Revenue < actual)", (x) => f1.format(100 * x.R.p_bajo_base) + " %"),
        fila("Value Share esperado", (x) => f3.format(100 * x.VS.media) + " %"),
        fila("P(Value Share < actual)", (x) => f1.format(100 * x.VS.p_bajo_base) + " %"),
        fila("Volume esperado", (x) => f3.format(x.V.media / 1e6) + " M UC")))),
    el("p", { class: "ayuda", style: "margin-top:10px" }, `${f0.format(d.N)} réplicas con los mismos números aleatorios para cada solución, por lo que las diferencias se deben a la solución y no al azar.`));
  cont.replaceChildren(el("div", { class: "riesgo-grid" }, graf, tabla));

  const hs = S.map((x) => (met === "R" ? x.hist_R : x.hist_VS));
  const bordes = hs[0].bordes, esc = met === "R" ? 1 : 100;
  const base = met === "R" ? d.base.R : d.base.VS;
  const maxC = Math.max(...hs.flatMap((h) => h.conteos));
  const L = lienzo(area, {
    xDom: [bordes[0] * esc, bordes[bordes.length - 1] * esc], yDom: [0, maxC * 1.08], alto: 300,
    xTitulo: met === "R" ? "Revenue (M MXN)" : "Value Share (%)", yTitulo: "Réplicas",
    yFmt: (v) => f0.format(v),
  });
  hs.forEach((h, j) => {
    let dd = `M${L.x(bordes[0] * esc)},${L.y(0)}`;
    h.conteos.forEach((c, k) => { dd += `L${L.x(bordes[k] * esc)},${L.y(c)}L${L.x(bordes[k + 1] * esc)},${L.y(c)}`; });
    dd += `L${L.x(bordes[bordes.length - 1] * esc)},${L.y(0)}`;
    L.g.append(s("path", { d: dd + "Z", fill: colores[j], "fill-opacity": j === 0 ? 0.16 : 0.1, stroke: "none" }));
    L.g.append(s("path", { d: dd, fill: "none", stroke: colores[j], "stroke-width": 2, "stroke-linejoin": "round" }));
    const p5 = (met === "R" ? S[j].R.p5 : S[j].VS.p5) * esc;
    L.g.append(s("line", { x1: L.x(p5), x2: L.x(p5), y1: L.y(0), y2: L.m.sup + 4 + j * 16, stroke: colores[j], "stroke-width": 1.5 }));
    L.g.append(s("text", { x: L.x(p5) + 5, y: L.m.sup + 14 + j * 16, class: "etq-dir" }, `P5 ${nombres[j].toLowerCase()}`));
  });
  if (base * esc >= bordes[0] * esc && base * esc <= bordes[bordes.length - 1] * esc) {
    L.g.append(s("line", { x1: L.x(base * esc), x2: L.x(base * esc), y1: L.y(0), y2: L.m.sup, stroke: COL.tinta, "stroke-width": 1.5, "stroke-dasharray": "5 4" }));
  } else {
    graf.append(el("p", { class: "ayuda" }, `La situación actual (${met === "R" ? f2.format(base) + " M MXN" : f2.format(100 * base) + " %"}) queda ${base * esc < bordes[0] * esc ? "por debajo de" : "por encima de"} todas las réplicas, fuera del rango de la gráfica.`));
  }
  const hit = s("rect", { x: L.m.izq, y: L.m.sup, width: L.ancho - L.m.izq - L.m.der, height: L.alto - L.m.sup - L.m.inf, fill: "transparent" });
  L.svg.append(hit);
  hit.addEventListener("mousemove", (e) => {
    const bx = L.svg.getBoundingClientRect();
    const v = L.x.inv(e.clientX - bx.left) / esc;
    const k = Math.min(Math.max(bordes.findIndex((b) => b > v) - 1, 0), hs[0].conteos.length - 1);
    const fmt = (b) => (met === "R" ? f2.format(b) : f3.format(100 * b));
    mostrarTip(e, hs.map((h, j) => [nombres[j], f0.format(h.conteos[k]) + " réplicas"]), `${fmt(bordes[k])} – ${fmt(bordes[k + 1])}${met === "R" ? " M" : " %"}`);
  });
  hit.addEventListener("mouseleave", ocultarTip);
}

/* ---------------- Pareto ---------------- */
["pw-r", "pw-v", "pw-s"].forEach((id) => $("#" + id).addEventListener("input", () => { $(`#${id}-out`).textContent = f2.format(+$("#" + id).value); pintarPareto(); }));
$("#par-wpi").addEventListener("change", pintarPareto);

function compromisoJS(F, pesos) {
  const n = F.R.length, ks = ["R", "V", "VS"];
  const ideal = ks.map((k) => Math.max(...F[k])), nadir = ks.map((k) => Math.min(...F[k]));
  const sw = pesos.reduce((a, b) => a + b, 0) || 1;
  const w = pesos.map((p) => p / sw);
  let mejor = 0, tmin = Infinity;
  for (let i = 0; i < n; i++) {
    let mx = 0, sum = 0;
    ks.forEach((k, j) => {
      const fn = (F[k][i] - nadir[j]) / ((ideal[j] - nadir[j]) || 1);
      const t = w[j] * (1 - fn); mx = Math.max(mx, t); sum += t;
    });
    const t = mx + 1e-4 * sum;
    if (t < tmin) { tmin = t; mejor = i; }
  }
  return mejor;
}

function pintarPareto() {
  if (!estado.frentes) return;
  const W = $("#par-wpi").value;
  const F = estado.frentes.frentes[W], base = estado.frentes.base;
  const area = $("#graf-pareto");
  const pesos = [+$("#pw-r").value, +$("#pw-v").value, +$("#pw-s").value];
  const k = compromisoJS(F, pesos);
  const vsMin = Math.min(...F.VS), vsMax = Math.max(...F.VS);
  const binVS = (v) => Math.min(RAMPA.length - 1, Math.floor(((v - vsMin) / ((vsMax - vsMin) || 1)) * RAMPA.length));
  const xs = F.V.map((v) => v / 1e6);
  const xlo = Math.min(...xs), xhi = Math.max(...xs), ylo = Math.min(...F.R), yhi = Math.max(...F.R);
  const px = (xhi - xlo) * 0.05 || 0.01, py = (yhi - ylo) * 0.06 || 0.1;
  area.replaceChildren();
  const tit = el("div", { class: "graf-titulo" }, el("h3", {}, `${F.R.length} soluciones no dominadas · WPI objetivo ${W} %`),
    el("div", { class: "leyenda" }, el("span", {}, "Value Share:"),
      RAMPA.map((c, j) => el("span", {}, el("i", { class: "pt", style: `background:${c}` }),
        f2.format(100 * (vsMin + (j / RAMPA.length) * (vsMax - vsMin))) + "–" + f2.format(100 * (vsMin + ((j + 1) / RAMPA.length) * (vsMax - vsMin))) + " %")),
      el("span", {}, el("i", { class: "pt", style: `background:#fff;border:2.5px solid ${COL.tinta};width:12px;height:12px` }), "Compromiso")));
  const lienzoDiv = el("div");
  area.append(tit, lienzoDiv);
  const L = lienzo(lienzoDiv, { xDom: [xlo - px, xhi + px], yDom: [ylo - py, yhi + py], alto: 420, xTitulo: "Volume (M UC)", yTitulo: "Revenue (M MXN)" });
  const orden = F.VS.map((v, i) => i).sort((a, b) => F.VS[a] - F.VS[b]);
  for (const i of orden) {
    L.g.append(s("circle", { cx: L.x(xs[i]), cy: L.y(F.R[i]), r: 4, fill: RAMPA[binVS(F.VS[i])], stroke: "#fff", "stroke-width": 1 }));
  }
  L.g.append(s("circle", { cx: L.x(xs[k]), cy: L.y(F.R[k]), r: 9, fill: "none", stroke: COL.tinta, "stroke-width": 2.5 }));
  L.g.append(s("circle", { cx: L.x(xs[k]), cy: L.y(F.R[k]), r: 4.5, fill: RAMPA[binVS(F.VS[k])], stroke: "#fff", "stroke-width": 1.5 }));
  const lx = L.x(xs[k]) > L.ancho * 0.7 ? -14 : 14;
  L.g.append(s("text", { x: L.x(xs[k]) + lx, y: L.y(F.R[k]) - 12, "text-anchor": lx < 0 ? "end" : "start", class: "etq-dir" }, "Compromiso"));
  const hl = s("circle", { r: 7, fill: "none", stroke: COL.tinta, "stroke-width": 1.5, visibility: "hidden" });
  L.svg.append(hl);
  const hit = s("rect", { x: L.m.izq, y: L.m.sup, width: L.ancho - L.m.izq - L.m.der, height: L.alto - L.m.sup - L.m.inf, fill: "transparent" });
  L.svg.append(hit);
  hit.addEventListener("mousemove", (e) => {
    const bx = L.svg.getBoundingClientRect();
    const mx = e.clientX - bx.left, my = e.clientY - bx.top;
    let b = -1, dmin = 400;
    for (let i = 0; i < xs.length; i++) { const dd = (L.x(xs[i]) - mx) ** 2 + (L.y(F.R[i]) - my) ** 2; if (dd < dmin) { dmin = dd; b = i; } }
    if (b < 0) { hl.setAttribute("visibility", "hidden"); ocultarTip(); return; }
    hl.setAttribute("cx", L.x(xs[b])); hl.setAttribute("cy", L.y(F.R[b])); hl.setAttribute("visibility", "visible");
    mostrarTip(e, [["Revenue", f2.format(F.R[b]) + " M"], ["Volume", f3.format(xs[b]) + " M UC"], ["Value Share", f3.format(100 * F.VS[b]) + " %"], ["WPI", f2.format(F.WPI[b]) + " %"]], "Solución del frente");
  });
  hit.addEventListener("mouseleave", () => { hl.setAttribute("visibility", "hidden"); ocultarTip(); });

  $("#par-sel").replaceChildren(el("div", { class: "sel-box" }, el("h3", {}, "Solución de compromiso"),
    el("dl", { class: "lista-dl" },
      el("dt", {}, "Revenue"), el("dd", {}, `${f2.format(F.R[k])} M (${signo(100 * (F.R[k] / base.R - 1), f2)} %)`),
      el("dt", {}, "Volume"), el("dd", {}, `${f3.format(xs[k])} M (${signo(100 * (F.V[k] / base.V - 1), f2)} %)`),
      el("dt", {}, "Value Share"), el("dd", {}, `${f3.format(100 * F.VS[k])} % (${signo(1e4 * (F.VS[k] - base.VS), f1)} pb)`),
      el("dt", {}, "WPI"), el("dd", {}, f2.format(F.WPI[k]) + " %")),
    el("button", { class: "boton secundario ancho", style: "margin-top:14px", onclick: () => usarPunto(+W, F.vector[k]) }, "Ver detalle y riesgo de esta solución")));
}

async function usarPunto(W, vector) {
  const cont = $("#res-sim");
  location.hash = "#simulador";
  cont.replaceChildren(cargando("Evaluando la solución del frente…"));
  try {
    const r = await api({ accion: "evaluar", wpi: W, delta: 1, vector });
    pintarRecomendacion(r);
  } catch (e) { cont.replaceChildren(errorBox(e)); }
}

/* ---------------- arranque ---------------- */
let redimensionar;
addEventListener("resize", () => {
  clearTimeout(redimensionar);
  redimensionar = setTimeout(() => { pintarPareto(); if (estado.ultimoRiesgo) pintarRiesgo(); }, 150);
});

(async function iniciar() {
  actualizarControles();
  try {
    const [info, frentes] = await Promise.all([api({ accion: "info" }), fetch("frentes.json").then((r) => r.json())]);
    estado.info = info; estado.frentes = frentes;
    $("#c-esc").textContent = f0.format(info.n_escenarios);
    $("#c-grupos").textContent = info.grupos.length;
    $("#c-comb").innerHTML = `10<sup>${f1.format(info.log10_combinaciones)}</sup>`;
    $("#wpi-max").textContent = f2.format(info.wpi_max) + " %";
    pintarPareto();
    form.requestSubmit();
  } catch (e) {
    $("#res-sim").replaceChildren(errorBox(e));
  }
})();
