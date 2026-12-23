"""Informe ejecutivo en PDF del pronóstico de fallas (fpdf2 + matplotlib; funciona también en el navegador)."""
from __future__ import annotations

import io
import re
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fpdf import FPDF
from fpdf.fonts import FontFace
from matplotlib.colors import LinearSegmentedColormap

import narrativa as nv
from narrativa import num, pct

# ── Identidad visual ───────────────────────────────────────────────────────
NAVY, AZUL, TEAL, GRIS_T, BORDE = "#1d2d3e", "#0a6ed1", "#1b9aaa", "#556b82", "#c8d1dc"
AMBAR, ROJO, VERDE, MORADO = "#c77700", "#c0392b", "#2f8f6b", "#8a4fb0"
SUPERFICIE = "#f3f6f9"
ESCALA = LinearSegmentedColormap.from_list(
    "escenarios", [(0, "#0f8292"), (.25, "#6bb3bd"), (.5, "#b4bfca"), (.75, "#dd9180"), (1, "#b93424")])
MES_CORTO = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]
TONO_RGB = {"success": VERDE, "warning": AMBAR, "error": ROJO, "info": AZUL}

SECCIONES = {
    "kpi": "Indicadores clave",
    "escenarios": "Escenarios Monte Carlo (fallas y horas)",
    "tabla": "Pronóstico mes a mes (tabla)",
    "equipos": "Riesgo por equipo",
    "causas": "Causas de falla",
    "metas": "Cumplimiento de metas",
    "validacion": "Validación del modelo",
    "comparativo": "Comparativo entre líneas",
    "metodo": "Metodología y glosario",
}

FUENTES = Path(matplotlib.get_data_path()) / "fonts" / "ttf"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": BORDE, "axes.labelcolor": GRIS_T,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": NAVY, "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#dfe5ec",
    "grid.linestyle": "-", "grid.linewidth": 0.6, "xtick.color": GRIS_T, "ytick.color": GRIS_T,
    "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False, "legend.fontsize": 7.5,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 220,
})


def _rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _mes(ts: pd.Timestamp) -> str:
    return f"{MES_CORTO[ts.month - 1]} {ts.year % 100:02d}"


def _miles(ax, eje: str = "y") -> None:
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: num(v))
    (ax.yaxis if eje == "y" else ax.xaxis).set_major_formatter(fmt)


def _png(fig) -> io.BytesIO:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    buf.seek(0)
    return buf


def _md(texto: str) -> str:
    """Markdown de la app → marcado de fpdf2 (**negrita**, __cursiva__)."""
    texto = re.sub(r"(?<!\*)\*(?!\*)([^*]+?)\*(?!\*)", r"__\1__", texto)
    return texto.replace("--", "–")


# ── Gráficos ───────────────────────────────────────────────────────────────

def graf_trayectorias(mensual: pd.DataFrame, meses: pd.DatetimeIndex, matriz: np.ndarray, col: str,
                      unidad: str, lo: int, hi: int, conf: int, mes_en_curso: dict | None) -> io.BytesIO:
    hist = mensual[~mensual["parcial"]].tail(24)
    ancla_x, ancla_y = hist.index[-1], float(hist[col].iloc[-1])
    x = [ancla_x, *meses]
    total = matriz.sum(1)
    orden = np.argsort(total)
    elegidos = orden[np.linspace(0, len(orden) - 1, min(120, len(orden))).astype(int)]

    fig = plt.figure(figsize=(7.6, 3.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[6, 1.1], wspace=0.03)
    ax, axd = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    ax.axvspan(ancla_x, meses[-1] + pd.Timedelta(days=15), color=AZUL, alpha=0.07, lw=0)
    for k, i in enumerate(elegidos):
        ax.plot(x, [ancla_y, *matriz[i]], color=ESCALA(k / max(len(elegidos) - 1, 1)), lw=0.6, alpha=0.4)
    ax.plot(hist.index, hist[col], color=NAVY, lw=2.2, label="Real")
    if mes_en_curso:
        ax.plot([mes_en_curso["mes"]], [mes_en_curso[col]], "D", ms=5, mfc="white", mec=NAVY, mew=1.4,
                label="Mes en curso (hasta hoy)")
    ax.plot(x, [ancla_y, *matriz.mean(0)], color=AZUL, lw=2.2, ls=(0, (4, 2)), marker="o", ms=4,
            mfc=AZUL, mec="white", mew=.9, label="Promedio de los escenarios")
    ax.text(ancla_x + pd.Timedelta(days=8), 0.97, f"Proyección {_mes(meses[0])} – {_mes(meses[-1])}",
            transform=ax.get_xaxis_transform(), va="top", fontsize=7.5, fontweight="bold", color=NAVY)
    techo = max(matriz[elegidos].max(), hist[col].max()) * 1.06
    ax.set_ylim(0, techo)
    ticks = pd.date_range(hist.index[0], meses[-1], freq="4MS")
    ax.set_xticks(ticks, [_mes(t) for t in ticks])
    ax.grid(axis="x", visible=False)
    _miles(ax)
    if unidad == "h":
        ax.set_ylabel("Horas de parada")
    else:
        ax.set_ylabel("Fallas por mes")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.09), ncol=3)

    ultimo = matriz[:, -1]
    cuentas, bordes = np.histogram(ultimo, bins=22)
    centros = (bordes[:-1] + bordes[1:]) / 2
    axd.barh(centros, cuentas, height=(bordes[1] - bordes[0]) * 0.86,
             color=[ESCALA((ultimo <= c).mean()) for c in centros])
    p_lo, p_hi = np.percentile(ultimo, [lo, hi])
    for v, t in [(p_lo, f"P{lo}"), (p_hi, f"P{hi}")]:
        axd.axhline(v, color=NAVY, lw=0.8, ls=":")
        axd.text(cuentas.max(), v, t, fontsize=6.5, color=NAVY, ha="right", va="bottom", fontweight="bold")
    axd.set_ylim(0, techo)
    axd.set_yticks([]); axd.set_xticks([])
    axd.spines["left"].set_visible(False); axd.spines["bottom"].set_visible(False); axd.grid(False)
    axd.set_title(f"Distribución {_mes(meses[-1])}", fontsize=7.5)
    axd.text(0, -0.06, f"IC {conf} %: {num(p_lo)}–{num(p_hi)}", transform=axd.transAxes, fontsize=7,
             color=NAVY, fontweight="bold", va="top")
    return _png(fig)


def graf_pareto(rq: pd.DataFrame) -> io.BytesIO:
    top = rq.sort_values("Horas parada", ascending=False)
    acum = (top["Horas parada"].cumsum() / max(top["Horas parada"].sum(), 1e-9)).head(15).to_numpy()[::-1]
    top = top.head(15).iloc[::-1]
    nombres = [e if len(e) <= 42 else e[:40] + "…" for e in top["Equipo"].map(nv.equipo)]
    pos = np.arange(len(top))
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    ax.barh(pos, top["Horas parada"], color=AZUL, height=0.6)
    ax.set_yticks(pos, nombres)
    for y, (v, a) in enumerate(zip(top["Horas parada"], acum)):
        ax.text(v, y, f"  {num(v)} h", va="center", fontsize=7, color=NAVY, fontweight="bold")
        ax.text(1.0, y, pct(a), va="center", ha="right", fontsize=7, color=GRIS_T, transform=ax.get_yaxis_transform())
    ax.text(1.0, len(top) - .3, "Acumulado", ha="right", va="bottom", fontsize=7, color=GRIS_T, transform=ax.get_yaxis_transform())
    ax.set_xlim(0, top["Horas parada"].max() * 1.28); ax.set_xticks([])
    ax.tick_params(axis="y", labelsize=7); ax.grid(False); ax.spines["bottom"].set_visible(False)
    return _png(fig)


def graf_causas(df: pd.DataFrame) -> io.BytesIO:
    g = df.groupby("causa").agg(fallas=("inicio", "size"), horas=("duracion_h", "sum")).sort_values("fallas")
    g.index = g.index.map(nv.tipo)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.6, 2.9), sharey=True)
    a1.barh(g.index, g["fallas"], color=AZUL, height=0.65)
    a2.barh(g.index, g["horas"], color=TEAL, height=0.65)
    for a, c, s in [(a1, "fallas", ""), (a2, "horas", " h")]:
        for y, v in enumerate(g[c]):
            a.text(v, y, f" {num(v)}{s}", va="center", fontsize=6.8, color=NAVY)
        a.grid(axis="y", visible=False); a.set_xlim(0, g[c].max() * 1.22); _miles(a, "x")
    a1.set_title("Número de fallas"); a2.set_title("Horas de parada")
    a1.tick_params(axis="y", labelsize=7)
    return _png(fig)


def graf_estacionalidad(df: pd.DataFrame) -> io.BytesIO:
    piv = df.assign(a=df["inicio"].dt.year, m=df["inicio"].dt.month).pivot_table(
        index="a", columns="m", values="inicio", aggfunc="size", fill_value=0).reindex(columns=range(1, 13), fill_value=0)
    fig, ax = plt.subplots(figsize=(7.6, 2.3))
    im = ax.imshow(piv.values, aspect="auto", cmap=LinearSegmentedColormap.from_list("b", ["#eef3f8", "#6fa8dc", "#0b4f94"]))
    ax.set_xticks(range(12), MES_CORTO); ax.set_yticks(range(len(piv)), piv.index)
    vmax = piv.values.max()
    for i in range(piv.shape[0]):
        for j in range(12):
            v = piv.values[i, j]
            ax.text(j, i, v, ha="center", va="center", fontsize=6.5, color="white" if v > vmax * 0.55 else NAVY)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01).outline.set_visible(False)
    return _png(fig)


def graf_metas(meses: pd.DatetimeIndex, prob: np.ndarray, meta: int) -> io.BytesIO:
    fig, ax = plt.subplots(figsize=(7.6, 2.5))
    colores = AZUL
    ax.bar(range(len(meses)), prob, color=colores, width=0.66)
    for i, p in enumerate(prob):
        ax.text(i, p + 0.02, pct(p), ha="center", fontsize=6.8, color=NAVY)
    ax.set_xticks(range(len(meses)), [_mes(m) for m in meses], fontsize=7)
    ax.set_ylim(0, 1.1); ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.set_title(f"Probabilidad de superar {meta} fallas en cada mes"); ax.grid(axis="x", visible=False)
    return _png(fig)


def graf_histogramas(fallas: np.ndarray, horas: np.ndarray, lo: int, hi: int) -> io.BytesIO:
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 2.5))
    for ax, v, c, t in [(axs[0], fallas, AZUL, "Fallas totales"), (axs[1], horas, TEAL, "Horas de parada totales")]:
        ax.hist(v, bins=40, color=c, alpha=0.55, edgecolor=c, linewidth=0.4)
        for p, cc, ls in [(lo, NAVY, "--"), (50, NAVY, "-"), (hi, NAVY, "--")]:
            ax.axvline(np.percentile(v, p), color=cc, ls=ls, lw=1.3)
        ax.set_title(t); ax.set_yticks([]); ax.grid(axis="y", visible=False); _miles(ax, "x")
        ax.spines["left"].set_visible(False)
    return _png(fig)


def graf_validacion(vc: pd.DataFrame) -> io.BytesIO:
    fig, ejes = plt.subplots(1, 2, figsize=(7.6, 2.9))
    x = np.arange(len(vc))
    for ax, m, titulo in [(ejes[0], "fallas", "Fallas en 12 meses"), (ejes[1], "horas", "Horas de parada en 12 meses")]:
        ax.bar(x, vc[f"{m}_hi"] - vc[f"{m}_lo"], bottom=vc[f"{m}_lo"], width=.45, color=AZUL, alpha=.24, label="Rango pronosticado (80 %)")
        ax.plot(x, vc[m], "_", ms=11, mew=2.4, color=AZUL, label="Pronóstico (promedio)")
        ax.plot(x, vc[f"{m}_real"], "o", ms=5.5, color=NAVY, mec="white", mew=.9, label="Lo que ocurrió")
        ax.set_xticks(x[::2], [_mes(c) for c in vc["corte"][::2]], fontsize=6.5)
        ax.set_ylim(0); ax.set_title(titulo, fontsize=8.5); ax.grid(axis="x", visible=False); _miles(ax)
    fig.legend(*ejes[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=7.5)
    fig.tight_layout(rect=(0, .07, 1, 1))
    return _png(fig)


def graf_comparativo(comp: pd.DataFrame) -> io.BytesIO:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.6, 2.9), gridspec_kw={"width_ratios": [1, 1.15]})
    a1.scatter(comp["Fallas media"], comp["Horas media"], s=comp["Reparación media (h)"] * 45, color=AZUL, alpha=0.6,
               edgecolor=NAVY)
    for _, r in comp.iterrows():
        a1.annotate(r["Proceso"], (r["Fallas media"], r["Horas media"]), xytext=(0, 7), textcoords="offset points",
                    ha="center", fontsize=7, color=NAVY)
    a1.axvline(comp["Fallas media"].mean(), color=GRIS_T, ls=":", lw=0.9)
    a1.axhline(comp["Horas media"].mean(), color=GRIS_T, ls=":", lw=0.9)
    a1.set_xlabel("Fallas esperadas"); a1.set_ylabel("Horas esperadas"); a1.set_title("Frecuencia contra impacto")
    a1.margins(0.18)
    x = np.arange(len(comp))
    a2.bar(x, comp["Fallas media"], color=AZUL, alpha=0.85, width=0.6, label="Pronóstico",
           yerr=[comp["Fallas media"] - comp["Fallas bajo"], comp["Fallas alto"] - comp["Fallas media"]],
           error_kw=dict(ecolor=GRIS_T, lw=0.9, capsize=2.5))
    a2.scatter(x, comp["Últimos 12 m"], marker="D", color=AMBAR, zorder=3, s=26, label="Últimos 12 meses")
    a2.set_xticks(x, comp["Proceso"], fontsize=7); a2.grid(axis="x", visible=False)
    a2.set_title("Fallas esperadas frente al último año"); a2.legend(loc="upper left", bbox_to_anchor=(0, -0.1), ncol=2)
    return _png(fig)


# ── Documento ──────────────────────────────────────────────────────────────

class Informe(FPDF):
    def __init__(self, titulo: str, fecha: str):
        super().__init__(format="A4", unit="mm")
        self.titulo_doc, self.fecha = titulo, fecha
        self.set_margins(15, 20, 15)
        self.set_auto_page_break(True, 18)
        self.add_font("dv", "", str(FUENTES / "DejaVuSans.ttf"))
        self.add_font("dv", "B", str(FUENTES / "DejaVuSans-Bold.ttf"))
        self.add_font("dv", "I", str(FUENTES / "DejaVuSans-Oblique.ttf"))
        self.add_font("dv", "BI", str(FUENTES / "DejaVuSans-BoldOblique.ttf"))
        self.set_title(titulo)
        self.set_author("Pronóstico de fallas")
        self.alias_nb_pages("{nb}")

    # cabecera y pie de las páginas interiores
    def header(self):
        if self.page_no() == 1:
            return
        self.set_fill_color(*_rgb(NAVY)); self.rect(0, 0, 210, 11, "F")
        self.set_fill_color(*_rgb(AZUL)); self.rect(0, 11, 210, 0.8, "F")
        self.set_xy(15, 3.2); self.set_font("dv", "B", 8); self.set_text_color(255, 255, 255)
        self.cell(120, 5, "Pronóstico de fallas")
        self.set_font("dv", "", 8); self.set_text_color(*_rgb("#c3cfdb"))
        self.cell(60, 5, self.titulo_doc[:48], align="R")
        self.set_y(20)

    def footer(self):
        self.set_y(-12); self.set_draw_color(*_rgb(BORDE)); self.line(15, self.get_y(), 195, self.get_y())
        self.set_font("dv", "", 7); self.set_text_color(*_rgb(GRIS_T))
        self.cell(90, 6, f"Generado el {self.fecha}")
        self.cell(90, 6, f"Página {self.page_no()} de {{nb}}", align="R")

    # bloques
    def titulo(self, texto: str, sub: str | None = None, reservar: float = 30):
        if self.get_y() > 277 - reservar:
            self.add_page()
        self.ln(2)
        self.set_x(14); self.set_font("dv", "B", 12.5); self.set_text_color(*_rgb(NAVY)); self.cell(0, 7, texto)
        self.ln(7)
        if sub:
            self.set_x(14); self.set_font("dv", "", 8.5); self.set_text_color(*_rgb(GRIS_T)); self.cell(0, 4.5, sub)
            self.ln(4.5)
        self.ln(3)

    def parrafo(self, texto: str, tam: float = 9.2, color: str = "#2b3c4f"):
        self.set_font("dv", "", tam); self.set_text_color(*_rgb(color))
        for p in texto.split("\n\n"):
            self.multi_cell(0, tam * 0.52, _md(p), markdown=True, new_x="LMARGIN", new_y="NEXT")
            self.ln(1.8)

    def recuadro(self, texto: str, tono: str = "info"):
        """Conclusión destacada sobre fondo de color suave."""
        self.set_font("dv", "", 8.8)
        lineas = self.multi_cell(170, 4.6, _md(texto), markdown=True, dry_run=True, output="LINES")
        alto = len(lineas) * 4.6 + 7
        if self.get_y() + alto > 277:
            self.add_page()
        y = self.get_y()
        self.set_fill_color(*_rgb("#eaf2fb" if tono == "info" else {"success": "#e9f4ee", "warning": "#fdf4e6",
                                                                    "error": "#fbeaea"}[tono]))
        self.rect(15, y, 180, alto, "F")
        self.set_xy(20, y + 3.5); self.set_text_color(*_rgb(NAVY))
        self.multi_cell(170, 4.6, _md(texto), markdown=True, new_x="LMARGIN", new_y="NEXT")
        self.set_y(y + alto + 4)

    def imagen(self, png: io.BytesIO, ancho: float = 180, alto_aprox: float = 80):
        if self.get_y() + alto_aprox > 277:
            self.add_page()
        self.image(png, x=15, w=ancho)
        self.ln(3)

    def kpis(self, items: list[tuple[str, str, str]]):
        n = len(items); gap = 3; w = (180 - gap * (n - 1)) / n; y = self.get_y()
        for i, (etq, valor, sub) in enumerate(items):
            x = 15 + i * (w + gap)
            self.set_fill_color(*_rgb(SUPERFICIE)); self.set_draw_color(*_rgb(BORDE))
            self.rect(x, y, w, 24, "DF")
            self.set_xy(x + 2.4, y + 3); self.set_font("dv", "", 6.9); self.set_text_color(*_rgb(GRIS_T))
            self.cell(w - 4, 4, etq)
            self.set_xy(x + 2.4, y + 8.5); self.set_font("dv", "B", 15); self.set_text_color(*_rgb(NAVY))
            self.cell(w - 4, 7, valor)
            self.set_xy(x + 2.4, y + 17); self.set_font("dv", "", 6.8); self.set_text_color(*_rgb(GRIS_T))
            self.cell(w - 4, 4, sub)
        self.set_y(y + 29)

    def tabla(self, df: pd.DataFrame, anchos: tuple | None = None, alinear: str | None = None, tam: float = 7.4):
        self.set_font("dv", "", tam); self.set_text_color(*_rgb(NAVY)); self.set_draw_color(*_rgb(BORDE))
        self.set_fill_color(*_rgb(SUPERFICIE))
        cab = FontFace(emphasis="BOLD", color=_rgb("#ffffff"), fill_color=_rgb(NAVY))
        with self.table(col_widths=anchos, text_align=alinear or "LEFT", headings_style=cab, line_height=tam * 0.62,
                        cell_fill_color=_rgb(SUPERFICIE), cell_fill_mode="ROWS", borders_layout="HORIZONTAL_LINES",
                        padding=1.4) as t:
            t.row([str(c) for c in df.columns])
            for fila in df.itertuples(index=False):
                t.row([str(v) for v in fila])
        self.ln(4)


def generar(c: dict, secciones: list[str]) -> bytes:
    """`c` es el contexto calculado por la aplicación; `secciones` son claves de SECCIONES."""
    an, sim, lo, hi, conf, hz = c["an"], c["sim"], c["lo"], c["hi"], c["confianza"], c["horizonte"]
    tot_f, tot_h = sim.fallas.sum(1), sim.horas.sum(1)
    fecha = datetime.now().strftime("%d/%m/%Y %H:%M")
    pdf = Informe(c["nombre"], fecha)

    # ── Portada + resumen ejecutivo
    pdf.add_page()
    pdf.set_fill_color(*_rgb(NAVY)); pdf.rect(0, 0, 210, 74, "F")
    pdf.set_fill_color(*_rgb(AZUL)); pdf.rect(0, 74, 210, 1.6, "F")
    pdf.set_xy(15, 17); pdf.set_font("dv", "", 9.5); pdf.set_text_color(*_rgb("#c3cfdb"))
    pdf.cell(0, 5, "Informe de pronóstico de fallas")
    pdf.set_xy(15, 33); pdf.set_font("dv", "B", 21); pdf.multi_cell(180, 9, c["nombre"])
    pdf.set_x(15); pdf.set_font("dv", "", 9.5); pdf.set_text_color(*_rgb("#c3cfdb"))
    pdf.multi_cell(180, 5, f"Pronóstico de {hz} meses ({_mes(sim.meses[0])} – {_mes(sim.meses[-1])}) con "
                           f"{num(c['n_sim'])} escenarios simulados a partir de {num(an.n_fallas)} fallas reales.")
    datos = [("Método", c["metodo"].split(" (")[0]), ("Ritmo de referencia", c["base"]), ("Datos al", f"{c['corte']:%d/%m/%Y}"),
             ("Rango", f"{conf} %"), ("Elaborado por", c.get("autor") or "")]
    anchos, x0 = [44, 40, 28, 20, 48], 15
    for w, (a, b) in zip(anchos, datos):
        pdf.set_xy(x0, 80); pdf.set_font("dv", "", 6.8); pdf.set_text_color(*_rgb(GRIS_T)); pdf.cell(w, 4, a if b else "")
        pdf.set_xy(x0, 84.5); pdf.set_font("dv", "B", 8.3); pdf.set_text_color(*_rgb(NAVY))
        pdf.cell(w - 2, 4.5, str(b)[:34])
        x0 += w
    pdf.set_y(95)
    tono = c["tono"]
    pdf.set_fill_color(*_rgb(TONO_RGB[tono])); pdf.set_font("dv", "B", 7.5); pdf.set_text_color(255, 255, 255)
    etq = f"  Último año: {c['etiqueta'].lower()}  "
    pdf.cell(pdf.get_string_width(etq) + 2, 6, etq, fill=True, align="C"); pdf.ln(10)
    pdf.titulo("Resumen")
    pdf.parrafo(c["resumen"])
    if c.get("notas"):
        pdf.recuadro("**Notas del responsable:** " + c["notas"], "info")

    if "kpi" in secciones:
        pdf.titulo("Indicadores clave", f"Pronóstico a {hz} meses; los tres últimos se miden en: {c['periodo'].lower()}")
        pdf.kpis([
            ("Fallas esperadas", nv.cuanto(tot_f.mean()), f"Rango {num(np.percentile(tot_f, lo))}–{num(np.percentile(tot_f, hi))}"),
            ("Horas de parada", f"{nv.cuanto(tot_h.mean())} h", f"Rango {num(np.percentile(tot_h, lo))}–{num(np.percentile(tot_h, hi))} h"),
            ("Una falla cada", f"{num(an.mtbf_h / 24, 1)} d", f"MTBF {num(an.mtbf_h, 1)} h"),
            ("Cada falla detiene", f"{num(an.mttr_h, 1)} h", "MTTR"),
            ("Disponibilidad por fallas", pct(an.disponibilidad, 1), "Tiempo calendario"),
        ])

    if "escenarios" in secciones:
        pdf.add_page()
        pdf.titulo("Escenarios de fallas por mes",
                   f"{min(120, c['n_sim'])} de {num(c['n_sim'])} futuros simulados, de menos (verde azulado) a más fallas (rojo)")
        pdf.imagen(graf_trayectorias(an.mensual, sim.meses, sim.fallas, "fallas", "fallas", lo, hi, conf, an.mes_en_curso), 180, 90)
        pdf.recuadro(c["lectura_fallas"])
        pdf.titulo("Escenarios de horas de parada por mes", reservar=110)
        pdf.imagen(graf_trayectorias(an.mensual.rename(columns={"horas": "h"}), sim.meses, sim.horas, "h", "h", lo, hi,
                                     conf, None), 180, 90)
        pdf.recuadro(c["lectura_horas"])

    if "tabla" in secciones:
        pdf.titulo("Pronóstico mes a mes", f"Escenario bajo (P{lo}), promedio y escenario alto (P{hi})")
        t = sim.tabla(lo, hi)
        cols = list(t.columns)
        tb = pd.DataFrame({
            "Mes": [_mes(m) for m in sim.meses],
            f"Fallas P{lo}": t[cols[1]].map(lambda v: num(v)), "Fallas media": t[cols[3]].map(lambda v: num(v, 1)),
            f"Fallas P{hi}": t[cols[4]].map(lambda v: num(v)), "Prob. ≥1 falla": t[cols[5]].map(lambda v: pct(v)),
            f"Horas P{lo}": t[cols[6]].map(lambda v: num(v, 1)), "Horas media": t[cols[8]].map(lambda v: num(v, 1)),
            f"Horas P{hi}": t[cols[9]].map(lambda v: num(v, 1)),
        })
        tb.loc[len(tb)] = ["Total", num(np.percentile(tot_f, lo)), num(tot_f.mean(), 1), num(np.percentile(tot_f, hi)), "",
                           num(np.percentile(tot_h, lo), 1), num(tot_h.mean(), 1), num(np.percentile(tot_h, hi), 1)]
        pdf.tabla(tb, (16, 20, 22, 20, 24, 24, 24, 24), "CENTER")

    if "equipos" in secciones and len(c["rq"]):
        rq = c["rq"]
        pdf.add_page()
        pdf.titulo("Riesgo por equipo", f"Probabilidad y número esperado de fallas en los próximos {c['ventana']} días")
        pdf.recuadro(c["lectura_equipos"])
        tb = rq.head(15)[["Equipo", "Prob. falla", "Fallas esperadas", "Horas esperadas", "Días sin falla", "MTTR (h)", "Causa principal"]].copy()
        tb["Equipo"] = tb["Equipo"].map(nv.legible).map(lambda e: e if len(e) <= 44 else e[:42] + "…")
        tb["Causa principal"] = tb["Causa principal"].map(nv.tipo)
        tb["Prob. falla"] = tb["Prob. falla"].map(pct)
        tb["Fallas esperadas"] = tb["Fallas esperadas"].map(lambda v: num(v, 2))
        tb["Horas esperadas"] = tb["Horas esperadas"].map(lambda v: f"{num(v, 1)} h")
        tb["Días sin falla"] = tb["Días sin falla"].map(lambda v: num(v))
        tb["MTTR (h)"] = tb["MTTR (h)"].map(lambda v: num(v, 1))
        tb.columns = ["Equipo", "Prob. fallar", "Fallas esp.", "Horas esp.", "Días sin falla", "MTTR (h)", "Causa principal"]
        pdf.tabla(tb, (60, 17, 20, 13, 17, 15, 38), tam=6.8)
        pdf.titulo("Pareto de horas perdidas", "Los 15 equipos con más horas de parada en el historial", reservar=100)
        pdf.imagen(graf_pareto(rq), 180, 95)

    if "causas" in secciones:
        pdf.add_page()
        pdf.titulo("Causas de falla", "Por grupo de causa SAP")
        pdf.recuadro(c["lectura_causas"])
        pdf.imagen(graf_causas(c["unidad"]), 180, 72)
        pdf.titulo("Estacionalidad", reservar=75, sub= "Fallas por mes y año: una columna oscura repetida indica un mes que suele tener más fallas")
        pdf.imagen(graf_estacionalidad(c["unidad"]), 180, 60)

    if "metas" in secciones:
        m = c["metas"]
        pdf.add_page()
        pdf.titulo("Cumplimiento de metas", f"Meta mensual {m['meta_mes']} fallas · presupuesto {num(m['presupuesto'])} h · "
                                            f"meta total {num(m['meta_total'])} fallas")
        pdf.recuadro(c["lectura_metas"][1], c["lectura_metas"][0])
        pdf.kpis([
            ("Meses sobre la meta", f"{num((sim.fallas > m['meta_mes']).sum(1).mean(), 1)} de {hz}", "Promedio de escenarios"),
            ("Exceder horas", pct((tot_h > m["presupuesto"]).mean()), "Probabilidad"),
            ("Exceder fallas", pct((tot_f > m["meta_total"]).mean()), "Probabilidad"),
        ])
        pdf.imagen(graf_metas(sim.meses, (sim.fallas > m["meta_mes"]).mean(0), m["meta_mes"]), 180, 62)
        pdf.titulo("Distribución de todos los escenarios", reservar=75, sub=
                   f"Líneas: P{lo}, valor central (P50) y P{hi}")
        pdf.imagen(graf_histogramas(tot_f, tot_h, lo, hi), 180, 62)

    if "validacion" in secciones and c.get("vc") is not None:
        pdf.add_page()
        pdf.titulo("Validación", "El pronóstico repetido en fechas pasadas, comparado con lo que ocurrió después")
        pdf.recuadro(c["lectura_validacion"][1], c["lectura_validacion"][0])
        pdf.imagen(graf_validacion(c["vc"]), 180, 69)

    if "comparativo" in secciones and c.get("comp") is not None and len(c["comp"]):
        comp = c["comp"]
        pdf.add_page()
        pdf.titulo("Comparativo entre líneas", "Misma configuración para todas las líneas, sin filtros")
        pdf.recuadro(c["lectura_comparativo"])
        pdf.imagen(graf_comparativo(comp), 180, 75)
        tb = pd.DataFrame({
            "Línea": comp["Proceso"], "Fallas esperadas": comp["Fallas media"].map(lambda v: num(v)),
            "Rango": [f"{num(a)}–{num(b)}" for a, b in zip(comp["Fallas bajo"], comp["Fallas alto"])],
            "Últimos 12 m": comp["Últimos 12 m"].map(lambda v: num(v)),
            "Horas esperadas": comp["Horas media"].map(lambda v: num(v)),
            "MTBF (d)": comp["Falla cada (días)"].map(lambda v: num(v, 2)),
            "MTTR (h)": comp["Reparación media (h)"].map(lambda v: num(v, 2)),
            "Disponib.": comp["Disponibilidad"].map(lambda v: pct(v, 1)),
        })
        pdf.tabla(tb, None, "CENTER")

    if "metodo" in secciones:
        pdf.add_page()
        pdf.titulo("Metodología")
        pdf.parrafo(
            "**Datos.** Cada aviso de SAP con parada es una falla. "
            + ("Se usan todas las duraciones registradas.\n\n" if c["pct_parada"] >= 100 else
               f"Se descartan los avisos con duración por encima del percentil P{c['pct_parada']:g}.\n\n") +
            f"**Ritmo de fallas.** Se toma del período de referencia: {c['base'].lower()}.\n\n"
            "**Patrón entre fallas.** Se ajustan Weibull, Gamma, Lognormal y Exponencial al tiempo entre fallas y se "
            "elige la de menor AIC.\n\n"
            f"**Simulación.** Desde la última falla real se encadenan tiempos aleatorios hasta cubrir el horizonte y a cada "
            f"falla se le asigna la duración de una parada reciente. Se repite {num(c['n_sim'])} veces ({c['metodo']}). Cada "
            f"escenario usa un ritmo algo distinto (variación típica de ±{pct(c['incertidumbre'])}).\n\n"
            "**Riesgo por equipo.** Fallas esperadas = ritmo del equipo × días de la ventana, con más peso a los avisos "
            "recientes. Probabilidad de fallar = E ÷ (1 + E), donde E son las fallas esperadas.\n\n"
            "**Limitaciones.** Supone que la operación y el mantenimiento siguen de forma parecida al período de referencia. "
            "Solo cuenta los avisos de falla registrados en SAP.")
        pdf.titulo("Glosario")
        pdf.tabla(pd.DataFrame([
            ("Monte Carlo", "Simulación de miles de futuros posibles a partir del historial."),
            (f"P{lo} / P{hi}", f"Escenario bajo y alto: entre ambos cae el resultado {conf} de cada 100 veces."),
            ("MTBF", "Tiempo medio entre fallas. Más alto es mejor."),
            ("MTTR", "Tiempo medio de reparación. Más bajo es mejor."),
            ("Disponibilidad por fallas", "Tiempo calendario sin parada por avisos de falla. "
                                           "No incluye paradas programadas; no equivale a la disponibilidad del OEE."),
            ("β de Weibull", "Riesgo frente al tiempo desde la última falla: < 1 baja · ≈ 1 constante · > 1 sube."),
            ("Pareto 80/20", "Pocos equipos concentran la mayor parte de las horas perdidas."),
        ], columns=["Término", "Significado"]), (40, 140))

    return bytes(pdf.output())
