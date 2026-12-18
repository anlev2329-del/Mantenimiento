"""Aplicación interactiva de pronóstico de fallas por Monte Carlo.

Ejecutar:  streamlit run app.py
"""
from __future__ import annotations

import io
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from plotly.subplots import make_subplots

import informe_pdf as ip
import motor_fallas as mf
import narrativa as nv
from narrativa import num, pct

st.set_page_config(
    page_title="Pronóstico de fallas",
    page_icon=":material/precision_manufacturing:",
    layout="wide",
    initial_sidebar_state="auto",
)

ARCHIVO_DEFECTO = Path(__file__).parent / "Datos_Pronostico_Fallas.xlsx"
NAVY, AZUL, TEAL, VIOLETA = "#1d2d3e", "#0a6ed1", "#1b9aaa", "#6c5fc7"
AMBAR, ROJO, VERDE, GRIS, ROSA = "#e8a33d", "#c0392b", "#3a8f5c", "#7a8794", "#a05ca8"
FONDO = "#f3f6f9"   # superficie de las tarjetas
SECUENCIA = [AZUL, NAVY, TEAL, AMBAR, ROJO, VERDE, VIOLETA, GRIS]
COLOR_DIST = {"Weibull": AZUL, "Gamma": VERDE, "Lognormal": VIOLETA, "Exponencial": AMBAR}
TONO_COLOR = {"success": VERDE, "warning": AMBAR, "error": ROJO, "info": AZUL}
PLANTA = "Planta completa"
URL_PUBLICA = "https://pronostico-fallas.vercel.app"


def _detectar_movil() -> bool:
    """Teléfono por User-Agent (servidor) o por ancho de pantalla informado por la versión web."""
    if os.environ.get("MOVIL") == "1":
        return True
    try:
        ua = st.context.headers.get("User-Agent", "") or ""
    except Exception:
        ua = ""
    return any(t in ua for t in ("Mobi", "Android", "iPhone"))


if "movil" not in st.session_state:
    st.session_state["movil"] = _detectar_movil()
MOVIL = bool(st.session_state["movil"])
FUENTE = "Inter, 'Segoe UI', Arial, sans-serif"
FUENTE_TITULO = FUENTE

st.markdown(
    """
    <style>
    /* ---------- Estructura y cromo ---------- */
    .block-container {padding-top: 1rem; padding-bottom: 4rem; max-width: 1440px;}
    [data-testid="stAppDeployButton"], [data-testid="stMainMenu"], #MainMenu,
    [data-testid="stDecoration"], [data-testid="stStatusWidget"] {display: none !important;}
    header[data-testid="stHeader"] {background: transparent; height: 2.4rem;}
    .stApp {background: #e6ebf1;}

    /* ---------- Encabezado ---------- */
    .cab {background: #fff; border: 1px solid #c8d1dc; border-radius: 8px; padding: 12px 22px 0; margin: 2px 0 14px;
          box-shadow: 0 1px 2px rgba(29,45,62,.08);}
    .migas {font-size: .78rem; color: #6a7d91;}
    .migas span {margin: 0 6px; color: #a3b1c0;}
    .cab-fila {display: flex; align-items: flex-start; gap: 16px; margin: 3px 0 12px;}
    .cab-t {font-size: 1.45rem; font-weight: 600; color: #1d2d3e; line-height: 1.25;}
    .cab-estado {margin-left: auto; display: flex; align-items: center; gap: 8px; font-size: .86rem; color: #3d5166;
                 white-space: nowrap; padding: 6px 12px; background: #f3f6f9; border: 1px solid #e1e7ee; border-radius: 6px;}
    .cab-estado i {width: 9px; height: 9px; border-radius: 50%; display: inline-block;}
    .facetas {display: flex; flex-wrap: wrap; border-top: 1px solid #e1e7ee; margin: 0 -22px; padding: 0 6px;}
    .facetas div {padding: 9px 16px 10px; border-right: 1px solid #e1e7ee;}
    .facetas div:last-child {border-right: none;}
    .facetas small {display: block; font-size: .72rem; color: #6a7d91; margin-bottom: 1px;}
    .facetas b {font-size: .87rem; font-weight: 600; color: #1d2d3e;}
    .st-key-selector {margin-bottom: -6px;}
    .st-key-selector label p {font-size: .78rem; color: #556b82;}

    /* ---------- Tarjetas ---------- */
    .st-key-resumen, [data-testid="stPlotlyChart"], .stMain [data-testid="stMetric"] {
        background: #f3f6f9 !important; border: 1px solid #c8d1dc !important; border-radius: 8px;
        box-shadow: 0 1px 2px rgba(29,45,62,.08);}
    [data-testid="stPlotlyChart"] {padding: 6px 0 2px; box-sizing: border-box; overflow: hidden;}
    [data-testid="stDataFrame"] {border-radius: 8px; overflow: hidden; border: 1px solid #c8d1dc;}
    [data-testid="stExpander"] details {background: #eef2f6; border-radius: 8px; border-color: #c8d1dc;}
    [data-testid="stSidebar"] [data-testid="stExpander"] details {background: transparent; border-color: #364c63;}
    .stMain [data-testid="stAlert"] {border-radius: 6px; border-left: 4px solid currentColor;}

    /* ---------- KPI ---------- */
    .stMain [data-testid="stMetric"] {padding: 14px 16px 10px;}
    [data-testid="stMetricLabel"] p {font-size: .8rem; font-weight: 600; color: #556b82; letter-spacing: .02em;}
    [data-testid="stMetricValue"] {font-variant-numeric: tabular-nums; font-size: 1.85rem; font-weight: 600; color: #1d2d3e;}
    [data-testid="stMetricDelta"] {font-size: .78rem;}
    [data-testid="stMetricChart"] path[fill="#6B7280"] {fill: #0a6ed1; opacity: .85;}
    [data-testid="stMetricChart"] path[stroke="#6B7280"]:not([fill="transparent"]) {stroke: #0a6ed1; stroke-width: 1.6;}
    [data-testid="stMetricChart"] path[fill="transparent"][stroke="#6B7280"] {stroke: transparent;}
    [data-testid="stMetricChart"] path[fill="#F5F4F2"] {fill: rgba(10,110,209,.12);}
    [data-testid="stMetricChart"] svg {background-color: transparent !important;}

    /* ---------- Secciones ---------- */
    .sec {margin: 18px 0 6px; padding-left: 10px; border-left: 3px solid #0a6ed1;}
    .sec-t {font-size: 1.12rem; font-weight: 600; color: #1d2d3e; line-height: 1.25;}
    .sec-s {font-size: .84rem; color: #556b82; margin-top: 1px;}
    .leyenda {display: flex; flex-wrap: wrap; gap: 16px; font-size: .8rem; color: #556b82; margin: 4px 0 8px;}
    .leyenda span {display: inline-flex; align-items: center; gap: 6px;}
    .sw {display: inline-block; width: 22px; height: 4px; border-radius: 1px;}

    /* ---------- Pestañas ---------- */
    .stTabs [role="tablist"] {gap: 0; background: #f3f6f9; border: 1px solid #c8d1dc; border-radius: 8px;
        padding: 0 6px; flex-wrap: wrap; box-shadow: 0 1px 2px rgba(29,45,62,.08);}
    .stTabs [role="tablist"] > :not([data-testid="stTab"]) {display: none;}
    .stTabs [data-testid="stTab"] {height: 44px; padding: 0 12px; background: transparent; border-radius: 0;
        border: none !important; border-bottom: 3px solid transparent !important;}
    .stTabs [data-testid="stTab"]:hover {background: #e6ebf1;}
    .stTabs [data-testid="stTab"] p {font-size: .84rem; font-weight: 500; color: #556b82;}
    .stTabs [data-testid="stTab"][data-selected="true"] {border-bottom-color: #0a6ed1 !important;}
    .stTabs [data-testid="stTab"][data-selected="true"] p,
    .stTabs [data-testid="stTab"][data-selected="true"] span {color: #0a6ed1 !important; font-weight: 600;}
    .stTabs [role="tabpanel"] {padding-top: 12px;}

    /* ---------- Barra lateral ---------- */
    .marca {padding: 2px 0 14px; border-bottom: 1px solid #364c63; margin-bottom: 8px;}
    .marca .n1 {font-size: 1.05rem; font-weight: 600; color: #fff; line-height: 1.2;}
    .marca .n2 {font-size: .78rem; color: #9fb4c9; margin-top: 2px;}
    .paso {margin: 18px 0 6px; padding-bottom: 6px; font-weight: 600; color: #fff; font-size: .86rem;
           border-bottom: 1px solid #364c63;}
    .qr {background: #fff; border-radius: 6px; padding: 8px; text-align: center; margin-bottom: 8px;}
    .qr svg {width: 100%; max-width: 200px; height: auto;}
    /* ---------- Celular ---------- */
    @media (max-width: 640px) {
      .block-container {padding: 3.2rem .7rem 2rem !important;}
      .cab {padding: 10px 14px 0;}
      .cab-fila {flex-wrap: wrap; gap: 8px;}
      .cab-t {font-size: 1.15rem;}
      .migas, .facetas div:nth-child(4) {display: none;}
      .facetas b {font-size: .8rem;}
      .cab-estado {font-size: .78rem; padding: 4px 10px;}
      .cab-estado {margin-left: 0;}
      .facetas {margin: 0 -14px;}
      .facetas div {flex: 1 1 50%; box-sizing: border-box; border-right: none; border-bottom: 1px solid #e1e7ee;}
      .st-key-kpis [data-testid="stHorizontalBlock"], .st-key-kpis_ficha [data-testid="stHorizontalBlock"],
      .st-key-kpis_plan [data-testid="stHorizontalBlock"] {flex-wrap: wrap !important; gap: 8px !important;}
      .st-key-kpis [data-testid="stColumn"], .st-key-kpis_ficha [data-testid="stColumn"],
      .st-key-kpis_plan [data-testid="stColumn"] {flex: 1 1 calc(50% - 8px) !important; min-width: calc(50% - 8px) !important;}
      [data-testid="stMetric"] {padding: 10px 11px !important;}
      [data-testid="stMetricValue"] {font-size: 1.3rem !important;}
      [data-testid="stMetricLabel"] p {font-size: .72rem !important;}
      [data-testid="stMetric"] [data-testid="stVegaLiteChart"], [data-testid="stMetric"] .vega-embed {max-height: 34px; overflow: hidden;}
      .stTabs [role="tablist"] {flex-wrap: nowrap !important; overflow-x: auto; scrollbar-width: none;
                                -webkit-overflow-scrolling: touch;}
      .stTabs [role="tablist"]::-webkit-scrollbar {display: none;}
      .stTabs [role="tab"] {flex: 0 0 auto; white-space: nowrap;}
      .sec {font-size: 1rem !important;}
      .leyenda {font-size: .74rem; gap: 6px 12px !important;}
      [data-testid="stPlotlyChart"] {padding: 6px 4px !important;}
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# Plantilla Plotly corporativa: se aplica a todos los gráficos (theme=None evita que Streamlit la reemplace).
pio.templates["corporativo"] = go.layout.Template(layout=dict(
    font=dict(family=FUENTE, size=12, color="#3d5166"),
    colorway=SECUENCIA,
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    xaxis=dict(gridcolor="rgba(29,45,62,0.08)", linecolor="#9aa9b9", zeroline=False, ticks="", showline=True,
               title=dict(font=dict(size=11.5, color="#556b82"))),
    yaxis=dict(gridcolor="rgba(29,45,62,0.08)", linecolor="#9aa9b9", zeroline=False, ticks="",
               title=dict(font=dict(size=11.5, color="#556b82"))),
    hoverlabel=dict(bgcolor="#1d2d3e", bordercolor="#1d2d3e", font=dict(family=FUENTE, color="#ffffff", size=12)),
    legend=dict(font=dict(size=11.5), bgcolor="rgba(0,0,0,0)"),
    coloraxis=dict(colorbar=dict(outlinewidth=0, thickness=12)),
))
pio.templates.default = "plotly_white+corporativo"
CONFIG_GRAF = {
    "displaylogo": False,
    "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d", "toggleSpikelines",
                               "hoverClosestCartesian", "hoverCompareCartesian"],
    "toImageButtonOptions": {"format": "png", "scale": 3, "filename": "grafico_pronostico_fallas"},
    "locale": "es",
}
if MOVIL:
    CONFIG_GRAF = {**CONFIG_GRAF, "displayModeBar": False, "scrollZoom": False}


def rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def _partir(texto: str, ancho: int = 36) -> str:
    """Parte un título largo en líneas para pantallas angostas."""
    lineas, actual = [], ""
    for w in texto.split():
        if actual and len(actual) + 1 + len(w) > ancho:
            lineas.append(actual); actual = w
        else:
            actual = f"{actual} {w}".strip()
    return "<br>".join([*lineas, actual])


def estilo(fig: go.Figure, alto: int = 400, titulo: str | None = None) -> go.Figure:
    """Estilo corporativo común a todos los gráficos."""
    if MOVIL:
        n_lineas = len(_partir(titulo).split("<br>")) if titulo else 0
        fig.update_layout(
            height=int(min(alto, 520) * 0.85) + 18 * max(n_lineas - 1, 0),
            title=dict(text=f"<b>{_partir(titulo)}</b>", x=0.02, xanchor="left",
                       font=dict(size=13, family=FUENTE_TITULO, color=NAVY)) if titulo else None,
            margin=dict(l=4, r=8, t=(30 + 18 * n_lineas) if titulo else 16, b=8),
            font=dict(family=FUENTE, size=10.5, color="#3d5166"),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", yanchor="top", y=-0.16, x=0, font=dict(size=10), bgcolor="rgba(0,0,0,0)"),
            hoverlabel=dict(namelength=-1, bgcolor="#1d2d3e", bordercolor="#1d2d3e",
                            font=dict(family=FUENTE, color="#ffffff", size=11)),
            separators=",.", dragmode=False,
        )
        fig.update_xaxes(gridcolor="rgba(29,45,62,0.10)", griddash="dot", linecolor="#9aa9b9", zeroline=False,
                         title_font=dict(size=10, color="#556b82"), ticks="", tickfont=dict(size=9.5))
        fig.update_yaxes(gridcolor="rgba(29,45,62,0.10)", griddash="dot", linecolor="#9aa9b9", zeroline=False,
                         title_font=dict(size=10, color="#556b82"), ticks="", tickfont=dict(size=9.5))
        return fig
    fig.update_layout(
        height=alto,
        title=dict(text=f"<b>{titulo}</b>", x=0.01, xanchor="left",
                   font=dict(size=14.5, family=FUENTE_TITULO, color=NAVY)) if titulo else None,
        margin=dict(l=16, r=20, t=56 if titulo else 20, b=10),
        font=dict(family=FUENTE, size=12, color="#3d5166"),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="top", y=-0.14, x=0, font=dict(size=12), bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(namelength=-1, bgcolor="#1d2d3e", bordercolor="#1d2d3e", font=dict(family=FUENTE, color="#ffffff", size=12)),
        separators=",.",
    )
    fig.update_xaxes(gridcolor="rgba(29,45,62,0.10)", griddash="dot", linecolor="#9aa9b9", zeroline=False,
                     title_font=dict(size=11.5, color="#556b82"), ticks="")
    fig.update_yaxes(gridcolor="rgba(29,45,62,0.10)", griddash="dot", linecolor="#9aa9b9", zeroline=False,
                     title_font=dict(size=11.5, color="#556b82"), ticks="")
    return fig


def seccion(titulo: str, sub: str | None = None) -> None:
    st.markdown(f"<div class='sec'><div class='sec-t'>{titulo}</div>"
                + (f"<div class='sec-s'>{sub}</div>" if sub else "") + "</div>", unsafe_allow_html=True)


def conclusion(tono: str, texto: str) -> None:
    iconos = {"success": ":material/check_circle:", "warning": ":material/warning:",
              "error": ":material/error:", "info": ":material/lightbulb:"}
    getattr(st, tono)(texto, icon=iconos[tono])


def como_leer(texto: str) -> None:
    with st.expander("Cómo leer este gráfico", icon=":material/help:"):
        st.markdown(texto)


# ── Interacción: clics en tablas y gráficos ────────────────────────────────

def _puntos(clave: str) -> list:
    """Puntos seleccionados en un gráfico Plotly con on_select (vacío si no hay)."""
    estado = st.session_state.get(clave)
    try:
        return list(estado["selection"]["points"])
    except (KeyError, TypeError):
        return []


def _limpiar_filtros() -> None:
    for k in ("causas", "equipos", "ficha_eq"):
        st.session_state.pop(k, None)


def _cambio_proceso() -> None:
    if st.session_state.get("proceso") is None:      # clic sobre la línea ya elegida: se mantiene
        st.session_state["proceso"] = st.session_state.get("_proceso_ok")
        return
    _limpiar_filtros()


def _abrir_equipo(nombre_eq: str | None) -> None:
    if nombre_eq:
        st.session_state["ficha_eq"] = nombre_eq
        st.session_state["_abrir_ficha"] = True


def _desde_tabla() -> None:
    try:
        filas = list(st.session_state["tabla_eq"]["selection"]["rows"])
    except (KeyError, TypeError):
        return
    lista = st.session_state.get("_lista_eq", [])
    if filas and filas[0] < len(lista):
        _abrir_equipo(lista[filas[0]])


def _desde_pareto() -> None:
    lista = st.session_state.get("_pareto_eq", [])
    for pt in _puntos("pareto"):
        i = pt.get("point_index", pt.get("point_number"))
        if pt.get("curve_number", 0) == 0 and i is not None and i < len(lista):
            _abrir_equipo(lista[i])
            return


def _desde_selector_equipo() -> None:
    _abrir_equipo(st.session_state.get("ficha_eq"))


def _desde_matriz() -> None:
    lista = st.session_state.get("_matriz_proc", [])
    for pt in _puntos("matriz"):
        i = pt.get("point_index", pt.get("point_number"))
        if i is not None and i < len(lista) and lista[i] != st.session_state.get("proceso"):
            st.session_state["proceso"] = lista[i]
            _limpiar_filtros()
            st.toast(f"Pronóstico de {lista[i]} abierto", icon=":material/swap_horiz:")
            return


# ── Datos y cálculo (con caché) ────────────────────────────────────────────

@st.cache_data(show_spinner="Leyendo el archivo de fallas…")
def cargar(contenido: bytes) -> pd.DataFrame:
    return mf.cargar_fallas(io.BytesIO(contenido))


@st.cache_data(show_spinner="Simulando miles de escenarios posibles…", max_entries=64)
def analizar(df: pd.DataFrame, corte: pd.Timestamp, cfg: dict) -> mf.Analisis:
    return mf.analizar_unidad(df, corte, mf.ConfigSim(**cfg))


@st.cache_data(show_spinner="Comprobando el modelo con el último año…", max_entries=32)
def validar(df: pd.DataFrame, corte: pd.Timestamp, cfg: dict) -> pd.DataFrame:
    return mf.backtest(df, corte, mf.ConfigSim(**cfg))


@st.cache_data(show_spinner="Calculando el riesgo de cada equipo…", max_entries=32)
def riesgo(df: pd.DataFrame, corte: pd.Timestamp, ventana: int, desde: pd.Timestamp, tope: float | None) -> pd.DataFrame:
    return mf.riesgo_equipos(df, corte, ventana, desde, tope_parada_h=tope)


# ── Barra lateral (contenedores en orden de presentación) ──────────────────

with st.sidebar:
    st.markdown("<div class='marca'><div class='n1'>Pronóstico de fallas</div>"
                "<div class='n2'>Mantenimiento · Confiabilidad</div></div>", unsafe_allow_html=True)
    st.toggle("Vista para celular", key="movil", help="Gráficos y tarjetas adaptados a pantallas angostas. "
              "Se activa sola al abrir la aplicación desde un teléfono.")
    caja_alcance = st.container()
    caja_horizonte = st.container()
    caja_avanzado = st.expander("Ajustes avanzados del modelo", icon=":material/tune:")
    caja_datos = st.expander("Archivo de datos", icon=":material/upload_file:")
    with st.expander("Abrir en el celular", icon=":material/smartphone:"):
        try:
            import segno
            qr = segno.make(URL_PUBLICA, error="m")
            st.markdown(f"<div class='qr'>{qr.svg_inline(scale=4, dark='#1d2d3e', light='#ffffff', border=2)}</div>",
                        unsafe_allow_html=True)
        except ImportError:
            pass
        st.markdown(f"Escanee el código con la cámara del teléfono o abra **{URL_PUBLICA.removeprefix('https://')}**.\n\n"
                    "**Instalar como aplicación:** en el teléfono abra el enlace y elija *Agregar a pantalla de inicio* "
                    "(Safari: botón Compartir · Chrome: menú ⋮). Queda con su ícono y a pantalla completa.")
    caja_descarga = st.container()

with caja_datos:
    subido = st.file_uploader("Cargar otro archivo de avisos (.xlsx)", type=["xlsx"], help=(
        "Mismo formato que la exportación de SAP: Proceso, Fecha/Hora de inicio de avería, "
        "Duración de parada, Equipo, Grupo de causa, Síntoma."))
    if subido is not None:
        contenido = subido.getvalue()
    elif ARCHIVO_DEFECTO.exists():
        contenido = ARCHIVO_DEFECTO.read_bytes()
    else:
        st.info("Cargue un archivo .xlsx para comenzar.")
        st.stop()

try:
    datos = cargar(contenido)
except ValueError as e:
    st.error(f"No se pudo leer el archivo: {e}")
    st.stop()

CORTE = datos["inicio"].max()
procesos = sorted(datos["Proceso"].unique())
caja_datos.caption(f"Usando {num(len(datos))} avisos registrados entre {datos['inicio'].min():%d/%m/%Y} y {CORTE:%d/%m/%Y}.")

# Selector de línea, siempre visible arriba de la página
OPCIONES_PROC = [PLANTA, *procesos]
if st.session_state.get("_proceso_ok") not in OPCIONES_PROC:
    st.session_state["_proceso_ok"] = procesos[0]
if st.session_state.get("proceso") not in OPCIONES_PROC:
    st.session_state["proceso"] = st.session_state["_proceso_ok"]
with st.container(key="selector"):
    proceso = st.segmented_control(
        "Línea o proceso", OPCIONES_PROC, key="proceso", on_change=_cambio_proceso,
        format_func=lambda p: "Planta completa" if p == PLANTA else p)
proceso = proceso or st.session_state["_proceso_ok"]
st.session_state["_proceso_ok"] = proceso

with caja_avanzado:
    st.caption("Los valores por defecto son los recomendados. Cámbielos solo para explorar escenarios.")
    primer_dia = datos["inicio"].min().date()
    desde = st.slider(
        "Usar historial desde", key="desde", min_value=primer_dia,
        max_value=(CORTE - pd.DateOffset(months=12)).date(), value=primer_dia, format="MMM YYYY",
        help="Si la línea cambió (overhaul, nuevos equipos, nuevo plan de mantenimiento), use solo el período reciente.")
    metodo = st.radio("Método de simulación", key="metodo", options=list(mf.METODOS), format_func=mf.METODOS.get,
                      help="Los tres suelen dar resultados parecidos; ver «Glosario y método».")
    distribucion = st.selectbox("Distribución del tiempo entre fallas", key="distribucion",
                                options=["Auto (AIC)", *mf.DISTRIBUCIONES], disabled=metodo != "renovacion",
                                help="«Auto» elige la que mejor se ajusta a los datos.")
    modelo_parada = st.radio("Duración de cada parada", key="parada", options=["lognormal", "empirico"],
                             horizontal=True, format_func={"lognormal": "Modelada", "empirico": "Histórica"}.get)
    pct_parada = st.select_slider("Ignorar paradas atípicas por encima de", [90.0, 95.0, 97.5, 99.0, 99.5, 100.0],
                                  value=100.0, format_func=lambda v: "No ignorar" if v == 100 else f"P{v:g}",
                                  help="Por defecto se usan todas las paradas. Descarte las más largas solo si sabe que "
                                       "son errores de registro (p. ej. avisos que quedaron abiertos): las paradas largas "
                                       "reales pesan mucho en el total de horas.")
    n_sim = st.select_slider("Escenarios simulados", key="n_sim", options=[1000, 2000, 5000, 10000, 20000], value=5000)
    confianza = st.radio("Nivel de confianza de los rangos", key="confianza", options=[80, 90],
                         format_func=lambda c: f"{c} %", horizontal=True)
    semilla = st.number_input("Semilla aleatoria", 0, 10**6, 42, help="Misma semilla = mismos resultados.")
    ventana = st.slider("Ventana para el riesgo por equipo (días)", 7, 90, 30)

with caja_alcance:
    st.markdown("<div class='paso'>Filtros</div>", unsafe_allow_html=True)
    base = datos if proceso == PLANTA else datos[datos["Proceso"] == proceso]
    base = base[base["inicio"] >= pd.Timestamp(desde)]
    causas = st.multiselect("Tipo de falla (opcional)", key="causas", options=sorted(base["causa"].unique()),
                            placeholder="Todos los tipos")
    if causas:
        base = base[base["causa"].isin(causas)]
    equipos = st.multiselect("Equipos específicos (opcional)", key="equipos",
                             options=base["equipo"].value_counts().index.tolist(), placeholder="Todos los equipos",
                             help="Ordenados de más a menos fallas. Deje vacío para ver la línea completa.")
    unidad = base[base["equipo"].isin(equipos)] if equipos else base

with caja_horizonte:
    st.markdown("<div class='paso'>Horizonte</div>", unsafe_allow_html=True)
    horizonte = st.slider("Meses a pronosticar", key="horizonte", min_value=3, max_value=36, value=12)

LO, HI = (10, 90) if confianza == 80 else (5, 95)
cfg = asdict(mf.ConfigSim(metodo, distribucion, n_sim, horizonte, int(semilla), modelo_parada, pct_parada))

try:
    an = analizar(unidad, CORTE, cfg)
except ValueError as e:
    st.error(str(e))
    st.stop()

sim = an.sim
tot_f, tot_h = sim.fallas.sum(1), sim.horas.sum(1)
ult_f, _ = an.ultimos_12
_dur_pos = unidad["duracion_h"][unidad["duracion_h"] > 0]
tope_parada = None if pct_parada >= 100 or _dur_pos.empty else float(np.percentile(_dur_pos, pct_parada))
rq = riesgo(unidad, CORTE, ventana, pd.Timestamp(desde), tope_parada)

# ── Encabezado y resumen ejecutivo ─────────────────────────────────────────

nombre = PLANTA if proceso == PLANTA else f"{proceso} · {mf.NOMBRES_PROCESO.get(proceso, proceso)}"
if equipos:
    nombre += f" ({len(equipos)} equipo{'s' if len(equipos) > 1 else ''})"
if causas:
    nombre += f" · fallas {', '.join(c.lower() for c in causas)}"
causa_top = unidad["causa"].value_counts(normalize=True)
equipo_top = unidad.groupby("equipo")["duracion_h"].sum().sort_values(ascending=False)
tono, etiqueta, texto = nv.resumen_ejecutivo(
    nombre=proceso if proceso != PLANTA else "la planta", horizonte=horizonte, inicio=sim.meses[0], fin=sim.meses[-1],
    conf=confianza, fallas=tot_f, horas=tot_h, lo=LO, hi=HI, real_12m=ult_f, mtbf_h=an.mtbf_h, mttr_h=an.mttr_h,
    beta=an.weibull.params[0] if an.weibull else None,
    causa=(causa_top.index[0], causa_top.iloc[0]) if len(causa_top) else None,
    equipo=(equipo_top.index[0], equipo_top.iloc[0]) if len(equipo_top) and not equipos else None,
)

facetas = [
    ("Datos SAP al", f"{CORTE:%d/%m/%Y}"),
    ("Historial", f"{num(an.n_fallas)} fallas desde {nv.mes(an.desde)}"),
    ("Pronóstico", f"{nv.mes(sim.meses[0])} – {nv.mes(sim.meses[-1])}"),
    ("Método", f"{mf.METODOS[metodo].split(' (')[0]} · {num(n_sim)} escenarios"),
]
st.markdown(
    "<div class='cab'><div class='migas'>Mantenimiento<span>/</span>Confiabilidad<span>/</span>Pronóstico de fallas</div>"
    f"<div class='cab-fila'><div class='cab-t'>{nombre}</div>"
    f"<div class='cab-estado'><i style='background:{TONO_COLOR[tono]}'></i>Tendencia frente al último año: <b>{etiqueta}</b></div></div>"
    f"<div class='facetas'>{''.join(f'<div><small>{k}</small><b>{v}</b></div>' for k, v in facetas)}</div></div>",
    unsafe_allow_html=True)

with st.container(border=True, key="resumen"):
    st.markdown("<div class='sec' style='margin-top:2px'><div class='sec-t'>Resumen ejecutivo</div>"
                "<div class='sec-s'>Lo que dice el pronóstico, en lenguaje de planta</div></div>", unsafe_allow_html=True)
    st.markdown(texto)

if metodo == "renovacion" and an.ajuste and an.ajuste.aic - an.ajustes[0].aic > 10:
    st.warning(f"La distribución {an.ajuste.nombre}, elegida en Ajustes avanzados, describe mucho peor los datos que "
               f"{an.ajustes[0].nombre}; el pronóstico puede estar sesgado. Se recomienda volver a «Auto (AIC)».",
               icon=":material/warning:")

reciente = an.mensual[~an.mensual["parcial"]].tail(24)
dias_mes = pd.Series(reciente.index.days_in_month, index=reciente.index)
fallas_mes = reciente["fallas"].replace(0, np.nan)
serie_mtbf = (dias_mes / fallas_mes).fillna(dias_mes).round(2).tolist()
serie_mttr = (reciente["horas"] / fallas_mes).fillna(0).round(2).tolist()
serie_disp = (100 * (1 - reciente["horas"] / (dias_mes * 24))).round(2).tolist()
neutro = dict(delta_color="off", delta_arrow="off", border=True)
with st.container(key="kpis"):
    k = st.columns(5)
k[0].metric("Fallas esperadas", num(tot_f.mean()),
            f"Rango {num(np.percentile(tot_f, LO))} a {num(np.percentile(tot_f, HI))}", **neutro,
            chart_data=reciente["fallas"].tolist(), chart_type="bar",
            help=f"Número total de fallas pronosticadas en los próximos {horizonte} meses. El minigráfico muestra las fallas reales de los últimos 24 meses.")
k[1].metric("Horas de parada", f"{num(tot_h.mean())} h",
            f"Escenario alto (P{HI}): {num(np.percentile(tot_h, HI))} h", **neutro,
            chart_data=reciente["horas"].round(1).tolist(), chart_type="bar",
            help=f"Tiempo total que el proceso estaría detenido por fallas en {horizonte} meses.")
k[2].metric("Una falla cada", f"{num(an.mtbf_h / 24, 1)} días", f"MTBF = {num(an.mtbf_h, 1)} h", **neutro,
            chart_data=serie_mtbf, chart_type="area",
            help="Tiempo medio entre fallas (MTBF). Más alto es mejor. El minigráfico muestra los días entre fallas de cada uno de los últimos 24 meses.")
k[3].metric("Cada falla detiene", f"{num(an.mttr_h, 1)} h", f"MTTR · mediana {num(np.median(an.paradas), 1)} h", **neutro,
            chart_data=serie_mttr, chart_type="area",
            help="Horas de parada promedio por falla (MTTR), calculadas con la duración de parada de los avisos de SAP. "
                 "La mediana muestra el caso típico: es menor que el promedio porque unas pocas paradas largas "
                 "elevan la media.")
k[4].metric("Disponibilidad por fallas", pct(an.disponibilidad, 1), "Tiempo calendario sin parada", **neutro,
            chart_data=serie_disp, chart_type="area",
            help="Porcentaje del tiempo calendario (24 h, todos los días) en que la línea no estuvo detenida por un "
                 "aviso de falla de SAP: 1 − MTTR / MTBF, es decir, 1 − horas de parada por falla / horas calendario. "
                 "No incluye paradas programadas, mantenimiento preventivo, cambios de producto ni otras paradas que no "
                 "se registran como aviso de falla, por eso no es igual a la disponibilidad del OEE. Se excluyen las "
                 "duraciones atípicas según «Ajustes avanzados». El minigráfico muestra el valor de cada uno de los "
                 "últimos 24 meses.")


# ── Gráficos reutilizables ─────────────────────────────────────────────────

ESCALA_ESCENARIOS = [[0, "#c0392b"], [0.3, "#a05ca8"], [0.55, "#5b6fd6"], [0.8, "#2f8fd0"], [1, "#1b9aaa"]]
MES_CORTO = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]
N_LINEAS = 80 if MOVIL else 150


def etiqueta_mes(ts: pd.Timestamp) -> str:
    return f"{MES_CORTO[ts.month - 1]} {ts.year % 100:02d}"


def trayectorias(col: str, matriz: np.ndarray, titulo: str, unidad: str) -> go.Figure:
    """Abanico de escenarios Monte Carlo con la distribución del último mes al costado."""
    from plotly.colors import sample_colorscale
    from scipy.stats import gaussian_kde

    hist = an.mensual[~an.mensual["parcial"]].tail(12 if MOVIL else 24)
    meses = sim.meses
    ancla_x, ancla_y = hist.index[-1], float(hist[col].iloc[-1])
    x_tray = [ancla_x, *meses]

    total = matriz.sum(1)
    orden = np.argsort(total)
    elegidos = orden[np.linspace(0, len(orden) - 1, min(N_LINEAS, len(orden))).astype(int)]
    rangos = np.linspace(0, 1, len(elegidos))
    colores = sample_colorscale(ESCALA_ESCENARIOS, list(rangos))

    fig = make_subplots(rows=1, cols=1) if MOVIL else make_subplots(
        rows=1, cols=2, shared_yaxes=True, column_widths=[0.85, 0.15], horizontal_spacing=0.012)
    fin_x = meses[-1] + pd.Timedelta(days=15)
    fig.add_vrect(x0=ancla_x, x1=fin_x, fillcolor=rgba(AZUL, 0.07), line_width=0, layer="below", row=1, col=1)
    fig.add_annotation(x=ancla_x, y=1, xref="x", yref="paper", xanchor="left", yanchor="top", showarrow=False,
                       text=f"<b>Proyección {etiqueta_mes(meses[0])} – {etiqueta_mes(meses[-1])}</b>",
                       font=dict(color=NAVY, size=10 if MOVIL else 13), xshift=4 if MOVIL else 8, yshift=-4)

    for i, r, c in zip(elegidos, rangos, colores):
        fig.add_scatter(x=x_tray, y=[ancla_y, *matriz[i]], mode="lines", line=dict(color=c, width=1),
                        opacity=0.45, showlegend=False, row=1, col=1,
                        hovertemplate=(f"Escenario del percentil {r * 100:.0f}<br>%{{x|%m/%Y}}: %{{y:,.0f}} {unidad}"
                                       f"<br>Total del período: {num(total[i])} {unidad}<extra></extra>"))
    fig.add_scatter(x=hist.index, y=hist[col], mode="lines", line=dict(color=NAVY, width=3), name="Real",
                    hovertemplate=f"Real %{{x|%m/%Y}}: %{{y:,.0f}} {unidad}<extra></extra>", row=1, col=1)
    if an.mes_en_curso:
        m = an.mes_en_curso
        fig.add_scatter(x=[m["mes"]], y=[m[col]], mode="markers", name="Mes en curso (hasta hoy)",
                        marker=dict(color=FONDO, size=10, line=dict(color=NAVY, width=2), symbol="diamond"),
                        hovertemplate=(f"Registrado hasta el {m['corte']:%d/%m}: %{{y:,.0f}} {unidad}<extra></extra>"),
                        row=1, col=1)
    media = matriz.mean(0)
    fig.add_scatter(x=x_tray, y=[ancla_y, *media], mode="lines+markers", name="Pronóstico para planear (media)",
                    line=dict(color="#111111", width=2.5, dash="dash"),
                    marker=dict(color=FONDO, size=8, line=dict(color="#111111", width=2)),
                    hovertemplate=f"Media %{{x|%m/%Y}}: %{{y:,.1f}} {unidad}<extra></extra>", row=1, col=1)

    ultimo = matriz[:, -1]
    p_lo, p_hi = np.percentile(ultimo, [LO, HI])
    techo = max(matriz[elegidos].max(), hist[col].max(), ancla_y) * 1.06
    if MOVIL:
        ticks = pd.date_range(hist.index[0], meses[-1], freq="6MS")
        fig.update_xaxes(tickvals=ticks, ticktext=[etiqueta_mes(t) for t in ticks], showgrid=False,
                         range=[hist.index[0] - pd.Timedelta(days=10), fin_x])
        fig.update_yaxes(range=[0, techo], ticksuffix=" h" if unidad == "h" else "", zeroline=True)
        fig.add_annotation(x=1, y=1, xref="paper", yref="paper", xanchor="right", yanchor="bottom", showarrow=False,
                           text=f"<b>{etiqueta_mes(meses[-1])}: {num(p_lo)}–{num(p_hi)} {unidad} (IC {confianza} %)</b>",
                           font=dict(size=10, color=NAVY))
        estilo(fig, 470, titulo)
        fig.update_layout(hovermode="closest", margin=dict(l=4, r=8, t=26, b=8),
                          legend=dict(orientation="h", yanchor="top", y=-0.1, x=0, font=dict(size=10)))
        return fig
    if np.allclose(ultimo % 1, 0):
        paso = max(1, int(np.ceil((ultimo.max() - ultimo.min() + 1) / 25)))
        bordes = np.arange(ultimo.min() - 0.5, ultimo.max() + paso + 0.5, paso)
    else:
        bordes = np.histogram_bin_edges(ultimo, bins=25)
    conteo, bordes = np.histogram(ultimo, bins=bordes)
    centros = (bordes[:-1] + bordes[1:]) / 2
    pos = [(ultimo <= c).mean() for c in centros]
    fig.add_bar(x=conteo, y=centros, orientation="h", width=(bordes[1] - bordes[0]) * 0.85,
                marker_color=sample_colorscale(ESCALA_ESCENARIOS, pos), showlegend=False, row=1, col=2,
                hovertemplate=f"%{{y:,.0f}} {unidad}: %{{x}} escenarios<extra></extra>")
    if ultimo.std() > 0:
        grilla = np.linspace(max(0, ultimo.min() - ultimo.std()), ultimo.max() + ultimo.std(), 200)
        dens = gaussian_kde(ultimo)(grilla)
        fig.add_scatter(x=dens / dens.max() * conteo.max(), y=grilla, mode="lines", line=dict(color=NAVY, width=2),
                        showlegend=False, hoverinfo="skip", row=1, col=2)
    for v, txt in [(p_hi, f"P{HI}"), (p_lo, f"P{LO}")]:
        fig.add_shape(type="line", xref="x2 domain", x0=0, x1=1, yref="y", y0=v, y1=v,
                      line=dict(color=NAVY, width=1, dash="dot"))
        fig.add_annotation(xref="x2 domain", x=1, y=v, yref="y", text=f"<b>{txt}</b>", showarrow=False,
                           xanchor="right", yanchor="bottom", font=dict(size=11, color=NAVY))
    fig.add_annotation(xref="x2 domain", x=0, yref="paper", y=1.0, yanchor="bottom", xanchor="left", showarrow=False,
                       text=f"<b>Distribución {etiqueta_mes(meses[-1])}</b>", font=dict(size=12, color=NAVY))
    fig.add_annotation(xref="x2 domain", x=0, yref="paper", y=-0.1, yanchor="top", xanchor="left", showarrow=False,
                       text=f"<b>IC {confianza} %: {num(p_lo)} – {num(p_hi)} {unidad}</b>", font=dict(size=12, color=NAVY))

    ticks = pd.date_range(hist.index[0], meses[-1], freq="4MS")
    fig.update_xaxes(tickvals=ticks, ticktext=[etiqueta_mes(t) for t in ticks], showgrid=False,
                     range=[hist.index[0] - pd.Timedelta(days=10), fin_x], row=1, col=1)
    fig.update_xaxes(visible=False, row=1, col=2)
    fig.update_yaxes(range=[0, techo], ticksuffix=f" {unidad}" if unidad == "h" else "", gridcolor=rgba(GRIS, 0.2),
                     griddash="dot", zeroline=True, row=1, col=1)
    estilo(fig, 520, titulo)
    fig.update_layout(hovermode="closest", bargap=0, margin=dict(l=10, r=40, t=34, b=60),
                      legend=dict(orientation="h", yanchor="top", y=-0.08, x=0))
    return fig


def leyenda_trayectorias() -> None:
    items = [
        (f"background:linear-gradient(90deg,{ESCALA_ESCENARIOS[0][1]},{ESCALA_ESCENARIOS[2][1]},{ESCALA_ESCENARIOS[-1][1]})",
         "Escenarios: rojo = bajos · morado = típicos · verde‑azul = altos"),
        (f"background:{NAVY};height:4px", "Real"),
        ("background:repeating-linear-gradient(90deg,#111 0 6px,transparent 6px 10px)", "Pronóstico para planear (media)"),
        (f"background:{rgba(AZUL, .18)};height:12px", "Zona proyectada"),
    ]
    if MOVIL:
        items[0] = (items[0][0], "Escenarios: rojo = bajos · azul verdoso = altos")
    st.markdown("<div class='leyenda'>" + "".join(f"<span><i class='sw' style='{e}'></i>{t}</span>" for e, t in items)
                + ("" if MOVIL else "<span>· Panel derecho: distribución del último mes</span>") + "</div>",
                unsafe_allow_html=True)


def histograma(valores: np.ndarray, titulo: str, eje: str, color: str) -> go.Figure:
    fig = go.Figure(go.Histogram(x=valores, nbinsx=50, marker_color=rgba(color, 0.55),
                                 marker_line=dict(color=color, width=0.5),
                                 hovertemplate="%{x}<br>%{y} escenarios<extra></extra>"))
    for p, c, d, txt, xa, ya in [(LO, VERDE, "dash", "Bajo", "right", 1.0), (50, AMBAR, "solid", "Más probable", "center", 1.075),
                                 (HI, ROJO, "dash", "Alto", "left", 1.0)]:
        v = np.percentile(valores, p)
        fig.add_vline(x=v, line=dict(color=c, dash=d, width=2))
        fig.add_annotation(x=v, y=ya, yref="paper", xanchor=xa, yanchor="bottom", showarrow=False,
                           text=f"<b>{txt}: {num(v)}</b>", font=dict(color=c, size=12), bgcolor="rgba(255,255,255,.85)")
    fig.update_layout(xaxis_title=eje, yaxis_title="Número de escenarios", showlegend=False, bargap=0.05)
    estilo(fig, 370, titulo)
    fig.update_layout(margin=dict(t=92), title_y=0.97)
    return fig


def _f(v, dec: int = 1, suf: str = "") -> str:
    return f"{num(v, dec)}{suf}" if pd.notna(v) else "—"


@st.dialog("Ficha del equipo", width="large")
def ficha_equipo(eq: str) -> None:
    fila = rq[rq["Equipo"] == eq]
    hist_eq = unidad[unidad["equipo"] == eq].sort_values("inicio")
    if fila.empty or hist_eq.empty:
        st.info("No hay avisos de este equipo con los filtros actuales.")
        return
    f = fila.iloc[0]
    st.markdown(f"<div class='sec' style='margin-top:0'><div class='sec-t'>{eq}</div>"
                f"<div class='sec-s'>Causa principal: {str(f['Causa principal']).lower()} · modelo: {f['Modelo']}</div></div>",
                unsafe_allow_html=True)
    with st.container(key="kpis_ficha"):
        c = st.columns(4)
    c[0].metric(f"Prob. de fallar en {ventana} días", pct(f["Prob. falla"]), border=True)
    c[1].metric("Fallas en el historial", num(f["Fallas"]), border=True)
    c[2].metric("Falla cada", _f(f["MTBF (d)"], 1, " días"), border=True)
    c[3].metric("Cada falla detiene", _f(f["MTTR (h)"], 1, " h"), border=True)
    st.markdown(
        f"Falló **{num(len(hist_eq))} veces** desde {nv.mes(hist_eq['inicio'].iloc[0])}; la última fue el "
        f"**{hist_eq['inicio'].iloc[-1]:%d/%m/%Y}** (hace {num(f['Días sin falla'])} días). Con su patrón, la probabilidad "
        f"de que vuelva a fallar en los próximos {ventana} días es **{pct(f['Prob. falla'])}**; en promedio se esperan "
        f"**{_f(f['Fallas esperadas'], 2)} fallas** y **{_f(f['Horas esperadas'], 1, ' h')}** de parada en ese lapso.")
    fig = go.Figure()
    for i, (causa, g) in enumerate(hist_eq.groupby("causa")):
        fig.add_scatter(x=g["inicio"], y=g["duracion_h"], mode="markers", name=str(causa).capitalize(),
                        marker=dict(size=10, color=SECUENCIA[i % len(SECUENCIA)], opacity=.85, line=dict(color="white", width=1)),
                        customdata=np.stack([g["sintoma"].astype(str), g["detalle_causa"].astype(str)], axis=-1),
                        hovertemplate="%{x|%d/%m/%Y} · %{y:.1f} h<br>%{customdata[0]}<br>%{customdata[1]}<extra></extra>")
    dur = hist_eq["duracion_h"]
    if dur.max() > 30 * max(dur.median(), 0.1):
        fig.update_yaxes(type="log", dtick=1)
    fig.update_layout(yaxis_title="Horas de parada", hovermode="closest")
    st.plotly_chart(estilo(fig, 330, "Cada punto es una falla: cuándo ocurrió y cuánto detuvo la línea"),
                    width="stretch", theme=None, config=CONFIG_GRAF)
    ult = hist_eq.tail(8).iloc[::-1][["inicio", "duracion_h", "causa", "sintoma", "detalle_causa"]]
    ult.columns = ["Fecha", "Horas", "Tipo de falla", "Síntoma", "Causa raíz"]
    st.dataframe(ult, hide_index=True, width="stretch", column_config={
        "Fecha": st.column_config.DatetimeColumn(format="DD/MM/YYYY HH:mm"),
        "Horas": st.column_config.NumberColumn(format="%.1f")})
    st.caption("Últimos 8 avisos del equipo.")


# ── Pestañas ───────────────────────────────────────────────────────────────

alcance = abs(hash((proceso, tuple(causas), tuple(equipos), horizonte, str(desde)))) % 10**8

tabs = st.tabs([
    ":material/trending_up: ¿Cuántas fallas?",
    ":material/build: ¿Qué equipos?",
    ":material/search: ¿Por qué falla?",
    ":material/flag: ¿Cumpliré la meta?",
    ":material/tune: ¿Y si mejoro?",
    ":material/compare_arrows: Comparar líneas",
    ":material/verified: ¿Es confiable?",
    ":material/science: Análisis técnico",
    ":material/picture_as_pdf: Informe PDF",
    ":material/menu_book: Glosario",
])

# 1. ¿Cuántas fallas vienen?
with tabs[0]:
    seccion("Escenarios de fallas por mes", f"{num(min(N_LINEAS, n_sim))} de {num(n_sim)} futuros simulados, coloreados según su nivel")
    leyenda_trayectorias()
    st.plotly_chart(trayectorias("fallas", sim.fallas, None, "fallas"), width="stretch", theme=None, config=CONFIG_GRAF)
    conclusion("info", nv.lectura_trayectorias(sim.meses, sim.fallas, an.mensual, LO, HI, confianza, "fallas",
                                               n_sim, min(N_LINEAS, n_sim), an.mes_en_curso))

    with st.container(border=True, key="explorar"):
        seccion("Explorar un mes del pronóstico", "Mueva los controles: la probabilidad se recalcula al instante")
        x1, x2 = st.columns([1, 1.7], gap="large")
        mes_i = x1.select_slider("Mes", options=list(range(len(sim.meses))), key=f"mes_exp_{alcance}",
                                 format_func=lambda i: nv.mes(sim.meses[i]).capitalize())
        col_mes = sim.fallas[:, mes_i].astype(int)
        tope = max(int(sim.fallas.max()), 1)          # mismo eje para todos los meses
        umbral = x1.slider("Umbral de fallas", 0, tope, int(np.median(sim.fallas)), key=f"umbral_{alcance}",
                           help="La zona roja del gráfico son los escenarios que superan este número.")
        p_mas = (col_mes > umbral).mean()
        cuentas = np.bincount(col_mes, minlength=tope + 1)
        prob_k = cuentas / cuentas.sum()
        x1.metric(f"Probabilidad de más de {umbral} fallas", pct(p_mas), **neutro)
        x1.metric("Lo más probable", f"{num(int(prob_k.argmax()))} fallas",
                  f"{confianza} % entre {num(np.percentile(col_mes, LO))} y {num(np.percentile(col_mes, HI))}", **neutro)
        k_vals = np.arange(tope + 1)
        fig = go.Figure(go.Bar(x=k_vals, y=prob_k, marker_color=[rgba(ROJO, .75) if v > umbral else rgba(AZUL, .7) for v in k_vals],
                               hovertemplate="%{x} fallas: %{y:.1%} de los escenarios<extra></extra>"))
        fig.add_vline(x=umbral + .5, line=dict(color=NAVY, dash="dash", width=1.5))
        fig.add_annotation(x=umbral + .5, y=1, yref="paper", xanchor="left", yanchor="top", showarrow=False, xshift=6,
                           text=f"<b>{pct(p_mas)}</b> supera {umbral}", font=dict(color=ROJO, size=12))
        fig.update_layout(bargap=.12, showlegend=False, xaxis_title="Fallas en el mes",
                          yaxis=dict(title="Probabilidad", tickformat=".0%"))
        x2.plotly_chart(estilo(fig, 330, f"{nv.mes(sim.meses[mes_i]).capitalize()}: probabilidad de cada número de fallas"),
                        width="stretch", theme=None, config=CONFIG_GRAF)
    como_leer(
        f"- **¿Por qué tantas líneas?** Ningún pronóstico de un solo número acierta. El modelo simula {num(n_sim)} futuros "
        f"posibles a partir del historial y aquí se dibujan {min(N_LINEAS, n_sim)}, escogidos para representar todo el rango.\n"
        "- **Color de cada línea**: según cuántas fallas acumula ese escenario en todo el período. Verde‑azul = años con "
        "muchas fallas; morado = años típicos; rojo = años con pocas fallas.\n"
        "- **Línea negra punteada con círculos**: el promedio de todos los escenarios. Es la cifra para presupuestar y planear.\n"
        "- **Línea azul oscura**: lo que realmente ocurrió. Todas las simulaciones parten del último mes real.\n"
        "- **Panel derecho**: cuántos escenarios terminan en cada valor en el último mes. La campana alta indica el "
        f"resultado más probable; entre las líneas P{LO} y P{HI} quedan {confianza // 10} de cada 10 escenarios.\n"
        "- Que una línea suba mucho un mes no es una predicción de ese mes: es un futuro posible entre miles.")

    seccion("Escenarios de horas de parada por mes", "Mismo ejercicio, medido en tiempo de línea detenida")
    leyenda_trayectorias()
    st.plotly_chart(trayectorias("horas", sim.horas, None, "h"), width="stretch", theme=None, config=CONFIG_GRAF)
    conclusion("info", nv.lectura_trayectorias(sim.meses, sim.horas, an.mensual.rename(columns={"horas": "h"}), LO, HI,
                                               confianza, "h", n_sim, min(N_LINEAS, n_sim), an.mes_en_curso, resumida=True))
    with st.expander("Ver la tabla mes a mes", icon=":material/table:"):
        tabla = sim.tabla(LO, HI)
        tabla.columns = ["Mes", "Fallas (escenario bajo)", "Fallas (más probable)", "Fallas (promedio)",
                         "Fallas (escenario alto)", "Probabilidad de al menos 1 falla",
                         "Horas (escenario bajo)", "Horas (más probable)", "Horas (promedio)", "Horas (escenario alto)"]
        st.dataframe(tabla, hide_index=True, width="stretch", column_config={
            "Probabilidad de al menos 1 falla": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
            **{c: st.column_config.NumberColumn(format="%.1f") for c in tabla.columns[1:] if "Probabilidad" not in c},
        })

# 2. ¿Qué equipos atender primero?
with tabs[1]:
    top = rq.sort_values("Horas parada", ascending=False)
    acum = top["Horas parada"].cumsum() / top["Horas parada"].sum()
    n80 = int((acum < 0.8).sum() + 1)
    conclusion("info", nv.lectura_equipos(rq, ventana, n80))
    r1, r2, r3 = st.columns(3)
    r1.metric(f"Fallas esperadas en {ventana} días", num(rq["Fallas esperadas"].sum(), 1), border=True,
              help="Suma del número esperado de fallas de cada equipo en la ventana.")
    r2.metric("Equipos con más de 50 % de probabilidad", num((rq["Prob. falla"] > .5).sum()), border=True)
    r3.metric(f"Horas de parada esperadas en {ventana} días", f"{num(rq['Horas esperadas'].sum())} h", border=True)
    b1, b2 = st.columns([1, 1.3])
    filtro = b1.text_input("Buscar equipo", placeholder="Ej.: SOLDADOR, BOMBA, MOTOR…", key="buscar")
    opciones_eq = top["Equipo"].tolist()
    if st.session_state.get("ficha_eq") not in opciones_eq:
        st.session_state["ficha_eq"] = None
    b2.selectbox("Abrir la ficha de un equipo", opciones_eq, key="ficha_eq", on_change=_desde_selector_equipo,
                 placeholder="Elija un equipo, o haga clic en la tabla o en el gráfico")
    vista = rq[rq["Equipo"].str.contains(filtro, case=False, regex=False)] if filtro else rq
    vista = vista[["Equipo", "Prob. falla", "Fallas esperadas", "Horas esperadas", "Fallas", "Días sin falla", "MTBF (d)", "MTTR (h)",
                   "Horas parada", "Causa principal", "Última falla", "Modelo"]].reset_index(drop=True)
    st.session_state["_lista_eq"] = vista["Equipo"].tolist()
    st.caption("Marque la casilla de una fila para abrir la ficha del equipo: historial de fallas, causas y últimos avisos.")
    st.dataframe(vista, hide_index=True, width="stretch", height=420, key="tabla_eq", on_select=_desde_tabla,
                 selection_mode="single-row", column_config={
        "Prob. falla": st.column_config.ProgressColumn(f"Prob. de fallar en {ventana} d", format="percent",
                                                       min_value=0, max_value=1),
        "Fallas esperadas": st.column_config.NumberColumn(f"Fallas esperadas en {ventana} d", format="%.2f",
                                                          help="Número medio de fallas en la ventana; puede ser mayor que 1."),
        "Horas esperadas": st.column_config.NumberColumn("Horas de parada esperadas", format="%.1f h",
                                                         help="Fallas esperadas × horas de parada promedio por falla del equipo."),
        "Fallas": st.column_config.NumberColumn("Fallas en el historial"),
        "Días sin falla": st.column_config.NumberColumn(format="%.0f", help="Días desde su última falla."),
        "MTBF (d)": st.column_config.NumberColumn("Falla cada (días)", format="%.1f"),
        "MTTR (h)": st.column_config.NumberColumn("Reparación media (h)", format="%.1f"),
        "Horas parada": st.column_config.NumberColumn("Horas perdidas (historial)", format="%.1f"),
        "Última falla": st.column_config.DatetimeColumn(format="DD/MM/YYYY"),
        "Modelo": st.column_config.TextColumn("Modelo usado", help="Weibull si tiene 7 o más fallas; si no, tasa constante."),
    })
    como_leer(
        "- **Prob. de fallar**: qué tan probable es que el equipo falle en la ventana, considerando cuántos días lleva "
        "sin fallar y su patrón histórico.\n"
        "- **Fallas esperadas**: número medio de fallas en la ventana. Un equipo que falla seguido puede esperar más de una.\n"
        "- **Horas de parada esperadas**: fallas esperadas × horas de parada promedio por falla del equipo.\n"
        "- Un equipo puede tener probabilidad baja pero aparecer arriba si cada falla suya detiene la línea muchas horas.")
    n_top, largo = (10, 22) if MOVIL else (15, 42)
    top15 = top.head(n_top).iloc[::-1]
    corto = [e if len(e) <= largo else e[:largo - 2] + "…" for e in top15["Equipo"]]
    acum15 = acum.head(n_top).iloc[::-1]
    st.session_state["_pareto_eq"] = top15["Equipo"].tolist()
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, column_widths=[0.78, 0.22], horizontal_spacing=0.02)
    if MOVIL:
        fig = make_subplots(rows=1, cols=1)
    fig.add_bar(y=corto, x=top15["Horas parada"], orientation="h", marker_color=AZUL, name="Horas perdidas",
                text=[f"{num(v)} h" for v in top15["Horas parada"]], textposition="outside", cliponaxis=False,
                customdata=top15["Equipo"], hovertemplate="%{customdata}<br>%{x:,.1f} h perdidas<extra></extra>",
                row=1, col=1)
    fig.add_scatter(y=corto, x=acum15, mode="lines+markers+text", line=dict(color=AMBAR, width=2.5), name="% acumulado",
                    marker=dict(size=7, color=AMBAR), text=[pct(v) for v in acum15], textposition="middle right",
                    textfont=dict(size=10, color=NAVY), hovertemplate="%{x:.1%} del total acumulado<extra></extra>",
                    row=1, col=2) if not MOVIL else None
    if not MOVIL:
        fig.add_vline(x=0.8, line=dict(color=GRIS, dash="dot"), row=1, col=2)
        fig.update_xaxes(tickformat=".0%", range=[0, 1.15], title_text="Acumulado", row=1, col=2)
    fig.update_xaxes(title_text="Horas perdidas en el historial", row=1, col=1)
    fig.update_yaxes(tickfont=dict(size=10.5), showgrid=False)
    fig.update_layout(showlegend=False, bargap=0.28)
    st.plotly_chart(estilo(fig, 520, f"Los {n_top} equipos con más horas perdidas · {n80} equipos suman el 80 %"),
                    width="stretch", theme=None, config=CONFIG_GRAF, key="pareto", on_select=_desde_pareto,
                    selection_mode="points")
    st.caption("Haga clic en una barra para abrir la ficha de ese equipo.")
    como_leer("Diagrama de Pareto. Las barras son las horas perdidas por cada equipo y la línea ámbar el porcentaje "
              "acumulado. Los equipos que quedan antes de que la línea cruce el 80 % concentran la mayor parte de "
              "las horas perdidas registradas.")
    if st.session_state.pop("_abrir_ficha", False) and st.session_state.get("ficha_eq"):
        ficha_equipo(st.session_state["ficha_eq"])

# 3. ¿Por qué falla?
with tabs[2]:
    conclusion("info", nv.lectura_causas(unidad))
    c1, c2 = st.columns([1.1, 1])
    metrica = c1.radio("Medir por", ["fallas", "horas"], horizontal=True, key="medir",
                       format_func={"fallas": "Número de fallas", "horas": "Horas de parada"}.get)
    jer = unidad.groupby(["causa", "sintoma"]).agg(fallas=("inicio", "size"), horas=("duracion_h", "sum")).reset_index()
    jer = jer[jer[metrica] > 0].sort_values(metrica, ascending=False)
    jer["sintoma"] = jer["sintoma"].where(jer.groupby("causa").cumcount() < 4, "OTROS")
    jer = jer.groupby(["causa", "sintoma"], as_index=False)[metrica].sum()
    fig = px.sunburst(jer, path=["causa", "sintoma"], values=metrica, color="causa", color_discrete_sequence=SECUENCIA)
    fig.update_traces(insidetextorientation="radial", insidetextfont=dict(color="white"), marker_line_color=FONDO,
                      hovertemplate="%{label}<br>%{value:,.0f}<br>%{percentParent:.1%} del grupo<extra></extra>")
    c1.plotly_chart(estilo(fig, 520, "Tipo de falla (centro) y síntoma (anillo exterior)"), width="stretch", theme=None, config=CONFIG_GRAF)
    c1.caption("Haga clic en un tipo de falla para ampliarlo; clic en el centro para volver.")

    est = unidad.assign(anio=unidad["inicio"].dt.year, mes=unidad["inicio"].dt.month)
    piv = est.pivot_table(index="anio", columns="mes", values="inicio", aggfunc="size", fill_value=0)
    piv = piv.reindex(columns=range(1, 13), fill_value=0)
    meses_es = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]
    fig = px.imshow(piv.values, x=meses_es, y=[str(a) for a in piv.index], text_auto=True, aspect="auto",
                    color_continuous_scale=[[0, "#eef3f8"], [0.5, "#6fa8dc"], [1, "#0b4f94"]], labels=dict(color="Fallas"))
    fig.update_traces(hovertemplate="%{y} %{x}: %{z} fallas<extra></extra>")
    c2.plotly_chart(estilo(fig, 300, "¿Hay meses del año con más fallas?"), width="stretch", theme=None, config=CONFIG_GRAF)
    c2.caption("Cada celda es el número de fallas de ese mes. Columnas oscuras repetidas año tras año indican estacionalidad.")

    det = unidad.groupby("detalle_causa").agg(fallas=("inicio", "size"), horas=("duracion_h", "sum"))
    det = det.sort_values(metrica, ascending=True).tail(10)
    fig = go.Figure(go.Bar(y=det.index, x=det[metrica], orientation="h", marker_color=rgba(VIOLETA, .7),
                           hovertemplate="%{y}: %{x:,.0f}<extra></extra>"))
    c2.plotly_chart(estilo(fig, 320, "Las 10 causas raíz más frecuentes"), width="stretch", theme=None, config=CONFIG_GRAF)

    tendencia = unidad.set_index("inicio").groupby("causa").resample("QS").size().unstack(0).fillna(0)
    fig = px.area(tendencia, color_discrete_sequence=SECUENCIA,
                  labels=dict(value="Fallas por trimestre", inicio="Trimestre", causa="Tipo de falla"))
    fig.update_layout(legend_title_text="", xaxis_title=None)
    st.plotly_chart(estilo(fig, 360, "¿Qué tipo de falla está creciendo o bajando?"), width="stretch", theme=None, config=CONFIG_GRAF)
    st.caption("Cada franja de color es un tipo de falla; su grosor es el número de fallas de cada trimestre.")

# 4. ¿Cumpliré mi meta?
with tabs[3]:
    st.markdown("Escriba sus metas y el modelo calcula la probabilidad de cumplirlas con miles de escenarios posibles.")
    e1, e2, e3 = st.columns(3)
    meta_mes = e1.number_input("Meta: máximo de fallas por mes", 0, 500,
                               int(np.ceil(np.percentile(sim.fallas, 50))), step=1, key=f"meta_mes_{alcance}")
    presupuesto = e2.number_input(f"Presupuesto de horas de parada ({horizonte} meses)", 0, 100000,
                                  int(np.round(np.percentile(tot_h, 50), -1)), step=10, key=f"presupuesto_{alcance}")
    meta_total = e3.number_input(f"Meta de fallas totales ({horizonte} meses)", 0, 100000,
                                 int(np.round(np.percentile(tot_f, 50))), step=5, key=f"meta_total_{alcance}")
    tono_meta, texto_meta = nv.lectura_escenarios(sim.fallas, meta_mes, tot_h, presupuesto, tot_f, meta_total, horizonte)
    conclusion(tono_meta, texto_meta)

    m1, m2, m3 = st.columns(3)
    m1.metric("Meses que superarían la meta mensual", f"{num((sim.fallas > meta_mes).sum(1).mean(), 1)} de {horizonte}",
              border=True)
    m2.metric("Probabilidad de exceder el presupuesto de horas", pct((tot_h > presupuesto).mean()), border=True)
    m3.metric("Probabilidad de exceder la meta de fallas", pct((tot_f > meta_total).mean()), border=True)

    c3, c4 = st.columns(2)
    prob_mes = (sim.fallas > meta_mes).mean(0)
    fig = go.Figure(go.Bar(x=sim.meses, y=prob_mes,
                           marker_color=[ROJO if p > .5 else (AMBAR if p > .2 else VERDE) for p in prob_mes],
                           text=[pct(p) for p in prob_mes], textposition="outside",
                           hovertemplate="%{x|%m/%Y}: %{y:.1%}<extra></extra>"))
    fig.update_layout(yaxis=dict(tickformat=".0%", range=[0, 1.1], title="Probabilidad"),
                      xaxis=dict(tickvals=list(sim.meses), ticktext=[etiqueta_mes(m) for m in sim.meses]))
    c3.plotly_chart(estilo(fig, 360, f"Probabilidad de pasar de {meta_mes} fallas en cada mes"), width="stretch", theme=None, config=CONFIG_GRAF)
    c3.caption("Verde: menos de 20 % de riesgo · Ámbar: entre 20 % y 50 % · Rojo: más probable fallar la meta que cumplirla.")

    xs = np.sort(tot_h)
    fig = go.Figure(go.Scatter(x=xs, y=1 - np.arange(len(xs)) / len(xs), line=dict(color=ROJO, width=3),
                               fill="tozeroy", fillcolor=rgba(ROJO, 0.12),
                               hovertemplate="Probabilidad de llegar a %{x:,.0f} h o más: %{y:.1%}<extra></extra>"))
    pu = (tot_h >= presupuesto).mean()
    fig.add_vline(x=presupuesto, line=dict(color=GRIS, dash="dash"))
    fig.add_annotation(x=presupuesto, y=pu, text=f"Su presupuesto: {pct(pu)} de excederlo", showarrow=True,
                       arrowcolor=GRIS, ax=60, ay=-40)
    fig.update_layout(xaxis_title=f"Horas de parada en {horizonte} meses",
                      yaxis=dict(title="Probabilidad de llegar a ese valor o más", tickformat=".0%"), showlegend=False)
    c4.plotly_chart(estilo(fig, 360, "¿Qué tan probable es perder X horas o más?"), width="stretch", theme=None, config=CONFIG_GRAF)
    c4.caption("Lea la curva así: elija un número de horas en el eje inferior y suba hasta la curva; "
               "la altura es la probabilidad de perder esas horas o más.")

    c5, c6 = st.columns(2)
    c5.plotly_chart(histograma(tot_f, f"Todos los escenarios de fallas en {horizonte} meses", "Fallas totales", AZUL),
                    width="stretch", theme=None, config=CONFIG_GRAF)
    c6.plotly_chart(histograma(tot_h, f"Todos los escenarios de horas de parada en {horizonte} meses", "Horas totales", ROJO),
                    width="stretch", theme=None, config=CONFIG_GRAF)
    como_leer(f"Cada barra cuenta cuántos de los {num(n_sim)} futuros simulados terminaron con ese total. La línea "
              "ámbar es el resultado más probable; entre las líneas verde y roja queda el "
              f"{confianza} % de los escenarios. Una campana ancha significa más incertidumbre.")

# 5. ¿Y si mejoro? Simulador de plan de mantenimiento
with tabs[4]:
    st.markdown("Pruebe un plan de mantenimiento **antes de ejecutarlo**: elija qué va a atacar, cuánto espera mejorar "
                "y desde cuándo. El resultado se recalcula al instante sobre los mismos escenarios simulados.")
    p1, p2 = st.columns([1.15, 1], gap="large")
    foco = p1.segmented_control("¿Qué va a atacar?", ["equipos", "causas", "todo"], default="equipos", key="plan_foco",
                                format_func={"equipos": "Equipos críticos", "causas": "Tipos de falla",
                                             "todo": "Toda la línea"}.get) or "equipos"
    rec = unidad[unidad["inicio"] >= CORTE - pd.DateOffset(months=24)]
    rec = rec if len(rec) >= 10 else unidad
    if foco == "equipos":
        opciones = rec.groupby("equipo")["duracion_h"].sum().sort_values(ascending=False).index.tolist()
        sel_plan = p1.multiselect("Equipos incluidos en el plan", opciones, default=opciones[:3], key=f"plan_eq_{alcance}",
                                  help="Ordenados por horas perdidas en los últimos 24 meses.")
        en_plan = rec["equipo"].isin(sel_plan)
    elif foco == "causas":
        opciones = rec["causa"].value_counts().index.tolist()
        sel_plan = p1.multiselect("Tipos de falla incluidos en el plan", opciones, default=opciones[:1],
                                  key=f"plan_causa_{alcance}")
        en_plan = rec["causa"].isin(sel_plan)
    else:
        en_plan = pd.Series(True, index=rec.index)
    s_f = float(en_plan.mean()) if len(rec) else 0.0
    s_h = float(rec.loc[en_plan, "duracion_h"].sum() / max(rec["duracion_h"].sum(), 1e-9))
    p1.caption(f"Lo elegido explica el **{pct(s_f)}** de las fallas y el **{pct(s_h)}** de las horas de parada "
               "de los últimos 24 meses.")
    red_f = p2.slider("Reducción de fallas en lo elegido", 0, 100, 30, 5, format="%d %%", key="plan_red",
                      help="Ej.: 30 % significa que el plan evitaría 3 de cada 10 fallas de lo elegido.")
    red_t = p2.slider("Reducción del tiempo de reparación en lo elegido", 0, 80, 0, 5, format="%d %%", key="plan_mttr",
                      help="Ej.: 20 % significa que cada reparación de lo elegido duraría un 20 % menos.")
    primer_mes_plan = 1 if an.mes_en_curso else 0       # lo ya registrado en el mes en curso no se puede evitar
    ini_plan = p2.select_slider("El plan empieza a dar efecto en", options=list(range(primer_mes_plan, len(sim.meses))),
                                value=min(1, len(sim.meses) - 1), key=f"plan_ini_{alcance}",
                                format_func=lambda i: nv.mes(sim.meses[i]).capitalize())
    costo = p2.number_input("Costo de una hora de parada (opcional)", min_value=0, value=0, step=100, key="plan_costo",
                            help="En su moneda. Déjelo en 0 si no quiere calcular el ahorro.")

    activo = np.arange(len(sim.meses)) >= ini_plan
    rng_plan = np.random.default_rng(int(semilla) + 2027)
    fallas_plan = sim.fallas - rng_plan.binomial(sim.fallas.astype(np.int64), s_f * red_f / 100) * activo
    horas_plan = sim.horas * np.where(activo, (1 - s_h) + s_h * (1 - red_f / 100) * (1 - red_t / 100), 1.0)
    tot_fp, tot_hp = fallas_plan.sum(1), horas_plan.sum(1)
    horas_periodo = float(np.sum(pd.DatetimeIndex(sim.meses).days_in_month) * 24)
    evit_f, evit_h = tot_f.mean() - tot_fp.mean(), tot_h.mean() - tot_hp.mean()
    d0, d1 = 1 - tot_h.mean() / horas_periodo, 1 - tot_hp.mean() / horas_periodo

    with st.container(key="kpis_plan"):
        q = st.columns(5 if costo else 4)
    q[0].metric("Fallas evitadas", num(evit_f), f"{num(tot_f.mean())} → {num(tot_fp.mean())}", **neutro)
    q[1].metric("Horas de línea recuperadas", f"{num(evit_h)} h", f"equivale a {num(evit_h / 24, 1)} días de 24 h", **neutro)
    q[2].metric("Disponibilidad por fallas", pct(d1, 1), f"{(d1 - d0) * 100:+.1f} puntos".replace(".", ","), **neutro)
    q[3].metric("Prob. de exceder el presupuesto de horas", pct((tot_hp > presupuesto).mean()),
                f"sin plan: {pct((tot_h > presupuesto).mean())}", **neutro,
                help=f"Presupuesto de {num(presupuesto)} h definido en la pestaña «¿Cumpliré la meta?».")
    if costo:
        q[4].metric("Ahorro esperado", num(evit_h * costo), "horas recuperadas × costo por hora", **neutro)

    if (foco != "todo" and not sel_plan) or red_f + red_t == 0:
        conclusion("info", "Elija qué incluir en el plan y mueva los controles de reducción para ver su efecto.")
    else:
        texto_plan = (f"Si el plan logra lo supuesto, en {horizonte} meses se evitarían unas **{num(evit_f)} fallas** y se "
                      f"recuperarían **{num(evit_h)} horas** de línea (equivale a {num(evit_h / 24, 1)} días de 24 h). "
                      f"La disponibilidad por fallas pasaría de **{pct(d0, 1)}** a **{pct(d1, 1)}**.")
        if costo:
            texto_plan += f" Con {num(costo)} por hora de parada, el ahorro esperado es de **{num(evit_h * costo)}**."
        if foco != "todo" and s_h < .05:
            texto_plan += (f" Lo elegido representa solo el {pct(s_h)} de las horas de parada recientes, así que "
                           "incluso eliminándolo por completo el efecto en el total de la línea sería pequeño.")
        conclusion("success" if evit_h > 0 else "info", texto_plan)

    ver = st.segmented_control("Ver el efecto en", ["horas", "fallas"], default="horas", key="plan_ver",
                               format_func={"horas": "Horas de parada", "fallas": "Número de fallas"}.get) or "horas"
    base_m, plan_m = (sim.horas, horas_plan) if ver == "horas" else (sim.fallas, fallas_plan)
    fig = go.Figure()
    for m_, nom_t, color_t in [(base_m, "Sin plan", GRIS), (plan_m, "Con el plan", VERDE)]:
        lo_, hi_ = np.percentile(m_, [LO, HI], axis=0)
        fig.add_scatter(x=sim.meses, y=hi_, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=sim.meses, y=lo_, mode="lines", fill="tonexty", fillcolor=rgba(color_t, .16), line=dict(width=0),
                        name=f"{nom_t}: rango {confianza} %", hoverinfo="skip")
        fig.add_scatter(x=sim.meses, y=m_.mean(0), name=f"{nom_t} (promedio)", mode="lines+markers",
                        line=dict(color=color_t, width=3), marker=dict(size=6),
                        hovertemplate=f"{nom_t}: %{{y:,.1f}}<extra></extra>")
    if ini_plan > 0:
        fig.add_vline(x=sim.meses[ini_plan], line=dict(color=NAVY, dash="dot", width=1.5))
        fig.add_annotation(x=sim.meses[ini_plan], y=1, yref="paper", xanchor="left", yanchor="top", xshift=6,
                           showarrow=False, text="Inicio del plan", font=dict(size=11, color=NAVY))
    paso_t = max(1, len(sim.meses) // 12)
    fig.update_layout(hovermode="x unified", yaxis_title="Horas de parada por mes" if ver == "horas" else "Fallas por mes",
                      xaxis=dict(tickvals=list(sim.meses)[::paso_t], ticktext=[etiqueta_mes(m) for m in sim.meses][::paso_t]))
    st.plotly_chart(estilo(fig, 400, "Pronóstico mes a mes: sin plan frente a con el plan"), width="stretch",
                    theme=None, config=CONFIG_GRAF)
    como_leer(
        "- **Cómo se calcula**: en cada uno de los escenarios simulados se retira, al azar, la fracción de fallas que el "
        "plan evitaría (participación de lo elegido × reducción) y se descuentan las horas en proporción, incluida la "
        "reducción del tiempo de reparación. Así el plan conserva la incertidumbre del pronóstico.\n"
        "- **Participación**: el peso de lo elegido se mide con los últimos 24 meses, para reflejar la situación actual.\n"
        "- **Supuesto clave**: las reducciones las define usted; la herramienta no estima cuánto logrará un plan, "
        "solo calcula el efecto de los valores que usted ingrese.")

# 6. ¿Cómo se comparan las líneas?
with tabs[5]:
    filas, medianas = [], {}
    for p in procesos:
        dp = datos[(datos["Proceso"] == p) & (datos["inicio"] >= pd.Timestamp(desde))]
        try:
            ap = analizar(dp, CORTE, cfg)
        except ValueError:
            continue
        f, h = ap.sim.fallas.sum(1), ap.sim.horas.sum(1)
        medianas[p] = np.percentile(ap.sim.fallas, 50, axis=0)
        filas.append({
            "Proceso": p, "Nombre": mf.NOMBRES_PROCESO.get(p, p),
            "Fallas media": f.mean(), "Fallas bajo": np.percentile(f, LO), "Fallas alto": np.percentile(f, HI),
            "Horas media": h.mean(), "Horas bajo": np.percentile(h, LO), "Horas alto": np.percentile(h, HI),
            "Últimos 12 m": ap.ultimos_12[0], "Falla cada (días)": ap.mtbf_h / 24, "Reparación media (h)": ap.mttr_h,
            "Disponibilidad": ap.disponibilidad, "β Weibull": ap.weibull.params[0] if ap.weibull else np.nan,
        })
    comp = pd.DataFrame(filas)
    conclusion("info", nv.lectura_comparativo(comp))
    st.caption("Todas las líneas con la misma configuración e historial, sin filtros de tipo de falla ni equipo.")

    c1, c2 = st.columns(2)
    procs = comp["Proceso"].tolist()
    st.session_state["_matriz_proc"] = procs
    rep_h = comp["Reparación media (h)"]
    fig = go.Figure(go.Scatter(
        x=comp["Fallas media"], y=comp["Horas media"], mode="markers+text", text=procs, textposition="top center",
        marker=dict(size=rep_h, sizemode="area", sizeref=2 * rep_h.max() / 38 ** 2, sizemin=8,
                    color=[SECUENCIA[i % len(SECUENCIA)] for i in range(len(procs))],
                    line=dict(color=[NAVY if pr == proceso else "white" for pr in procs],
                              width=[3 if pr == proceso else 1 for pr in procs])),
        customdata=np.stack([comp["Disponibilidad"], comp["Falla cada (días)"], rep_h], axis=-1),
        hovertemplate="<b>%{text}</b><br>Fallas esperadas: %{x:,.0f}<br>Horas de parada: %{y:,.0f}"
                      "<br>Disponibilidad: %{customdata[0]:.2%}<br>Falla cada %{customdata[1]:.1f} días"
                      "<br>Reparación media: %{customdata[2]:.2f} h<extra></extra>"))
    fig.add_vline(x=comp["Fallas media"].mean(), line=dict(color=GRIS, dash="dot"))
    fig.add_hline(y=comp["Horas media"].mean(), line=dict(color=GRIS, dash="dot"))
    fig.add_annotation(x=1, y=1, xref="paper", yref="paper", text="Más fallas y más horas", showarrow=False,
                       font=dict(color=ROJO, size=12), xanchor="right", yanchor="top")
    rx = comp["Fallas media"].max() - comp["Fallas media"].min()
    ry = comp["Horas media"].max() - comp["Horas media"].min()
    fig.update_layout(showlegend=False, xaxis_title="Fallas esperadas (frecuencia)",
                      yaxis_title="Horas de parada esperadas (impacto)",
                      xaxis_range=[comp["Fallas media"].min() - .12 * rx, comp["Fallas media"].max() + .12 * rx],
                      yaxis_range=[comp["Horas media"].min() - .15 * ry, comp["Horas media"].max() + .2 * ry])
    c1.plotly_chart(estilo(fig, 430, "Matriz de riesgo: frecuencia contra impacto"), width="stretch", theme=None,
                    config=CONFIG_GRAF, key="matriz", on_select=_desde_matriz, selection_mode="points")
    c1.caption("Cada burbuja es una línea; su tamaño es lo que tarda cada reparación. Las líneas punteadas marcan el "
               "promedio: arriba a la derecha están las líneas que fallan más y pierden más horas. "
               "**Haga clic en una burbuja para abrir el pronóstico de esa línea** (la línea abierta tiene borde oscuro).")

    fig = go.Figure()
    fig.add_bar(x=comp["Proceso"], y=comp["Fallas media"], name="Fallas esperadas", marker_color=rgba(AZUL, .75),
                error_y=dict(type="data", symmetric=False, array=comp["Fallas alto"] - comp["Fallas media"],
                             arrayminus=comp["Fallas media"] - comp["Fallas bajo"], color=GRIS))
    fig.add_scatter(x=comp["Proceso"], y=comp["Últimos 12 m"], name="Fallas reales últimos 12 m", mode="markers",
                    marker=dict(symbol="diamond", size=12, color=AMBAR))
    fig.update_layout(yaxis_title="Fallas")
    c2.plotly_chart(estilo(fig, 430, f"Fallas esperadas en {horizonte} meses frente al último año"), width="stretch", theme=None, config=CONFIG_GRAF)
    c2.caption("La barra es el pronóstico y la línea vertical su rango probable; el rombo ámbar es lo ocurrido "
               "en los últimos 12 meses (comparable con horizonte de 12 meses).")

    tabla_comp = comp.drop(columns=["Fallas bajo", "Fallas alto", "Horas bajo", "Horas alto"])
    st.dataframe(tabla_comp, hide_index=True, width="stretch", column_config={
        "Fallas media": st.column_config.NumberColumn("Fallas esperadas", format="%.0f"),
        "Horas media": st.column_config.NumberColumn("Horas de parada esperadas", format="%.0f"),
        "Falla cada (días)": st.column_config.NumberColumn(format="%.2f"),
        "Reparación media (h)": st.column_config.NumberColumn(format="%.2f"),
        "β Weibull": st.column_config.NumberColumn(format="%.2f", help="< 1 riesgo que baja con el tiempo · ≈ 1 riesgo constante · > 1 riesgo que sube con el tiempo"),
        "Disponibilidad": st.column_config.NumberColumn("Disponibilidad por fallas", format="percent"),
    })

# 7. ¿Es confiable el pronóstico?
with tabs[6]:
    st.markdown("Para saber si puede confiar en el pronóstico, se repitió el ejercicio **como si estuviéramos hace un año**: "
                "el modelo solo vio los datos anteriores y se comparó su pronóstico con lo que realmente pasó.")
    bt = None
    try:
        bt = validar(unidad, CORTE, cfg)
    except ValueError as e:
        st.warning(str(e))
    else:
        tono_v, texto_v = nv.lectura_validacion(bt)
        conclusion(tono_v, texto_v)
        dentro = ((bt["real"] >= bt["p10"]) & (bt["real"] <= bt["p90"])).mean()
        v1, v2, v3 = st.columns(3)
        v1.metric("Fallas reales (12 meses)", num(bt["real"].sum()), border=True)
        v2.metric("Fallas que habría pronosticado", num(bt["media"].sum()),
                  f"Error {pct(bt['media'].sum() / bt['real'].sum() - 1, 1)}", **neutro)
        v3.metric("Meses dentro del rango", f"{num(dentro * len(bt))} de {len(bt)}", "Lo ideal: 8 de 12", **neutro)
        fig = go.Figure()
        fig.add_scatter(x=bt.index, y=bt["p90"], mode="lines", line=dict(width=0), showlegend=False,
                        hovertemplate="Escenario alto: %{y:.0f}<extra></extra>")
        fig.add_scatter(x=bt.index, y=bt["p10"], mode="lines", fill="tonexty", fillcolor=rgba(AZUL, .18),
                        line=dict(width=0), name="Rango pronosticado (80 %)",
                        hovertemplate="Escenario bajo: %{y:.0f}<extra></extra>")
        fig.add_scatter(x=bt.index, y=bt["p50"], name="Pronóstico", mode="lines", line=dict(color=AZUL, width=3),
                        hovertemplate="Pronóstico: %{y:.0f}<extra></extra>")
        fig.add_scatter(x=bt.index, y=bt["real"], name="Lo que realmente pasó", mode="lines+markers",
                        line=dict(color=AMBAR, width=2), marker=dict(size=10, symbol="diamond"),
                        hovertemplate="Real: %{y:.0f}<extra></extra>")
        fig.update_layout(hovermode="x unified", yaxis_title="Fallas por mes")
        st.plotly_chart(estilo(fig, 400, "Pronóstico hecho «hace un año» frente a la realidad"), width="stretch", theme=None, config=CONFIG_GRAF)
        como_leer("Si los rombos ámbar (realidad) caen casi siempre dentro de la franja azul, el modelo describe bien "
                  "la variabilidad. Que algunos meses queden fuera es normal (se espera 2 de cada 10). Lo importante "
                  "para planear es que el total anual pronosticado se parezca al real.")

# 8. Análisis técnico de confiabilidad
with tabs[7]:
    if not an.ajustes:
        st.warning("No hay suficientes fallas para este análisis.")
    else:
        conclusion("info", nv.lectura_confiabilidad(an.ajustes[0].dist, an.ajustes[0].nombre,
                                                    an.ajuste.nombre if an.ajuste and metodo == "renovacion" else None))
        if an.weibull:
            st.markdown(nv.patron_falla(an.weibull.params[0]))
        x = np.sort(an.tbf)
        t = np.linspace(0, np.percentile(x, 99), 300)[1:]
        c1, c2 = st.columns(2)
        fig = go.Figure(go.Scatter(x=x, y=1 - np.arange(1, len(x) + 1) / len(x), name="Datos reales",
                                   line=dict(color=GRIS, width=3, shape="hv")))
        for a in an.ajustes:
            fig.add_scatter(x=t, y=a.dist.sf(t), name=a.nombre, line=dict(color=COLOR_DIST[a.nombre], width=2))
        fig.update_layout(xaxis=dict(title="Días desde la última falla", range=[0, t[-1]]),
                          yaxis=dict(title="Probabilidad de seguir sin fallar", tickformat=".0%"), hovermode="x unified")
        c1.plotly_chart(estilo(fig, 380, "¿Qué probabilidad hay de seguir operando sin fallar?"), width="stretch", theme=None, config=CONFIG_GRAF)
        c1.caption("Curva de confiabilidad R(t). Ejemplo: si en el día 2 marca 40 %, hay 40 % de probabilidad de "
                   "pasar 2 días seguidos sin ninguna falla. Las curvas de colores son modelos; la gris, los datos.")

        fig = go.Figure()
        for a in an.ajustes:
            with np.errstate(all="ignore"):
                h = a.dist.pdf(t) / a.dist.sf(t)
            fig.add_scatter(x=t, y=h, name=a.nombre, line=dict(color=COLOR_DIST[a.nombre], width=2))
        fig.update_layout(xaxis_title="Días desde la última falla", hovermode="x unified",
                          yaxis=dict(title="Fallas por día", type="log",
                                     tickvals=[0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20],
                                     ticktext=["0,01", "0,02", "0,05", "0,1", "0,2", "0,5", "1", "2", "5", "10", "20"]))
        c2.plotly_chart(estilo(fig, 380, "¿El riesgo sube o baja con el tiempo?"), width="stretch", theme=None, config=CONFIG_GRAF)
        c2.caption("Tasa de falla h(t). Si la curva baja, el riesgo es mayor justo después de una falla; si es plana, "
                   "el riesgo no cambia con el tiempo; si sube, el riesgo aumenta con el tiempo desde la última falla.")

        seccion("Comparación de modelos matemáticos")
        mejor = an.ajustes[0].aic
        st.dataframe(pd.DataFrame([{
            "Modelo": a.nombre, "Parámetros": a.parametros(), "Tiempo medio entre fallas (días)": a.media,
            "AIC": a.aic, "Diferencia con el mejor": a.aic - mejor, "Distancia KS": a.ks,
            "Veredicto": "Mejor ajuste" if a.aic == mejor else ("Equivalente" if a.aic - mejor < 2 else
                                                               ("Aceptable" if a.aic - mejor < 10 else "Descartado")),
        } for a in an.ajustes]), hide_index=True, width="stretch", column_config={
            "Tiempo medio entre fallas (días)": st.column_config.NumberColumn(format="%.2f"),
            "AIC": st.column_config.NumberColumn(format="%.0f", help="Criterio de Akaike: menor es mejor."),
            "Diferencia con el mejor": st.column_config.NumberColumn(format="%.1f"),
            "Distancia KS": st.column_config.NumberColumn(format="%.3f", help="Máxima diferencia entre datos y modelo: menor es mejor."),
        })
        if an.weibull:
            beta, _, eta = an.weibull.params
            n = len(x)
            f = (np.arange(1, n + 1) - 0.3) / (n + 0.4)
            lx, ly = np.log(x), np.log(-np.log(1 - f))
            fig = go.Figure(go.Scattergl(x=lx, y=ly, mode="markers", name="Fallas reales",
                                         marker=dict(color=rgba(AZUL, .45), size=5)))
            xl = np.array([lx.min(), lx.max()])
            fig.add_scatter(x=xl, y=beta * (xl - np.log(eta)), name=f"Weibull β={num(beta, 2)}, η={num(eta, 2)} d",
                            line=dict(color=ROJO, width=2))
            fig.update_layout(xaxis_title="ln(tiempo entre fallas)", yaxis_title="ln(−ln(1−F))")
            st.plotly_chart(estilo(fig, 380, "Papel Weibull: si los puntos siguen la recta, el modelo Weibull es adecuado"),
                            width="stretch", theme=None, config=CONFIG_GRAF)

# 9. Informe PDF
with tabs[8]:
    seccion("Informe ejecutivo en PDF", "Elija qué incluir; el informe usa la línea, filtros y ajustes seleccionados")
    i1, i2 = st.columns([1.2, 1])
    with i1:
        elegidas = st.pills("Secciones del informe", options=list(ip.SECCIONES), format_func=ip.SECCIONES.get,
                            selection_mode="multi", default=list(ip.SECCIONES), key="secciones_pdf")
        st.caption("La portada con el resumen ejecutivo siempre se incluye.")
    with i2:
        autor = st.text_input("Elaborado por", placeholder="Nombre y cargo", key="autor_pdf")
        notas = st.text_area("Notas o conclusiones del responsable (opcional)", height=96, key="notas_pdf",
                             placeholder="Ej.: observaciones del área de mantenimiento sobre este período…")
    firma = (proceso, tuple(causas), tuple(equipos), horizonte, str(desde), metodo, distribucion, n_sim, confianza,
             meta_mes, presupuesto, meta_total, ventana, tuple(elegidas or []), autor, notas)
    if st.button("Generar informe PDF", type="primary", icon=":material/picture_as_pdf:"):
        with st.spinner("Armando el informe con gráficos y tablas…"):
            contexto = dict(
                an=an, sim=sim, lo=LO, hi=HI, confianza=confianza, horizonte=horizonte, n_sim=n_sim, corte=CORTE,
                nombre=nombre, metodo=mf.METODOS[metodo], tono=tono, etiqueta=etiqueta, resumen=texto,
                autor=autor, notas=notas, rq=rq, ventana=ventana, unidad=unidad, bt=bt, comp=comp,
                metas=dict(meta_mes=meta_mes, presupuesto=presupuesto, meta_total=meta_total),
                lectura_fallas=nv.lectura_trayectorias(sim.meses, sim.fallas, an.mensual, LO, HI, confianza, "fallas",
                                                       n_sim, min(120, n_sim), an.mes_en_curso),
                lectura_horas=nv.lectura_trayectorias(sim.meses, sim.horas, an.mensual.rename(columns={"horas": "h"}),
                                                      LO, HI, confianza, "h", n_sim, 120, an.mes_en_curso, resumida=True),
                lectura_equipos=nv.lectura_equipos(rq, ventana, n80), lectura_causas=nv.lectura_causas(unidad),
                lectura_metas=(tono_meta, texto_meta),
                lectura_validacion=nv.lectura_validacion(bt) if bt is not None else None,
                lectura_comparativo=nv.lectura_comparativo(comp),
            )
            st.session_state["pdf"] = (firma, ip.generar(contexto, list(elegidas or [])))
    guardado = st.session_state.get("pdf")
    if guardado and guardado[0] == firma:
        st.success(f"Informe listo ({num(len(guardado[1]) / 1024)} KB).", icon=":material/task_alt:")
        st.download_button("Descargar informe PDF", guardado[1], type="primary", icon=":material/download:",
                           file_name=f"informe_fallas_{proceso.replace(' ', '_')}_{CORTE:%Y%m%d}.pdf",
                           mime="application/pdf")
    elif guardado:
        st.info("Cambió la selección o los ajustes: genere el informe de nuevo para actualizarlo.", icon=":material/refresh:")

# 10. Glosario y método
with tabs[9]:
    st.markdown("""
#### Glosario
| Término | Qué significa | Cómo usarlo |
|---|---|---|
| **Monte Carlo** | Técnica que simula miles de futuros posibles a partir del comportamiento histórico. | En lugar de un solo número, da un rango y la probabilidad de cada resultado. |
| **Escenario más probable (P50)** | La mitad de los futuros simulados quedan por debajo y la otra mitad por encima. | Valor central para planear. |
| **Rango probable (P10–P90 / P5–P95)** | Intervalo donde cae el resultado 8 (o 9) de cada 10 escenarios simulados. | El extremo alto corresponde a un escenario desfavorable. |
| **MTBF** | Tiempo medio entre el inicio de una falla y el de la siguiente. | Más alto significa fallas menos frecuentes. |
| **MTTR** | Duración media de la parada por falla registrada en SAP. | Más bajo significa paradas más cortas. |
| **Disponibilidad por fallas** | Porcentaje del tiempo calendario (24 h, todos los días) sin parada por avisos de falla de SAP: 1 − MTTR / MTBF. | No incluye paradas programadas, preventivos ni cambios de producto; no equivale a la disponibilidad del OEE. |
| **β de Weibull** | Describe cómo cambia el riesgo con el tiempo desde la última falla: < 1 baja, ≈ 1 constante, > 1 sube. | Describe el patrón de los datos; no identifica la causa de las fallas. |
| **η de Weibull** | Vida característica: tiempo en que ya falló el 63 % de las veces. | Escala de tiempo típica entre fallas. |
| **Pareto 80/20** | Cuántos equipos acumulan el 80 % de las horas perdidas registradas. | Muestra dónde se concentran las horas de parada. |
| **Validación retrospectiva** | Pronosticar el último año sin verlo y compararlo con la realidad. | Indica cuánto confiar en el pronóstico. |
""")
    st.markdown(rf"""
#### Cómo se calcula
1. **Datos.** Cada aviso de SAP con parada es una falla. Se combina fecha y hora de inicio; las fallas simultáneas se
   separan un minuto para no perder ninguna. {"Se usan todas las duraciones de parada registradas." if pct_parada >= 100 else f"Se descartan las duraciones por encima del percentil P{pct_parada:g}."}
2. **Tiempo entre fallas.** Se mide el tiempo entre cada falla y la siguiente en la selección y se ajustan cuatro modelos
   (Weibull, Gamma, Lognormal, Exponencial). Se usa el de menor AIC.
3. **Simulación.** Desde la última falla real se encadenan tiempos aleatorios del modelo hasta cubrir el horizonte, y se
   cuentan las fallas de cada mes. A cada falla se le asigna una duración aleatoria. Se repite {num(n_sim)} veces.
4. **Métodos alternativos** (Ajustes avanzados): *bootstrap* remuestrea los tiempos reales sin suponer un modelo;
   *Poisson-Gamma* simula directamente el número de fallas de cada mes, respetando que hay meses buenos y malos.
5. **Riesgo por equipo.** Probabilidad de fallar en la ventana dado el tiempo $t$ que lleva sin fallar:
   $P = 1 - R(t+w)/R(t)$, con Weibull propio si el equipo tiene 7 o más fallas; si no, tasa constante
   $P = 1 - e^{{-\lambda w}}$. El número esperado de fallas en la ventana se obtiene simulando sus fallas sucesivas
   (o $\lambda w$ con tasa constante), y las horas esperadas son ese número por las horas promedio de parada del equipo.
6. **Indicadores.** MTBF = promedio del tiempo entre inicios de fallas consecutivas. MTTR = horas de parada
   promedio por falla. Disponibilidad por fallas = $1 - \text{{MTTR}}/\text{{MTBF}}$.

#### Limitaciones
- Supone que la operación y el mantenimiento seguirán como en el período analizado. Si hubo cambios importantes,
  acorte el historial en Ajustes avanzados.
- A nivel de línea se agregan muchos equipos; para decidir sobre un activo concreto use el filtro de equipos.
""")

# ── Exportación ────────────────────────────────────────────────────────────

def reporte_excel() -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        pd.DataFrame({"Resumen ejecutivo": [nombre, f"Tendencia: {etiqueta}",
                                            *texto.replace("**", "").split("\n\n")]}).to_excel(
            w, sheet_name="Resumen", index=False)
        pd.DataFrame({
            "Indicador": ["Método", "Modelo TBF", "Escenarios", "Horizonte (meses)", "Historial desde", "Corte de datos",
                          "Fallas en la selección", "Fallas esperadas", f"Fallas P{LO}", f"Fallas P{HI}",
                          "Horas de parada esperadas", f"Horas P{HI}", "MTBF (h)", "MTTR (h)", "Disponibilidad",
                          "Fallas últimos 12 m"],
            "Valor": [mf.METODOS[metodo], an.ajuste.parametros() if an.ajuste else "—", n_sim, horizonte,
                      f"{an.desde:%Y-%m-%d}", f"{CORTE:%Y-%m-%d %H:%M}", an.n_fallas, round(tot_f.mean(), 1),
                      np.percentile(tot_f, LO), np.percentile(tot_f, HI), round(tot_h.mean(), 1),
                      round(np.percentile(tot_h, HI), 1), round(an.mtbf_h, 2), round(an.mttr_h, 2),
                      round(an.disponibilidad, 4), ult_f],
        }).to_excel(w, sheet_name="Indicadores", index=False)
        sim.tabla(LO, HI).round(2).to_excel(w, sheet_name="Pronostico_mensual", index=False)
        an.mensual.rename_axis("Mes").reset_index().to_excel(w, sheet_name="Historico_mensual", index=False)
        rq.to_excel(w, sheet_name="Riesgo_equipos", index=False)
        comp.to_excel(w, sheet_name="Comparativo_lineas", index=False)
    return buf.getvalue()


with caja_descarga:
    st.divider()
    st.download_button(
        "Descargar reporte en Excel", reporte_excel(), type="primary", width="stretch",
        file_name=f"pronostico_fallas_{proceso.replace(' ', '_')}_{CORTE:%Y%m%d}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        icon=":material/download:",
    )
