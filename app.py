"""Aplicación interactiva de pronóstico de fallas por Monte Carlo.

Ejecutar:  streamlit run app.py
"""
from __future__ import annotations

import hashlib
import html
import importlib
import inspect
from functools import partial
import io
import os
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from plotly.subplots import make_subplots

import marca
import motor_fallas as mf
import narrativa as nv
from narrativa import num, pct

st.set_page_config(
    page_title=marca.PRODUCTO,
    page_icon=marca.imagen(64),
    layout="wide",
    initial_sidebar_state="auto",
)

ARCHIVO_DEFECTO = Path(__file__).parent / "Datos_Pronostico_Fallas.xlsx"
NAVY, AZUL, TEAL = "#1d2d3e", "#0a6ed1", "#1b9aaa"
AMBAR, ROJO, VERDE, GRIS, MORADO = "#c77700", "#c0392b", "#2f8f6b", "#7a8794", "#8a4fb0"
FONDO = "#f3f6f9"   # superficie de las tarjetas
SECUENCIA = [AZUL, AMBAR, TEAL, MORADO]   # orden validado para daltonismo; de la quinta serie en adelante, «Otros» en gris
COLOR_DIST = {"Weibull": AZUL, "Exponencial": AMBAR, "Gamma": TEAL, "Lognormal": MORADO}
AZUL_CLARO = "#a9c8ea"   # barras de contexto
MENOS, MAS = "#0f8292", "#b93424"   # menos / más que lo típico, igual que en la escala de escenarios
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
    html {font-size: 14px !important;}   /* misma escala en la versión local y en la web */
    .block-container {padding-top: 1rem; padding-bottom: 4rem; max-width: 1440px;}
    [data-testid="stAppDeployButton"], [data-testid="stMainMenu"], #MainMenu,
    [data-testid="stDecoration"], [data-testid="stStatusWidget"] {display: none !important;}
    header[data-testid="stHeader"] {background: transparent; height: 2.4rem;}
    .stApp {background: #e6ebf1;}

    /* ---------- Encabezado ---------- */
    .cab {background: #fff; border: 1px solid #c8d1dc; border-radius: 8px; padding: 12px 22px 0; margin: 2px 0 14px;
          box-shadow: 0 1px 2px rgba(29,45,62,.08);}
    .pie {display: flex; align-items: center; justify-content: flex-end; gap: 6px; margin-top: 34px; padding-top: 12px;
          border-top: 1px solid #c8d1dc; font-size: .72rem; color: #6a7d91;}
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
    [data-testid="stPlotlyChart"], .stMain [data-testid="stMetric"] {
        background: #f3f6f9 !important; border: 1px solid #c8d1dc !important; border-radius: 8px;
        box-shadow: 0 1px 2px rgba(29,45,62,.08);}
    [data-testid="stPlotlyChart"] {padding: 0; box-sizing: border-box; overflow: hidden;}
    [data-testid="stDataFrame"] {border-radius: 8px; overflow: hidden; border: 1px solid #c8d1dc;}
    [data-testid="stExpander"] details {background: #eef2f6; border-radius: 8px; border-color: #c8d1dc;}
    .stMain [data-testid="stAlert"] {border-radius: 6px;}
    .cab-l {font-size: 1.02rem; color: #3d5166; line-height: 1.5; margin: -4px 0 14px; max-width: 78ch;}
    .cab-l b {color: #1d2d3e; font-weight: 600;}
    .bloques {display: grid; grid-template-columns: repeat(3, 1fr); background: #f3f6f9; border: 1px solid #c8d1dc;
              border-radius: 8px; box-shadow: 0 1px 2px rgba(29,45,62,.08); margin: 2px 0 6px;}
    .bloques > div {padding: 14px 20px 16px; border-right: 1px solid #dde4ec;}
    .bloques > div:last-child {border-right: none;}
    .bloques h4 {font-size: .92rem; font-weight: 600; color: #1d2d3e; margin: 0 0 5px; padding: 0;}
    .bloques p {font-size: .88rem; line-height: 1.55; color: #3d5166; margin: 0;}
    .bloques b, .lectura b {color: #1d2d3e; font-weight: 600;}
    .lectura {background: #dde8f4; border: 1px solid #c3d5e8; border-radius: 8px; padding: 12px 18px; margin: 2px 0 10px;
              font-size: .92rem; line-height: 1.6; color: #2c3e52;}
    .lectura p {margin: 0 0 6px; max-width: 110ch;} .lectura p:last-child {margin-bottom: 0;}
    .lectura.warning {background: #f6ecd9; border-color: #e6d3ae;}
    .lectura.error {background: #f5e1de; border-color: #e6c3be;}
    .lectura.success {background: #dcece4; border-color: #bcd9cb;}
    .st-key-explorar {background: #f3f6f9; border-radius: 8px;}

    /* ---------- KPI ---------- */
    .stMain [data-testid="stMetric"] {padding: 13px 15px 4px;}
    .stMain [data-testid="stMetric"] > div {padding: 0;}
    [data-testid="stMetricLabel"] p {font-size: .8rem; font-weight: 600; color: #556b82; letter-spacing: .02em;}
    [data-testid="stMetricValue"] {font-variant-numeric: tabular-nums; font-size: 1.85rem; font-weight: 600; color: #1d2d3e;}
    [data-testid="stMetricDelta"] {font-size: .78rem; background: transparent !important; padding: 0 !important; color: #556b82 !important;}
    [data-testid="stMetricChart"] path[fill="#6B7280"] {fill: #0a6ed1; opacity: .85;}
    [data-testid="stMetricChart"] path[stroke="#6B7280"]:not([fill="transparent"]) {stroke: #0a6ed1; stroke-width: 1.6;}
    [data-testid="stMetricChart"] path[fill="transparent"][stroke="#6B7280"] {stroke: transparent;}
    [data-testid="stMetricChart"] path[fill="#a3a8b8"] {fill: #0a6ed1; opacity: .85;}
    [data-testid="stMetricChart"] path[stroke="#a3a8b8"]:not([fill="transparent"]) {stroke: #0a6ed1; stroke-width: 1.6;}
    [data-testid="stMetricChart"] path[fill="transparent"][stroke="#a3a8b8"] {stroke: transparent;}
    [data-testid="stMetricChart"] path[fill="#F5F4F2"],
    [data-testid="stMetricChart"] path[fill="rgba(49, 51, 63, 0.1)"] {fill: rgba(10,110,209,.12);}
    [data-testid="stMetricChart"] svg {background-color: transparent !important;}

    /* ---------- Secciones ---------- */
    .sec {margin: 18px 0 6px;}
    .sec-t {font-size: 1.12rem; font-weight: 600; color: #1d2d3e; line-height: 1.25;}
    .sec-s {font-size: .84rem; color: #556b82; margin-top: 1px;}
    .leyenda {display: flex; flex-wrap: wrap; gap: 16px; font-size: .8rem; color: #556b82; margin: 4px 0 8px;}
    .leyenda span {display: inline-flex; align-items: center; gap: 6px;}
    .sw {display: inline-block; width: 22px; height: 4px; border-radius: 1px;}

    /* ---------- Pestañas ---------- */
    .stTabs [role="tablist"] {gap: 0; background: #f3f6f9; border: 1px solid #c8d1dc; border-radius: 8px;
        padding: 0 6px; flex-wrap: wrap; box-shadow: 0 1px 2px rgba(29,45,62,.08);}
    .stTabs [role="tablist"] > :not([data-testid="stTab"]) {display: none;}
    .stTabs [data-testid="stTab"] {height: 46px; padding: 0 clamp(6px, .62vw, 18px); background: transparent; border-radius: 0;
        border: none !important; border-bottom: 3px solid transparent !important;}
    .stTabs [data-testid="stTab"]:hover {background: #e6ebf1;}
    .stTabs [data-testid="stTab"] p {font-size: clamp(.8rem, .92vw, .92rem); font-weight: 500; color: #556b82;}
    .stTabs [data-testid="stTab"][data-selected="true"] {border-bottom-color: #0a6ed1 !important;}
    .stTabs [data-testid="stTab"][data-selected="true"] p,
    .stTabs [data-testid="stTab"][data-selected="true"] span {color: #0a6ed1 !important; font-weight: 600;}
    .stTabs [role="tabpanel"] {padding-top: 12px;}

    /* ---------- Barra lateral ---------- */
    [data-testid="stSidebarHeader"] {position: absolute; top: 12px; right: 10px; height: auto; padding: 0; margin: 0; z-index: 5;}
    [data-testid="stSidebarContent"], [data-testid="stSidebarContent"] > div:has(> [data-testid="stSidebarUserContent"]) {padding-left: 0; padding-right: 0;}
    [data-testid="stSidebarContent"] {scrollbar-width: thin; scrollbar-color: #40566d transparent;}
    [data-testid="stSidebarContent"] [data-testid="stSidebarUserContent"] {padding: 20px 20px 28px !important;}
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {margin-bottom: 0;}
    .marca .n1 {white-space: nowrap; font-size: 1.08rem; font-weight: 600; color: #fff; line-height: 1.25; padding-right: 34px;}
    .marca .n2 {display: flex; align-items: center; gap: 6px; font-size: .74rem; color: #9fb4c9; margin-top: 3px;}
    .paso {margin: 16px 0 2px; font-weight: 600; color: #fff; font-size: .92rem; line-height: 1.3;}
    [data-testid="stSidebar"] p.nota {font-size: .82rem; color: #a9bccf; line-height: 1.4; margin: 0;} .nota b {color: #e5eaf0; font-weight: 600;}
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap: .7rem;}
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {font-size: .82rem; color: #c3d0dd;}
    /* período: el valor elegido se lee bien sobre el fondo oscuro */
    .st-key-periodo [data-testid="stSliderThumbValue"], .st-key-periodo [data-testid="stSliderThumbValue"] * {color: #fff !important; font-weight: 600; font-size: .86rem;}
    .st-key-periodo [data-testid="stSlider"] {padding: 12px 6px 0; margin-bottom: -14px;}
    .st-key-periodo [data-testid="stSliderTickBar"] {display: none;}
    [data-testid="stSidebar"] [data-testid="stMultiSelect"] [data-tag] {background: #0a6ed1; color: #fff;}
    .st-key-opciones [data-testid="stMarkdownContainer"] {font-size: .86rem; line-height: 1.5;}
    .st-key-opciones [data-testid="stCaptionContainer"] {opacity: 1;}
    .st-key-opciones [data-testid="stCaptionContainer"] p {font-size: .82rem; color: #a9bccf;}
    /* listas agrupadas: exportar y más opciones */
    [data-testid="stSidebar"] .st-key-exportar, [data-testid="stSidebar"] .st-key-opciones {
        gap: 0; background: #26394d; border: 1px solid #3a5068; border-radius: 8px; overflow: hidden;}
    .st-key-exportar > div + div, .st-key-opciones > div + div {border-top: 1px solid #3a5068;}
    .st-key-exportar .stButton button, .st-key-exportar .stDownloadButton button {
        min-height: 42px; border: none; border-radius: 0; background: transparent; padding: 0 14px; justify-content: flex-start; color: #e5eaf0; box-shadow: none;}
    .st-key-exportar .stButton button:hover {background: #30465d; color: #fff;}
    .st-key-exportar .stDownloadButton button {background: #0a6ed1; color: #fff;}
    .st-key-exportar .stDownloadButton button:hover {background: #0b7be8;}
    .st-key-exportar button:focus-visible, .st-key-opciones summary:focus-visible {outline: 2px solid #7ab8f5; outline-offset: -2px;}
    .st-key-exportar button > div, .st-key-exportar button > div > span, .st-key-exportar button [data-testid="stMarkdownContainer"] {flex: 1 1 auto; width: 100%; justify-content: flex-start;}
    .st-key-exportar button [data-testid="stIconMaterial"] {flex: 0 0 auto;}
    .st-key-exportar button p {display: flex; justify-content: space-between; align-items: center; width: 100%; font-size: .88rem; font-weight: 500;}
    .st-key-exportar button p span {font-size: .78rem; font-weight: 400; color: #a9bccf !important;}
    .st-key-exportar .stDownloadButton button p span {color: #fff !important; font-weight: 600;}
    .st-key-exportar [data-testid="stSpinner"] {min-height: 42px; padding: 0 14px; display: flex; align-items: center;}
    [data-testid="stSidebar"] .st-key-opciones [data-testid="stExpander"] details {border: none; border-radius: 0; background: transparent;}
    .st-key-opciones [data-testid="stExpander"] summary {min-height: 42px; padding: 0 14px;}
    .st-key-opciones [data-testid="stExpander"] summary:hover {background: #30465d;}
    .st-key-opciones [data-testid="stExpander"] summary p {font-size: .88rem; font-weight: 500; color: #e5eaf0;}
    .st-key-quitar button {padding: 0; min-height: 0; color: #7ab8f5;} .st-key-quitar button p {font-size: .82rem;}
    /* cuadrantes: resumen que hace también de leyenda */
    .cuad {display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 2px 0 12px;}
    .cuad > div {background: #f3f6f9; border: 1px solid #c9d4df; border-radius: 8px; padding: 12px 16px;}
    .cuad .q {display: flex; align-items: baseline; gap: 8px; font-size: .84rem; font-weight: 600; color: #1d2d3e; line-height: 1.3;}
    .cuad .q i {flex: 0 0 10px; height: 10px; border-radius: 50%;}
    .cuad .v {font-size: 1.05rem; font-weight: 600; color: #1d2d3e; margin-top: 8px;}
    .cuad .d {font-size: .8rem; color: #556b82; margin-top: 2px;}
    @media (max-width: 900px) {.cuad {grid-template-columns: 1fr 1fr; gap: 8px;} .cuad > div {padding: 10px 12px;}}
    .cuad.tres {grid-template-columns: repeat(3, 1fr);}
    @media (max-width: 640px) {.cuad.tres {grid-template-columns: 1fr;}}
    .qr {background: #fff; border-radius: 6px; padding: 8px; text-align: center; margin-bottom: 8px;}
    .qr svg {display: block; width: 100%; max-width: 190px; height: auto; margin: 0 auto;}
    /* ---------- Celular ---------- */
    @media (max-width: 640px) {
      .block-container {padding: 3.2rem .7rem 2rem !important;}
      .cab {padding: 10px 14px 0;}
      .cab-fila {flex-wrap: wrap; gap: 8px;}
      .cab-t {font-size: 1.15rem;}
      .facetas div:nth-child(4) {display: none;}
      .facetas b {font-size: .8rem;}
      .cab-estado {font-size: .78rem; padding: 4px 10px;}
      .cab-estado {margin-left: 0; white-space: normal;}
      .facetas {margin: 0 -14px;}
      .facetas div {flex: 1 1 50%; box-sizing: border-box; border-right: none; border-bottom: 1px solid #e1e7ee;}
      .st-key-kpis [data-testid="stHorizontalBlock"], .st-key-kpis_ficha [data-testid="stHorizontalBlock"],
      .st-key-kpis_plan [data-testid="stHorizontalBlock"] {flex-wrap: wrap !important; gap: 8px !important;}
      .st-key-kpis [data-testid="stColumn"], .st-key-kpis_ficha [data-testid="stColumn"],
      .st-key-kpis_plan [data-testid="stColumn"] {flex: 1 1 calc(50% - 8px) !important; min-width: calc(50% - 8px) !important;}
      [data-testid="stMetric"] {padding: 11px 12px 4px !important;}
      [data-testid="stMetricValue"] {font-size: 1.3rem !important;}
      [data-testid="stMetricLabel"] p {font-size: .72rem !important;}
      .stTabs [role="tablist"] {flex-wrap: nowrap !important; overflow-x: auto; scrollbar-width: none;
                                -webkit-overflow-scrolling: touch;}
      .stTabs [role="tablist"]::-webkit-scrollbar {display: none;}
      .stTabs [role="tab"] {flex: 0 0 auto; white-space: nowrap;}
      .sec {font-size: 1rem !important;}
      .bloques {grid-template-columns: 1fr;}
      .bloques > div {border-right: none; border-bottom: 1px solid #dde4ec; padding: 11px 14px 12px;}
      .cab-l {font-size: .92rem;}
      .lectura {padding: 10px 13px; font-size: .86rem;}
      .leyenda {font-size: .74rem; gap: 6px 12px !important;}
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


def estilo(fig: go.Figure, alto: int = 400, titulo: str | None = None, sub: str | None = None, medio: bool = False) -> go.Figure:
    """Estilo común a todos los gráficos: título, subtítulo que explica qué se ve, leyenda arriba y rejilla discreta."""
    con_nombre = [t for t in fig.data if t.name and t.showlegend is not False]
    leyenda = fig.layout.showlegend is not False and len(con_nombre) >= 2
    n_tit = n_sub = 0
    if titulo:
        titulo = _partir(titulo, 40) if MOVIL else titulo
        n_tit = titulo.count("<br>") + 1
    if sub:
        sub = _partir(sub, 50 if MOVIL else 64 if medio else 140)
        n_sub = sub.count("<br>") + 1
    t_tit, t_sub = (13.5, 11) if MOVIL else (15.5, 12.5)
    arriba = 22 + n_tit * t_tit * 1.35 + n_sub * t_tit * 1.3 + (12 if titulo else 4)
    if leyenda and not MOVIL:
        arriba += 28
    fig.update_layout(
        height=int(min(alto, 520) * 0.88 + (n_sub * 14 if MOVIL else 0)) if MOVIL else alto,
        margin=dict(l=8, r=10, t=arriba, b=26) if MOVIL else dict(l=20, r=24, t=arriba, b=24),
        font=dict(family=FUENTE, size=10.5 if MOVIL else 12.5, color="#3d5166"),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", bgcolor="rgba(0,0,0,0)", font=dict(size=10.5 if MOVIL else 12, color="#3d5166"),
                    **(dict(yanchor="top", y=-0.14, x=0) if MOVIL else
                       dict(xref="container", yref="container", xanchor="left", x=16 / 1000, yanchor="top",
                            y=1 - (arriba - 32) / alto))),
        hoverlabel=dict(namelength=-1, bgcolor=NAVY, bordercolor=NAVY, font=dict(family=FUENTE, color="#ffffff", size=11 if MOVIL else 12.5)),
        separators=",.", **(dict(dragmode=False) if MOVIL else {}),
    )
    if titulo:
        fig.update_layout(title=dict(
            text=f"<b>{titulo}</b>" + (f"<br><span style='font-size:{t_sub}px;color:#556b82'>{sub}</span>" if sub else ""), x=0, xanchor="left", xref="container", yref="container", y=1, yanchor="top",
            pad=dict(l=12 if MOVIL else 20, t=24), font=dict(size=t_tit, family=FUENTE_TITULO, color=NAVY)))
    ejes = dict(gridcolor="#dde4eb", griddash="solid", gridwidth=1, linecolor="#b3c0cd", zeroline=False, ticks="",
                title_font=dict(size=10 if MOVIL else 12, color="#556b82"), tickfont=dict(size=9.5 if MOVIL else 12, color="#556b82"))
    fig.update_xaxes(**ejes)
    fig.update_yaxes(**{**ejes, "showline": False, "ticklabelstandoff": 6})
    return fig


# Un selector de una sola opción no debe quedar sin ninguna al tocar la que ya está elegida.
UNO = {"required": True} if "required" in inspect.signature(st.segmented_control).parameters else {}


def barras_h(fig: go.Figure) -> go.Figure:
    """Barras horizontales con su valor al final: sin ejes ni rejilla que compitan con la cifra."""
    fig.update_xaxes(visible=False)
    fig.update_yaxes(showgrid=False, showline=False, ticklabelstandoff=8, tickfont=dict(size=10 if MOVIL else 12, color="#2c3e52"))
    return fig


def seccion(titulo: str, sub: str | None = None) -> None:
    st.markdown(f"<div class='sec'><div class='sec-t'>{titulo}</div>"
                + (f"<div class='sec-s'>{sub}</div>" if sub else "") + "</div>", unsafe_allow_html=True)


def _html(texto: str) -> str:
    """Markdown mínimo (párrafos, **negrita**, *cursiva*) a HTML."""
    t = html.escape(texto, quote=False)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"\*(.+?)\*", r"<i>\1</i>", t)
    return "".join(f"<p>{x}</p>" for x in t.split("\n\n"))


def conclusion(tono: str, texto: str) -> None:
    st.markdown(f"<div class='lectura {tono}'>{_html(texto)}</div>", unsafe_allow_html=True)


def grafico(fig: go.Figure, lugar=None, **extra):
    return (lugar or st).plotly_chart(fig, width="stretch", theme=None, config=CONFIG_GRAF, **extra)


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


def _desde_alertas(origen: str) -> None:
    lista = st.session_state.get("_alertas_lista", [])
    if origen == "tabla":
        try:
            filas = list(st.session_state["tabla_alertas"]["selection"]["rows"])
        except (KeyError, TypeError):
            return
    else:
        n = st.session_state.get("_alertas_barras", 0)
        filas = [n - 1 - pt.get("point_index", pt.get("point_number", 0)) for pt in _puntos("barras_alertas")]
    if filas and 0 <= filas[0] < len(lista):
        _abrir_equipo(lista[filas[0]])


def _desde_matriz_pri() -> None:
    lista = st.session_state.get("_pri_puntos", [])
    for pt in _puntos("matriz_pri"):
        i = pt.get("customdata")
        i = i[0] if isinstance(i, (list, tuple)) else i
        if i is not None and int(i) < len(lista):
            st.session_state["pri_zona"] = lista[int(i)]
            return


def _desde_tabla_pri() -> None:
    try:
        filas = list(st.session_state["tabla_pri"]["selection"]["rows"])
    except (KeyError, TypeError):
        return
    lista = st.session_state.get("_pri_tabla", [])
    if filas and filas[0] < len(lista):
        st.session_state["pri_zona"] = lista[filas[0]]


def _simular_plan(clave: str, elegidos: list[str]) -> None:
    st.session_state["plan_foco"] = "equipos"
    st.session_state[clave] = elegidos
    st.session_state["pestana"] = "Metas y plan"


def _abrir_detalle(por: str, nombre_: str) -> None:
    """Desde los cuadrantes: un equipo abre su ficha; una causa o un tipo de falla, la lista de sus paradas."""
    if por == "equipo":
        _abrir_equipo(nombre_)
    else:
        st.session_state["_abrir_causa"] = (por, nombre_)


def _desde_cuadrante(por: str) -> None:
    lista = st.session_state.get("_cuad_puntos", [])
    for pt in _puntos(f"cuadrante_{por}"):
        i = pt.get("point_index", pt.get("point_number"))
        if i is not None and i < len(lista):
            _abrir_detalle(por, lista[i])
            return


def _desde_tabla_cuadrante(por: str) -> None:
    try:
        filas = list(st.session_state[f"tabla_cuad_{por}"]["selection"]["rows"])
    except (KeyError, TypeError):
        return
    lista = st.session_state.get("_cuad_tabla", [])
    if filas and filas[0] < len(lista):
        _abrir_detalle(por, lista[filas[0]])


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

def zonas_generales() -> set[str]:
    return mf.zonas_generales(pd.read_csv(Path(__file__).with_name("ubicaciones_abc.csv"), dtype=str))


@st.cache_data(show_spinner="Leyendo el archivo de fallas…")
def cargar(contenido: bytes) -> tuple[pd.DataFrame, dict]:
    """Los avisos y el conteo de lo que no se pudo leer."""
    df = mf.cargar_fallas_rapido(contenido, Path(__file__).with_name("fallas_rapido.csv"))
    df = mf.cargar_fallas(io.BytesIO(contenido)) if df is None else df
    carga = df.attrs.pop("carga")
    return mf.marcar_sin_equipo(df, zonas_generales()), carga


def sin_formulas(libro) -> None:
    """Un texto de SAP que empiece por «=» debe quedar como texto, no ejecutarse como fórmula al abrir el Excel."""
    for hoja in libro.worksheets:
        for fila in hoja.iter_rows():
            for c in fila:
                if c.data_type == "f":
                    c.data_type = "s"


def _informe(tipo: str) -> bytes:
    """PDF o PowerPoint con todos los temas. Sus librerías se cargan al pedirlo, para no alargar el ingreso."""
    import informe_pdf as ip
    if tipo == "pdf":
        return ip.generar(contexto_informe(), list(ip.SECCIONES))
    import informe_ppt as ippt
    return ippt.generar(contexto_informe(), list(ip.SECCIONES))


@st.cache_data(show_spinner=False)
def leer_costos(contenido: bytes) -> tuple[pd.DataFrame, pd.DataFrame, int, pd.DataFrame]:
    return mf.cargar_costos(io.BytesIO(contenido))


@st.cache_data(show_spinner=False)
def clases_abc(df: pd.DataFrame, corte: pd.Timestamp, costos: tuple | None) -> pd.DataFrame:
    matriz, ubicaciones, niveles = [pd.read_csv(Path(__file__).with_name(f"{n}_abc.csv"), dtype=str) for n in ("criticidad", "ubicaciones", "costos")]
    if costos:
        niveles = costos[0]
        nuevas = costos[1][~costos[1]["clave"].isin(ubicaciones.loc[ubicaciones["tipo"] == "equipo", "clave"])]
        ubicaciones = pd.concat([ubicaciones, nuevas], ignore_index=True)
    return mf.clasificar_abc(df, corte, matriz, ubicaciones, niveles)


@st.cache_data(show_spinner="Ordenando las zonas por prioridad…", max_entries=48)
def priorizar(df: pd.DataFrame, corte: pd.Timestamp, dias: int, inicios: dict, criticos: frozenset, completa: bool) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    generales = zonas_generales()
    u = df[(corte - df["inicio"]) <= pd.Timedelta(days=365)]
    sin_zona = float(u["zona"].map(lambda z: mf._nombre_ubicacion(z) in generales).mean()) if len(u) else 0.0
    return (mf.prioridades(df, corte, dias, inicios, generales, criticos, completa),
            mf.validar_prioridades(df, corte, dias, inicios, generales, criticos, lista_completa=completa), sin_zona)


@st.cache_data(show_spinner="Calculando las fallas probables…", max_entries=48)
def probables(df: pd.DataFrame, corte: pd.Timestamp, dias: int, inicios: dict, completa: bool) -> tuple[pd.DataFrame, dict, float]:
    generales = zonas_generales()
    u = df[(corte - df["inicio"]) <= pd.Timedelta(days=365)]
    sin_zona = 1 - float(mf.con_zona(u, generales).mean()) if len(u) else 0.0
    t = mf.fallas_probables(df, corte, inicios, generales, completa)
    return t, mf.validar_detalle(df, corte, dias, inicios, generales, completa) if len(t) else {}, sin_zona


@st.cache_data(show_spinner="Simulando miles de escenarios posibles…", max_entries=64)
def analizar(df: pd.DataFrame, corte: pd.Timestamp, cfg: dict, inicio_obs: pd.Timestamp, n_lineas: int, inicios: dict) -> mf.Analisis:
    return mf.analizar_unidad(df, corte, mf.ConfigSim(**cfg), inicio_obs, n_lineas, inicios)


@st.cache_data(show_spinner="Repitiendo el pronóstico en fechas pasadas…", max_entries=32)
def validar(df: pd.DataFrame, corte: pd.Timestamp, cfg: dict, inicio_obs: pd.Timestamp, inicios: dict) -> pd.DataFrame:
    return mf.validar_cortes(df, corte, mf.ConfigSim(**cfg), inicio_obs, inicios=inicios)


@st.cache_data(show_spinner="Comparando el último año con su pronóstico…", max_entries=32)
def validar_mensual(df: pd.DataFrame, corte: pd.Timestamp, cfg: dict, inicio_obs: pd.Timestamp, inicios: dict) -> pd.DataFrame:
    return mf.backtest(df, corte, mf.ConfigSim(**cfg), inicio_obs=inicio_obs, inicios=inicios)


@st.cache_data(show_spinner="Calculando el riesgo de cada equipo…", max_entries=32)
def riesgo(df: pd.DataFrame, corte: pd.Timestamp, ventana: int, inicios: dict, tope: float | None,
           lista_completa: bool) -> pd.DataFrame:
    return mf.riesgo_equipos(df, corte, ventana, inicios, tope, lista_completa)


@st.cache_data(show_spinner="Buscando equipos en alerta…", max_entries=24)
def alertas(df: pd.DataFrame, corte: pd.Timestamp, dias: int, inicios: dict) -> pd.DataFrame:
    return mf.alertas_equipos(df, corte, dias, inicios)


@st.cache_data(show_spinner="Comprobando las alertas en fechas pasadas…", max_entries=12)
def comprobar_alertas(df: pd.DataFrame, corte: pd.Timestamp, dias: int, inicios: dict) -> pd.DataFrame:
    return mf.validar_alertas(df, corte, dias, inicios)


@st.cache_data(show_spinner="Pronosticando todas las líneas…", max_entries=16)
def comparar(df: pd.DataFrame, corte: pd.Timestamp, cfg: dict, inicios: dict, lo: int, hi: int) -> pd.DataFrame:
    filas = []
    for p, dp in df.groupby("Proceso"):
        try:
            a = mf.analizar_unidad(dp, corte, mf.ConfigSim(**cfg), inicios[p], 1)
        except ValueError:
            continue
        f, h = a.sim.fallas.sum(1), a.sim.horas.sum(1)
        filas.append({
            "Proceso": p, "Nombre": mf.NOMBRES_PROCESO.get(p, p),
            "Fallas media": f.mean(), "Fallas bajo": np.percentile(f, lo), "Fallas alto": np.percentile(f, hi),
            "Horas media": h.mean(), "Horas bajo": np.percentile(h, lo), "Horas alto": np.percentile(h, hi),
            "Últimos 12 m": a.ultimos_12[0], "12 m previos": a.anterior["fallas"] if a.anterior else np.nan,
            "Horas 12 m": a.ultimos_12[1], "Falla cada (días)": a.mtbf_h / 24, "Reparación media (h)": a.mttr_h,
            "Disponibilidad": a.disponibilidad,
        })
    return pd.DataFrame(filas)


# ── Barra lateral (contenedores en orden de presentación) ──────────────────

with st.sidebar:
    st.markdown(f"<div class='marca'><div class='n1'>{marca.PRODUCTO}</div>"
                f"<div class='n2'>{marca.svg(14)}{marca.NOMBRE}</div></div>", unsafe_allow_html=True)
    caja_alcance = st.container()
    caja_horizonte = st.container(key="periodo")
    caja_descarga = st.container()
    st.markdown("<div class='paso'>Más opciones</div>", unsafe_allow_html=True)
    with st.container(key="opciones"):
        caja_avanzado = st.expander("Ajustes del modelo", icon=":material/tune:")
        caja_datos = st.expander("Archivos de datos", icon=":material/table_chart:")
        caja_celular = st.expander("Ver en el celular", icon=":material/smartphone:")

with caja_celular:
    try:
        import segno
        qr = segno.make(URL_PUBLICA, error="m")
        st.markdown(f"<div class='qr'>{qr.svg_inline(omitsize=True, dark='#1d2d3e', light='#ffffff', border=2)}</div>",
                    unsafe_allow_html=True)
    except ImportError:
        pass
    st.markdown(f"Escanee el código con la cámara del teléfono o abra **{URL_PUBLICA.removeprefix('https://')}**.\n\n"
                "**Instalar como aplicación:** en el teléfono abra el enlace y elija *Agregar a pantalla de inicio* "
                "(Safari: botón Compartir · Chrome: menú ⋮). Queda con su ícono y a pantalla completa.")
    st.toggle("Usar la vista para celular", key="movil", help="Gráficos y tarjetas adaptados a pantallas angostas. "
              "Se activa sola al abrir la aplicación desde un teléfono.")

with caja_datos:
    subido = st.file_uploader("Fallas: avisos de SAP (.xlsx)", type=["xlsx"], help=(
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
    datos, carga = cargar(contenido)
except ValueError as e:
    if "Excel file format" not in str(e):
        st.error(f"No se pudo usar el archivo: {e}.")
    else:
        st.error("El archivo no se pudo abrir como libro de Excel. Ábralo en Excel, guárdelo de nuevo como .xlsx y cárguelo otra vez.")
    st.stop()
except Exception:                                   # dañado, con contraseña o que no es un .xlsx
    st.error("El archivo no se pudo abrir. Revise que sea un .xlsx sin contraseña; si lo es, ábralo en Excel, guárdelo de nuevo y cárguelo otra vez.")
    st.stop()
HUELLA = hashlib.sha256(contenido).hexdigest()[:16]          # identifica el archivo: metas e informes de uno no pasan a otro

CORTE = datos["inicio"].max()
procesos = sorted(datos["Proceso"].unique())
if carga["sin_fecha"] or carga["futuras"] or carga["sin_duracion"] or carga["negativas"]:
    st.warning("Revise el archivo cargado:"
               + (f"\n- {num(carga['sin_fecha'])} de {num(carga['filas'])} filas no tienen una fecha legible y no se usan." if carga["sin_fecha"] else "")
               + (f"\n- Con fecha futura, no se usan: {', '.join(carga['futuras'][:5])}{' y otras' if len(carga['futuras']) > 5 else ''}." if carga["futuras"] else "")
               + (f"\n- {num(carga['sin_duracion'])} con una duración que no es un número: cuentan como falla, sin horas." if carga["sin_duracion"] else "")
               + (f"\n- {num(carga['negativas'])} con duración negativa: cuentan como falla, con 0 horas." if carga["negativas"] else ""))
costos_abc = None
with caja_datos:
    st.caption(f"Usando {num(len(datos))} avisos registrados entre {datos['inicio'].min():%d/%m/%Y} y {CORTE:%d/%m/%Y}.")
    sub_costos = st.file_uploader("Costos por aviso (.xlsx), opcional", type=["xlsx"], key="archivo_costos", help=(
        "Columnas: Codigo_Equipo, Codigo_Aviso e Importe moneda sociedad (en COP). Codigo_Ubicacion_tecnica es opcional. "
        "Solo se usa en la clase ABC de los equipos; no cambia el pronóstico."))
    if sub_costos is not None:
        try:
            costos_abc = leer_costos(sub_costos.getvalue())
            HUELLA += hashlib.sha256(sub_costos.getvalue()).hexdigest()[:16]
            st.caption(f"Usando los costos de {num(costos_abc[2])} avisos del archivo cargado.")
        except Exception as e:                      # un archivo de costos ilegible no debe detener el pronóstico
            st.error(f"No se pudo leer el archivo de costos: {e}. Se siguen usando los de la matriz.")
    if costos_abc is None:
        st.caption("Usando los costos de la Matriz ABC 2026.")

# Selector de línea, siempre visible arriba de la página
OPCIONES_PROC = [PLANTA, *procesos]
if st.session_state.get("_proceso_ok") not in OPCIONES_PROC:
    st.session_state["_proceso_ok"] = procesos[0]
if st.session_state.get("proceso") not in OPCIONES_PROC:
    st.session_state["proceso"] = st.session_state["_proceso_ok"]
with st.container(key="selector"):
    proceso = st.segmented_control(
        "Línea o proceso", OPCIONES_PROC, key="proceso", **UNO, on_change=_cambio_proceso,
        format_func=lambda p: "Planta completa" if p == PLANTA else p)
proceso = proceso or st.session_state["_proceso_ok"]
st.session_state["_proceso_ok"] = proceso

with caja_avanzado:
    primer_dia = datos["inicio"].min().date()
    RECOMENDADO = dict(base_ritmo=next(iter(mf.BASES)), desde=primer_dia, incertidumbre=0.30, metodo=next(iter(mf.METODOS)),
                       distribucion="Auto (AIC)", parada="empirico", pct_parada=100.0, n_sim=5000, confianza=80, semilla=42, ventana=30)
    for clave, valor in RECOMENDADO.items():
        st.session_state.setdefault(clave, valor)
    cambiados = sum(st.session_state[c] != v for c, v in RECOMENDADO.items())
    if cambiados:
        st.caption(f"{cambiados} ajuste{'s' if cambiados > 1 else ''} distinto{'s' if cambiados > 1 else ''} del valor recomendado.")
        st.button("Volver a los recomendados", key="btn_recomendado", width="stretch", icon=":material/restart_alt:",
                  on_click=lambda: st.session_state.update(RECOMENDADO))
    else:
        st.caption("Está usando los valores recomendados. Cámbielos solo para explorar otros supuestos.")
    base_ritmo = st.radio(
        "Ritmo de fallas de referencia", key="base_ritmo", options=list(mf.BASES), format_func=mf.BASES.get,
        help="Período que fija cuántas fallas se esperan. En las pruebas con fechas pasadas, los últimos 12 meses "
             "se acercaron más a lo que ocurrió que todo el historial.")
    desde = st.slider(
        "Usar historial desde", key="desde", min_value=primer_dia,
        max_value=(CORTE - pd.DateOffset(months=12)).date(), format="MM/YYYY",
        help="El historial define cómo se agrupan las fallas en el tiempo. Con «Todo el historial» también fija el ritmo.")
    incertidumbre = st.select_slider(
        "Cuánto puede cambiar el ritmo", key="incertidumbre", options=[0.0, 0.15, 0.30, 0.45],
        format_func={0.0: "Nada", 0.15: "Poco (±15 %)", 0.30: "Medio (±30 %)", 0.45: "Mucho (±45 %)"}.get,
        help="El ritmo de un año no se repite exacto al siguiente. Con ±30 %, el rango de 80 % contuvo el total real en "
             "cerca de 8 de cada 10 pruebas; sin esta variación, en unas 6 de cada 10 por línea y en ninguna para la planta completa.")
    metodo = st.radio("Método de simulación", key="metodo", options=list(mf.METODOS), format_func=mf.METODOS.get,
                      help="Los tres suelen dar resultados parecidos; ver «Informe y método».")
    distribucion = st.selectbox("Distribución del tiempo entre fallas", key="distribucion",
                                options=["Auto (AIC)", *mf.DISTRIBUCIONES], disabled=metodo != "renovacion",
                                help="«Auto» elige la que mejor se ajusta a los datos.")
    modelo_parada = st.radio("Duración de cada parada", key="parada", options=["empirico", "lognormal"],
                             horizontal=True, format_func={"lognormal": "Modelada", "empirico": "Histórica"}.get)
    pct_parada = st.select_slider("Ignorar paradas atípicas por encima de", [90.0, 95.0, 97.5, 99.0, 99.5, 100.0],
                                  key="pct_parada", format_func=lambda v: "No ignorar" if v == 100 else f"P{v:g}",
                                  help="Por defecto se usan todas las paradas. Descarte las más largas solo si sabe que "
                                       "son errores de registro (p. ej. avisos que quedaron abiertos): las paradas largas "
                                       "reales pesan mucho en el total de horas.")
    n_sim = st.select_slider("Escenarios simulados", key="n_sim", options=[1000, 2000, 5000, 10000, 20000])
    confianza = st.radio("Nivel de confianza de los rangos", key="confianza", options=[80, 90],
                         format_func=lambda c: f"{c} %", horizontal=True)
    semilla = st.number_input("Semilla aleatoria", 0, 10**6, key="semilla", help="Misma semilla = mismos resultados.")
    ventana = st.slider("Ventana para el riesgo por equipo (días)", 7, 90, key="ventana")

with caja_alcance:
    st.markdown("<div class='paso'>Filtros</div>", unsafe_allow_html=True)
    base = datos if proceso == PLANTA else datos[datos["Proceso"] == proceso]
    base = base[base["inicio"] >= pd.Timestamp(desde)]
    causas = st.multiselect("Tipo de falla", key="causas", options=sorted(base["causa"].unique()), format_func=nv.tipo,
                            placeholder="Todos los tipos")
    if causas:
        base = base[base["causa"].isin(causas)]
    equipos = st.multiselect("Equipo", key="equipos", options=base["equipo"].value_counts().index.tolist(), format_func=nv.legible,
                             placeholder="Todos los equipos", help="Ordenados de más a menos fallas. Deje vacío para ver la línea completa.")
    unidad = base[base["equipo"].isin(equipos)] if equipos else base
    # Referencias de los cuadrantes: el filtro sobre lo que se está graficando no cambia el promedio con que se compara.
    ref_equipos = base
    ref_causas = datos[(datos["Proceso"] == proceso) & (datos["inicio"] >= pd.Timestamp(desde))]
    ref_causas = ref_causas[ref_causas["equipo"].isin(equipos)] if equipos else ref_causas
    n_eq = unidad["equipo"].nunique()
    st.markdown(f"<p class='nota'><b>{num(len(unidad))}</b> falla{'s' if len(unidad) != 1 else ''} en <b>{num(n_eq)}</b> "
                f"equipo{'s' if n_eq != 1 else ''}</p>", unsafe_allow_html=True)
    if causas or equipos:
        with st.container(key="quitar"):
            st.button("Quitar filtros", type="tertiary", icon=":material/filter_alt_off:", key="btn_quitar", on_click=_limpiar_filtros)

with caja_horizonte:
    st.markdown("<div class='paso'>Período a pronosticar</div>", unsafe_allow_html=True)
    horizonte = st.slider("Meses a pronosticar", key="horizonte", min_value=3, max_value=36, value=12, format="%d meses", label_visibility="collapsed")
    nota_periodo = st.empty()

LO, HI = (10, 90) if confianza == 80 else (5, 95)
cfg = asdict(mf.ConfigSim(metodo, distribucion, n_sim, horizonte, int(semilla), modelo_parada, pct_parada,
                          base_ritmo, incertidumbre))
INICIOS = {p: max(t, pd.Timestamp(desde)) for p, t in datos.groupby("Proceso")["inicio"].min().items()}
inicio_obs = min(INICIOS.values()) if proceso == PLANTA else INICIOS[proceso]
n_lineas = max(unidad["Proceso"].nunique(), 1)

try:
    an = analizar(unidad, CORTE, cfg, inicio_obs, n_lineas, INICIOS)
except ValueError as e:
    st.error(str(e))
    st.stop()

sim = an.sim
nota_periodo.markdown(f"<p class='nota'>{nv.mes(sim.meses[0]).capitalize()} a {nv.mes(sim.meses[-1])}</p>", unsafe_allow_html=True)
tot_f, tot_h = sim.fallas.sum(1), sim.horas.sum(1)
ult_f, _ = an.ultimos_12
act, ant = an.actual, an.anterior
u12 = an.ult12
_dur_pos = unidad["duracion_h"][unidad["duracion_h"] > 0]
tope_parada = None if pct_parada >= 100 or _dur_pos.empty else float(np.percentile(_dur_pos, pct_parada))
rq = riesgo(unidad, CORTE, ventana, INICIOS, tope_parada, not equipos)
# La clase usa todos los avisos del equipo: no cambia con los filtros ni interviene en la simulación.
rq = rq.merge(clases_abc(datos, CORTE, costos_abc)[["Proceso", "Equipo", "Clase", "Regla", "Origen", "S", "Q", "W", "D", "F", "M"]], on=["Proceso", "Equipo"], how="left")

# ── Encabezado y resumen ejecutivo ─────────────────────────────────────────

nombre = PLANTA if proceso == PLANTA else f"{proceso} · {mf.NOMBRES_PROCESO.get(proceso, proceso)}"
if equipos:
    nombre += f" ({len(equipos)} equipo{'s' if len(equipos) > 1 else ''})"
if causas:
    nombre += f" · fallas {', '.join(nv.tipo(c).lower() for c in causas)}"
causa_12 = unidad.loc[unidad["inicio"] > CORTE - pd.Timedelta(days=365), "causa"].value_counts(normalize=True)
res = nv.resumen_ejecutivo(
    nombre=proceso if proceso != PLANTA else "la planta", horizonte=horizonte, inicio=sim.meses[0], fin=sim.meses[-1],
    conf=confianza, fallas=tot_f, horas=tot_h, lo=LO, hi=HI, actual=u12, anterior=ant, base=base_ritmo, rq=rq,
    ventana=ventana, causa=(causa_12.index[0], causa_12.iloc[0]) if len(causa_12) and not causas else None)
tono, etiqueta, texto = res["tono"], res["etiqueta"], res["texto"]
PERIODO = "Últimos 12 meses" if base_ritmo == "reciente" and act["dias"] >= 365 else "Historial elegido"

facetas = [
    ("Datos SAP al", f"{CORTE:%d/%m/%Y}"),
    ("Historial", f"{num(an.n_fallas)} fallas desde {nv.mes(an.desde)}"),
    ("Ritmo de referencia", mf.BASES[base_ritmo]),
    ("Simulación", f"{num(n_sim)} escenarios · {mf.METODOS[metodo].split(' (')[0]}"),
]
st.markdown(
    f"<div class='cab'><div class='cab-fila'><div class='cab-t'>{html.escape(nombre)}</div>"
    f"<div class='cab-estado'><i style='background:{TONO_COLOR[tono]}'></i>Último año: {etiqueta}</div></div>"
    f"<div class='cab-l'>{_html(res['titular']).removeprefix('<p>').removesuffix('</p>')}</div>"
    f"<div class='facetas'>{''.join(f'<div><small>{k}</small><b>{v}</b></div>' for k, v in facetas)}</div></div>",
    unsafe_allow_html=True)

if metodo == "renovacion" and an.ajuste and an.ajuste.aic - an.ajustes[0].aic > 10:
    st.warning(f"La distribución {an.ajuste.nombre}, elegida en Ajustes avanzados, describe mucho peor los datos que "
               f"{an.ajustes[0].nombre}; el pronóstico puede estar sesgado. Se recomienda volver a «Auto (AIC)».",
               icon=":material/warning:")

reciente = an.mensual[~an.mensual["parcial"]].tail(24)
dias_mes = pd.Series(reciente.index.days_in_month, index=reciente.index)
fallas_mes = reciente["fallas"].replace(0, np.nan)
serie_mtbf = (dias_mes / fallas_mes).fillna(dias_mes).round(2).tolist()
serie_mttr = (reciente["horas"] / fallas_mes).fillna(0).round(2).tolist()
serie_disp = (100 * (1 - reciente["horas"] / (dias_mes * 24 * n_lineas))).round(2).tolist()
neutro = dict(delta_color="off", delta_arrow="off", border=True)
with st.container(key="kpis"):
    k = st.columns(5)
previo = lambda t: f"12 meses previos: {t}" if ant and base_ritmo == "reciente" else PERIODO
k[0].metric("Fallas esperadas", nv.cuanto(tot_f.mean()),
            f"Rango {confianza} %: {num(np.percentile(tot_f, LO))} a {num(np.percentile(tot_f, HI))}", **neutro,
            chart_data=reciente["fallas"].tolist(), chart_type="bar",
            help=f"Total pronosticado para los próximos {horizonte} meses. El minigráfico muestra las fallas reales de los últimos 24 meses.")
k[1].metric("Horas de parada", f"{nv.cuanto(tot_h.mean())} h",
            f"Rango {confianza} %: {num(np.percentile(tot_h, LO))} a {num(np.percentile(tot_h, HI))}", **neutro,
            chart_data=reciente["horas"].round(1).tolist(), chart_type="bar",
            help=f"Tiempo total que el proceso estaría detenido por fallas en {horizonte} meses.")
k[2].metric("Una falla cada", f"{num(an.mtbf_h / 24, 1)} días", previo(f"{num(ant['mtbf_h'] / 24, 1)}" if ant else ""), **neutro,
            chart_data=serie_mtbf, chart_type="area",
            help=f"MTBF medido en: {PERIODO.lower()} ({num(an.mtbf_h, 1)} h). Son las horas calendario divididas entre el "
                 "número de fallas. Más alto es mejor. El minigráfico muestra los días entre fallas de cada mes.")
k[3].metric("Cada falla detiene", f"{num(an.mttr_h, 1)} h", previo(f"{num(ant['mttr_h'], 1)} h" if ant else ""), **neutro,
            chart_data=serie_mttr, chart_type="area",
            help=f"MTTR medido en: {PERIODO.lower()}. Horas de parada divididas entre el número de avisos de falla de SAP. "
                 f"La parada típica (mediana) es de {num(np.median(an.paradas), 1)} h: es menor que el promedio porque unas "
                 "pocas paradas largas elevan la media.")
k[4].metric("Disponibilidad por fallas", pct(an.disponibilidad, 1),
            previo(pct(ant["disponibilidad"], 1) if ant else ""), **neutro,
            chart_data=serie_disp, chart_type="area",
            help=f"Medida en: {PERIODO.lower()}. Porcentaje del tiempo calendario (24 h, todos los días) sin parada por "
                 "avisos de falla de SAP: 1 − horas de parada / horas calendario" + (f" de las {n_lineas} líneas" if n_lineas > 1 else "") +
                 ". No incluye paradas programadas, mantenimiento preventivo ni cambios de producto, por eso no es igual "
                 "a la disponibilidad del OEE.")

st.markdown("<div class='bloques'>" + "".join(f"<div><h4>{t}</h4>{_html(x)}</div>" for t, x in res["bloques"]) + "</div>",
            unsafe_allow_html=True)


# ── Gráficos reutilizables ─────────────────────────────────────────────────

# Divergente: menos de lo típico (verde azulado) → típico (gris) → más de lo típico (rojo)
ESCALA_ESCENARIOS = [[0, "#0f8292"], [0.25, "#6bb3bd"], [0.5, "#b4bfca"], [0.75, "#dd9180"], [1, "#b93424"]]
MES_CORTO = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]
N_LINEAS = 80 if MOVIL else 150


def eje_meses(meses, maximo: int = 12) -> dict:
    """Marcas de mes sin inclinar: el año aparece solo en la primera y en cada enero."""
    paso = max(1, int(np.ceil(len(meses) / (6 if MOVIL else maximo))))
    marcas, textos, anio = [], [], None
    for m in list(meses)[::paso]:
        marcas.append(m)
        textos.append(MES_CORTO[m.month - 1] + (f"<br>{m.year}" if m.year != anio else ""))
        anio = m.year
    return dict(tickvals=marcas, ticktext=textos, tickangle=0)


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
    fig.add_vrect(x0=ancla_x, x1=fin_x, fillcolor=rgba(AZUL, 0.06), line_width=0, layer="below", row=1, col=1)
    fig.add_annotation(x=ancla_x, y=1, xref="x", yref="paper", xanchor="left", yanchor="top", showarrow=False,
                       text=f"<b>Proyección {etiqueta_mes(meses[0])} – {etiqueta_mes(meses[-1])}</b>",
                       font=dict(color=NAVY, size=10 if MOVIL else 13), xshift=4 if MOVIL else 8, yshift=-4)

    for i, r, c in zip(elegidos, rangos, colores):
        fig.add_scatter(x=x_tray, y=[ancla_y, *matriz[i]], mode="lines", line=dict(color=c, width=1),
                        opacity=0.34, showlegend=False, row=1, col=1,
                        hovertemplate=(f"Escenario del percentil {r * 100:.0f}<br>%{{x|%m/%Y}}: %{{y:,.0f}} {unidad}"
                                       f"<br>Total del período: {num(total[i])} {unidad}<extra></extra>"))
    fig.add_scatter(x=hist.index, y=hist[col], mode="lines", line=dict(color=NAVY, width=3), name="Real",
                    fill="tozeroy", fillcolor=rgba(NAVY, .05), hovertemplate=f"Real %{{x|%m/%Y}}: %{{y:,.0f}} {unidad}<extra></extra>", row=1, col=1)
    if an.mes_en_curso:
        m = an.mes_en_curso
        fig.add_scatter(x=[m["mes"]], y=[m[col]], mode="markers", name="Mes en curso (hasta hoy)",
                        marker=dict(color=FONDO, size=10, line=dict(color=NAVY, width=2), symbol="diamond"),
                        hovertemplate=(f"Registrado hasta el {m['corte']:%d/%m}: %{{y:,.0f}} {unidad}<extra></extra>"),
                        row=1, col=1)
    for p in (LO, HI):
        fig.add_scatter(x=meses, y=np.percentile(matriz, p, axis=0), mode="lines", showlegend=False,
                        line=dict(color=NAVY, width=1.6, dash="2px,3px"),
                        hovertemplate=f"P{p} %{{x|%m/%Y}}: %{{y:,.0f}} {unidad}<extra></extra>", row=1, col=1)
    media = matriz.mean(0)
    fig.add_scatter(x=x_tray, y=[ancla_y, *media], mode="lines", line=dict(color=FONDO, width=8), opacity=.85, showlegend=False,
                    hoverinfo="skip", row=1, col=1)                      # borde claro para que el promedio resalte sobre los escenarios
    fig.add_scatter(x=x_tray, y=[ancla_y, *media], mode="lines+markers", name="Pronóstico para planear (media)",
                    line=dict(color=AZUL, width=3, dash="6px,4px"),
                    marker=dict(color=AZUL, size=8, line=dict(color=FONDO, width=2)),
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
        fig.update_layout(hovermode="closest", margin=dict(l=4, r=8, t=26, b=34), showlegend=False)
        return fig
    if ultimo.std() > 0:                                       # silueta suave, coloreada con la escala de los escenarios
        grilla = np.linspace(0, min(ultimo.max() + ultimo.std(), techo), 110)
        dens = gaussian_kde(ultimo)(grilla)
        dens = dens / dens.max()
        pos = np.array([(ultimo <= g).mean() for g in grilla])
        fig.add_bar(x=dens, y=grilla, orientation="h", width=(grilla[1] - grilla[0]) * 1.03, marker=dict(
                        color=sample_colorscale(ESCALA_ESCENARIOS, list(pos)), line_width=0), opacity=.8, showlegend=False, row=1, col=2,
                    customdata=pos, hovertemplate=f"%{{customdata:.0%}} de los escenarios termina en %{{y:,.0f}} {unidad} o menos<extra></extra>")
        fig.add_scatter(x=dens, y=grilla, mode="lines", line=dict(color=NAVY, width=1.8), showlegend=False, hoverinfo="skip", row=1, col=2)
    for v, txt, tr in [(p_hi, f"P{HI}", "dot"), (ultimo.mean(), "Promedio", "solid"), (p_lo, f"P{LO}", "dot")]:
        fig.add_shape(type="line", xref="x2 domain", x0=0, x1=1.05, yref="y", y0=v, y1=v, line=dict(color=NAVY, width=1.2, dash=tr))
        fig.add_annotation(xref="x2 domain", x=1.07, y=v, yref="y", text=f"{txt}<br><b>{num(v)}{' h' if unidad == 'h' else ''}</b>",
                           showarrow=False, xanchor="left", yanchor="middle", align="left", font=dict(size=12, color=NAVY))
    fig.add_annotation(xref="x2 domain", x=0, yref="paper", y=1.0, yanchor="bottom", xanchor="left", showarrow=False,
                       text=f"<b>Dónde termina {etiqueta_mes(meses[-1])}</b>", font=dict(size=12, color=NAVY))

    ticks = pd.date_range(hist.index[0], meses[-1], freq="4MS")
    fig.update_xaxes(tickvals=ticks, ticktext=[etiqueta_mes(t) for t in ticks], showgrid=False,
                     range=[hist.index[0] - pd.Timedelta(days=10), fin_x], row=1, col=1)
    fig.update_xaxes(visible=False, row=1, col=2)
    fig.update_yaxes(range=[0, techo], ticksuffix=f" {unidad}" if unidad == "h" else "", row=1, col=1)
    estilo(fig, 520, titulo)
    fig.update_xaxes(visible=False, row=1, col=2); fig.update_yaxes(showgrid=False, row=1, col=2)
    fig.update_layout(hovermode="closest", bargap=0, margin=dict(l=20, r=82, t=38, b=34), showlegend=False)
    return fig


def leyenda_trayectorias() -> None:
    items = [
        (f"background:{NAVY};height:4px", "Real"),
        (f"background:repeating-linear-gradient(90deg,{AZUL} 0 6px,transparent 6px 10px)", "Promedio de los escenarios"),
        (f"background:repeating-linear-gradient(90deg,{NAVY} 0 2px,transparent 2px 5px);height:2px", f"Rango de {confianza} % de cada mes"),
        ("background:linear-gradient(90deg," + ",".join(c for _, c in ESCALA_ESCENARIOS) + ")",
         "Escenarios: de menos a más en todo el período"),
    ]
    if an.mes_en_curso:
        items.append((f"background:{FONDO};border:2px solid {NAVY};width:7px;height:7px;transform:rotate(45deg)", "Mes en curso, hasta hoy"))
    st.markdown("<div class='leyenda'>" + "".join(f"<span><i class='sw' style='{e}'></i>{t}</span>" for e, t in items)
                + "</div>", unsafe_allow_html=True)


def evolucion(col: str, matriz: np.ndarray, unidad: str) -> go.Figure:
    """Acumulado móvil de 12 meses: el pasado real y su continuación según el pronóstico."""
    movil, media, bandas = mf.evolucion_12m(an.mensual, matriz, col, (LO, 25, 75, HI))
    movil = movil.tail(24 if MOVIL else 48)
    x = [movil.index[-1], *sim.meses]
    curva = lambda v: [movil.iloc[-1], *v]
    fig = go.Figure()
    for a, b, alfa, nom_b in [(LO, HI, .13, f"Rango de {confianza} %"), (25, 75, .20, "Mitad central de los escenarios")]:
        fig.add_scatter(x=x, y=curva(bandas[b]), mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=x, y=curva(bandas[a]), mode="lines", line=dict(width=0), fill="tonexty", fillcolor=rgba(AZUL, alfa),
                        name=nom_b, hoverinfo="skip")
    fig.add_scatter(x=movil.index, y=movil, mode="lines", name="Real", line=dict(color=NAVY, width=3), fill="tozeroy",
                    fillcolor=rgba(NAVY, .05), hovertemplate=f"12 meses hasta %{{x|%m/%Y}}: %{{y:,.0f}} {unidad}<extra></extra>")
    fig.add_scatter(x=x, y=curva(media), mode="lines", name="Pronóstico (promedio)", line=dict(color=AZUL, width=3, dash="6px,4px"),
                    customdata=np.stack([curva(bandas[LO]), curva(bandas[HI])], axis=-1),
                    hovertemplate=f"%{{x|%m/%Y}}: %{{y:,.0f}} {unidad} (%{{customdata[0]:,.0f}} a %{{customdata[1]:,.0f}})<extra></extra>")
    fig.add_scatter(x=[movil.index[-1]], y=[movil.iloc[-1]], mode="markers+text", text=[f"<b>{num(movil.iloc[-1])}</b>"],
                    textposition="top center", textfont=dict(color=NAVY, size=13), showlegend=False, hoverinfo="skip", cliponaxis=False,
                    marker=dict(size=10, color=NAVY, line=dict(color=FONDO, width=2)))
    fig.add_scatter(x=[x[-1]] * 3, y=[bandas[HI][-1], media[-1], bandas[LO][-1]], mode="markers+text", showlegend=False, hoverinfo="skip",
                    text=[f"  {num(bandas[HI][-1])}", f"<b>{num(media[-1])}</b>", f"  {num(bandas[LO][-1])}"], textposition="middle right", cliponaxis=False,
                    textfont=dict(color=NAVY, size=[11.5, 13, 11.5]), marker=dict(size=[0, 10, 0], color=AZUL, line=dict(color=FONDO, width=2)))
    marcas = pd.date_range(movil.index[0], x[-1], freq="6MS")
    fig.update_xaxes(tickvals=marcas, ticktext=[etiqueta_mes(t) for t in marcas], showgrid=False,
                     range=[movil.index[0], x[-1] + pd.Timedelta(days=75 if MOVIL else 50)])
    fig.update_yaxes(rangemode="tozero", nticks=6)
    estilo(fig, 400, f"{'Fallas' if col == 'fallas' else 'Horas de parada'} acumuladas en 12 meses",
           "Cada punto suma los 12 meses anteriores: quita el ruido de un mes a otro y deja ver hacia dónde va")
    fig.update_layout(hovermode="closest", legend_traceorder="reversed")
    return fig


def histograma(valores: np.ndarray, titulo: str, eje: str, suf: str = "") -> go.Figure:
    """Distribución de un total: las barras dentro del rango van en azul y las de fuera, en claro."""
    p_lo, p_med, p_hi = np.percentile(valores, [LO, 50, HI])
    conteo, bordes = np.histogram(valores, bins=40)
    centros = (bordes[:-1] + bordes[1:]) / 2
    fig = go.Figure(go.Bar(x=centros, y=conteo / conteo.sum(), width=(bordes[1] - bordes[0]) * .88, marker_cornerradius=2, showlegend=False,
                           marker_color=[AZUL if p_lo <= c <= p_hi else AZUL_CLARO for c in centros],
                           hovertemplate=f"Cerca de %{{x:,.0f}}{suf}: %{{y:.1%}} de los escenarios<extra></extra>"))
    for v, txt, anc in [(p_lo, f"P{LO}", "right"), (p_med, "Centro", "center"), (p_hi, f"P{HI}", "left")]:
        fig.add_vline(x=v, line=dict(color=NAVY, width=1.5, dash="solid" if anc == "center" else "dot"))
        fig.add_annotation(x=v, y=1, yref="paper", xanchor=anc, yanchor="bottom", showarrow=False, text=f"{txt} <b>{num(v)}{suf}</b>",
                           font=dict(color=NAVY, size=12))
    fig.update_layout(xaxis_title=eje, yaxis=dict(visible=False))
    estilo(fig, 380, titulo, f"En azul, el {confianza} % de los escenarios: de {num(p_lo)} a {num(p_hi)}{suf}", medio=True)
    fig.update_xaxes(showgrid=False)
    fig.update_layout(margin_t=fig.layout.margin.t + 24)
    return fig


def mapa_causas(df: pd.DataFrame, metrica: str, periodo: str) -> go.Figure:
    """Tipo de falla (centro) → síntoma → causa raíz. Un clic acerca una rama; otro en el centro regresa."""
    d = df[["causa", "sintoma", "detalle_causa", "duracion_h"]].copy()
    d["v"] = d["duracion_h"].fillna(0) if metrica == "horas" else 1.0
    orden = df["causa"].value_counts().index.tolist()            # el color sigue al tipo, sin importar la medida

    def principales(campo: str, por: list[str], n: int) -> pd.Series:
        rango = d.groupby([*por, campo])["v"].sum().groupby(level=list(range(len(por)))).rank(ascending=False, method="first")
        puesto = pd.MultiIndex.from_frame(d[[*por, campo]]).map(rango)
        return d[campo].where(np.asarray(puesto, dtype=float) <= n, "Otros")
    d["sintoma"] = principales("sintoma", ["causa"], 6)
    d["detalle_causa"] = principales("detalle_causa", ["causa", "sintoma"], 4)
    tono = {c: SECUENCIA[k] if k < 4 else ["#66747f", "#87939d", "#a5afb8"][min(k - 4, 2)] for k, c in enumerate(orden)}

    def aclarar(c: str, f: float) -> str:
        r = [int(c[j:j + 2], 16) for j in (1, 3, 5)]
        return "#" + "".join(f"{round(x + (247 - x) * f):02x}" for x in r)
    total_n, total_h = len(d), d["duracion_h"].sum()
    ids, etiq, padres, val, col, txt, ficha = [], [], [], [], [], [], []

    def nodo(id_, nombre, padre, g, color, claro, rotulo_padre, base_padre):
        n, h = len(g), g["duracion_h"].sum()
        ids.append(id_); etiq.append(nombre); padres.append(padre); val.append(g["v"].sum()); col.append(color); txt.append(claro)
        parte = g["v"].sum() / max(base_padre, 1e-9)
        ficha.append(f"<b>{nombre}</b><br>{num(n)} falla{'s' if n != 1 else ''} · {num(h)} h de parada<br>"
                     f"{pct(parte)} de {rotulo_padre}<br>Cada falla detiene {num(h / max(n, 1), 1)} h en promedio")
    total_v = d["v"].sum()
    unidad_t = "las horas" if metrica == "horas" else "las fallas"
    centro = f"{num(total_h)} h" if metrica == "horas" else f"{num(total_n)} fallas"
    ids.append("t"); etiq.append(centro); padres.append(""); val.append(total_v); col.append("#e3eaf1"); txt.append(NAVY)
    ficha.append(f"<b>Todas las fallas</b><br>{num(total_n)} fallas · {num(total_h)} h de parada<br>{periodo}")
    for c, gc in d.groupby("causa"):
        if gc["v"].sum() <= 0:
            continue
        nom_c = nv.tipo(c)
        nodo(c, nom_c, "t", gc, tono[c], "#ffffff", f"{unidad_t} de todos los tipos", total_v)
        for sn, gs in gc.groupby("sintoma"):
            if gs["v"].sum() <= 0:
                continue
            nom_s = nv.tipo(sn)
            nodo(f"{c}/{sn}", nom_s, c, gs, aclarar(tono[c], .45), NAVY, f"las {nom_c.lower()}", gc["v"].sum())
            for r, gr in gs.groupby("detalle_causa"):
                if gr["v"].sum() > 0:
                    nodo(f"{c}/{sn}/{r}", nv.tipo(r), f"{c}/{sn}", gr, aclarar(tono[c], .72), NAVY,
                         f"«{nom_s.lower()}» en {nom_c.lower()}", gs["v"].sum())
    fig = go.Figure(go.Sunburst(
        ids=ids, labels=etiq, parents=padres, values=val, branchvalues="total", maxdepth=3, sort=True, rotation=90,
        marker=dict(colors=col, line=dict(color=FONDO, width=1.5)), insidetextorientation="radial", textfont=dict(color=txt, size=11.5 if MOVIL else 14),
        leaf=dict(opacity=1), customdata=ficha, hovertemplate="%{customdata}<extra></extra>"))
    estilo(fig, 620, "Fallas y sus causas", "Haga clic en un tipo o síntoma para acercarlo; clic en el centro para volver. "
           "Del centro hacia afuera: tipo, síntoma y causa raíz", medio=True)
    fig.update_layout(margin=dict(b=14, l=14, r=14))
    return fig


def _f(v, dec: int = 1, suf: str = "") -> str:
    return f"{num(v, dec)}{suf}" if pd.notna(v) else "—"


def _codigo(eq: str) -> str:
    return eq.rsplit("[", 1)[-1].rstrip("] ").strip()


@st.dialog("Ficha del equipo", width="large")
def ficha_equipo(eq: str) -> None:
    fila = rq[rq["Equipo"] == eq]
    if fila.empty:
        st.info("No hay avisos de este equipo con los filtros actuales.")
        return
    f = fila.iloc[0]
    hist_eq = unidad[(unidad["equipo"] == eq) & (unidad["Proceso"] == f["Proceso"])].sort_values("inicio")
    st.markdown(f"<div class='sec' style='margin-top:0'><div class='sec-t'>{html.escape(nv.equipo(eq))}</div>"
                f"<div class='sec-s'>{html.escape(eq.replace(" [No]", ""))} · {f['Proceso']} · Tipo de falla principal: {nv.tipo(f['Causa principal']).lower()} · {num(f['Fallas 12 m'])} fallas en los últimos 12 meses</div></div>",
                unsafe_allow_html=True)
    if len(fila) > 1:
        st.caption(f"También tiene avisos en {', '.join(fila['Proceso'].iloc[1:])}. Elija esa línea arriba para verlos.")
    with st.container(key="kpis_ficha"):
        c = st.columns(4)
    c[0].metric(f"Prob. de fallar en {ventana} días", pct(f["Prob. falla"]), border=True)
    c[1].metric("Fallas en el historial", num(f["Fallas"]), border=True)
    c[2].metric("Una falla cada", _f(f["MTBF (d)"], 1, " días"), border=True)
    c[3].metric("Cada falla detiene", _f(f["MTTR (h)"], 1, " h"), border=True)
    st.markdown(
        f"Falló **{num(len(hist_eq))} veces** desde {nv.mes(hist_eq['inicio'].iloc[0])}; la última fue el "
        f"**{hist_eq['inicio'].iloc[-1]:%d/%m/%Y}** (hace {num(f['Días sin falla'])} día{'s' if round(f['Días sin falla']) != 1 else ''}). Con su ritmo de fallas, dando más "
        f"peso a lo reciente, la probabilidad de que falle en los próximos {ventana} días es **{pct(f['Prob. falla'])}**; en "
        f"promedio se esperan **{_f(f['Fallas esperadas'], 2)} fallas** y **{_f(f['Horas esperadas'], 1, ' h')}** de parada.")
    niveles = " · ".join(f"{n} {f[k].lower()}" for k, n in (("S", "seguridad"), ("Q", "calidad"), ("W", "funcionamiento"), ("D", "operación"),
                                                            ("F", "frecuencia"), ("M", "mantenibilidad")) if pd.notna(f[k]))
    if f["Regla"]:
        de = {"Ubicación": " Seguridad, calidad y funcionamiento se toman de los equipos evaluados en su ubicación técnica, porque su código no está en la matriz.",
              "Línea": " Seguridad, calidad y funcionamiento se toman de los equipos evaluados de su línea, porque ni su código ni su ubicación están en la matriz."}
        st.markdown(f"**Clase {f['Clase']}** (regla {f['Regla']}: {mf.REGLAS_ABC[f['Regla']].replace('D, F y M', 'operación, frecuencia y mantenibilidad').lower()}). Niveles: {niveles}.{de.get(f['Origen'], '')}")
    fig = go.Figure()
    principales = hist_eq["causa"].value_counts().index[:4].tolist()
    grupo = hist_eq["causa"].where(hist_eq["causa"].isin(principales), "Otros")
    for i, causa in enumerate([*principales, *(["Otros"] if (grupo == "Otros").any() else [])]):
        g = hist_eq[grupo == causa]
        fig.add_scatter(x=g["inicio"], y=g["duracion_h"], mode="markers", name=nv.tipo(causa),
                        marker=dict(size=10, color=SECUENCIA[i] if i < 4 else GRIS, opacity=.85, line=dict(color="white", width=1)),
                        customdata=np.stack([g["sintoma"].map(nv.tipo), g["detalle_causa"].map(nv.tipo)], axis=-1),
                        hovertemplate="%{x|%d/%m/%Y} · %{y:.1f} h<br>%{customdata[0]}<br>%{customdata[1]}<extra></extra>")
    dur = hist_eq["duracion_h"]
    if dur.max() > 30 * max(dur.median(), 0.1):
        fig.update_yaxes(type="log", dtick=1)
    fig.update_layout(yaxis_title="Horas de parada", hovermode="closest")
    st.plotly_chart(estilo(fig, 370, "Historia de fallas", "Cada punto es una falla: cuándo ocurrió y cuántas horas detuvo la línea"),
                    width="stretch", theme=None, config=CONFIG_GRAF)
    if costos_abc:
        c_eq = costos_abc[3][costos_abc[3]["codigo"] == _codigo(eq)]
        if len(c_eq):
            n_c, v_c = int(c_eq["Avisos con costo"].iloc[0]), c_eq["Costo total"].iloc[0]
            st.markdown(f"**Costos del archivo cargado:** {num(v_c)} COP en {num(n_c)} aviso{'s' if n_c != 1 else ''}, {num(v_c / n_c)} COP por aviso.")
    ult = hist_eq.iloc[::-1][["inicio", "duracion_h", "descripcion", "causa", "sintoma", "detalle_causa", "zona", "aviso"]]
    ult.columns = ["Fecha", "Horas", "Qué se reportó", "Tipo de falla", "Síntoma", "Causa raíz", "Zona", "Aviso"]
    for col in ("Tipo de falla", "Síntoma", "Causa raíz", "Zona"):
        ult[col] = ult[col].map(nv.tipo)
    st.dataframe(ult, hide_index=True, width="stretch", height=min(36 * (len(ult) + 1) + 2, 330), column_config={
        "Fecha": st.column_config.DatetimeColumn(format="DD/MM/YYYY HH:mm"),
        "Horas": st.column_config.NumberColumn(format="localized")})
    st.caption(f"{num(len(ult))} aviso{'s' if len(ult) != 1 else ''} del equipo, del más reciente al más antiguo.")


# ── Cuadrantes: paradas y horas de cada equipo ─────────────────────────────

COLOR_CUAD = dict(zip(mf.CUADRANTES, (AZUL, AMBAR, TEAL, "#9aa9b8")))


def _corto(t: str, largo: int) -> str:
    return t if len(t) <= largo else t[:largo - 1].rstrip() + "…"


def _codigo_equipo(nombre: str) -> str:
    """Código SAP que va entre corchetes al final del nombre; vacío si el aviso no lo trae."""
    m = re.search(r"\[([^\]]+)\]\s*$", nombre)
    return m.group(1) if m and m.group(1) not in ("No", "s/c") else ""


def _rotulos(px: np.ndarray, py: np.ndarray, nombres: list[str], radio: float, letra: float, ancho: float, alto: float,
             tope: int, orden: np.ndarray, raya_x: float, raya_y: float, segundas: list[list[str]] | None = None,
             reservado: tuple = ()) -> list[tuple[int, str, str, float]]:
    """Elige qué puntos llevan nombre y a qué lado, sin que un texto pise otro texto, otro punto ni las líneas de promedio.

    Coordenadas en píxeles; `orden` son los puntos candidatos, del más al menos importante. `segundas`: opciones de segundo
    renglón, de la más larga a la más corta; se omite si ninguna cabe. `reservado`: cajas ya escritas. Devuelve (punto, lado, segundo
    renglón, corrimiento horizontal en píxeles para no salirse del gráfico).
    """
    ocupado: list[tuple[float, float, float, float]] = list(reservado)
    salida = []
    for i in orden:
        for seg, lado in ((c, l_) for c in [*dict.fromkeys(filter(None, segundas[i] if segundas else [])), ""] for l_ in ("derecha", "izquierda", "arriba", "abajo")):
            w = max(len(nombres[i]), .9 * len(seg)) * letra * .57 + 4
            h = letra * (2.75 if seg else 1.35)
            x0 = {"derecha": px[i] + radio + 3, "izquierda": px[i] - radio - 3 - w}.get(lado, min(max(px[i] - w / 2, 2), ancho - 2 - w))
            y0 = {"arriba": py[i] + radio + 2, "abajo": py[i] - radio - 2 - h}.get(lado, py[i] - h / 2)
            caja = (x0, y0, x0 + w, y0 + h)
            if x0 < 2 or caja[2] > ancho - 2 or y0 < 2 or caja[3] > alto - 2:
                continue
            if x0 < raya_x < caja[2] or y0 < raya_y < caja[3]:
                continue
            if any(caja[0] < c[2] and c[0] < caja[2] and caja[1] < c[3] and c[1] < caja[3] for c in ocupado):
                continue
            dentro = (px > x0 - radio) & (px < caja[2] + radio) & (py > y0 - radio * .8) & (py < caja[3] + radio * .8)
            dentro[i] = False
            if dentro.any():
                continue
            ocupado.append(caja)
            salida.append((i, lado, seg, x0 + w / 2 - px[i] if lado in ("arriba", "abajo") else 0))
            break
        if len(salida) >= tope:
            break
    return salida


def _lados(puntos: list[tuple[float, float, float]], anchos: list[float], alto_t: float, ancho: float, alto: float,
           raya_x: float, raya_y: float) -> list[str]:
    """Lado del rótulo de cada burbuja (x, y, radio en píxeles) con el menor número de choques entre rótulos, burbujas, línea y bordes."""
    opciones = ("derecha", "izquierda", "abajo", "arriba")

    def caja(i: int, lado: str) -> tuple[float, float, float, float]:
        x, y, r = puntos[i]
        x0 = {"derecha": x + r, "izquierda": x - r - anchos[i]}.get(lado, x - anchos[i] / 2)
        y0 = {"arriba": y + r, "abajo": y - r - alto_t}.get(lado, y - alto_t / 2)
        return x0, y0, x0 + anchos[i], y0 + alto_t

    def comun(a, b) -> float:
        return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))

    def costo(i: int, lado: str, elegido: list[str]) -> float:
        c = caja(i, lado)
        fuera = max(0, -c[0]) + max(0, c[2] - ancho) + max(0, 16 - c[1]) + max(0, c[3] - alto + 16)
        otros = sum(comun(c, caja(k, elegido[k])) + comun(c, (x - r, y - r, x + r, y + r))
                    for k, (x, y, r) in enumerate(puntos) if k != i)
        return 60 * fuera + 5 * otros + 150 * (c[0] < raya_x < c[2]) + 150 * (c[1] < raya_y < c[3]) + opciones.index(lado)

    soluciones = []
    for inicial_ in opciones:                       # varios puntos de partida: evita quedarse en un acomodo a medias
        elegido = [inicial_] * len(puntos)
        for _ in range(4):
            for i in range(len(puntos)):
                elegido[i] = min(opciones, key=lambda lado: costo(i, lado, elegido))
        soluciones.append((sum(costo(i, l_, elegido) for i, l_ in enumerate(elegido)), elegido))
    return min(soluciones, key=lambda r: r[0])[1]


def grafico_cuadrantes(t: pd.DataFrame, mp: float, mh: float, titulo: str, sub: str, rotulo, por: str) -> go.Figure:
    """Cada punto es una causa, un tipo de falla o un equipo: paradas (horizontal) y horas (vertical), en escala logarítmica con cifras reales en los ejes."""
    alto = 560 if MOVIL else 700
    ancho_px, alto_px = (300, 370) if MOVIL else (940, 575)
    radio, letra = (4.5, 9.5) if MOVIL else (6.5, 11.5)
    piso = max(min(t.loc[t["Horas"] > 0, "Horas"].min() if (t["Horas"] > 0).any() else .1, mh / 3), .05)
    ly = np.log10(t["Horas"].clip(lower=piso).to_numpy(float))
    lx = np.log10(t["Paradas"].to_numpy(float))
    cx, cy = np.log10(mp), np.log10(max(mh, piso))
    x0, x1 = min(lx.min(), cx) - .12, max(lx.max(), cx, np.log10(3)) + .14
    y0, y1 = min(ly.min(), cy), max(ly.max(), cy)
    y0, y1 = y0 - .13 * (y1 - y0 + .3), y1 + .16 * (y1 - y0 + .3)
    # Varios comparten el mismo número de paradas: se separan un poco de lado para que se vean todos.
    paso = 2 * radio * (x1 - x0) / ancho_px
    x = lx.copy()
    for v in np.unique(lx):
        idx = np.flatnonzero(lx == v)
        siguiente = np.log10(10 ** v + 1) - v
        libre = min(.42 * siguiente, .8 * abs(v - cx) if abs(v - cx) > 1e-9 else .42 * siguiente, 5 * paso)
        puestos: list[tuple[float, float]] = []
        for k in idx[np.argsort(-ly[idx])]:
            for d in sorted(np.linspace(-libre, libre, 11), key=abs):
                if all(np.hypot((d - a) / (x1 - x0) * ancho_px, (ly[k] - b) / (y1 - y0) * alto_px) >= 1.7 * radio for a, b in puestos):
                    break
            puestos.append((d, ly[k]))
            x[k] = v + d
    def linea(e: str, n: int, h: float) -> str:
        c = _codigo_equipo(e)
        return f"<br>  {_corto(nv.equipo(e), 40)}{f' [{c}]' if c else ''}: {f'{num(h, 1)} h' if h > 0 else 'sin horas registradas'}, {num(n)} parada{'s' if n != 1 else ''}"

    if por == "equipo":
        detalle = [_codigo_equipo(n) or "Sin código en SAP" for n in t["Nombre"]]
        segundas = [[_codigo_equipo(n)] for n in t["Nombre"]]
    else:
        detalle = [("Equipos con más horas:" + "".join(linea(*x) for x in p) if p else "")
                   + (("<br>" if p else "") + "Sin equipo identificado en el aviso:" + linea("Toda la línea", *s) if s[0] else "")
                   for p, s in zip(t["Principales"], t["Sin equipo"])]
        segundas = []
        for p in t["Principales"]:
            if not p or p[0][2] <= 0:                                           # sin equipo o sin horas: no hay «el de más horas»
                segundas.append([])
                continue
            n_, c_ = nv.equipo(p[0][0]), _codigo_equipo(p[0][0])
            c_ = c_ if len(c_) <= 10 else ""                                    # las rutas largas de SAP solo salen al pasar el cursor y en la tabla
            segundas.append([f"{_corto(n_, k)} {c_}".strip() for k in (30, 18)] + [c_ or _corto(n_, 12)])
    fig = go.Figure(go.Scatter(
        x=10 ** x, y=10 ** ly, mode="markers", showlegend=False, cliponaxis=False,
        marker=dict(size=2 * radio, color=[COLOR_CUAD[q] for q in t["Cuadrante"]], opacity=.9, line=dict(color=FONDO, width=1.5)),
        customdata=np.stack([t["Nombre"].map(rotulo), t["Paradas"], t["Horas"], t["Horas por parada"], t["Cuadrante"],
                             t["Tipo"].map(nv.tipo), t["Equipos"], detalle], axis=-1),
        hovertemplate="<b>%{customdata[0]}</b><br>Paradas: %{customdata[1]:,.0f}<br>Horas de parada: %{customdata[2]:,.1f}"
                      "<br>Horas por parada: %{customdata[3]:,.1f}<br>Tipo de falla más frecuente: %{customdata[5]}"
                      + ("<br>Código: %{customdata[7]}" if por == "equipo" else "<br>Equipos: %{customdata[6]:,.0f}<br>%{customdata[7]}")
                      + "<br>%{customdata[4]}<extra></extra>"))
    fig.add_shape(type="rect", xref="paper", yref="paper", x0=(cx - x0) / (x1 - x0), x1=1, y0=(cy - y0) / (y1 - y0), y1=1,
                  fillcolor=rgba(AZUL, .07), line_width=0, layer="below")
    raya = dict(color="#8fa0b1", dash="6px,4px", width=1.2)
    fig.add_vline(x=mp, line=raya, layer="below"); fig.add_hline(y=max(mh, piso), line=raya, layer="below")
    for q, (px_, py_) in zip(mf.CUADRANTES, ((1, 1), (0, 1), (1, 0), (0, 0))):
        fig.add_annotation(xref="paper", yref="paper", x=px_, y=py_, xanchor="right" if px_ else "left", yanchor="top" if py_ else "bottom",
                           text=q.replace(" y ", "<br>y ").replace(", ", ",<br>") if MOVIL else q, align="right" if px_ else "left",
                           showarrow=False, font=dict(color="#556b82", size=9.5 if MOVIL else 12))
    fig.add_annotation(xref="x", yref="paper", x=cx, y=1, yanchor="bottom", text=f"Promedio: {nv.promedio(mp)}", showarrow=False,
                       font=dict(color="#556b82", size=9.5 if MOVIL else 11.5))
    en_px = (x - x0) / (x1 - x0) * ancho_px, (ly - y0) / (y1 - y0) * alto_px
    rx, ry, lt = (cx - x0) / (x1 - x0) * ancho_px, (cy - y0) / (y1 - y0) * alto_px, 9.5 if MOVIL else 12
    # El rótulo del promedio de horas va en el primer extremo de la línea que no tenga puntos.
    def libre_(der: bool, sobre: bool) -> bool:
        cerca_x = en_px[0] > ancho_px - 9 * lt - radio if der else en_px[0] < 9 * lt + radio
        return not (cerca_x & (en_px[1] > ry - radio - (0 if sobre else 1.5 * lt)) & (en_px[1] < ry + radio + (1.5 * lt if sobre else 0))).any()
    derecha, encima = next((o for o in ((True, True), (False, True), (True, False), (False, False)) if libre_(*o)), (True, True))
    fig.add_annotation(xref="paper", yref="y", x=int(derecha), y=cy, xanchor="right" if derecha else "left", yanchor="bottom" if encima else "top", text=f"Promedio: {nv.promedio(mh)} h",
                       showarrow=False, font=dict(color="#556b82", size=9.5 if MOVIL else 11.5))
    cortos = [n if len(n) <= (20 if MOVIL else 34) else n[:19 if MOVIL else 33].rstrip() + "…" for n in t["Nombre"].map(rotulo)]
    # Se nombran los puntos por encima de algún promedio; los demás solo si son pocos en total.
    rango = t["Cuadrante"].map({q: k for k, q in enumerate(mf.CUADRANTES)}).to_numpy()
    orden = np.lexsort((-ly, rango))
    orden = orden if len(t) <= 12 else orden[rango[orden] < 3]
    esquina = lt * (13 if MOVIL else 17)
    x_prom = ancho_px - lt * 9 if derecha else 0
    reservado = ((x_prom, ry if encima else ry - 1.5 * lt, x_prom + lt * 9, ry + 1.5 * lt if encima else ry), (0, 0, esquina, lt * (2.8 if MOVIL else 1.6)), (ancho_px - esquina, 0, ancho_px, lt * (2.8 if MOVIL else 1.6)))
    for i, lado, seg, dx in _rotulos(*en_px, cortos, radio, letra, ancho_px, alto_px - (30 if MOVIL else 22), 6 if MOVIL else 16, orden,
                                 rx, ry, None if MOVIL else segundas, reservado):
        fig.add_annotation(x=x[i], y=ly[i], text=cortos[i] + (f"<br><span style='font-size:{.9 * letra:.1f}px;color:#556b82'>{seg}</span>" if seg else ""), showarrow=False,
                           align={"derecha": "left", "izquierda": "right"}.get(lado, "center"), font=dict(color=NAVY, size=letra),
                           xanchor={"derecha": "left", "izquierda": "right"}.get(lado, "center"),
                           yanchor={"arriba": "bottom", "abajo": "top"}.get(lado, "middle"),
                           xshift={"derecha": radio, "izquierda": -radio}.get(lado, dx), yshift={"arriba": radio, "abajo": -radio}.get(lado, 0))
    marcas = [v for v in ((1, 2, 3, 4, 5, 6, 8, 10) if t['Paradas'].max() <= 10 else (1, 2, 3, 5, 10, 20, 50, 100, 200, 500)) if x0 <= np.log10(v) <= x1]
    marcas_y = [v for v in (.1, .2, .5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000) if y0 <= np.log10(v) <= y1]
    if len(marcas_y) > 8:
        marcas_y = [v for v in marcas_y if round(np.log10(v), 6) % 1 == 0]
    fig = estilo(fig, alto, titulo, sub + (". Toque un punto para ver sus cifras y otra vez para abrir el detalle" if MOVIL else ". Clic en un punto para abrir el detalle"))
    fig.update_layout(hovermode="closest", margin_t=fig.layout.margin.t + 18)
    fig.update_xaxes(type="log", range=[x0, x1], tickvals=marcas, ticktext=[num(v) for v in marcas], showgrid=False, title="Número de paradas")
    fig.update_yaxes(type="log", range=[y0, y1], tickvals=marcas_y, ticktext=[num(v, 1 if v < 1 else 0) for v in marcas_y], title="Horas de parada")
    return fig


COLOR_ABC = {"A": NAVY, "B": AZUL, "C": "#8fb8e6"}

# Qué representa cada punto: columna → (opción del selector, (singular, plural, artículo), cómo se escribe el nombre)
VISTAS_CUAD = {
    "detalle_causa": ("Causa", ("causa", "causas", "Las"), nv.tipo),
    "causa": ("Tipo de falla", ("tipo de falla", "tipos de falla", "Los"), nv.tipo),
    "equipo": ("Equipo", ("equipo", "equipos", "Los"), nv.equipo),
}


def cuadrantes_linea() -> None:
    """Paradas, horas y cuadrante de cada causa (o tipo de falla, o equipo) de la línea elegida, con los filtros de la barra lateral."""
    seccion(f"{proceso}: causas, paradas y horas", "Datos reales de los avisos de SAP, con los filtros elegidos en la barra lateral")
    a, b = st.columns([1, 1.6])
    por = a.segmented_control("Ver por", list(VISTAS_CUAD), key=inicial("por_cuad", "detalle_causa"), **UNO,
                              format_func=lambda c: VISTAS_CUAD[c][0]) or "detalle_causa"
    per = b.segmented_control("Período", ["12m", "todo"], key=inicial("per_cuad", "12m"), **UNO,
                              format_func={"12m": "Últimos 12 meses", "todo": "Todo el historial"}.get) or "12m"
    opcion, grupo, rotulo = VISTAS_CUAD[por]
    uno, varios, articulo = grupo
    dias = 365 if per == "12m" else None
    t, mp, mh = mf.cuadrantes(unidad, CORTE, por, dias, ref_equipos if por == "equipo" else ref_causas)
    if t.empty:
        st.info("No hay paradas en este período con los filtros elegidos. Pruebe con todo el historial.")
        return
    referencia = ("los equipos elegidos" if equipos and por != "equipo" else
                  "la línea con los tipos de falla elegidos" if causas and por == "equipo" else "toda la línea")
    aparte = ""
    if por == "equipo":
        x = unidad[unidad["equipo"] == mf.SIN_EQUIPO]
        x = x[(CORTE - x["inicio"]) <= pd.Timedelta(days=365)] if dias else x
        if len(x):
            aparte = f" Aparte hay {num(len(x))} parada{'s' if len(x) != 1 else ''} ({num(x['duracion_h'].clip(lower=0).sum(), 1)} h) a nombre de toda la línea, sin equipo identificado."
    conclusion("info", nv.lectura_cuadrantes(
        t, mp, mh, proceso if not (causas or equipos) else f"la selección de {proceso}",
        "En los últimos 12 meses" if per == "12m" else f"Desde {nv.mes(inicio_obs)}", mf.CUADRANTES[0], grupo, rotulo, referencia) + aparte)
    comparable = t["Cuadrante"].iat[0] != mf.SIN_COMPARACION
    if comparable:
        _dibujar_cuadrantes(t, mp, mh, por)
    _tabla_cuadrantes(t, mp, mh, por, referencia, comparable)


def _dibujar_cuadrantes(t: pd.DataFrame, mp: float, mh: float, por: str) -> None:
    (uno, varios, articulo), rotulo = VISTAS_CUAD[por][1:]
    tot_p, tot_hr = t["Paradas"].sum(), max(t["Horas"].sum(), 1e-9)
    tarjetas = ""
    for q in mf.CUADRANTES:
        g = t[t["Cuadrante"] == q]
        tarjetas += (f"<div><div class='q'><i style='background:{COLOR_CUAD[q]}'></i>{q}</div>"
                     f"<div class='v'>{num(len(g))} {uno if len(g) == 1 else varios}</div>"
                     f"<div class='d'>{num(g['Paradas'].sum())} parada{'s' if g['Paradas'].sum() != 1 else ''} ({pct(g['Paradas'].sum() / tot_p)})</div>"
                     f"<div class='d'>{num(g['Horas'].sum(), 1)} h ({pct(g['Horas'].sum() / tot_hr)})</div></div>")
    st.markdown(f"<div class='cuad'>{tarjetas}</div>", unsafe_allow_html=True)
    st.session_state["_cuad_puntos"] = t["Nombre"].tolist()
    un = "una" if articulo == "Las" else "un"
    grafico(grafico_cuadrantes(t, mp, mh, f"Frecuencia y horas de parada por {uno}",
                               f"Cada punto es {un} {uno}. Más a la derecha, más paradas; más arriba, más horas"
                               + ("" if MOVIL else ". Bajo el nombre, su código" if por == "equipo" else ". Bajo el nombre, el equipo con más horas o su código; los que no caben aparecen al pasar el cursor"), rotulo, por),
            key=f"cuadrante_{por}", on_select=partial(_desde_cuadrante, por), selection_mode="points")


def _principal(p: list, horas: float) -> str:
    """El equipo con más horas de una causa: código, horas y su parte del total."""
    if not p:
        return "Sin equipo identificado"
    e, n, h = p[0]
    c = _codigo_equipo(e)
    return f"{nv.equipo(e)} · " + (f"{num(h, 1)} h ({pct(h / horas)})" if h > 0 else "sin horas registradas") + (f" · {c}" if c else "")


def _tabla_cuadrantes(t: pd.DataFrame, mp: float, mh: float, por: str, referencia: str, comparable: bool) -> None:
    opcion, (uno, varios, articulo), rotulo = VISTAS_CUAD[por]
    ver = st.pills("Cuadrante", mf.CUADRANTES, key=inicial("ver_cuad", None), label_visibility="collapsed") if comparable else None
    v = t[t["Cuadrante"] == ver] if ver else t
    st.session_state["_cuad_tabla"] = v["Nombre"].tolist()
    if por == "equipo":
        v = v.assign(Principal=[_codigo_equipo(e) or "Sin código" for e in v["Nombre"]])
    else:
        v = v.assign(Principal=[_principal(p, h) for p, h in zip(v["Principales"], v["Horas"])])
    v = v.assign(Nombre=v["Nombre"].map(rotulo), Tipo=v["Tipo"].map(nv.tipo))
    orden = ["Nombre", "Horas", "Principal", "Paradas"] if MOVIL else ["Nombre", "Principal", "Paradas", "Horas"] if por == "equipo" else ["Nombre", "Paradas", "Horas", "Principal"]
    v = v[[*orden, "Horas por parada", *(["Cuadrante"] if comparable else []),
           *(["Tipo"] if por != "causa" else []), *(["Equipos"] if por != "equipo" else []), "Última parada"]].round({"Horas": 1, "Horas por parada": 1})
    st.dataframe(v, hide_index=True, width="stretch", height=min(36 * (len(v) + 1) + 2, 398), key=f"tabla_cuad_{por}",
                 on_select=partial(_desde_tabla_cuadrante, por), selection_mode="single-row", column_config={
        "Nombre": st.column_config.TextColumn(opcion, **({"width": 118} if MOVIL else {})),
        "Paradas": st.column_config.NumberColumn(format="%.0f"),
        "Horas": st.column_config.NumberColumn("Horas" if MOVIL else "Horas de parada", format="localized"),
        "Horas por parada": st.column_config.NumberColumn(format="localized"),
        "Tipo": st.column_config.TextColumn("Tipo de falla más frecuente"),
        "Principal": st.column_config.TextColumn("Código SAP" if por == "equipo" else "Equipo con más horas", width=(110 if MOVIL else 160) if por == "equipo" else 210 if MOVIL else 400),
        "Equipos": st.column_config.NumberColumn("Equipos con esta falla", format="%.0f"),
        "Última parada": st.column_config.DatetimeColumn(format="DD/MM/YYYY")})
    cero = int((t["Horas"] <= 0).sum())
    como_leer(
        "- **Paradas**: avisos de falla en el período. **Horas**: suma de lo que duraron.\n"
        + ("- **Causa**: la causa raíz escrita en el aviso de SAP, tal como se registró.\n" if por == "detalle_causa" else "")
        + ("- **Equipo con más horas**: el que más tiempo detuvo la línea por esa causa y qué parte del total le corresponde. Los avisos hechos a nombre de toda la línea "
           "cuentan en las paradas y las horas, pero no dicen qué equipo falló.\n" if por != "equipo" else
           "- **Avisos a nombre de toda la línea**: no aparecen aquí porque no dicen qué equipo falló.\n")
        + ("" if not comparable else f"- **Cuadrantes**: las líneas punteadas son el promedio por {uno} de {referencia}: {nv.promedio(mp)} paradas y {nv.promedio(mh)} horas. "
        f"Solo cuentan {articulo.lower()} que tienen al menos una parada en el período.\n"
        "- **Escala**: los ejes avanzan por multiplicación (1, 10, 100) para que se distingan tanto los valores pequeños como los grandes. "
        "Los puntos con el mismo número de paradas se dibujan ligeramente separados; la cifra exacta aparece al tocar el punto y en la tabla.")
        + (f"\n- **Sin horas**: {cero} {uno if cero == 1 else varios} sin duración registrada figura{'n' if cero != 1 else ''} con 0 horas." if cero else ""))


@st.dialog("Detalle de las paradas", width="large")
def ficha_causa(por: str, valor: str) -> None:
    """Las paradas de una causa o tipo de falla en el período elegido en los cuadrantes."""
    doce = st.session_state.get("per_cuad") != "todo"
    u = unidad[unidad[por] == valor]
    u = u[(CORTE - u["inicio"]) <= pd.Timedelta(days=365)] if doce else u
    if u.empty:
        st.info("No hay paradas de esta causa con los filtros actuales.")
        return
    t, mp, mh = mf.cuadrantes(u, CORTE, por, 365 if doce else None, ref_causas)
    f, uno = t.iloc[0], VISTAS_CUAD[por][1][0]
    st.markdown(f"<div class='sec' style='margin-top:0'><div class='sec-t'>{html.escape(nv.tipo(valor))}</div>"
                f"<div class='sec-s'>{proceso} · {'últimos 12 meses' if doce else 'todo el historial'} "
                + (f" · Cuadrante: {f['Cuadrante'].lower()} (promedio por {uno}: {nv.promedio(mp)} paradas y {nv.promedio(mh)} h)" if f["Cuadrante"] != mf.SIN_COMPARACION else "")
                + "</div></div>", unsafe_allow_html=True)
    with st.container(key="kpis_ficha"):
        c = st.columns(4)
    c[0].metric("Paradas", num(f["Paradas"]), border=True)
    c[1].metric("Horas de parada", f"{num(f['Horas'], 1)} h", border=True)
    c[2].metric("Horas por parada", f"{num(f['Horas por parada'], 1)} h", border=True)
    c[3].metric("Equipos", num(f["Equipos"]), border=True)
    eq = u.groupby("equipo")["duracion_h"].agg(["size", "sum"]).sort_values(["sum", "size"]).tail(8)
    fig = go.Figure(go.Bar(
        y=[_partir(nv.equipo(e), 24) if MOVIL else nv.equipo(e)[:44] for e in eq.index], x=eq["sum"], orientation="h", marker_color=AZUL, marker_cornerradius=4, width=.6,
        text=[f"{num(h, 1)} h · {num(n)} parada{'s' if n != 1 else ''}" for n, h in zip(eq["size"], eq["sum"])], textposition="outside", cliponaxis=False,
        textfont=dict(color=NAVY), hovertemplate="%{y}: %{text}<extra></extra>"))
    fig = barras_h(estilo(fig, 110 + 34 * len(eq), "Equipos con más horas por " + ("esta causa" if por == "detalle_causa" else "este tipo de falla")))
    fig.update_xaxes(range=[0, max(eq["sum"].max(), .1) * (1.7 if MOVIL else 1.3)])
    grafico(fig)
    st.markdown("**Paradas registradas**")
    otra = "detalle_causa" if por == "causa" else "causa"
    lista = u.sort_values("inicio", ascending=False)[["inicio", "duracion_h", "equipo", "descripcion", "sintoma", otra]]
    lista = lista.assign(equipo=lista["equipo"].map(nv.legible), sintoma=lista["sintoma"].map(nv.tipo), **{otra: lista[otra].map(nv.tipo)})
    st.dataframe(lista, hide_index=True, width="stretch", height=min(36 * (len(lista) + 1) + 2, 330), column_config={
        "inicio": st.column_config.DatetimeColumn("Fecha", format="DD/MM/YYYY HH:mm"),
        "duracion_h": st.column_config.NumberColumn("Horas", format="localized"), "equipo": "Equipo", "descripcion": "Qué se reportó", "sintoma": "Síntoma",
        otra: "Causa" if por == "causa" else "Tipo de falla"})


# ── Pestañas (solo se calcula y dibuja la que está abierta) ────────────────

alcance = abs(hash((HUELLA[:16], proceso, tuple(causas), tuple(equipos), horizonte, str(desde), base_ritmo))) % 10**8

# Los valores escritos en una pestaña se conservan aunque esa pestaña no esté abierta.
PERSISTENTES = ("meta_mes_", "presupuesto_", "meta_total_", "plan_", "umbral_", "mes_exp_", "secciones_pdf",
                "autor_pdf", "notas_pdf", "formato_inf", "per_causas", "pri_dias", "prob_dias", "alerta_", "crit_", "per_avisos", "buscar_aviso", "per_cuad", "por_cuad", "ver_cuad", "ver_clase", "medir", "ver_val", "ver_pron")
for clave in list(st.session_state):
    if str(clave).startswith(PERSISTENTES):
        st.session_state[clave] = st.session_state[clave]


def inicial(clave: str, valor) -> str:
    st.session_state.setdefault(clave, valor)
    return clave


K_MES = inicial(f"meta_mes_{alcance}", int(np.ceil(np.percentile(sim.fallas, 50))))
K_HORAS = inicial(f"presupuesto_{alcance}", int(np.round(np.percentile(tot_h, 50), -1)))
K_TOTAL = inicial(f"meta_total_{alcance}", int(np.round(np.percentile(tot_f, 50))))
meta_mes, presupuesto, meta_total = (int(st.session_state[c]) for c in (K_MES, K_HORAS, K_TOTAL))

top = mf.con_equipo(rq).sort_values("Horas parada", ascending=False)
acum = top["Horas parada"].cumsum() / max(top["Horas parada"].sum(), 1e-9)
n80 = int((acum < 0.8).sum() + 1)
base_lineas = datos[datos["inicio"] >= pd.Timestamp(desde)]


def base_alertas() -> pd.DataFrame:
    """Avisos de la línea elegida, sin los filtros de tipo de falla ni de equipo."""
    return base_lineas if proceso == PLANTA else base_lineas[base_lineas["Proceso"] == proceso]


def contexto_informe(autor: str = "", notas: str = "") -> dict:
    """Todo lo que necesitan los informes (PDF y PowerPoint) para la selección actual."""
    comp = comparar(base_lineas, CORTE, cfg, INICIOS, LO, HI)
    try:
        vc = validar(unidad, CORTE, cfg, inicio_obs, INICIOS)
    except ValueError:
        vc = None
    cambios = mf.cambios_equipos(unidad, CORTE, inicio_obs=inicio_obs)
    return dict(
        an=an, sim=sim, lo=LO, hi=HI, confianza=confianza, horizonte=horizonte, n_sim=n_sim, corte=CORTE,
        nombre=nombre, metodo=mf.METODOS[metodo], tono=tono, etiqueta=etiqueta, resumen=texto, bloques=res["bloques"], periodo=PERIODO,
        base=mf.BASES[base_ritmo], incertidumbre=incertidumbre, pct_parada=pct_parada,
        autor=autor, notas=notas, rq=rq, ventana=ventana, unidad=unidad, vc=vc, comp=comp, cambios=cambios,
        metas=dict(meta_mes=meta_mes, presupuesto=presupuesto, meta_total=meta_total),
        lectura_fallas=nv.lectura_trayectorias(sim.meses, sim.fallas, an.mensual, LO, HI, confianza, "fallas",
                                               n_sim, min(120, n_sim), an.mes_en_curso),
        lectura_horas=nv.lectura_trayectorias(sim.meses, sim.horas, an.mensual.rename(columns={"horas": "h"}),
                                              LO, HI, confianza, "h", n_sim, 120, an.mes_en_curso, resumida=True),
        lectura_equipos=nv.lectura_equipos(rq, ventana, n80, u12["fallas"] / u12["dias"]) + "\n\n" + nv.lectura_cambios(cambios),
        lectura_causas=nv.lectura_causas(unidad, unidad, f"el historial desde {nv.mes(an.desde)}"),
        lectura_metas=nv.lectura_escenarios(sim.fallas, meta_mes, tot_h, presupuesto, tot_f, meta_total, horizonte),
        lectura_validacion=nv.lectura_validacion(vc) if vc is not None else None,
        lectura_comparativo=nv.lectura_comparativo(comp),
    )


ARCHIVO = f"{proceso.replace(' ', '_')}_{CORTE:%Y%m%d}"
MIME_PPT = "application/vnd.openxmlformats-officedocument.presentationml.presentation"

t_pron, t_alerta, t_prior, t_prob, t_crit, t_equipos, t_causas, t_avisos, t_metas, t_lineas, t_val, t_inf = st.tabs(
    ["Pronóstico", "Alertas", "Prioridades", "Fallas probables", "Criticidad", "Equipos", "Causas", "Avisos", "Metas y plan", "Líneas", "Validación", "Informe y método"],
    key="pestana", on_change="rerun")

# 1. Pronóstico
if t_pron.open:
    with t_pron:
        ver = st.segmented_control("Ver en", ["fallas", "horas"], key=inicial("ver_pron", "fallas"), **UNO, label_visibility="collapsed",
                                   format_func={"fallas": "Número de fallas", "horas": "Horas de parada"}.get) or "fallas"
        en_h = ver == "horas"
        matriz, unid = (sim.horas, "h") if en_h else (sim.fallas, "fallas")
        seccion("Escenarios de horas de parada por mes" if en_h else "Escenarios de fallas por mes",
                f"{num(min(N_LINEAS, n_sim))} de {num(n_sim)} futuros simulados")
        leyenda_trayectorias()
        grafico(trayectorias(ver, matriz, None, unid))
        conclusion("info", nv.lectura_trayectorias(
            sim.meses, matriz, an.mensual.rename(columns={"horas": "h"}) if en_h else an.mensual, LO, HI, confianza,
            unid, n_sim, min(N_LINEAS, n_sim), an.mes_en_curso))
        if len(an.mensual) > 24:
            grafico(evolucion(ver, matriz, unid))

        with st.container(border=True, key="explorar"):
            seccion("Explorar un mes", "Elija un mes y un número de fallas para ver qué tan probable es superarlo")
            x1, x2 = st.columns([1, 1.7], gap="large")
            mes_i = x1.select_slider("Mes", options=list(range(len(sim.meses))), key=inicial(f"mes_exp_{alcance}", 0),
                                     format_func=lambda i: nv.mes(sim.meses[i]).capitalize())
            col_mes = sim.fallas[:, mes_i].astype(int)
            tope = max(int(np.percentile(sim.fallas, 99.8)), 1)          # mismo eje para todos los meses
            k_umbral = inicial(f"umbral_{alcance}", int(np.median(sim.fallas)))
            st.session_state[k_umbral] = min(st.session_state[k_umbral], tope)      # el tope baja si cambian los ajustes
            umbral = x1.slider("Número de fallas", 0, tope, key=k_umbral)
            p_mas = (col_mes > umbral).mean()
            cuentas = np.bincount(np.minimum(col_mes, tope), minlength=tope + 1)
            prob_k = cuentas / cuentas.sum()
            x1.metric(f"Probabilidad de más de {umbral} fallas", pct(p_mas),
                      f"Rango {confianza} % del mes: {num(np.percentile(col_mes, LO))} a {num(np.percentile(col_mes, HI))}", **neutro)
            k_vals = np.arange(tope + 1)
            fig = go.Figure(go.Bar(x=k_vals, y=prob_k, marker_color=[AZUL if v > umbral else AZUL_CLARO for v in k_vals],
                                   marker_cornerradius=3, hovertemplate="%{x} fallas: %{y:.1%} de los escenarios<extra></extra>"))
            fig.update_layout(bargap=.14, showlegend=False, xaxis_title="Fallas en el mes",
                              yaxis=dict(title="Probabilidad", tickformat=".0%"))
            fig = estilo(fig, 350, nv.mes(sim.meses[mes_i]).capitalize(), f"En azul, los escenarios con más de {umbral} fallas: {pct(p_mas)}", medio=True)
            fig.update_xaxes(showgrid=False)
            grafico(fig, x2)
        with st.expander("Ver la tabla mes a mes", icon=":material/table:"):
            tabla = sim.tabla(LO, HI)
            tabla.columns = ["Mes", f"Fallas P{LO}", "Fallas central (P50)", "Fallas promedio", f"Fallas P{HI}",
                             "Probabilidad de al menos 1 falla", f"Horas P{LO}", "Horas central (P50)", "Horas promedio", f"Horas P{HI}"]
            tabla["Probabilidad de al menos 1 falla"] *= 100
            st.dataframe(tabla.round(1), hide_index=True, width="stretch", column_config={
                "Probabilidad de al menos 1 falla": st.column_config.ProgressColumn(format="%.0f %%", min_value=0, max_value=100),
                **{c: st.column_config.NumberColumn(format="localized") for c in tabla.columns[1:] if "Probabilidad" not in c},
            })
        como_leer(
            f"- **Por qué tantas líneas**: el modelo simula {num(n_sim)} futuros posibles y aquí se dibujan "
            f"{min(N_LINEAS, n_sim)}, escogidos para representar todo el rango.\n"
            "- **Color de cada línea**: cuánto acumula ese escenario en todo el período. Verde azulado, menos de lo "
            "típico; gris, lo típico; rojo, más de lo típico.\n"
            "- **Línea azul punteada**: el promedio de todos los escenarios. Es la cifra para planear.\n"
            f"- **Líneas de puntos**: entre ellas queda cada mes en {confianza} de cada 100 escenarios.\n"
            "- **Panel derecho**: cuántos escenarios terminan en cada valor en el último mes.\n"
            "- Que una línea suba mucho un mes no es una predicción de ese mes: es un futuro posible entre miles.")

# 2. Prioridades: qué atender antes de que falle
COLOR_NIVEL = {1: ROJO, 2: AMBAR, 3: AZUL}


def _nombre_zona(p: str, z: str) -> str:
    return f"{nv.tipo(z)} ({p})" if proceso == PLANTA else nv.tipo(z)


def matriz_prioridad(t: pd.DataFrame, dias: int) -> go.Figure:
    """Matriz de riesgo: probabilidad de fallar (horizontal) y horas que detiene cada falla (vertical), con las bandas de cada nivel."""
    ancho_px, alto_px = (290, 330) if MOVIL else (930, 420)
    (p1, p2), (h1, h2) = [[100 * v for v in mf.BANDAS_PROB], mf.BANDAS_HORAS]
    y0, y1 = min(t["Horas por falla"].min() * .85, h1 * .6), max(t["Horas por falla"].max() * 1.18, h2 * 1.7)
    x1 = min(max(100 * t["Prob. falla"].max() * (1.32 if MOVIL else 1.12), 72), 104)
    fig = go.Figure()
    for i, (xa, xb) in enumerate([(0, p1), (p1, p2), (p2, x1)]):
        for j, (ya, yb) in enumerate([(y0, h1), (h1, h2), (h2, y1)]):
            fig.add_shape(type="rect", x0=xa, x1=xb, y0=ya, y1=yb, layer="below", line=dict(color=FONDO, width=2),
                          fillcolor=rgba(COLOR_NIVEL[1 if i + j >= 3 else 2 if i + j == 2 else 3], .13 if i + j >= 2 else .07))
    for n in (3, 2, 1):
        g = t[t["Nivel"] == n].sort_values("Crítico")
        if g.empty:
            continue
        fig.add_scatter(x=100 * g["Prob. falla"], y=g["Horas por falla"], mode="markers", name=f"Nivel {n}",
                        marker=dict(size=9 if MOVIL else 13, color=COLOR_NIVEL[n], opacity=.9, line=dict(color="white", width=1.2),
                                    symbol=np.where(g["Crítico"], "diamond", "circle")),
                        customdata=np.stack([g.index, [_nombre_zona(p, z) for p, z in zip(g["Proceso"], g["Zona"])], g["Fallas esperadas"], g["Horas esperadas"]], axis=-1),
                        hovertemplate=f"<b>%{{customdata[1]}}</b><br>%{{x:.0f}} % de probabilidad de fallar en {dias} días<br>%{{y:.1f}} h por falla"
                                      "<br>%{customdata[3]:.1f} h esperadas<extra></extra>")
    ly = np.log10(t["Horas por falla"].to_numpy(float))
    px_, py_ = 100 * t["Prob. falla"].to_numpy(float) / x1 * ancho_px, (ly - np.log10(y0)) / (np.log10(y1) - np.log10(y0)) * alto_px
    nombres = [_nombre_zona(p, z) for p, z in zip(t["Proceso"], t["Zona"])]
    nombres = [x if len(x) <= (18 if MOVIL else 34) else x[:16 if MOVIL else 32] + "…" for x in nombres]
    lado = {"derecha": "middle right", "izquierda": "middle left", "arriba": "top center", "abajo": "bottom center"}
    for i, l_, *_ in _rotulos(px_, py_, nombres, 5 if MOVIL else 7, 9.5 if MOVIL else 11.5, ancho_px, alto_px, 5 if MOVIL else 12, t.index[t["Nivel"] <= 2].to_numpy(), -9, -9):
        fig.add_scatter(x=[100 * t.at[i, "Prob. falla"]], y=[t.at[i, "Horas por falla"]], mode="markers+text", marker=dict(size=10 if MOVIL else 15, color="rgba(0,0,0,0)"), text=[nombres[i]], textposition=lado[l_], showlegend=False,
                        textfont=dict(color=NAVY, size=9.5 if MOVIL else 11.5), hoverinfo="skip", cliponaxis=False)
    marcas = [v for v in (.5, 1, 2, 3, 5, 8, 12, 20, 40) if y0 <= v <= y1]
    fig.update_layout(hovermode="closest", legend_traceorder="reversed",
                      xaxis=dict(title=f"Probabilidad de fallar en {dias} días", range=[0, x1], tickvals=[0, 25, 50, 75, 100], ticktext=["0 %", "25 %", "50 %", "75 %", "100 %"]),
                      yaxis=dict(title="Horas de parada por falla", type="log", range=[np.log10(y0), np.log10(y1)], tickvals=marcas, ticktext=[f"{num(v, 1 if v < 1 else 0)} h" for v in marcas]))
    rombo = " El rombo marca zonas cuyo equipo principal tiene seguridad o calidad alta en la matriz ABC" if t["Crítico"].any() else ""
    fig = estilo(fig, 470 if MOVIL else 560, "Matriz de prioridad por zona", "Más a la derecha, más probable que falle; más arriba, más horas detiene cada falla." + rombo)
    fig.update_xaxes(showgrid=False); fig.update_yaxes(showgrid=False)
    return fig


def tabla_plan(t: pd.DataFrame, dias: int) -> pd.DataFrame:
    """Una fila por zona, con lo necesario para programar el trabajo."""
    minimo = pd.Timestamp.now().normalize() + pd.Timedelta(days=7)
    filas = []
    for _, f in t.iterrows():
        e = mf.evidencia_zona(unidad, CORTE, f["Proceso"], f["Zona"])
        plazo = int(np.clip(mf.dias_hasta(f["Fallas esperadas"] / dias), 7, dias))
        filas.append({
            "Nivel": f["Nivel"], "Línea": f["Proceso"], "Zona": nv.tipo(f["Zona"]), "Revisar antes de": max(CORTE.normalize() + pd.Timedelta(days=plazo), minimo),
            "Prob. de fallar": 100 * f["Prob. falla"], "Horas esperadas": f["Horas esperadas"], "Horas por falla": f["Horas por falla"],
            "Equipos por revisar": "; ".join(nv.equipo(x) for x in e["equipos"].index[:2]) or "Sin código en los avisos",
            "Tipos de falla más frecuentes": ", ".join(f"{nv.tipo(k).lower()} {pct(v)}" for k, v in e["tipos"].head(2).items()).capitalize(),
            "Qué incluir": "; ".join(a for a, _ in nv.enfoque_zona(f, e, mf.BANDAS_HORAS[1])[:3]),
            "Por qué": "; ".join(b for _, b in nv.enfoque_zona(f, e, mf.BANDAS_HORAS[1])[:3]), "Fallas en 12 meses": e["n12"]})
    return pd.DataFrame(filas)[["Nivel", "Línea", "Zona", "Prob. de fallar", "Revisar antes de", "Qué incluir", "Equipos por revisar", "Horas esperadas", "Horas por falla",
                                "Tipos de falla más frecuentes", "Por qué", "Fallas en 12 meses"]]


def excel_plan(plan: pd.DataFrame, dias: int) -> bytes:
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    buf = io.BytesIO()
    hoja = plan.assign(**{"Prob. de fallar": plan["Prob. de fallar"] / 100, "Responsable": "", "Fecha programada": "", "Orden de trabajo": "", "Estado": "Pendiente", "Resultado": ""})
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        hoja.to_excel(w, sheet_name="Plan", index=False)
        h = w.sheets["Plan"]
        h.freeze_panes, h.auto_filter.ref = "D2", h.dimensions
        anchos = {"Zona": 34, "Equipos por revisar": 44, "Tipos de falla más frecuentes": 34, "Qué incluir": 48, "Por qué": 60, "Resultado": 30, "Responsable": 20}
        formatos = {"Prob. de fallar": "0%", "Horas esperadas": "0.0", "Horas por falla": "0.0", "Revisar antes de": "dd/mm/yyyy"}
        for i, col in enumerate(hoja.columns, 1):
            h.column_dimensions[get_column_letter(i)].width = anchos.get(col, 15)
            for (c,) in h.iter_rows(min_row=1, min_col=i, max_col=i):
                c.alignment = Alignment(wrap_text=True, vertical="top")
                if c.row == 1:
                    c.font, c.fill = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor=NAVY[1:])
                elif col in formatos:
                    c.number_format = formatos[col]
        sin_formulas(w.book)
        w.book.properties.title = f"Plan de mantenimiento a {dias} días: {nombre}"
    return buf.getvalue()


if t_prior.open:
    with t_prior:
        o1, _ = st.columns([1, 2])
        dias_p = o1.segmented_control("Ventana", [30, 90], key=inicial("pri_dias", 90), **UNO, label_visibility="collapsed", format_func=lambda d: f"Próximos {d} días") or 90
        criticos_sq = frozenset(rq.loc[(rq["S"] == "Alto") | (rq["Q"] == "Alto"), ["Proceso", "Equipo"]].itertuples(index=False, name=None))
        tz, val_p, sin_zona = priorizar(unidad, CORTE, dias_p, INICIOS, criticos_sq, not equipos)
        if tz.empty:
            st.info("Los avisos de esta selección no indican una zona: están a nombre de toda la línea.")
        else:
            conclusion("info", nv.lectura_prioridades(tz, dias_p, "la planta" if proceso == PLANTA else proceso if not (causas or equipos) else f"la selección de {proceso}", val_p, sin_zona))
            tarjetas = ""
            for n_, que in ((1, "Programar primero"), (2, "Incluir en la ruta"), (3, "Seguimiento normal")):
                g = tz[tz["Nivel"] == n_]
                paso = f"En fechas pasadas falló el {pct(val_p.at[n_, 'Fallaron'])}" if len(val_p) and pd.notna(val_p.at[n_, "Fallaron"]) else "Sin historia suficiente para comprobarlo"
                tarjetas += (f"<div><div class='q'><i style='background:{COLOR_NIVEL[n_]}'></i>Nivel {n_}: {que.lower()}</div>"
                             f"<div class='v'>{num(len(g))} zona{'s' if len(g) != 1 else ''}</div>"
                             f"<div class='d'>{num(g['Fallas esperadas'].sum(), 1)} fallas y {num(g['Horas esperadas'].sum(), 1)} h esperadas</div><div class='d'>{paso}</div></div>")
            st.markdown(f"<div class='cuad tres'>{tarjetas}</div>", unsafe_allow_html=True)

            claves = list(zip(tz["Proceso"], tz["Zona"]))
            st.session_state["_pri_puntos"] = claves
            if st.session_state.get("pri_zona") not in claves:
                st.session_state["pri_zona"] = claves[0]
            grafico(matriz_prioridad(tz, dias_p), key="matriz_pri", on_select=_desde_matriz_pri, selection_mode="points")

            tope_plan = tz[tz["Nivel"] <= 2].head(20)
            tope_plan = tope_plan if len(tope_plan) else tz.head(5)
            plan = tabla_plan(tope_plan, dias_p)
            seccion("Plan de trabajo sugerido", "Zonas de nivel 1 y 2, de la más a la menos prioritaria. Marque una fila para ver el detalle de la zona")
            st.session_state["_pri_tabla"] = claves[:len(tope_plan)]
            st.dataframe(plan if proceso == PLANTA else plan.drop(columns="Línea"), hide_index=True, width="stretch", height=min(36 * (len(plan) + 1) + 2, 440), key="tabla_pri",
                         on_select=_desde_tabla_pri, selection_mode="single-row", column_config={
                "Nivel": st.column_config.NumberColumn(width="small"), "Revisar antes de": st.column_config.DatetimeColumn(format="DD/MM/YYYY"),
                "Prob. de fallar": st.column_config.ProgressColumn(f"Prob. en {dias_p} días", format="%.0f %%", min_value=0, max_value=100),
                "Horas esperadas": st.column_config.NumberColumn(format="localized"), "Horas por falla": st.column_config.NumberColumn(format="localized")})
            b1, b2, _ = st.columns([1, 1, 1.2])
            firma_p = (HUELLA, proceso, tuple(causas), tuple(equipos), dias_p, str(desde))
            listo_p = st.session_state.get("excel_plan")
            if listo_p and listo_p[0] == firma_p:
                b1.download_button("Descargar el plan en Excel", listo_p[1], key="baja_plan", width="stretch", on_click="ignore", icon=":material/download:",
                                   file_name=f"plan_{re.sub(r'[^A-Za-z0-9]+', '_', proceso)}_{dias_p}_dias.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
            elif b1.button("Preparar el plan en Excel", key="btn_plan", width="stretch", icon=":material/table_view:"):
                st.session_state["excel_plan"] = (firma_p, excel_plan(plan, dias_p))
                st.rerun()
            uno = set(zip(tz.loc[tz["Nivel"] == 1, "Proceso"], tz.loc[tz["Nivel"] == 1, "Zona"])) or {claves[0]}
            u24 = unidad[unidad["inicio"] >= CORTE - pd.DateOffset(months=24)]
            u24 = u24 if len(u24) >= 10 else unidad
            en_uno = u24[[k in uno for k in zip(u24["Proceso"], u24["zona"])]]
            b2.button("Simular su efecto en el pronóstico", key="btn_simular", width="stretch", icon=":material/trending_down:", disabled=en_uno.empty,
                      on_click=_simular_plan, args=(f"plan_equipos_{alcance}", en_uno.groupby("equipo")["duracion_h"].sum().sort_values(ascending=False).index.tolist()),
                      help="Lleva los equipos de las zonas de nivel 1 a «Metas y plan», donde usted define cuánto espera reducir.")

            seccion("Detalle de la zona")
            clave_z = st.selectbox("Zona", claves, key="pri_zona", format_func=lambda k: f"{_nombre_zona(*k)} · nivel {tz['Nivel'].iloc[claves.index(k)]}", label_visibility="collapsed")
            fz = tz.iloc[claves.index(clave_z)]
            ez = mf.evidencia_zona(unidad, CORTE, *clave_z)
            d1, d2 = st.columns([1, 1.3])
            puntos = "\n".join(f"- **{a}**: {b}." for a, b in nv.enfoque_zona(fz, ez, mf.BANDAS_HORAS[1]))
            d1.markdown(f"**{pct(fz['Prob. falla'])}** de probabilidad de fallar en {dias_p} días, con **{num(fz['Horas esperadas'], 1)} h** de parada esperadas. "
                        f"En los últimos 12 meses: {num(ez['n12'])} falla{'s' if ez['n12'] != 1 else ''} y {num(ez['h12'], 1)} h; la última, el {ez['ultima']:%d/%m/%Y}.\n\n"
                        f"**Qué incluir en el plan**\n{puntos}")
            clase = dict(zip(zip(rq["Proceso"], rq["Equipo"]), rq["Clase"]))
            eq_z = ez["equipos"].head(5)
            if len(eq_z):
                d2.markdown("**Equipos de la zona, según sus fallas recientes**")
                d2.dataframe(pd.DataFrame({"Equipo": [nv.legible(x) for x in eq_z.index], "Clase ABC": [clase.get((clave_z[0], x), "") for x in eq_z.index],
                                           "Peso en la zona": 100 * eq_z.to_numpy()}), hide_index=True, width="stretch",
                             column_config={"Peso en la zona": st.column_config.NumberColumn(format="%.0f %%")})
            ult_z = unidad[(unidad["Proceso"] == clave_z[0]) & (unidad["zona"] == clave_z[1])].sort_values("inicio", ascending=False).head(10)
            st.markdown("**Últimos avisos de la zona**")
            st.dataframe(pd.DataFrame({"Fecha": ult_z["inicio"], "Horas": ult_z["duracion_h"], "Qué se reportó": ult_z["descripcion"], "Equipo": ult_z["equipo"].map(nv.legible),
                                       "Tipo de falla": ult_z["causa"].map(nv.tipo), "Causa raíz": ult_z["detalle_causa"].map(nv.tipo)}), hide_index=True, width="stretch",
                         column_config={"Fecha": st.column_config.DatetimeColumn(format="DD/MM/YYYY HH:mm"), "Horas": st.column_config.NumberColumn(format="localized")})

            if len(val_p):
                fig = go.Figure()
                for col, nom_, color_ in (("Fallaron", "Zonas que fallaron", AZUL), ("Fallas", "Parte de todas las fallas", AZUL_CLARO), ("Horas", "Parte de todas las horas", GRIS)):
                    v = 100 * val_p[col].fillna(0)
                    fig.add_bar(x=[f"Nivel {i}<br>{num(z)} zonas" for i, z in zip(val_p.index, val_p["Zonas"])], y=v, name=nom_, marker_color=color_, marker_cornerradius=4,
                                text=[f"{num(x)} %" for x in v], textposition="outside", cliponaxis=False, textfont=dict(color=NAVY, size=11 if MOVIL else 12.5), hovertemplate=f"{nom_}: %{{y:.0f}} %<extra></extra>")
                fig.update_layout(barmode="group", bargap=.3, bargroupgap=.08)
                fig = estilo(fig, 400, "Qué tan bien habría funcionado", f"El mismo cálculo hecho en {num(val_p['Fechas'].iloc[0])} fechas de los últimos dos años, comparado con lo que pasó en los {dias_p} días siguientes")
                fig.update_yaxes(visible=False); fig.update_xaxes(showgrid=False)
                grafico(fig)
            with st.expander("Cómo se asigna la prioridad y hasta dónde llega", icon=":material/help:"):
                st.markdown(
                    f"- **Probabilidad**: ritmo de fallas de la zona, con más peso a lo reciente. Media desde {pct(mf.BANDAS_PROB[0])}, alta desde {pct(mf.BANDAS_PROB[1])}.\n"
                    f"- **Consecuencia**: horas que detiene cada falla, con los umbrales de la matriz ABC. Media desde {num(mf.BANDAS_HORAS[0], 1)} h, alta desde {num(mf.BANDAS_HORAS[1], 1)} h; también es alta si el equipo "
                    "principal de la zona tiene seguridad o calidad alta en la matriz.\n"
                    "- **Nivel 1**: una alta y la otra al menos media. **Nivel 2**: ambas medias, o una alta y la otra baja. **Nivel 3**: las demás. Dentro de cada nivel se ordena por horas esperadas.\n"
                    f"- **Revisar antes de**: día en que la probabilidad acumulada de fallar llega a {pct(mf.BANDAS_PROB[0])}, contado desde el último aviso ({CORTE:%d/%m/%Y}). Nunca es antes de 7 días a partir de hoy.\n"
                    "- **Qué incluir**: sale de patrones en los avisos. El alcance del trabajo lo define quien conoce el equipo.\n"
                    "- **Límite**: el modelo aprende del historial de avisos, así que dice dónde es más probable una falla, no el día exacto. Para anticipar una falla concreta hacen falta mediciones de condición, "
                    "como vibración, temperatura o corriente.")

# Alertas: equipos concretos con probabilidad alta de fallar
if t_alerta.open:
    with t_alerta:
        seccion("Equipos en alerta", "Equipos con probabilidad alta de fallar, con todos los avisos de la línea. Aquí no se aplican los filtros de tipo de falla ni de equipo")
        o1, _ = st.columns([1.5, 1])
        dias_al = o1.segmented_control("Plazo de la alerta", list(mf.ALERTAS), key=inicial("alerta_dias", 90), **UNO, label_visibility="collapsed", format_func=lambda d: f"Próximos {d} días") or 90
        umbral_al = mf.ALERTAS[dias_al]
        ta_ = alertas(base_alertas(), CORTE, dias_al, INICIOS)
        if ta_.empty:
            st.info("Los avisos de esta línea no traen código de equipo: no se puede avisar por equipo.")
        else:
            va_ = comprobar_alertas(base_lineas, CORTE, dias_al, INICIOS)
            en_alerta = ta_[ta_["Alerta"]]
            conclusion("mal" if len(en_alerta) else "info", nv.lectura_alertas(ta_, dias_al, umbral_al, "la planta" if proceso == PLANTA else proceso, va_, CORTE))
            n_av = int(va_["avisados"].sum()) if len(va_) else 0
            tarjetas = [("Equipos en alerta", f"{num(len(en_alerta))} de {num(len(ta_))}", f"Con {pct(umbral_al)} o más en {dias_al} días")]
            if n_av:
                tarjetas += [("Acierto de la alerta", pct(va_["fallaron"].sum() / n_av), f"{num(va_['fallaron'].sum())} de {num(n_av)} alertas pasadas, todas las líneas"),
                             ("Todos los equipos", pct(va_["todos"].sum() / va_["equipos"].sum()), f"Los que fallaron en {dias_al} días, con alerta o sin ella")]
            st.markdown("<div class='cuad tres'>" + "".join(f"<div><div class='q'>{a}</div><div class='v'>{b}</div><div class='d'>{c}</div></div>" for a, b, c in tarjetas) + "</div>", unsafe_allow_html=True)

            nombre_al = lambda f: _corto(nv.equipo(f["Equipo"]), 24 if MOVIL else 44)
            m = ta_.head(max(10, min(len(en_alerta) + 3, 20)))
            st.session_state["_alertas_lista"], st.session_state["_alertas_barras"] = ta_["Equipo"].tolist(), len(m)
            b_ = m.iloc[::-1]
            ejes = [f"{nombre_al(f)}<br><span style='font-size:{9 if MOVIL else 11}px;color:#556b82'>{_corto(_codigo_equipo(f['Equipo']), 20)}{' · ' + f['Proceso'] if proceso == PLANTA else ''}</span>" for _, f in b_.iterrows()]
            fig = go.Figure(go.Bar(y=list(range(len(b_))), x=100 * b_["Prob. falla"], orientation="h", marker_cornerradius=4, marker_color=np.where(b_["Alerta"], ROJO, AZUL_CLARO),
                                   text=[pct(v) for v in b_["Prob. falla"]], textposition="inside", insidetextanchor="end", textangle=0, constraintext="none",
                                   textfont=dict(color=np.where(b_["Alerta"], "#ffffff", NAVY).tolist(), size=12), showlegend=False,
                                   customdata=np.stack([b_["Equipo"].map(nv.legible), b_["Tipo"].map(nv.tipo), 100 * b_["Prob. tipo"], b_["Fallas 12 m"], b_["Fallas 90 d"]], axis=-1),
                                   hovertemplate="<b>%{customdata[0]}</b><br>Probabilidad: %{x:.0f} %<br>Tipo más probable: %{customdata[1]} (%{customdata[2]:.0f} %)"
                                                 "<br>%{customdata[3]} fallas en 12 meses, %{customdata[4]} en los últimos 90 días<extra></extra>"))
            fig.update_layout(bargap=.42)
            fig = barras_h(estilo(fig, 130 + (40 if MOVIL else 42) * len(b_), f"Probabilidad de fallar en {dias_al} días",
                                  f"En rojo, los equipos en alerta. La línea punteada marca el {pct(umbral_al)}. " + ("Toque" if MOVIL else "Clic en") + " una barra para abrir su ficha"))
            fig.update_yaxes(tickvals=list(range(len(b_))), ticktext=ejes)
            fig.update_xaxes(range=[0, max(100 * b_["Prob. falla"].max(), 100 * umbral_al) * 1.04])
            fig.add_vline(x=100 * umbral_al, line=dict(color="#8fa0b1", dash="6px,4px", width=1.2), layer="below")
            grafico(fig, key="barras_alertas", on_select=partial(_desde_alertas, "barras"), selection_mode="points")

            if len(en_alerta):
                seccion("Qué respalda cada alerta", "Marque una fila para abrir la ficha del equipo")
                orden_al = ["Equipo", "Prob.", "Código SAP", "Tipo de falla más probable"] if MOVIL else ["Equipo", "Código SAP", "Prob.", "Tipo de falla más probable"]
                vista_al = pd.DataFrame({
                    "Línea": en_alerta["Proceso"], "Equipo": en_alerta["Equipo"].map(nv.equipo), "Código SAP": en_alerta["Equipo"].map(_codigo_equipo), "Prob.": 100 * en_alerta["Prob. falla"],
                    "Tipo de falla más probable": [f"{nv.tipo(a)} ({pct(b)})" for a, b in zip(en_alerta["Tipo"], en_alerta["Prob. tipo"])], "Fallas en 12 meses": en_alerta["Fallas 12 m"],
                    "Últimos 90 días": en_alerta["Fallas 90 d"], "Última falla": en_alerta["Última"], "Días sin fallar": en_alerta["Días sin falla"].round()})
                st.dataframe(vista_al[[*(["Línea"] if proceso == PLANTA else []), *orden_al, "Fallas en 12 meses", "Últimos 90 días", "Última falla", "Días sin fallar"]],
                             hide_index=True, width="stretch", key="tabla_alertas", on_select=partial(_desde_alertas, "tabla"), selection_mode="single-row",
                             column_config={"Prob.": st.column_config.ProgressColumn(f"Prob. en {dias_al} días", format="%.0f %%", min_value=0, max_value=100), "Última falla": st.column_config.DatetimeColumn(format="DD/MM/YYYY"),
                                            "Equipo": st.column_config.TextColumn(width=150 if MOVIL else 300), "Días sin fallar": st.column_config.NumberColumn(format="%.0f")})
                st.caption("La lista sale también en el Excel de la barra lateral, una hoja por plazo.")

            if n_av:
                fig = go.Figure()
                for y_, n_, k_ in ((va_["fallaron"], "En alerta y falló", AZUL), (va_["avisados"] - va_["fallaron"], "En alerta y no falló", "#c3ccd6")):
                    fig.add_bar(x=va_["corte"], y=y_, name=n_, marker_color=k_, hovertemplate=f"%{{x|%d/%m/%Y}}: %{{y}}<extra>{n_}</extra>")
                fig.update_layout(barmode="stack", bargap=.3)
                fig = estilo(fig, 340, "Qué pasó con las alertas en fechas pasadas", f"Cada barra es una fecha: equipos que habrían estado en alerta y cuántos fallaron en los {dias_al} días siguientes. Todas las líneas")
                fig.update_xaxes(showgrid=False, tickformat="%m/%Y", nticks=5 if MOVIL else 9); fig.update_yaxes(rangemode="tozero", nticks=5)
                grafico(fig)
            como_leer(
                f"- **Cuándo se avisa**: {', '.join(f'{pct(u)} o más a {d} días' for d, u in mf.ALERTAS.items())}. A 7 días casi ningún equipo llega a una probabilidad alta, por eso no se ofrece.\n"
                "- **Probabilidad**: sale del ritmo de avisos de cada equipo; un aviso de hace 6 meses pesa la mitad que uno de hoy.\n"
                "- **Tipo de falla**: el más probable de ese equipo y, entre paréntesis, la probabilidad de que falle por ese tipo. No se avisa por síntoma: en las pruebas acertó mucho menos de lo que anunciaba.\n"
                "- **Límites**: indica qué equipos tienen más riesgo en el plazo, no el día exacto. No cubre equipos sin avisos previos ni avisos a nombre de toda la línea. "
                "Se actualiza al cargar un archivo nuevo de SAP.\n"
                "- **Comprobación**: las fechas son cercanas entre sí y sus plazos se traslapan; el acierto es una referencia, no una garantía.")
        if st.session_state.pop("_abrir_ficha", False) and st.session_state.get("ficha_eq"):
            ficha_equipo(st.session_state["ficha_eq"])

# 3. Fallas probables: zona, tipo de falla, equipo y causa, hasta donde los avisos lo sostienen
def mapa_probables(t: pd.DataFrame, dias: int, elegida: tuple) -> go.Figure:
    """Zonas (filas) por tipo de falla (columnas); cada casilla es la probabilidad de esa falla y se puede tocar."""
    col = f"P{dias}"
    zonas = t.groupby(["Proceso", "Zona"], sort=False)["tasa"].sum().nlargest(10 if MOVIL else 14).index[::-1]
    m = t[pd.MultiIndex.from_frame(t[["Proceso", "Zona"]]).isin(zonas)]
    tipos = m.groupby("Tipo")["tasa"].sum().sort_values(ascending=False).index[:4 if MOVIL else 7]
    m = m[m["Tipo"].isin(tipos)]
    xi, yi = {v: i for i, v in enumerate(tipos)}, {v: i for i, v in enumerate(zonas)}
    tope = max(m[col].max(), 1e-9)
    fig = go.Figure()
    for _, f in m.iterrows():
        i, j, sel_ = xi[f["Tipo"]], yi[(f["Proceso"], f["Zona"])], (f["Proceso"], f["Zona"], f["Tipo"]) == elegida
        fig.add_shape(type="rect", x0=i - .48, x1=i + .48, y0=j - .45, y1=j + .45, layer="below", fillcolor=rgba(AZUL, .08 + .87 * f[col] / tope),
                      line=dict(color=NAVY, width=2.5 if sel_ else 0))
    fig.add_scatter(x=[xi[v] for v in m["Tipo"]], y=[yi[v] for v in zip(m["Proceso"], m["Zona"])], mode="markers+text", text=[pct(v) for v in m[col]], textposition="middle center",
                    textfont=dict(size=11 if MOVIL else 13, color=["#ffffff" if v > .66 else NAVY for v in m[col] / tope]), customdata=m[["Proceso", "Zona", "Tipo", "Avisos", "Fallas 12 m"]].to_numpy(),
                    marker=dict(size=26, symbol="square", color="rgba(0,0,0,0)"), showlegend=False, cliponaxis=False,
                    hovertemplate="%{customdata[1]}<br>%{customdata[2]}: %{text}<br>%{customdata[4]} fallas en 12 meses, %{customdata[3]} avisos en total<extra></extra>")
    fig.update_traces(selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)))
    fig.update_layout(hovermode="closest", dragmode=False,
                      xaxis=dict(range=[-.5, len(tipos) - .5], tickvals=list(range(len(tipos))), ticktext=[nv.tipo(v).replace("Equipos auxiliares", "Equipos<br>auxiliares") for v in tipos], side="top"),
                      yaxis=dict(range=[-.5, len(zonas) - .5], tickvals=list(range(len(zonas))), ticktext=[_corto(_nombre_zona(*z), 17 if MOVIL else 34) for z in zonas]))
    fig = estilo(fig, 150 + (36 if MOVIL else 38) * len(zonas), f"Probabilidad de cada falla en los próximos {dias} días",
                 "Zonas con más fallas esperadas. Casilla vacía: nunca se ha registrado ese tipo de falla en la zona")
    fig.update_layout(height=fig.layout.height + 16, margin_t=fig.layout.margin.t + 16)
    fig.update_xaxes(showgrid=False, showline=False); fig.update_yaxes(showgrid=False, showline=False)
    return fig


def _desde_mapa_prob() -> None:
    for pt in _puntos("mapa_prob"):
        c = pt.get("customdata")
        c = [c.get(str(i)) for i in range(3)] if isinstance(c, dict) else c
        if c:
            st.session_state["prob_sel"] = tuple(c[:3])
            return


def _desde_tabla_prob() -> None:
    try:
        filas = list(st.session_state["tabla_prob"]["selection"]["rows"])
    except (KeyError, TypeError):
        return
    lista = st.session_state.get("_prob_tabla", [])
    if filas and filas[0] < len(lista):
        st.session_state["prob_sel"] = lista[filas[0]]


if t_prob.open:
    with t_prob:
        o1, _ = st.columns([1.5, 1])
        dias_b = o1.segmented_control("Plazo", mf.PLAZOS, key=inicial("prob_dias", 30), **UNO, label_visibility="collapsed", format_func=lambda d: f"{d} días") or 30
        tp, val_d, sin_zona_d = probables(unidad, CORTE, dias_b, INICIOS, not equipos)
        if tp.empty:
            st.info("Los avisos de esta selección no indican una zona: están a nombre de toda la línea.")
        else:
            conclusion("info", nv.lectura_probables(tp, dias_b, "la planta" if proceso == PLANTA else proceso if not (causas or equipos) else f"la selección de {proceso}", val_d, sin_zona_d))
            claves_p = list(tp[["Proceso", "Zona", "Tipo"]].itertuples(index=False, name=None))
            if st.session_state.get("prob_sel") not in claves_p:
                st.session_state["prob_sel"] = claves_p[0]
            grafico(mapa_probables(tp, dias_b, st.session_state["prob_sel"]), key="mapa_prob", on_select=_desde_mapa_prob, selection_mode="points")

            ac = val_d.get("aciertos", {})
            ver_eq, ver_ca = ac.get("equipo", {}).get("sirve", False), ac.get("causa", {}).get("sirve", False)
            seccion("Fallas más probables", ("Toque" if MOVIL else "Marque") + " una fila o una casilla del mapa para ver sus equipos, causas y avisos")
            lista = tp.head(25)
            filas = []
            for _, f in lista.iterrows():
                dp = mf.detalle_probable(unidad, CORTE, f["Proceso"], f["Zona"], f["Tipo"]) if f["Avisos"] >= mf.MIN_AVISOS_DETALLE else None
                filas.append({"Línea": f["Proceso"], "Zona": nv.tipo(f["Zona"]), "Tipo de falla": nv.tipo(f["Tipo"]), **{f"{d} días": 100 * f[f"P{d}"] for d in mf.PLAZOS},
                              "Equipo más probable": nv.equipo(dp["equipos"].index[0]) if ver_eq and dp and len(dp["equipos"]) else "Pocos avisos", "Causa más frecuente": nv.tipo(dp["causas"].index[0]) if ver_ca and dp else "Pocos avisos",
                              "Horas típicas": f["Horas típicas"], "Fallas en 12 meses": f["Fallas 12 m"], "Avisos que lo respaldan": f["Avisos"]})
            tabla_p = pd.DataFrame(filas)
            tabla_p = tabla_p.drop(columns=[c for c, quitar in (("Línea", proceso != PLANTA), ("Equipo más probable", not ver_eq), ("Causa más frecuente", not ver_ca)) if quitar])
            st.session_state["_prob_tabla"] = claves_p[:len(lista)]
            st.dataframe(tabla_p, hide_index=True, width="stretch", height=min(36 * (len(tabla_p) + 1) + 2, 440), key="tabla_prob", on_select=_desde_tabla_prob, selection_mode="single-row",
                         column_config={**{f"{d} días": st.column_config.ProgressColumn(format="%.0f %%", min_value=0, max_value=100, width=88) for d in mf.PLAZOS},
                                        "Horas típicas": st.column_config.NumberColumn(format="localized")})

            seccion("Detalle de la falla")
            sel_p = st.selectbox("Falla", claves_p, key="prob_sel", label_visibility="collapsed", format_func=lambda k: f"{nv.tipo(k[2])} en {_nombre_zona(k[0], k[1])}")
            fp = tp.iloc[claves_p.index(sel_p)]
            dp = mf.detalle_probable(unidad, CORTE, *sel_p)
            st.markdown("Probabilidad de que ocurra: " + ", ".join(f"**{pct(fp[f'P{d}'])}** en {d} días" for d in mf.PLAZOS)
                        + f". Se apoya en {num(fp['Avisos'])} aviso{'s' if fp['Avisos'] != 1 else ''}, {num(fp['Fallas 12 m'])} de los últimos 12 meses; el último, el {fp['Última']:%d/%m/%Y}. "
                        f"La mitad de esas paradas duró {num(fp['Horas típicas'], 1)} h o menos.")
            if fp["Avisos"] < mf.MIN_AVISOS_DETALLE:
                st.caption(f"Con menos de {mf.MIN_AVISOS_DETALLE} avisos no se indica equipo ni causa probable.")
            else:
                columnas_d = [(t_, dp[k], f_) for t_, k, f_, v_ in (("Equipos, según sus avisos", "equipos", nv.equipo, ver_eq), ("Causas anotadas", "causas", nv.tipo, ver_ca)) if v_ and len(dp[k])]
                for lugar, (t_, g, f_) in zip(st.columns(max(len(columnas_d), 1)), columnas_d):
                    g = g[g["peso"] >= .005].head(5).iloc[::-1]
                    fig = go.Figure(go.Bar(y=[_corto(f_(e), 24 if MOVIL else 36) + "\u200b" * i for i, e in enumerate(g.index)], x=100 * g["peso"], orientation="h", marker_color=AZUL, marker_cornerradius=4,
                                           text=[f"{pct(p)}, {num(n)} aviso{'s' if n != 1 else ''}" for p, n in zip(g["peso"], g["n"])], textposition="outside", cliponaxis=False,
                                           textfont=dict(color=NAVY, size=12), hoverinfo="skip"))
                    fig = barras_h(estilo(fig, 110 + 34 * len(g), t_, "Peso de cada uno; los avisos recientes cuentan más", medio=True))
                    fig.update_xaxes(range=[0, 100 * g["peso"].max() * (2 if MOVIL else 1.55)], visible=False)
                    grafico(fig, lugar)
            av = dp["avisos"].head(10)
            st.dataframe(pd.DataFrame({"Fecha": av["inicio"], "Horas": av["duracion_h"], "Qué se reportó": av["descripcion"], "Equipo": av["equipo"].map(nv.legible), "Causa": av["detalle_causa"].map(nv.tipo)}),
                         hide_index=True, width="stretch", column_config={"Fecha": st.column_config.DatetimeColumn(format="DD/MM/YYYY HH:mm"), "Horas": st.column_config.NumberColumn(format="localized")})

            if val_d:
                seccion("Hasta dónde llega el detalle", f"El mismo cálculo hecho en {num(val_d['fechas'])} fechas de los últimos dos años, comparado con lo que pasó en los {dias_b} días siguientes")
                g1, g2 = st.columns(2)
                b = val_d["bandas"]
                fig = go.Figure()
                for c_, n_, k_ in (("anunciada", "Probabilidad anunciada", AZUL_CLARO), ("ocurrio", "Ocurrió", AZUL)):
                    fig.add_bar(x=[f"{i}<br>{num(n)} casos" for i, n in zip(b.index, b["casos"])], y=100 * b[c_], name=n_, marker_color=k_, marker_cornerradius=4, text=[pct(v) for v in b[c_]],
                                textposition="outside", cliponaxis=False, textfont=dict(color=NAVY, size=10 if MOVIL else 12), hoverinfo="skip")
                fig.update_layout(barmode="group", bargap=.3, bargroupgap=.06)
                fig = estilo(fig, 380, "Lo anunciado y lo que ocurrió", "Por zona y tipo de falla. Alturas parecidas indican que la probabilidad es confiable", medio=True)
                fig.update_yaxes(visible=False); fig.update_xaxes(showgrid=False)
                grafico(fig, g1)
                nd = val_d["niveles"].iloc[::-1]
                fig = go.Figure()
                for c_, n_, k_ in (("Al azar", "Elegidas al azar", "#c3ccd6"), ("Mejores", "Las más probables", AZUL)):
                    fig.add_bar(y=nd["Nivel"], x=100 * nd[c_], name=n_, orientation="h", marker_color=k_, marker_cornerradius=4, text=[pct(v, 1 if v < .02 else 0) for v in nd[c_]], textposition="outside",
                                cliponaxis=False, textfont=dict(color=NAVY, size=11.5), hoverinfo="skip")
                fig.update_layout(barmode="group", bargap=.3, bargroupgap=.06, legend=dict(traceorder="reversed"))
                fig = barras_h(estilo(fig, 380, f"Cuántas fallaron en {dias_b} días", "La cuarta parte más probable de cada nivel, hasta 20. A más detalle, menos avisos y menos acierto", medio=True))
                fig.update_xaxes(range=[0, 100 * nd["Mejores"].max() * 1.2], visible=False)
                grafico(fig, g2)
                st.markdown("**Qué se puede anticipar de una falla, dada su zona y su tipo**\n\n" + nv.lectura_limite(val_d))
            with st.expander("Cómo se calcula y qué no puede decir", icon=":material/help:"):
                st.markdown(
                    "- **Probabilidad**: al menos una falla de ese tipo en esa zona dentro del plazo. Sale del ritmo de sus avisos; uno de hace 6 meses pesa la mitad que uno de hoy.\n"
                    f"- **Equipo y causa**: son los que más pesan en los avisos de la combinación. Se muestran solo si hay al menos {mf.MIN_AVISOS_DETALLE} avisos y si, en las pruebas con fechas pasadas, aciertan más que mirar la línea completa.\n"
                    "- **Las probabilidades no se suman**: varias fallas pueden ocurrir en el mismo plazo.\n"
                    "- **Lo que no puede decir**: el día o la hora de una falla, ni una falla que nunca se ha registrado en esa zona.")

# 4. Criticidad: la matriz ABC con sus seis criterios
CRITERIOS = {"S": "Seguridad", "Q": "Calidad", "W": "Funcionamiento", "D": "Operación", "F": "Frecuencia", "M": "Mantenibilidad"}
NIVELES = ("Bajo", "Medio", "Alto")
FONDO_NIVEL = {"Alto": "#eec9c5", "Medio": "#f3dfbd", "Bajo": "#dbe7f4"}
RANGOS_F = ("sin fallas", "1 o 2 fallas", "3 o más fallas")


def matriz_criticidad(t: pd.DataFrame, eje: str, celda: tuple | None) -> go.Figure:
    """Cuadrícula de equipos: frecuencia de fallas (horizontal) contra el criterio elegido (vertical). Cada casilla se puede tocar."""
    fig = go.Figure()
    xs, ys, textos, datos_c, tam = [], [], [], [], 9.5 if MOVIL else 12.5
    for i, f_ in enumerate(NIVELES):
        for j, v_ in enumerate(NIVELES):
            g = t[(t["F"] == f_) & (t[eje] == v_)]
            color = FONDO_NIVEL["Alto" if i + j >= 3 else "Medio" if i + j == 2 else "Bajo"]
            fig.add_shape(type="rect", x0=i - .485, x1=i + .485, y0=j - .475, y1=j + .475, layer="below", fillcolor=color if len(g) else rgba(GRIS, .07),
                          line=dict(color=NAVY if celda == (f_, v_) else color if len(g) else rgba(GRIS, .07), width=2.5 if celda == (f_, v_) else 1))
            n_a = int((g["Clase"] == "A").sum())
            xs.append(i); ys.append(j); datos_c.append([f_, v_])
            textos.append(f"<b style='font-size:{15 if MOVIL else 22}px'>{num(len(g))}</b><br>equipo{'s' if len(g) != 1 else ''}<br>{num(n_a)} de clase A<br>{num(g['Horas ABC'].sum(), 0 if MOVIL else 1)} h de parada" if len(g) else "Sin equipos")
    fig.add_scatter(x=xs, y=ys, mode="markers+text", text=textos, textposition="middle center", textfont=dict(color=NAVY, size=tam), customdata=datos_c,
                    marker=dict(size=70 if MOVIL else 104, symbol="square", color="rgba(0,0,0,0)"), hovertemplate="Tocar para ver estos equipos<extra></extra>", showlegend=False, cliponaxis=False)
    fig.update_traces(selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1), textfont=dict(color=NAVY)))
    fig.update_layout(hovermode="closest", dragmode=False,
                      xaxis=dict(range=[-.5, 2.5], tickvals=[0, 1, 2], ticktext=[f"{a.replace('o', 'a') if a != 'Medio' else 'Media'}<br>{b}" for a, b in zip(("Bajo", "Medio", "Alto"), RANGOS_F)], title="Frecuencia en 12 meses"),
                      yaxis=dict(range=[-.5, 2.5], tickvals=[0, 1, 2], ticktext=list(NIVELES), title=CRITERIOS[eje]))
    fig = estilo(fig, 480 if MOVIL else 500, f"Matriz de criticidad: frecuencia y {CRITERIOS[eje].lower()}",
                 "Equipos de cada casilla, cuántos son clase A y sus horas de parada en 12 meses. El color indica la posición en la matriz, no la clase")
    fig.update_xaxes(showgrid=False, showline=False); fig.update_yaxes(showgrid=False, showline=False)
    return fig


def _desde_criticidad() -> None:
    for pt in _puntos("matriz_crit"):
        c = pt.get("customdata")
        if isinstance(c, dict):
            c = [c.get("0"), c.get("1")]
        if c:
            nueva = tuple(c[:2])
            st.session_state["crit_celda"] = None if st.session_state.get("crit_celda") == nueva else nueva
            return


def _desde_tabla_crit() -> None:
    try:
        filas = list(st.session_state["tabla_crit"]["selection"]["rows"])
    except (KeyError, TypeError):
        return
    lista = st.session_state.get("_crit_tabla", [])
    if filas and filas[0] < len(lista):
        _abrir_equipo(lista[filas[0]])


if t_crit.open:
    with t_crit:
        doce = unidad[(CORTE - unidad["inicio"]) <= pd.Timedelta(days=365)]
        doce = doce.assign(h=doce["duracion_h"].clip(lower=0)).groupby(["Proceso", "equipo"])["h"].agg(["size", "sum"])
        ta = mf.con_equipo(rq)[["Proceso", "Equipo", "Clase", "Origen", "Horas esperadas"]].merge(
            doce.rename(columns={"size": "Fallas", "sum": "Horas"}).reset_index(names=["Proceso", "Equipo"]), on=["Proceso", "Equipo"], how="left").fillna({"Fallas": 0, "Horas": 0})
        conclusion("info", nv.lectura_abc(ta, "la planta" if proceso == PLANTA else proceso if not (causas or equipos) else f"la selección de {proceso}"))
        tarjetas = ""
        for c_, color in COLOR_ABC.items():
            g = ta[ta["Clase"] == c_]
            tarjetas += (f"<div><div class='q'><i style='background:{color}'></i>Clase {c_}</div>"
                         f"<div class='v'>{num(len(g))} equipo{'s' if len(g) != 1 else ''}</div>"
                         f"<div class='d'>{num(g['Fallas'].sum())} fallas · {num(g['Horas'].sum(), 1)} h en 12 meses</div>"
                         f"<div class='d'>{num(g['Horas esperadas'].sum(), 1)} h esperadas en {ventana} días</div></div>")
        st.markdown(f"<div class='cuad tres'>{tarjetas}</div>", unsafe_allow_html=True)
        tm = mf.con_equipo(rq).drop(columns=["Clase", "Regla", "Origen", *CRITERIOS]).merge(clases_abc(datos, CORTE, costos_abc).drop(columns=["codigo", "Ubicacion_tecnica"], errors="ignore"), on=["Proceso", "Equipo"])
        eje_c = st.segmented_control("Comparar la frecuencia con", ["D", "M", "Q", "S", "W"], key=inicial("crit_eje", "D"), **UNO, format_func=CRITERIOS.get,
                                     on_change=lambda: st.session_state.update(crit_celda=None)) or "D"
        celda = st.session_state.get("crit_celda")
        grafico(matriz_criticidad(tm, eje_c, celda), key="matriz_crit", on_select=_desde_criticidad, selection_mode="points")

        seccion("Los seis criterios de cada equipo", ("Toque dos veces una" if MOVIL else "Haga clic en una") + " casilla de la matriz para ver solo sus equipos. Marque una fila para abrir la ficha")
        k1, k2 = st.columns([1.2, 1])
        busca_c = k1.text_input("Buscar equipo", placeholder="Buscar equipo", key=inicial("crit_buscar", ""), label_visibility="collapsed")
        clase_c = k2.pills("Clase", list(COLOR_ABC), key=inicial("crit_clase", None), format_func=lambda c: f"Clase {c}", label_visibility="collapsed")
        vc_ = tm
        if celda:
            vc_ = vc_[(vc_["F"] == celda[0]) & (vc_[eje_c] == celda[1])]
        if clase_c:
            vc_ = vc_[vc_["Clase"] == clase_c]
        if busca_c:
            vc_ = vc_[vc_["Equipo"].map(mf._sin_tildes).str.contains(mf._sin_tildes(busca_c), case=False, regex=False)]
        vc_ = vc_.merge(mf.repeticiones(datos, CORTE), on=["Proceso", "Equipo"], how="left")
        vc_ = vc_.sort_values(["Clase", "Horas ABC", "Fallas ABC"], ascending=[True, False, False])
        q1, q2 = st.columns([2.4, 1], vertical_alignment="center")
        q1.markdown(f"**{num(len(vc_))} equipo{'s' if len(vc_) != 1 else ''}**" + (f" con frecuencia {({'Bajo': 'baja', 'Medio': 'media', 'Alto': 'alta'})[celda[0]]} y {CRITERIOS[eje_c].lower()} en nivel {celda[1].lower()}" if celda else ""))
        if celda:
            q2.button("Ver todos los equipos", key="btn_crit_todos", width="stretch", on_click=lambda: st.session_state.update(crit_celda=None))
        st.session_state["_crit_tabla"] = vc_["Equipo"].tolist()
        ver_c = pd.DataFrame({"Clase": vc_["Clase"], "Equipo": vc_["Equipo"].map(nv.legible), "Línea": vc_["Proceso"], **{n: vc_[c] for c, n in CRITERIOS.items()},
                              "Prob. de fallar": 100 * vc_["Prob. falla"], "Fallas en 12 meses": vc_["Fallas ABC"].astype(int), "Horas en 12 meses": vc_["Horas ABC"], "Repetidas antes de 30 días": vc_["Repetidas"],
                              "Regla": [f"{r}: {mf.REGLAS_ABC.get(r, '')}" for r in vc_["Regla"]],
                              "S, Q y W tomados de": vc_["Origen"].map({"Matriz": "Matriz ABC", "Ubicación": "Su ubicación técnica", "Línea": "Su línea"})}).reset_index(drop=True)
        ver_c = ver_c if proceso == PLANTA else ver_c.drop(columns="Línea")
        if len(ver_c):
            pintada = ver_c.style.map(lambda v: f"background-color: {FONDO_NIVEL.get(v, '')}; color: {NAVY}", subset=list(CRITERIOS.values())).format({"Horas en 12 meses": lambda v: num(v, 1)})
            st.dataframe(pintada, hide_index=True, width="stretch", height=min(36 * (len(ver_c) + 1) + 2, 520), key="tabla_crit", on_select=_desde_tabla_crit, selection_mode="single-row",
                         column_config={"Clase": st.column_config.TextColumn(width=60), "Equipo": st.column_config.TextColumn(width=130 if MOVIL else 300), **{n: st.column_config.TextColumn(width=118 if n in ("Funcionamiento", "Mantenibilidad") else 88) for n in CRITERIOS.values()},
                                        "Prob. de fallar": st.column_config.ProgressColumn(f"Prob. de fallar en {ventana} d", format="%.0f %%", min_value=0, max_value=100)})
        else:
            st.info("Ningún equipo cumple esta selección.")
        with st.expander("Cómo se asigna la clase", icon=":material/help:"):
            st.markdown(
                "- **De la matriz**: seguridad (S), calidad (Q) y funcionamiento (W), tal como están evaluados en ella.\n"
                "- **Equipos que no están en la matriz**: S, Q y W son los niveles más frecuentes entre los equipos evaluados de su ubicación técnica; "
                "si esa ubicación no tiene ninguno, los de su línea. La ficha del equipo indica cuál se usó.\n"
                "- **De los avisos de SAP, últimos 12 meses**: operación (D: alto desde 6,8 h de parada, medio desde 2,8 h) "
                "y frecuencia (F: alta desde 3 fallas, media con 1 o 2).\n"
                "- **Mantenibilidad** (M): alta desde 3,7 h por falla o 3,3 millones de COP por aviso; media desde 1,9 h o 1,3 millones. "
                "El costo es el promedio por aviso del archivo de costos cargado o, si no se carga, el de la matriz; sin costo registrado, cuentan solo las horas.\n"
                "- **Clase A**: S alta; o Q alta; o W alto o medio con D, F y M altos a la vez.\n"
                "- **Clase B**: W alto o medio sin los tres altos; o W bajo con los tres altos. **Clase C**: los demás.\n"
                "- Los umbrales son los de la hoja 08_Umbrales_2026, que la matriz marca como propuestos.\n"
                "- La clase no modifica el pronóstico ni las probabilidades.")

        if st.session_state.pop("_abrir_ficha", False) and st.session_state.get("ficha_eq"):
            ficha_equipo(st.session_state["ficha_eq"])

# 5. Equipos
if t_equipos.open:
    with t_equipos:
        conclusion("info", nv.lectura_equipos(rq, ventana, n80, u12["fallas"] / u12["dias"]))
        n_top, largo = (8, 22) if MOVIL else (12, 40)
        cuenta_n = pd.Series([nv.equipo(e) for e in rq["Equipo"].unique()]).value_counts()
        en_lineas = rq.groupby("Equipo")["Proceso"].nunique()

        def con_linea(e: str, p: str) -> str:
            """El mismo nombre en dos líneas son dos filas distintas."""
            return f"{recorta(e)} · {p}" if en_lineas.get(e, 1) > 1 else recorta(e)

        def recorta(e: str) -> str:
            t, c = nv.equipo(e), _codigo_equipo(e)
            if cuenta_n.get(t, 1) > 1 and 0 < len(c) <= 10:                      # el código solo si hace falta distinguir
                return f"{_corto(t, largo - len(c) - 1)} {c}"
            return _corto(t, largo)
        opciones_eq = list(dict.fromkeys(top["Equipo"]))
        if st.session_state.get("ficha_eq") not in opciones_eq:
            st.session_state["ficha_eq"] = None

        g1, g2 = st.columns(2)
        sel = mf.con_equipo(rq).nlargest(n_top, "Horas esperadas").iloc[::-1]
        st.session_state["_pareto_eq"] = sel["Equipo"].tolist()
        fig = go.Figure(go.Bar(
            y=[con_linea(e, p) for e, p in zip(sel["Equipo"], sel["Proceso"])], x=sel["Horas esperadas"], orientation="h",
            marker_color=[AZUL if k >= len(sel) - 3 else AZUL_CLARO for k in range(len(sel))], textfont=dict(color=NAVY, size=12),
            marker_cornerradius=4, text=[f"{num(v, 1)} h" for v in sel["Horas esperadas"]], textposition="outside",
            cliponaxis=False, customdata=np.stack([sel["Equipo"], sel["Prob. falla"], sel["Fallas esperadas"], sel["Fallas 12 m"]], axis=-1),
            hovertemplate="<b>%{customdata[0]}</b><br>%{x:.1f} h esperadas · %{customdata[2]:.2f} fallas esperadas"
                          "<br>Probabilidad de fallar: %{customdata[1]:.0%}<br>Fallas en 12 meses: %{customdata[3]}<extra></extra>"))
        fig.update_layout(showlegend=False, bargap=.42)
        parte3 = sel["Horas esperadas"].tail(3).sum() / max(rq["Horas esperadas"].sum(), 1e-9)
        fig = barras_h(estilo(fig, 500, f"Horas de parada esperadas en {ventana} días",
                              f"Los tres primeros suman el {pct(parte3)} de las horas esperadas. Clic en una barra para abrir su ficha", medio=True))
        fig.update_xaxes(range=[0, sel["Horas esperadas"].max() * 1.18])
        grafico(fig, g1, key="pareto", on_select=_desde_pareto, selection_mode="points")

        ce = mf.cambios_equipos(unidad, CORTE, inicio_obs=inicio_obs)
        if len(ce):
            orden_s = ce["Señal"].map({"Clara": 0, "Por confirmar": 1, "Variación normal": 2})
            cam = ce.assign(o=orden_s, m=ce["Cambio"].abs()).sort_values(["o", "m"], ascending=[True, False]).head(n_top).iloc[::-1]
            nom = [con_linea(e, p) for e, p in zip(cam["Equipo"], cam["Proceso"])]
            grupo_c = np.where(cam["Señal"] == "Variación normal", "Variación normal", np.where(cam["Cambio"] > 0, "Subió", "Bajó"))
            tinte = {"Subió": MAS, "Bajó": MENOS, "Variación normal": GRIS}
            fig = go.Figure()
            for y_, a, b, g_ in zip(nom, cam["Antes"], cam["Ahora"], grupo_c):
                fig.add_scatter(x=[a, b], y=[y_, y_], mode="lines", showlegend=False, hoverinfo="skip",
                                line=dict(color=rgba(tinte[g_], .45 if g_ == "Variación normal" else .7), width=5))
            plant = "<b>%{customdata[0]}</b><br>12 meses previos: %{customdata[1]} fallas<br>Últimos 12 meses: %{customdata[2]} fallas<br>%{customdata[3]}<extra></extra>"
            cd = np.stack([cam["Equipo"], cam["Antes"], cam["Ahora"], cam["Señal"]], axis=-1)
            lado = np.where(cam["Ahora"] >= cam["Antes"], "middle right", "middle left")
            otro = np.where(cam["Ahora"] >= cam["Antes"], "middle left", "middle right")
            fig.add_scatter(x=cam["Antes"], y=nom, mode="markers+text", name="12 meses previos", customdata=cd, hovertemplate=plant,
                            text=[f" {v} " for v in cam["Antes"]], textposition=otro.tolist(), textfont=dict(color="#556b82", size=11.5),
                            cliponaxis=False, marker=dict(size=12, color=FONDO, line=dict(color=GRIS, width=2.5)))
            for g_, rot in [("Subió", "Hoy: subió"), ("Bajó", "Hoy: bajó"), ("Variación normal", "Hoy: normal")]:
                m_ = grupo_c == g_
                if m_.any():
                    fig.add_scatter(x=cam["Ahora"][m_], y=np.array(nom)[m_], mode="markers+text", name=rot, customdata=cd[m_], hovertemplate=plant,
                                    text=[f" <b>{v}</b> " for v in cam["Ahora"][m_]], textposition=lado[m_].tolist(), textfont=dict(color=NAVY, size=12.5), cliponaxis=False,
                                    marker=dict(size=14, color=tinte[g_], line=dict(color=FONDO, width=2)))
            tope_c = max(cam["Antes"].max(), cam["Ahora"].max())
            fig.update_yaxes(categoryorder="array", categoryarray=nom)
            fig = barras_h(estilo(fig, 500, "Fallas por equipo: último año frente al anterior",
                                  "En color, los cambios que superan la variación normal o están por confirmar", medio=True))
            fig.update_xaxes(range=[-.09 * tope_c, tope_c * (1.2 if MOVIL else 1.09)])
            grafico(fig, g2)
        else:
            g2.info("No hay avisos suficientes para comparar un año con otro.")
        conclusion("info", nv.lectura_cambios(ce))

        if costos_abc:
            tc = rq[["Equipo", "Clase"]].assign(codigo=rq["Equipo"].map(_codigo)).merge(costos_abc[3], on="codigo")
            seccion("Costos por equipo", "Avisos del archivo de costos cargado. Incluye trabajos que no son fallas, por eso no se leen como costo de las paradas")
            if tc.empty:
                st.info("Ningún equipo de la selección aparece en el archivo de costos.")
            else:
                conclusion("info", nv.lectura_costos(tc, "la planta" if proceso == PLANTA else proceso if not (causas or equipos) else f"la selección de {proceso}"))
                m = tc.nlargest(10, "Costo total").iloc[::-1]
                fig = go.Figure(go.Bar(y=[recorta(e) for e in m["Equipo"]], x=m["Costo total"] / 1e6, orientation="h", marker_color=AZUL, marker_cornerradius=4,
                                       text=[f"{num(v / 1e6, 1)} M" if MOVIL else f"{num(v / 1e6, 1)} M en {num(n)} aviso{'s' if n != 1 else ''}" for v, n in zip(m["Costo total"], m["Avisos con costo"])],
                                       textposition="outside", cliponaxis=False, textfont=dict(color=NAVY, size=12), hovertemplate="%{y}: %{text}<extra></extra>"))
                fig = barras_h(estilo(fig, 110 + 32 * len(m), "Equipos con mayor costo", "Millones de COP, suma de sus avisos"))
                fig.update_xaxes(range=[0, max(m["Costo total"].max() / 1e6, .1) * 1.25])
                grafico(fig)

        seccion("Todos los equipos", "Marque la casilla de una fila, o elija el equipo en la lista, para abrir su ficha")
        b1, b2 = st.columns([1, 1.3])
        filtro = b1.text_input("Buscar equipo", placeholder="Ej.: SOLDADOR, BOMBA, MOTOR…", key="buscar")
        b2.selectbox("Abrir la ficha de un equipo", opciones_eq, key="ficha_eq", on_change=_desde_selector_equipo,
                     placeholder="Elija un equipo")
        ver_clase = st.pills("Clase ABC", list(COLOR_ABC), key=inicial("ver_clase", None),
                             format_func=lambda c: f"Clase {c}", label_visibility="collapsed")
        vista = rq[rq["Equipo"].str.contains(filtro, case=False, regex=False)] if filtro else rq
        vista = vista[vista["Clase"] == ver_clase] if ver_clase else vista
        propio = vista["Equipo"] != mf.SIN_EQUIPO                                # los avisos de toda la línea van al final y sin clase
        vista = pd.concat([vista[propio], vista[~propio].assign(Clase=None)])
        vista = vista[["Equipo", *(["Proceso"] if proceso == PLANTA else []), "Clase", "Prob. falla", "Fallas esperadas", "Horas esperadas", "Fallas 12 m", "Fallas", "Días sin falla",
                       "MTTR (h)", "Horas parada", "Causa principal", "Última falla"]].reset_index(drop=True)
        st.session_state["_lista_eq"] = vista["Equipo"].tolist()
        vista = vista.assign(Equipo=vista["Equipo"].map(nv.legible), **{"Causa principal": vista["Causa principal"].map(nv.tipo)})
        st.dataframe(vista.assign(**{"Prob. falla": vista["Prob. falla"] * 100}).round({c: 2 for c in vista.select_dtypes("number")}), hide_index=True, width="stretch", height=400, key="tabla_eq", on_select=_desde_tabla,
                     selection_mode="single-row", column_config={
            "Prob. falla": st.column_config.ProgressColumn(f"Prob. de fallar en {ventana} d", format="%.0f %%",
                                                           min_value=0, max_value=100),
            "Equipo": st.column_config.TextColumn(width=170 if MOVIL else 330), "Proceso": st.column_config.TextColumn("Línea"),
            "Causa principal": st.column_config.TextColumn("Tipo de falla principal"),
            "Fallas esperadas": st.column_config.NumberColumn(f"Fallas esperadas en {ventana} d", format="localized",
                                                              help="Número medio de fallas en la ventana; puede ser mayor que 1."),
            "Horas esperadas": st.column_config.NumberColumn("Horas esperadas", format="localized",
                                                             help="Fallas esperadas × horas de parada por falla del equipo."),
            "Clase": st.column_config.TextColumn("Clase ABC"),
            "Fallas 12 m": st.column_config.NumberColumn("Fallas en 12 meses"),
            "Fallas": st.column_config.NumberColumn("Fallas en el historial"),
            "Días sin falla": st.column_config.NumberColumn(format="%.0f", help="Días desde su última falla."),
            "MTTR (h)": st.column_config.NumberColumn("Horas por falla", format="localized"),
            "Horas parada": st.column_config.NumberColumn("Horas perdidas (historial)", format="localized"),
            "Última falla": st.column_config.DatetimeColumn(format="DD/MM/YYYY"),
        })
        como_leer(
            "- **Fallas esperadas**: ritmo de fallas del equipo por los días de la ventana. Los avisos "
            "recientes pesan más: uno de hace 6 meses pesa la mitad que uno de hoy.\n"
            "- **Horas esperadas**: fallas esperadas × horas por falla. También aquí lo reciente pesa más: una parada de hace un año pesa la mitad. En "
            "equipos con pocas fallas, las horas por falla se acercan a la media de la línea, para que una sola parada larga no domine el orden.\n"
            "- **Cambios**: se comparan los días con falla de los dos últimos años. «Supera la variación normal» significa que sería raro "
            "ver esa diferencia por azar, aun revisando muchos equipos a la vez. No indica la causa.")
        if st.session_state.pop("_abrir_ficha", False) and st.session_state.get("ficha_eq"):
            ficha_equipo(st.session_state["ficha_eq"])

# 6. Causas
if t_causas.open:
    with t_causas:
        arriba = st.container()
        op1, op2, _ = st.columns([1, 1, 1.4])
        metrica = op1.segmented_control("Medir por", ["fallas", "horas"], key=inicial("medir", "fallas"), **UNO, label_visibility="collapsed",
                                       format_func={"fallas": "Número de fallas", "horas": "Horas de parada"}.get) or "fallas"
        suf = " h" if metrica == "horas" else ""
        medir = lambda d, por: (d.groupby(por)["duracion_h"].sum() if metrica == "horas" else d.groupby(por).size())
        per = op2.segmented_control("Período", ["12m", "todo"], key=inicial("per_causas", "12m"), **UNO, label_visibility="collapsed",
                                   format_func={"todo": "Todo el historial", "12m": "Últimos 12 meses"}.get) or "12m"
        ed = (CORTE - unidad["inicio"]).dt.days
        base_c = unidad[ed < 365] if per == "12m" and (ed < 365).any() else unidad
        periodo_c = "los últimos 12 meses" if per == "12m" else f"el historial desde {nv.mes(an.desde)}"
        with arriba:
            conclusion("info", nv.lectura_causas(base_c, unidad, periodo_c))
        m1, m2 = st.columns([1.25, 1])
        grafico(mapa_causas(base_c, metrica, periodo_c.capitalize()), m1)
        grupos = medir(base_c, "causa").sort_values(ascending=False).index.tolist()
        if st.session_state.get("grupo_det") not in grupos:
            st.session_state["grupo_det"] = grupos[0]
        with m2:
            grupo_sel = st.selectbox("Explicar un tipo de falla", grupos, key="grupo_det", format_func=nv.tipo)
            conclusion("info", nv.lectura_tipo(base_c, grupo_sel, CORTE, periodo_c))
            sub_c = base_c[base_c["causa"] == grupo_sel]
            for campo, tit in [("sintoma", "Síntomas más registrados"), ("detalle_causa", "Causas raíz más registradas")]:
                v = medir(sub_c, campo).sort_values().tail(5)
                fig = go.Figure(go.Bar(y=[nv.tipo(i)[:30 if MOVIL else 34] for i in v.index], x=v, orientation="h", marker_cornerradius=4,
                                       marker_color=[AZUL if k == len(v) - 1 else AZUL_CLARO for k in range(len(v))],
                                       text=[f"{num(x)}{suf}" for x in v], textposition="outside", cliponaxis=False,
                                       textfont=dict(color=NAVY, size=12), hovertemplate=f"%{{y}}: %{{x:,.0f}}{suf}<extra></extra>"))
                fig.update_layout(bargap=.42, showlegend=False)
                fig = barras_h(estilo(fig, 205, tit))
                fig.update_xaxes(range=[0, max(v.max(), 1) * 1.15])
                grafico(fig)

        seccion("Cómo cambian con el tiempo")
        ahora, antes = medir(unidad[ed < 365], "causa"), medir(unidad[(ed >= 365) & (ed < 730)], "causa")
        cmp_c = pd.DataFrame({"antes": antes, "ahora": ahora}).fillna(0).sort_values("ahora")
        cmp_c = cmp_c[cmp_c.sum(axis=1) > 0].tail(8)
        c1, c2 = st.columns(2)
        eje_c = [nv.tipo(c) for c in cmp_c.index]
        fig = go.Figure()
        for col, nom_c, color_c in [("antes", "12 meses previos", AZUL_CLARO), ("ahora", "Últimos 12 meses", AZUL)]:
            fig.add_bar(y=eje_c, x=cmp_c[col], name=nom_c, orientation="h", marker_color=color_c, marker_cornerradius=4,
                        text=[f"{num(v)}{suf}" for v in cmp_c[col]], textposition="outside", cliponaxis=False, textfont=dict(color=NAVY, size=11.5),
                        hovertemplate=f"%{{y}} · {nom_c}: %{{x:,.0f}}{suf}<extra></extra>")
        fig.update_layout(barmode="group", bargap=.3, bargroupgap=.08, legend_traceorder="reversed")
        dif_c = (cmp_c["ahora"] - cmp_c["antes"])
        mayor = dif_c.abs().idxmax()
        fig = barras_h(estilo(fig, 430, "Tipos de falla: último año frente al anterior",
                              f"El mayor cambio: {nv.tipo(mayor).lower()}, de {num(cmp_c.at[mayor, 'antes'])} a {num(cmp_c.at[mayor, 'ahora'])}{suf or ' fallas'}", medio=True))
        fig.update_xaxes(range=[0, max(cmp_c.to_numpy().max(), 1) * 1.15])
        grafico(fig, c1)

        est = unidad.assign(anio=unidad["inicio"].dt.year, mes=unidad["inicio"].dt.month)
        piv = (est.pivot_table(index="anio", columns="mes", values="duracion_h", aggfunc="sum") if metrica == "horas" else
               est.pivot_table(index="anio", columns="mes", values="inicio", aggfunc="size"))
        piv = piv.reindex(index=range(est["anio"].min(), est["anio"].max() + 1), columns=range(1, 13)).fillna(0)
        dentro_obs = np.array([[pd.Timestamp(a, m, 1) + pd.offsets.MonthEnd(0) >= inicio_obs and pd.Timestamp(a, m, 1) <= CORTE
                                for m in piv.columns] for a in piv.index])
        fig = px.imshow(np.where(dentro_obs, piv.to_numpy(dtype=float), np.nan), x=MES_CORTO, y=[int(a) for a in piv.index],
                        text_auto=".0f", aspect="auto", color_continuous_scale=[[0, "#e4ecf5"], [0.5, "#6fa8dc"], [1, "#0b4f94"]])
        fig.update_traces(hovertemplate="%{x} %{y}: %{z:,.0f}" + suf + "<extra></extra>", xgap=3, ygap=3)
        fig.update_layout(coloraxis_showscale=False)
        for a in piv.index:
            fig.add_annotation(x=1.01, xref="paper", y=int(a), text=f"<b>{num(piv.loc[a].sum())}</b>", showarrow=False, xanchor="left",
                               font=dict(color=NAVY, size=12))
        fig.add_annotation(x=1.01, xref="paper", y=1, yref="paper", yanchor="bottom", text="Total", showarrow=False, xanchor="left",
                           font=dict(color="#556b82", size=11.5))
        fig = estilo(fig, 430, f"{'Horas de parada' if suf else 'Fallas'} por mes y año", "Más oscuro, más " + ("horas de parada" if suf else "fallas") + ". A la derecha, el total del año", medio=True)
        fig.update_xaxes(showline=False, showgrid=False); fig.update_yaxes(showgrid=False, tickmode="array", tickvals=[int(a) for a in piv.index], ticktext=[str(a) for a in piv.index])
        fig.update_layout(margin_r=48, margin_t=fig.layout.margin.t + 12)
        grafico(fig, c2)

# 7. Avisos: lo que quedó escrito en SAP
if t_avisos.open:
    with t_avisos:
        a1, _ = st.columns([1, 2])
        per_a = a1.segmented_control("Período", ["12m", "todo"], key=inicial("per_avisos", "12m"), **UNO, label_visibility="collapsed",
                                     format_func={"todo": "Todo el historial", "12m": "Últimos 12 meses"}.get) or "12m"
        av = unidad[(CORTE - unidad["inicio"]) <= pd.Timedelta(days=365)] if per_a == "12m" else unidad
        if av.empty:
            av, per_a = unidad, "todo"
            st.caption("No hay avisos en los últimos 12 meses con estos filtros: se muestra todo el historial.")
        av = av.assign(duracion_h=av["duracion_h"].clip(lower=0).fillna(0))
        conclusion("info", nv.lectura_avisos(av, "los últimos 12 meses" if per_a == "12m" else f"el historial desde {nv.mes(av['inicio'].min())}"))

        z1, z2 = st.columns(2)
        zona = ["Proceso", "zona"] if proceso == PLANTA else ["zona"]
        z = av.groupby(zona)["duracion_h"].agg(["size", "sum"]).sort_values(["sum", "size"]).tail(10)
        nombre_z = [f"{nv.tipo(i[-1])} ({i[0]})" if isinstance(i, tuple) else nv.tipo(i) for i in z.index]
        fig = go.Figure(go.Bar(y=[_partir(n, 24) if MOVIL else n[:42] for n in nombre_z], x=z["sum"], orientation="h", marker_color=AZUL, marker_cornerradius=4,
                               text=[f"{num(h, 1)} h · {num(n)}" + ("" if MOVIL else f" aviso{'s' if n != 1 else ''}") for n, h in zip(z["size"], z["sum"])], textposition="outside", cliponaxis=False,
                               textfont=dict(color=NAVY, size=12), hovertemplate="%{y}: %{text}<extra></extra>"))
        fig = barras_h(estilo(fig, 430, "Zonas con más horas de parada", "Ubicación técnica del aviso: horas de parada y número de avisos", medio=True))
        fig.update_xaxes(range=[0, max(z["sum"].max(), .1) * (1.4 if MOVIL else 1.5)])
        grafico(fig, z1)

        cortes_d = [0, .5, 1, 2, 4, 8, np.inf]
        rot_d = ["< ½ h", "½ a 1", "1 a 2", "2 a 4", "4 a 8", "8 o más"] if MOVIL else ["Menos de ½ h", "½ a 1 h", "1 a 2 h", "2 a 4 h", "4 a 8 h", "8 h o más"]
        dd = av.groupby(pd.cut(av["duracion_h"], cortes_d, labels=rot_d, right=False), observed=False)["duracion_h"].agg(["size", "sum"])
        fig = go.Figure()
        for col, nom_d, color_d in (("size", "% de los avisos", AZUL_CLARO), ("sum", "% de las horas", AZUL)):
            v = 100 * dd[col] / max(dd[col].sum(), 1e-9)
            fig.add_bar(x=rot_d, y=v, name=nom_d, marker_color=color_d, marker_cornerradius=4, text=[f"{num(x)} %" for x in v], textposition="outside",
                        cliponaxis=False, textfont=dict(color=NAVY, size=10 if MOVIL else 12), customdata=dd[col],
                        hovertemplate="%{x}: %{y:.0f} %<br>%{customdata:,.0f} " + ("avisos" if col == "size" else "horas") + "<extra></extra>")
        fig.update_layout(barmode="group", bargap=.25, bargroupgap=.06)
        fig = estilo(fig, 430, "Paradas cortas y largas", "Qué parte de los avisos y de las horas corresponde a cada duración", medio=True)
        fig.update_yaxes(visible=False); fig.update_xaxes(showgrid=False, tickangle=0)
        grafico(fig, z2)

        DIAS, FRANJAS = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"], [f"{h:02d} a {h + 3:02d} h" for h in range(0, 24, 3)]
        dh = pd.crosstab(av["inicio"].dt.dayofweek, av["inicio"].dt.hour // 3).reindex(index=range(7), columns=range(8), fill_value=0)
        fig = px.imshow(dh.to_numpy(), x=[f[:2] + "–" + f[5:7] for f in FRANJAS] if MOVIL else FRANJAS, y=[d[:3] for d in DIAS] if MOVIL else DIAS, text_auto=True, aspect="auto",
                        color_continuous_scale=[[0, "#e4ecf5"], [0.5, "#6fa8dc"], [1, "#0b4f94"]])
        fig.update_traces(hovertemplate="%{y}, %{x}: %{z} avisos<extra></extra>", xgap=3, ygap=3)
        fig.update_layout(coloraxis_showscale=False)
        en_punto = av["inicio"].dt.minute.eq(0).mean()
        fig = estilo(fig, 400, "Día y hora en que empiezan las fallas", f"Número de avisos según la hora de inicio escrita en SAP. El {pct(en_punto)} tiene una hora exacta, "
                     "sin minutos: puede ser aproximada")
        fig.update_xaxes(showline=False, showgrid=False); fig.update_yaxes(showgrid=False)
        grafico(fig)

        seccion("Buscar en los avisos", "Escriba una palabra del aviso, el equipo, la zona, el síntoma, la causa o el número de aviso")
        busca = st.text_input("Buscar", placeholder="Ej.: rodamiento, fuga, comunicación…", key=inicial("buscar_aviso", ""), label_visibility="collapsed")
        lista = av.sort_values("inicio", ascending=False)
        if busca.strip():
            sin = lambda x: x.fillna("").astype(str).map(mf._sin_tildes).str.upper()
            texto_a = sin(lista["descripcion"] + " " + lista["equipo"] + " " + lista["zona"] + " " + lista["sintoma"] + " " + lista["detalle_causa"] + " " + lista["causa"] + " " + lista["aviso"])
            for palabra in mf._sin_tildes(busca).upper().split():
                lista = lista[texto_a.loc[lista.index].str.contains(palabra, regex=False)]
        n_l = len(lista)
        st.markdown(f"**{num(n_l)} aviso{'s' if n_l != 1 else ''}** · {num(lista['duracion_h'].sum(), 1)} horas de parada · {num(lista['equipo'].nunique())} equipo{'s' if lista['equipo'].nunique() != 1 else ''}")
        if n_l:
            ver = pd.DataFrame({"Fecha": lista["inicio"], "Horas": lista["duracion_h"], "Qué se reportó": lista["descripcion"], "Equipo": lista["equipo"].map(nv.legible),
                                "Zona": lista["zona"].map(nv.tipo), "Tipo de falla": lista["causa"].map(nv.tipo), "Síntoma": lista["sintoma"].map(nv.tipo),
                                "Causa raíz": lista["detalle_causa"].map(nv.tipo), "Aviso": lista["aviso"]})
            if proceso == PLANTA:
                ver.insert(1, "Línea", lista["Proceso"])
            st.dataframe(ver, hide_index=True, width="stretch", height=min(36 * (n_l + 1) + 2, 420), column_config={
                "Fecha": st.column_config.DatetimeColumn(format="DD/MM/YYYY HH:mm"), "Horas": st.column_config.NumberColumn(format="localized")})

        casos_r = mf.revision_avisos(unidad)
        if casos_r:
            seccion("Avisos por revisar en SAP", "Datos incompletos o que se contradicen en todo el historial elegido. Se usan como están escritos")
            rev = {f"{k}: {num(len(v))}": v for k, v in casos_r.items()}
            motivo = st.selectbox("Motivo", list(rev), key="motivo_rev", label_visibility="collapsed")
            r_ = rev[motivo]
            vista_r = pd.DataFrame({"Aviso": r_["aviso"], "Línea": r_["Proceso"], "Inicio": r_["inicio"], "Duración en SAP (h)": r_["duracion_h"], "Entre inicio y fin (h)": r_["lapso_h"],
                                    "Equipo": r_["equipo"].map(nv.legible), "Zona": r_["zona"].map(nv.tipo), "Qué se reportó": r_["descripcion"], "Filas": r_["filas"]})
            if motivo.startswith("Aviso en varias"):
                st.caption("Cada uno se cuenta como una sola falla, con la primera causa que trae el archivo.")
            else:
                vista_r = vista_r.drop(columns="Filas")
            st.dataframe(vista_r, hide_index=True, width="stretch", height=min(36 * (len(r_) + 1) + 2, 340), column_config={
                "Inicio": st.column_config.DatetimeColumn(format="DD/MM/YYYY HH:mm"), "Duración en SAP (h)": st.column_config.NumberColumn(format="localized"),
                "Entre inicio y fin (h)": st.column_config.NumberColumn(format="localized")})

# 8. Metas y plan
if t_metas.open:
    with t_metas:
        seccion("Metas", "Escriba sus metas para ver qué tan probable es cumplirlas")
        e1, e2, e3 = st.columns(3)
        e1.number_input("Máximo de fallas por mes", 0, 500, step=1, key=K_MES)
        e2.number_input(f"Presupuesto de horas de parada ({horizonte} meses)", 0, 100000, step=10, key=K_HORAS)
        e3.number_input(f"Máximo de fallas en total ({horizonte} meses)", 0, 100000, step=5, key=K_TOTAL)
        tono_meta, texto_meta = nv.lectura_escenarios(sim.fallas, meta_mes, tot_h, presupuesto, tot_f, meta_total, horizonte)
        conclusion(tono_meta, texto_meta)

        c3, c4 = st.columns(2)
        prob_mes = (sim.fallas > meta_mes).mean(0)
        fig = go.Figure(go.Bar(x=sim.meses, y=prob_mes, marker_color=AZUL, marker_cornerradius=4, textfont=dict(color="#fff", size=9 if MOVIL else 11), textangle=0, constraintext="none",
                               text=[pct(p) for p in prob_mes] if len(prob_mes) <= 14 else None, textposition="inside", insidetextanchor="middle",
                               hovertemplate="%{x|%m/%Y}: %{y:.1%}<extra></extra>"))
        fig.add_hline(y=.5, line=dict(color="#556b82", width=1.5, dash="6px,4px"))
        fig.update_layout(bargap=.22, yaxis=dict(tickformat=".0%", range=[0, max(.62, prob_mes.max() * 1.18)], tickvals=[0, .25, .5, .75, 1]),
                          xaxis=eje_meses(sim.meses))
        fig = estilo(fig, 400, f"Probabilidad de pasar de {meta_mes} fallas en cada mes",
                     "Por encima de la línea de 50 %, superar la meta es más probable que cumplirla", medio=True)
        fig.update_xaxes(showgrid=False)
        grafico(fig, c3)

        xs = np.sort(tot_h)
        prob_x = 1 - np.arange(len(xs)) / len(xs)
        pu = (tot_h > presupuesto).mean()
        paso_x = max(len(xs) // 500, 1)
        xe, pe = xs[::paso_x], prob_x[::paso_x]
        fig = go.Figure()
        for m_, c_, al in [(xe <= presupuesto, AZUL, .10), (xe >= presupuesto, AMBAR, .22)]:
            fig.add_scatter(x=np.r_[presupuesto, xe[m_]] if c_ == AMBAR else np.r_[xe[m_], presupuesto],
                            y=np.r_[pu, pe[m_]] if c_ == AMBAR else np.r_[pe[m_], pu], mode="lines", line=dict(color=c_, width=3), fill="tozeroy",
                            fillcolor=rgba(c_, al), hovertemplate="Llegar a %{x:,.0f} h o más: %{y:.1%}<extra></extra>")
        fig.add_shape(type="line", x0=presupuesto, x1=presupuesto, y0=0, y1=pu, line=dict(color="#556b82", width=1.5, dash="6px,4px"))
        fig.add_scatter(x=[presupuesto], y=[pu], mode="markers", marker=dict(size=13, color=NAVY, line=dict(color=FONDO, width=2)), hoverinfo="skip")
        fig.add_annotation(x=presupuesto, y=pu, text=f"<b>{pct(pu)}</b> de superar {num(presupuesto)} h", showarrow=False,
                           xanchor="left", yanchor="bottom", xshift=10, font=dict(color=NAVY, size=13))
        fig.update_layout(xaxis_title=f"Horas de parada en {horizonte} meses", showlegend=False,
                          yaxis=dict(tickformat=".0%", range=[0, 1.04], tickvals=[0, .25, .5, .75, 1]))
        fig = estilo(fig, 400, "Probabilidad de llegar a cada nivel de horas", "En ámbar, los totales que superan el presupuesto", medio=True)
        fig.update_xaxes(showgrid=False)
        grafico(fig, c4)
        with st.expander("Ver la distribución de los totales", icon=":material/bar_chart:"):
            c5, c6 = st.columns(2)
            grafico(histograma(tot_f, f"Total de fallas en {horizonte} meses", "Fallas en el período"), c5)
            grafico(histograma(tot_h, f"Total de horas de parada en {horizonte} meses", "Horas de parada en el período", " h"), c6)

        seccion("Simular un plan", "Elija qué va a atacar, cuánto espera reducir y desde cuándo; el efecto se calcula sobre los mismos escenarios")
        p1, p2 = st.columns([1.15, 1], gap="large")
        foco = p1.segmented_control("Qué va a atacar", ["equipos", "causas", "todo"], key=inicial("plan_foco", "equipos"), **UNO,
                                    format_func={"equipos": "Equipos", "causas": "Tipos de falla",
                                                 "todo": "Toda la selección"}.get) or "equipos"
        rec = unidad[unidad["inicio"] >= CORTE - pd.DateOffset(months=24)]
        rec = rec if len(rec) >= 10 else unidad
        campo_plan = {"equipos": "equipo", "causas": "causa"}.get(foco)
        if campo_plan:
            opciones = rec.groupby(campo_plan)["duracion_h"].sum().sort_values(ascending=False).index.tolist()
            sel_plan = p1.multiselect("Incluidos en el plan", opciones, help="Ordenados por horas perdidas en los últimos 24 meses.",
                                      key=inicial(f"plan_{foco}_{alcance}", opciones[:3 if foco == "equipos" else 1]))
            en_plan = rec[campo_plan].isin(sel_plan)
        else:
            sel_plan, en_plan = ["todo"], pd.Series(True, index=rec.index)
        # Peso en fallas: últimos 12 meses (igual que el ritmo). Peso en horas: últimos 24, porque las paradas largas son escasas.
        en_12 = rec["inicio"] > CORTE - pd.Timedelta(days=365)
        s_f = float(en_plan[en_12].mean()) if en_12.any() else float(en_plan.mean())
        s_h = float(rec.loc[en_plan, "duracion_h"].sum() / max(rec["duracion_h"].sum(), 1e-9))
        p1.caption(f"Lo elegido reúne el **{pct(s_f)}** de las fallas de los últimos 12 meses y el **{pct(s_h)}** de las horas de "
                   "parada de los últimos 24.")
        red_f = p2.slider("Reducción de fallas en lo elegido", 0, 100, step=5, format="%d %%", key=inicial("plan_red", 30))
        red_t = p2.slider("Reducción de la duración de cada parada", 0, 80, step=5, format="%d %%", key=inicial("plan_mttr", 0))
        primer_mes_plan = 1 if an.mes_en_curso else 0       # lo ya registrado en el mes en curso no se puede evitar
        ini_plan = p2.select_slider("Empieza a dar efecto en", options=list(range(primer_mes_plan, len(sim.meses))),
                                    key=inicial(f"plan_ini_{alcance}", min(1, len(sim.meses) - 1)),
                                    format_func=lambda i: nv.mes(sim.meses[i]).capitalize())
        costo = p2.number_input("Costo de una hora de parada (opcional)", min_value=0, step=100, key=inicial("plan_costo", 0),
                                help="En su moneda. Déjelo en 0 si no quiere calcular el ahorro.")

        activo = np.arange(len(sim.meses)) >= ini_plan
        rng_plan = np.random.default_rng(int(semilla) + 2027)
        fallas_plan = sim.fallas - rng_plan.binomial(sim.fallas.astype(np.int64), s_f * red_f / 100) * activo
        horas_plan = sim.horas * np.where(activo, (1 - s_h) + s_h * (1 - red_f / 100) * (1 - red_t / 100), 1.0)
        tot_fp, tot_hp = fallas_plan.sum(1), horas_plan.sum(1)
        horas_periodo = float(np.sum(pd.DatetimeIndex(sim.meses).days_in_month) * 24 * n_lineas)
        evit_f, evit_h = tot_f.mean() - tot_fp.mean(), tot_h.mean() - tot_hp.mean()
        d0, d1 = 1 - tot_h.mean() / horas_periodo, 1 - tot_hp.mean() / horas_periodo
        with st.container(key="kpis_plan"):
            q = st.columns(5 if costo else 4)
        q[0].metric("Fallas evitadas", num(evit_f), f"{num(tot_f.mean())} → {num(tot_fp.mean())}", **neutro)
        q[1].metric("Horas recuperadas", f"{num(evit_h)} h", f"{num(tot_h.mean())} → {num(tot_hp.mean())} h", **neutro)
        q[2].metric("Disponibilidad pronosticada", pct(d1, 2), f"sin plan: {pct(d0, 2)}", **neutro)
        q[3].metric("Superar el presupuesto de horas", pct((tot_hp > presupuesto).mean()), f"sin plan: {pct(pu)}", **neutro)
        if costo:
            q[4].metric("Ahorro esperado", num(evit_h * costo), "horas recuperadas × costo", **neutro)
        if not sel_plan or red_f + red_t == 0:
            conclusion("info", "Elija qué incluir en el plan y mueva los controles de reducción para ver su efecto.")
        else:
            texto_plan = (f"Si se logra la reducción supuesta, en {horizonte} meses habría unas **{num(evit_f)} fallas** y "
                          f"**{num(evit_h)} horas de parada** menos, y la probabilidad de superar {num(presupuesto)} horas pasaría de "
                          f"**{pct(pu)}** a **{pct((tot_hp > presupuesto).mean())}**.")
            if costo:
                texto_plan += f" Con {num(costo)} por hora de parada, el ahorro esperado es **{num(evit_h * costo)}**."
            conclusion("info", texto_plan + " Las reducciones las define usted: la herramienta no estima cuánto logrará un plan.")
        ac0, ac1 = np.cumsum(sim.horas, axis=1), np.cumsum(horas_plan, axis=1)
        lo_, hi_ = np.percentile(ac1, [LO, HI], axis=0)
        fig = go.Figure()
        fig.add_scatter(x=sim.meses, y=hi_, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=sim.meses, y=lo_, mode="lines", fill="tonexty", fillcolor=rgba(TEAL, .12), line=dict(width=0),
                        name=f"Rango de {confianza} % con el plan", hoverinfo="skip")
        fig.add_scatter(x=sim.meses, y=ac0.mean(0), name="Sin plan (promedio)", mode="lines", line=dict(color=GRIS, width=3, dash="6px,4px"),
                        hovertemplate="Sin plan: %{y:,.0f} h<extra></extra>")
        fig.add_scatter(x=sim.meses, y=ac1.mean(0), name="Con el plan (promedio)", mode="lines", line=dict(color=TEAL, width=3.5),
                        fill="tonexty", fillcolor=rgba(TEAL, .30), hovertemplate="Con el plan: %{y:,.0f} h<extra></extra>")
        juntos = abs(ac0[:, -1].mean() - ac1[:, -1].mean()) < .06 * hi_[-1]
        for v, c_, pos_ in [(ac0[:, -1].mean(), GRIS, "top right" if juntos else "middle right"), (ac1[:, -1].mean(), TEAL, "bottom right" if juntos else "middle right")]:
            fig.add_scatter(x=[sim.meses[-1]], y=[v], mode="markers+text", text=[f"<b>{num(v)} h</b>"], textposition=pos_, showlegend=False,
                            textfont=dict(color=NAVY, size=13), hoverinfo="skip", cliponaxis=False, marker=dict(size=10, color=c_, line=dict(color=FONDO, width=2)))
        fig.add_hline(y=presupuesto, line=dict(color="#556b82", dash="6px,4px", width=1.5))
        fig.add_annotation(x=0, xref="paper", y=presupuesto, text=f"Presupuesto: <b>{num(presupuesto)} h</b>", showarrow=False,
                           xanchor="left", yanchor="bottom", xshift=6, font=dict(color=NAVY, size=12))
        fig.update_layout(hovermode="x unified", xaxis=eje_meses(sim.meses), yaxis=dict(rangemode="tozero", ticksuffix=" h"))
        fig = estilo(fig, 430, "Horas de parada acumuladas en el período", "La zona más oscura entre las dos líneas son las horas que evitaría el plan")
        fig.update_xaxes(showgrid=False)
        fig.update_layout(margin_r=64)
        grafico(fig)

# 9. Líneas
if t_lineas.open:
    with t_lineas:
        comp = comparar(base_lineas, CORTE, cfg, INICIOS, LO, HI)
        if proceso != PLANTA:
            cuadrantes_linea()
            seccion(f"{proceso} frente a las demás líneas", "Todas las líneas con la misma configuración, sin filtros de tipo de falla ni de equipo")
            conclusion("info", nv.posicion_linea(comp, proceso, horizonte) + "\n\n" + nv.lectura_comparativo(comp))
        else:
            st.caption("Elija una línea en la parte superior para ver las paradas, las horas y el cuadrante de cada una de sus causas.")
            conclusion("info", nv.lectura_comparativo(comp))
        n_col = 2 if MOVIL else 3
        n_fil = int(np.ceil(len(comp) / n_col))
        fig = make_subplots(rows=n_fil, cols=n_col, subplot_titles=[" "] * len(comp), shared_yaxes="all",
                            vertical_spacing=.14, horizontal_spacing=.04)
        for i, p in enumerate(comp["Proceso"]):
            m12 = mf.movil_12m(mf.serie_mensual(base_lineas[base_lineas["Proceso"] == p], CORTE))
            m12 = m12[m12.index >= INICIOS[p] + pd.DateOffset(months=11)]
            r_, c_ = i // n_col + 1, i % n_col + 1
            tinta = AZUL if proceso in (p, PLANTA) else "#7f9dbd"
            cambio_l = ""
            if len(m12) > 12 and m12["fallas"].iloc[-13]:
                v_ = m12["fallas"].iloc[-1] / m12["fallas"].iloc[-13] - 1
                cambio_l = f"  {'+' if v_ > 0 else '−' if v_ < 0 else ''}{pct(abs(v_))} en un año"
            fig.layout.annotations[i].update(text=f"<b>{p}</b><span style='color:#556b82;font-size:{10 if MOVIL else 12}px'>{cambio_l}</span>", xanchor="left",
                                             x=fig.layout[f"xaxis{i + 1 if i else ''}"].domain[0])
            fig.add_scatter(x=m12.index, y=m12["fallas"], mode="lines", line=dict(color=tinta, width=3), showlegend=False,
                            fill="tozeroy", fillcolor=rgba(tinta, .10),
                            hovertemplate=f"{p}, 12 meses hasta %{{x|%m/%Y}}: %{{y:.0f}} fallas<extra></extra>", row=r_, col=c_)
            if len(m12):
                fig.add_scatter(x=[m12.index[-1]], y=[m12["fallas"].iloc[-1]], mode="markers+text", showlegend=False, cliponaxis=False,
                                marker=dict(size=10, color=tinta, line=dict(color=FONDO, width=2)), hoverinfo="skip",
                                text=[f"<b>{num(m12['fallas'].iloc[-1])}</b>"], textposition="top center",
                                textfont=dict(color=NAVY, size=12), row=r_, col=c_)
        fig.update_annotations(font=dict(size=12 if MOVIL else 14, color=NAVY), yshift=4)
        fig = estilo(fig, 235 * n_fil + 60, "Fallas acumuladas en 12 meses, línea por línea",
                     "Cada punto suma 12 meses calendario completos, sin contar el mes en curso; todas las líneas usan la misma escala")
        fig.update_layout(margin_t=fig.layout.margin.t + 26)
        fig.update_yaxes(rangemode="tozero"); fig.update_xaxes(
            showgrid=False, tickformat="%Y", tickvals=pd.date_range(base_lineas["inicio"].min(), CORTE, freq="2YS" if MOVIL else "YS"),
                                                               range=[base_lineas["inicio"].min(), CORTE + pd.Timedelta(days=330 if MOVIL else 90)])
        fig.update_layout(hovermode="closest")
        grafico(fig)
        tarde = [p for p in comp["Proceso"] if INICIOS[p] > base_lineas["inicio"].min() + pd.Timedelta(days=60)]
        if tarde:
            st.caption(f"{', '.join(tarde)}: los avisos comienzan en {nv.mes(INICIOS[tarde[0]])}, por eso su curva empieza después.")

        c1, c2 = st.columns(2) if proceso == PLANTA else (st.container(), None)
        co = comp.sort_values("Fallas media")
        fig = go.Figure()
        fig.add_bar(y=co["Proceso"], x=co["Fallas alto"] - co["Fallas bajo"], base=co["Fallas bajo"], orientation="h", width=.30, marker_cornerradius=8,
                    marker_color=rgba(AZUL, .26), name=f"Rango de {confianza} %", customdata=co["Fallas alto"],
                    hovertemplate="%{y}: de %{base:.0f} a %{customdata:.0f} fallas<extra></extra>")
        fig.add_scatter(y=co["Proceso"], x=co["Fallas media"], mode="markers+text", name="Pronóstico (promedio)",
                        marker=dict(size=14, color=AZUL, line=dict(color=FONDO, width=2)), text=[f"<b>{num(v)}</b>" for v in co["Fallas media"]],
                        textposition="top center", textfont=dict(color=NAVY, size=12.5), hovertemplate="%{y}: %{x:.0f} fallas esperadas<extra></extra>")
        if horizonte == 12:
            fig.add_scatter(y=co["Proceso"], x=co["Últimos 12 m"], mode="markers", name="Últimos 12 meses",
                            marker=dict(symbol="line-ns", size=15, line=dict(color=NAVY, width=2.5)),
                            hovertemplate="%{y}: %{x:.0f} fallas en los últimos 12 meses<extra></extra>")
        fig.update_xaxes(rangemode="tozero")
        fig = estilo(fig, 470, f"Fallas esperadas en {horizonte} meses", "El punto es el promedio y la barra, el rango en que queda la mayoría de los escenarios", medio=proceso == PLANTA)
        fig.update_yaxes(showgrid=False, ticklabelstandoff=10)
        grafico(fig, c1)

        if c2 is not None:      # con una línea elegida, los cuadrantes de arriba muestran sus causas
            procs = comp["Proceso"].tolist()
            st.session_state["_matriz_proc"] = procs
            rep_h = comp["Reparación media (h)"]
            fig = go.Figure(go.Scatter(
                x=comp["Fallas media"], y=comp["Horas media"], mode="markers", text=procs,
                marker=dict(size=rep_h, sizemode="area", sizeref=2 * rep_h.max() / 40 ** 2, sizemin=9,
                            color=[AZUL if pr == proceso else "#8fb8e6" for pr in procs], line=dict(color=FONDO, width=2)),
                customdata=np.stack([comp["Disponibilidad"], comp["Falla cada (días)"], rep_h], axis=-1),
                hovertemplate="<b>%{text}</b><br>Fallas esperadas: %{x:,.0f}<br>Horas de parada: %{y:,.0f}"
                              "<br>Disponibilidad por fallas: %{customdata[0]:.1%}<br>Una falla cada %{customdata[1]:.1f} días"
                              "<br>Horas por falla: %{customdata[2]:.1f}<extra></extra>"))
            mx, my = comp["Fallas media"].mean(), comp["Horas media"].mean()
            rx = max(comp["Fallas media"].max() - comp["Fallas media"].min(), 1)
            ry = max(comp["Horas media"].max() - comp["Horas media"].min(), 1)
            ex = [comp["Fallas media"].min() - .22 * rx, comp["Fallas media"].max() + .26 * rx]
            ey = [comp["Horas media"].min() - .2 * ry, comp["Horas media"].max() + .25 * ry]
            fig.add_shape(type="rect", x0=mx, x1=ex[1], y0=my, y1=ey[1], fillcolor=rgba(AZUL, .07), line_width=0, layer="below")
            fig.add_vline(x=mx, line=dict(color="#8fa0b1", dash="6px,4px", width=1.2)); fig.add_hline(y=my, line=dict(color="#8fa0b1", dash="6px,4px", width=1.2))
            ancho_g, alto_g, letra_g = (275, 290, 9.5) if MOVIL else (430, 325, 11.5)
            a_px = lambda r_: ((r_["Fallas media"] - ex[0]) / (ex[1] - ex[0]) * ancho_g, (r_["Horas media"] - ey[0]) / (ey[1] - ey[0]) * alto_g,  # noqa: E731
                               max(20 * np.sqrt(r_["Reparación media (h)"] / rep_h.max()), 5) + 3)
            cifras = [f"{num(r_['Fallas media'])} fallas · {num(r_['Horas media'])} h" for _, r_ in comp.iterrows()]
            lados = _lados([a_px(r_) for _, r_ in comp.iterrows()], [len(c) * letra_g * .48 + 3 for c in cifras], letra_g * 2.7,
                           ancho_g, alto_g, (mx - ex[0]) / (ex[1] - ex[0]) * ancho_g, (my - ey[0]) / (ey[1] - ey[0]) * alto_g)
            for (_, r_), cifra, lado in zip(comp.iterrows(), cifras, lados):
                radio_ = a_px(r_)[2]
                ax_ = {"derecha": "left", "izquierda": "right"}.get(lado, "center")
                fig.add_annotation(x=r_["Fallas media"], y=r_["Horas media"], showarrow=False, xanchor=ax_, align=ax_,
                                   yanchor={"arriba": "bottom", "abajo": "top"}.get(lado, "middle"),
                                   xshift={"derecha": radio_, "izquierda": -radio_}.get(lado, 0), yshift={"arriba": radio_, "abajo": -radio_}.get(lado, 0),
                                   text=f"<b>{r_['Proceso']}</b><br><span style='color:#556b82'>{cifra}</span>", font=dict(color=NAVY, size=letra_g))
            for x_, y_, ax_, ay_, t_ in [(ex[1], ey[1], "right", "top", "Más fallas y más horas"), (ex[0], ey[1], "left", "top", "Menos fallas, más horas"),
                                         (ex[0], ey[0], "left", "bottom", "Menos fallas y menos horas"), (ex[1], ey[0], "right", "bottom", "Más fallas, menos horas")]:
                fig.add_annotation(x=x_, y=y_, xanchor=ax_, yanchor=ay_, text=t_, showarrow=False, font=dict(color="#6a7d91", size=9.5 if MOVIL else 11.5))
            fig.update_layout(showlegend=False, xaxis_title="Fallas esperadas", yaxis_title="Horas de parada esperadas", xaxis_range=ex, yaxis_range=ey)
            fig = estilo(fig, 470, "Frecuencia y horas de parada por línea", "Burbuja más grande, paradas más largas. Clic en una para abrir esa línea", medio=True)
            fig.update_xaxes(showgrid=False); fig.update_yaxes(showgrid=False)
            grafico(fig, c2, key="matriz", on_select=_desde_matriz, selection_mode="points")
        st.dataframe(comp.drop(columns=["Fallas bajo", "Fallas alto", "Horas bajo", "Horas alto"]).assign(
            Disponibilidad=comp["Disponibilidad"] * 100).round(2), hide_index=True, width="stretch", column_config={
            "Fallas media": st.column_config.NumberColumn("Fallas esperadas", format="%.0f"),
            "Horas media": st.column_config.NumberColumn("Horas esperadas", format="%.0f"),
            "Últimos 12 m": st.column_config.NumberColumn("Fallas últimos 12 m"),
            "12 m previos": st.column_config.NumberColumn("Fallas 12 m previos", format="%.0f"),
            "Horas 12 m": st.column_config.NumberColumn("Horas últimos 12 m", format="%.0f"),
            "Falla cada (días)": st.column_config.NumberColumn(format="localized"),
            "Reparación media (h)": st.column_config.NumberColumn("Horas por falla", format="localized"),
            "Disponibilidad": st.column_config.NumberColumn("Disponibilidad por fallas (%)", format="localized"),
        })
        if proceso == PLANTA:
            st.caption("Todas las líneas con la misma configuración, sin filtros de tipo de falla ni de equipo.")
        elif st.session_state.pop("_abrir_ficha", False) and st.session_state.get("ficha_eq"):
            ficha_equipo(st.session_state["ficha_eq"])
        elif abrir := st.session_state.pop("_abrir_causa", None):
            ficha_causa(*abrir)

# 10. Validación
if t_val.open:
    with t_val:
        st.markdown("El pronóstico se repite como si se hubiera hecho en fechas pasadas, viendo solo los datos que existían entonces, "
                    "y se compara con lo que ocurrió después. También se compara con la alternativa más sencilla: suponer que "
                    "se repite el año anterior.")
        medida = st.segmented_control("Medida", ["fallas", "horas"], key=inicial("ver_val", "fallas"), **UNO, label_visibility="collapsed",
                                      format_func={"fallas": "Número de fallas", "horas": "Horas de parada"}.get) or "fallas"
        try:
            vc = validar(unidad, CORTE, cfg, inicio_obs, INICIOS)
        except ValueError as e:
            st.warning(str(e))
        else:
            rv = nv.resumen_validacion(vc, medida)
            v1, v2, v3 = st.columns(3)
            v1.metric("Total real dentro del rango de 80 %", f"{rv['dentro']} de {rv['n']}", "Lo esperado: 8 de cada 10", **neutro)
            v2.metric("Error medio del pronóstico", pct(rv["error"]), f"repetir el año anterior: {pct(rv['error_igual'])}", **neutro)
            v3.metric("Tendencia a pronosticar de más o de menos", f"{'+' if rv['sesgo'] > 0 else ''}{pct(rv['sesgo'])}",
                      "0 % sería lo ideal", **neutro)
            conclusion(*nv.lectura_validacion(vc, medida))
            etiq = [etiqueta_mes(c) for c in vc["corte"]]
            sv = " h" if medida == "horas" else ""
            fig = go.Figure()
            fig.add_bar(x=etiq, y=vc[f"{medida}_hi"] - vc[f"{medida}_lo"], base=vc[f"{medida}_lo"], width=.34, marker_color=rgba(AZUL, .24), marker_cornerradius=8,
                        name="Rango pronosticado (80 %)", customdata=vc[f"{medida}_hi"],
                        hovertemplate=f"Rango: %{{base:,.0f}} a %{{customdata:,.0f}}{sv}<extra></extra>")
            fig.add_scatter(x=etiq, y=vc[medida], mode="markers", name="Pronóstico (promedio)",
                            marker=dict(symbol="line-ew", size=20, line=dict(color=AZUL, width=3)), hovertemplate=f"Pronóstico: %{{y:,.0f}}{sv}<extra></extra>")
            dentro_v = ((vc[f"{medida}_real"] >= vc[f"{medida}_lo"]) & (vc[f"{medida}_real"] <= vc[f"{medida}_hi"])).to_numpy()
            for m_, nom_v, c_ in [(dentro_v, "Lo que ocurrió, dentro del rango", NAVY), (~dentro_v, "Lo que ocurrió, fuera del rango", AMBAR)]:
                if m_.any():
                    fig.add_scatter(x=np.array(etiq)[m_], y=vc[f"{medida}_real"][m_], mode="markers", name=nom_v,
                                    marker=dict(size=13, color=c_, line=dict(color=FONDO, width=2)), hovertemplate=f"Real: %{{y:,.0f}}{sv}<extra></extra>")
            fig.update_layout(hovermode="x unified", xaxis_title=None if MOVIL else "Fecha en que se habría hecho el pronóstico", yaxis=dict(rangemode="tozero", ticksuffix=sv))
            fig.update_xaxes(categoryorder="array", categoryarray=etiq)
            fig = estilo(fig, 450, f"{'Horas de parada' if sv else 'Fallas'} en los 12 meses siguientes a cada fecha",
                         "La barra es lo que se habría pronosticado y el punto, lo que ocurrió")
            fig.update_xaxes(showgrid=False)
            grafico(fig)
            st.caption("Las fechas están separadas 3 meses, así que los períodos se traslapan: las pruebas vecinas no son "
                       "independientes y el resultado es una referencia, no una garantía.")
            try:
                bt = validar_mensual(unidad, CORTE, cfg, inicio_obs, INICIOS)
            except ValueError:
                bt = None
            if bt is not None:
                fig = go.Figure()
                fig.add_scatter(x=bt.index, y=bt["p90"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
                fig.add_scatter(x=bt.index, y=bt["p10"], mode="lines", fill="tonexty", fillcolor=rgba(AZUL, .18), line=dict(width=0),
                                name="Rango pronosticado (80 %)", hoverinfo="skip")
                fig.add_scatter(x=bt.index, y=bt["media"], name="Pronóstico (promedio)", mode="lines", line=dict(color=AZUL, width=3, dash="6px,4px"),
                                customdata=bt[["p10", "p90"]], hovertemplate="Pronóstico: %{y:.0f} (%{customdata[0]:.0f} a %{customdata[1]:.0f})<extra></extra>")
                fig.add_scatter(x=bt.index, y=bt["real"], name="Lo que ocurrió", mode="lines+markers", line=dict(color=NAVY, width=2.5),
                                marker=dict(size=10, color=NAVY, line=dict(color=FONDO, width=2)), hovertemplate="Real: %{y:.0f}<extra></extra>")
                fig.update_layout(hovermode="x unified", yaxis_rangemode="tozero",
                                  xaxis=eje_meses(bt.index))
                fig = estilo(fig, 410, "Fallas mes a mes en el último año", "La franja es el pronóstico hecho un año antes; un mes suelto varía mucho más que el total")
                fig.update_xaxes(showgrid=False)
                grafico(fig)

        if an.ajustes:
            with st.expander("Análisis técnico del tiempo entre fallas", icon=":material/science:"):
                conclusion("info", nv.lectura_confiabilidad(an.ajustes[0].dist, an.ajustes[0].nombre,
                                                            an.ajuste.nombre if an.ajuste and metodo == "renovacion" else None)
                           + ("\n\n" + nv.patron_falla(an.weibull.params[0]) if an.weibull else ""))
                st.caption("Estas curvas usan todo el historial elegido; el pronóstico toma de ellas la forma y ajusta la escala al ritmo de referencia.")
                x = np.sort(an.tbf)
                t = np.linspace(0, np.percentile(x, 99), 300)[1:]
                c1, c2 = st.columns(2)
                fig = go.Figure(go.Scatter(x=x, y=1 - np.arange(1, len(x) + 1) / len(x), name="Datos reales",
                                           line=dict(color=GRIS, width=4, shape="hv")))
                for a in an.ajustes:
                    fig.add_scatter(x=t, y=a.dist.sf(t), name=a.nombre, line=dict(color=COLOR_DIST[a.nombre], width=2))
                fig.update_layout(xaxis=dict(title="Días desde la última falla", range=[0, t[-1]]),
                                  yaxis=dict(tickformat=".0%"), hovermode="x unified")
                grafico(estilo(fig, 380, "Probabilidad de seguir sin fallar"), c1)
                fig = go.Figure()
                for a in an.ajustes:
                    with np.errstate(all="ignore"):
                        h = a.dist.pdf(t) / a.dist.sf(t)
                    fig.add_scatter(x=t, y=h, name=a.nombre, line=dict(color=COLOR_DIST[a.nombre], width=2))
                fig.update_layout(xaxis_title="Días desde la última falla", hovermode="x unified",
                                  yaxis=dict(type="log", tickvals=[0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20],
                                             ticktext=["0,01", "0,02", "0,05", "0,1", "0,2", "0,5", "1", "2", "5", "10", "20"]))
                grafico(estilo(fig, 380, "Tasa de falla (fallas por día)"), c2)
                mejor = an.ajustes[0].aic
                st.dataframe(pd.DataFrame([{
                    "Modelo": a.nombre, "Parámetros": a.parametros(), "Tiempo medio entre fallas (días)": a.media,
                    "AIC": a.aic, "Diferencia con el mejor": a.aic - mejor, "Distancia KS": a.ks,
                } for a in an.ajustes]), hide_index=True, width="stretch", column_config={
                    "Tiempo medio entre fallas (días)": st.column_config.NumberColumn(format="%.2f"),
                    "AIC": st.column_config.NumberColumn(format="%.0f", help="Criterio de Akaike: menor es mejor."),
                    "Diferencia con el mejor": st.column_config.NumberColumn(format="localized"),
                    "Distancia KS": st.column_config.NumberColumn(format="%.3f", help="Máxima diferencia entre datos y modelo: menor es mejor."),
                })
                if an.weibull:
                    beta, _, eta = an.weibull.params
                    n = len(x)
                    f = (np.arange(1, n + 1) - 0.3) / (n + 0.4)
                    lx, ly = np.log(x), np.log(-np.log(1 - f))
                    fig = go.Figure(go.Scattergl(x=lx, y=ly, mode="markers", name="Fallas reales", marker=dict(color=rgba(AZUL, .45), size=5)))
                    xl = np.array([lx.min(), lx.max()])
                    fig.add_scatter(x=xl, y=beta * (xl - np.log(eta)), name=f"Weibull β={num(beta, 2)}, η={num(eta, 2)} d",
                                    line=dict(color=NAVY, width=2))
                    fig.update_layout(xaxis_title="ln(tiempo entre fallas)", yaxis_title="ln(−ln(1−F))")
                    grafico(estilo(fig, 380, "Papel Weibull: cuanto más cerca de la recta, mejor describe el modelo los datos"))


# 11. Informe y método
if t_inf.open:
    with t_inf:
        import informe_pdf as ip
        seccion("Presentación e informe", "Usan la línea, los filtros y los ajustes seleccionados")
        i1, i2 = st.columns([1.2, 1])
        with i1:
            formato = st.segmented_control("Formato", ["ppt", "pdf"], key=inicial("formato_inf", "ppt"), **UNO,
                                           format_func={"ppt": "PowerPoint", "pdf": "PDF"}.get) or "ppt"
            elegidas = st.pills("Temas que incluye", options=list(ip.SECCIONES), format_func=ip.SECCIONES.get,
                                selection_mode="multi", wrap=True, key=inicial("secciones_pdf", list(ip.SECCIONES)))
            st.caption("Cada diapositiva trae un mensaje, su gráfico editable, la explicación al lado y el detalle en las notas del orador. "
                       "La portada siempre se incluye." if formato == "ppt" else
                       "Documento para leer o imprimir. La portada con el resumen siempre se incluye.")
        with i2:
            autor = st.text_input("Elaborado por (opcional)", placeholder="Nombre y cargo", key="autor_pdf")
            notas = st.text_area("Notas del responsable (opcional)", height=96, key="notas_pdf",
                                 placeholder="Observaciones del área de mantenimiento sobre este período…")
        firma = (HUELLA, formato, proceso, tuple(causas), tuple(equipos), str(desde), tuple(cfg.items()), confianza,
                 meta_mes, presupuesto, meta_total, ventana, tuple(elegidas or []), autor, notas)
        es_ppt = formato == "ppt"
        if st.button("Generar presentación" if es_ppt else "Generar informe PDF", type="primary",
                     icon=":material/slideshow:" if es_ppt else ":material/picture_as_pdf:"):
            with st.spinner("Armando gráficos, textos y tablas…"):
                generador = importlib.import_module("informe_ppt") if es_ppt else ip
                st.session_state["informe"] = (firma, generador.generar(contexto_informe(autor, notas), list(elegidas or [])))
        guardado = st.session_state.get("informe")
        if guardado and guardado[0] == firma:
            st.download_button(f"Descargar {'presentación' if es_ppt else 'informe'} ({num(len(guardado[1]) / 1024)} KB)", guardado[1],
                               type="primary", icon=":material/download:", on_click="ignore",
                               file_name=f"{'presentacion' if es_ppt else 'informe'}_fallas_{ARCHIVO}.{'pptx' if es_ppt else 'pdf'}",
                               mime=MIME_PPT if es_ppt else "application/pdf")
        elif guardado:
            st.info("Cambió la selección o los ajustes: genere el archivo de nuevo para actualizarlo.", icon=":material/refresh:")

        with st.container(key="metodo_txt"):
            st.markdown(f"""
#### Cómo se calcula
1. **Datos.** Cada aviso de SAP con parada es una falla; si el aviso viene en varias filas, una por causa, se cuenta una vez. {"Se usan todas las duraciones registradas." if pct_parada >= 100 else f"Se descartan los avisos con duración por encima del percentil P{pct_parada:g}."}
2. **Ritmo de fallas.** Se cuenta cuántas fallas hubo en el período de referencia ({mf.BASES[base_ritmo].lower()}).
   Con pocas fallas recientes, el ritmo se apoya en parte en todo el historial.
3. **Patrón entre fallas.** Se ajustan cuatro modelos (Weibull, Gamma, Lognormal, Exponencial) al tiempo entre una falla y la
   siguiente, y se usa el de menor AIC. De ahí sale si las fallas llegan agrupadas o repartidas.
4. **Duración de las paradas.** Cada falla simulada toma la duración de una parada real de los últimos 24 meses.
5. **Incertidumbre.** El ritmo de un año no se repite exacto al siguiente. Cada uno de los {num(n_sim)} escenarios usa un ritmo
   algo distinto (variación típica de ±{pct(incertidumbre)}).
6. **Riesgo por equipo.** Fallas esperadas = ritmo del equipo × días de la ventana; un aviso de hace 6 meses pesa la mitad
   que uno de hoy. Probabilidad de fallar = E ÷ (1 + E), donde E son las fallas esperadas; tiene en cuenta que las fallas llegan agrupadas. Horas esperadas = fallas esperadas × horas por falla.
7. **Indicadores.** MTBF = horas calendario / número de fallas. MTTR = horas de parada / número de fallas. Disponibilidad por
   fallas = 1 − horas de parada / horas calendario.

#### Glosario
| Término | Qué significa |
|---|---|
| **Monte Carlo** | Simular miles de futuros posibles a partir de los datos, para obtener un rango y no un solo número. |
| **P{LO} y P{HI}** | Límites del rango: {confianza} de cada 100 escenarios quedan entre ellos. |
| **Valor central (P50)** | La mitad de los escenarios queda por debajo y la otra mitad por encima. |
| **MTBF** | Tiempo medio entre fallas. Más alto significa fallas menos frecuentes. |
| **MTTR** | Horas de parada por falla registrada en SAP. Más bajo significa paradas más cortas. |
| **Disponibilidad por fallas** | Tiempo calendario (24 h, todos los días) sin parada por avisos de falla. No equivale a la disponibilidad del OEE. |
| **β de Weibull** | Cómo cambia el riesgo con el tiempo desde la última falla: menor que 1 baja, cerca de 1 no cambia, mayor que 1 sube. |

#### Limitaciones
- Supone que la operación y el mantenimiento siguen de forma parecida al período de referencia. No conoce cambios futuros.
- En número de fallas, el promedio pronosticado acierta más o menos igual que suponer que se repite el año anterior. Lo que añade la
  simulación es el rango, las probabilidades de cumplir una meta y el detalle por equipo. Vea la pestaña «Validación».
- Solo cuenta los avisos de falla de SAP: lo que no se registra no aparece.
""")

st.markdown(f"<div class='pie'>{marca.svg(14, '#6a7d91', '#6a7d91')}{marca.NOMBRE}</div>",
            unsafe_allow_html=True)

# ── Exportación ────────────────────────────────────────────────────────────

def reporte_excel() -> bytes:
    comp = comparar(base_lineas, CORTE, cfg, INICIOS, LO, HI)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        pd.DataFrame({"Resumen": [nombre, f"Último año: {etiqueta}", *texto.replace("**", "").split("\n\n")]}).to_excel(
            w, sheet_name="Resumen", index=False)
        pd.DataFrame({
            "Indicador": ["Método", "Ritmo de referencia", "Variación del ritmo", "Modelo TBF", "Escenarios", "Horizonte (meses)",
                          "Historial desde", "Corte de datos", "Fallas en la selección", "Fallas esperadas", f"Fallas P{LO}",
                          f"Fallas P{HI}", "Horas de parada esperadas", f"Horas P{LO}", f"Horas P{HI}", f"MTBF (h), {PERIODO.lower()}",
                          f"MTTR (h), {PERIODO.lower()}", f"Disponibilidad por fallas, {PERIODO.lower()}", "Fallas últimos 12 m"],
            "Valor": [mf.METODOS[metodo], mf.BASES[base_ritmo], incertidumbre, an.ajuste.parametros() if an.ajuste else "", n_sim,
                      horizonte, f"{an.desde:%Y-%m-%d}", f"{CORTE:%Y-%m-%d %H:%M}", an.n_fallas, round(tot_f.mean(), 1),
                      np.percentile(tot_f, LO), np.percentile(tot_f, HI), round(tot_h.mean(), 1), round(np.percentile(tot_h, LO), 1),
                      round(np.percentile(tot_h, HI), 1), round(an.mtbf_h, 2), round(an.mttr_h, 2),
                      round(an.disponibilidad, 4), ult_f],
        }).to_excel(w, sheet_name="Indicadores", index=False)
        sim.tabla(LO, HI).round(2).to_excel(w, sheet_name="Pronostico_mensual", index=False)
        an.mensual.rename_axis("Mes").reset_index().to_excel(w, sheet_name="Historico_mensual", index=False)
        rq.to_excel(w, sheet_name="Riesgo_equipos", index=False)
        mf.cambios_equipos(unidad, CORTE, inicio_obs=inicio_obs).to_excel(w, sheet_name="Cambios_equipos", index=False)
        comp.to_excel(w, sheet_name="Comparativo_lineas", index=False)
        for d in mf.ALERTAS:
            t = alertas(base_alertas(), CORTE, d, INICIOS)
            if len(t):
                t[t["Alerta"]].drop(columns="Alerta").to_excel(w, sheet_name=f"Alertas_{d}_dias", index=False)
        sin_formulas(w.book)
        w.book.properties.title = f"{marca.PRODUCTO}: {nombre}"
    return buf.getvalue()


def descarga(formato_arch: str, clave: str, generar, archivo: str, mime: str, icono: str) -> None:
    """Fila de «Exportar» en dos pasos: prepara el archivo y lo ofrece. Generarlo al vuelo con un solo clic no funciona en la versión web."""
    firma = (HUELLA, proceso, tuple(causas), tuple(equipos), str(desde), tuple(cfg.items()), confianza, meta_mes, presupuesto, meta_total, ventana)
    hueco, listo = st.empty(), st.session_state.get(clave)
    if not (listo and listo[0] == firma):
        if not hueco.button(f"{formato_arch} :gray[Preparar]", key=f"btn_{clave}", width="stretch", icon=icono):
            return
        with hueco, st.spinner(f"Preparando {formato_arch}…"):
            listo = st.session_state[clave] = (firma, generar())
    hueco.download_button(f"{formato_arch} :gray[Descargar]", listo[1], key=f"baja_{clave}", width="stretch", on_click="ignore",
                          file_name=archivo, mime=mime, icon=":material/download:")


caja_descarga.markdown("<div class='paso'>Exportar</div>", unsafe_allow_html=True)
with caja_descarga.container(key="exportar"):
    descarga("PowerPoint", "ppt_lateral", lambda: _informe("ppt"),
             f"presentacion_fallas_{ARCHIVO}.pptx", MIME_PPT, ":material/slideshow:")
    descarga("PDF", "pdf_lateral", lambda: _informe("pdf"),
             f"informe_fallas_{ARCHIVO}.pdf", "application/pdf", ":material/picture_as_pdf:")
    descarga("Excel", "excel_lateral", reporte_excel, f"pronostico_fallas_{ARCHIVO}.xlsx",
             "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", ":material/table_view:")
