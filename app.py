"""Aplicación interactiva de pronóstico de fallas por Monte Carlo.

Ejecutar:  streamlit run app.py
"""
from __future__ import annotations

import io
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import motor_fallas as mf
import narrativa as nv
from narrativa import num, pct

st.set_page_config(
    page_title="Pronóstico de fallas",
    page_icon=":material/precision_manufacturing:",
    layout="wide",
    initial_sidebar_state="expanded",
)

ARCHIVO_DEFECTO = Path(__file__).parent / "Datos_Pronostico_Fallas.xlsx"
AZUL, AMBAR, ROJO, VERDE, GRIS, VIOLETA = "#1f6feb", "#d29922", "#da3633", "#2ea043", "#8b949e", "#8957e5"
SECUENCIA = [AZUL, VIOLETA, "#0e9aa7", VERDE, AMBAR, ROJO, "#bf4b8a", "#6e7781"]
COLOR_DIST = {"Weibull": AZUL, "Gamma": VERDE, "Lognormal": VIOLETA, "Exponencial": AMBAR}
TONO_COLOR = {"success": VERDE, "warning": AMBAR, "error": ROJO, "info": AZUL}
PLANTA = "Planta completa"

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1400px;}
    [data-testid="stMetricValue"] {font-variant-numeric: tabular-nums; font-size: 1.9rem;}
    [data-testid="stMetricLabel"] p {font-size: .9rem; font-weight: 600;}
    .estado {display:inline-block; padding:4px 14px; border-radius:999px; font-weight:700; font-size:.85rem;
             letter-spacing:.03em; color:#fff; margin-bottom:.4rem;}
    .contexto {color: rgba(128,128,128,1); font-size:.95rem; margin-top:-.8rem; margin-bottom:1rem;}
    [data-testid="stSidebar"] h4 {margin-top: .6rem;}
    button[role="tab"] p {font-size: .95rem; font-weight: 600;}
    </style>
    """,
    unsafe_allow_html=True,
)


def rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def estilo(fig: go.Figure, alto: int = 400, titulo: str | None = None) -> go.Figure:
    fig.update_layout(
        height=alto,
        title=dict(text=titulo, x=0, font=dict(size=16)) if titulo else None,
        margin=dict(l=10, r=10, t=50 if titulo else 20, b=10),
        legend=dict(orientation="h", yanchor="top", y=-0.14, x=0),
        hoverlabel=dict(namelength=-1),
        separators=",.",
    )
    return fig


def conclusion(tono: str, texto: str) -> None:
    iconos = {"success": ":material/check_circle:", "warning": ":material/warning:",
              "error": ":material/error:", "info": ":material/lightbulb:"}
    getattr(st, tono)(texto, icon=iconos[tono])


def como_leer(texto: str) -> None:
    with st.expander("Cómo leer este gráfico", icon=":material/help:"):
        st.markdown(texto)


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
def riesgo(df: pd.DataFrame, corte: pd.Timestamp, ventana: int, desde: pd.Timestamp) -> pd.DataFrame:
    return mf.riesgo_equipos(df, corte, ventana, desde)


# ── Barra lateral (contenedores en orden de presentación) ──────────────────

with st.sidebar:
    st.markdown("## :material/precision_manufacturing: Pronóstico de fallas")
    caja_alcance = st.container()
    caja_horizonte = st.container()
    caja_avanzado = st.expander("Ajustes avanzados del modelo", icon=":material/tune:")
    caja_datos = st.expander("Archivo de datos", icon=":material/upload_file:")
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
                                  value=99.0, format_func=lambda v: "No ignorar" if v == 100 else f"P{v:g}",
                                  help="Descarta avisos con duraciones irreales (p. ej. avisos que quedaron abiertos meses).")
    n_sim = st.select_slider("Escenarios simulados", key="n_sim", options=[1000, 2000, 5000, 10000, 20000], value=5000)
    confianza = st.radio("Nivel de confianza de los rangos", key="confianza", options=[80, 90],
                         format_func=lambda c: f"{c} %", horizontal=True)
    semilla = st.number_input("Semilla aleatoria", 0, 10**6, 42, help="Misma semilla = mismos resultados.")
    ventana = st.slider("Ventana para el riesgo por equipo (días)", 7, 90, 30)

with caja_alcance:
    st.markdown("#### 1 · ¿Qué quiere analizar?")
    proceso = st.selectbox(
        "Línea o proceso", key="proceso", options=[PLANTA, *procesos], index=1,
        format_func=lambda p: p if p == PLANTA else f"{p} · {mf.NOMBRES_PROCESO.get(p, p)}")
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
    st.markdown("#### 2 · ¿Para cuánto tiempo?")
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
rq = riesgo(unidad, CORTE, ventana, pd.Timestamp(desde))

# ── Encabezado y resumen ejecutivo ─────────────────────────────────────────

nombre = PLANTA if proceso == PLANTA else f"{proceso} · {mf.NOMBRES_PROCESO.get(proceso, proceso)}"
if equipos:
    nombre += f" ({len(equipos)} equipo{'s' if len(equipos) > 1 else ''})"
if causas:
    nombre += f" · fallas {', '.join(c.lower() for c in causas)}"
st.title(nombre)
st.markdown(
    f"<p class='contexto'>Pronóstico basado en {num(an.n_fallas)} fallas reales registradas entre "
    f"{nv.mes(an.desde)} y {CORTE:%d/%m/%Y}, simulando {num(n_sim)} futuros posibles.</p>",
    unsafe_allow_html=True)

causa_top = unidad["causa"].value_counts(normalize=True)
equipo_top = unidad.groupby("equipo")["duracion_h"].sum().sort_values(ascending=False)
tono, etiqueta, texto = nv.resumen_ejecutivo(
    nombre=proceso if proceso != PLANTA else "la planta", horizonte=horizonte, inicio=sim.meses[0], fin=sim.meses[-1],
    conf=confianza, fallas=tot_f, horas=tot_h, lo=LO, hi=HI, real_12m=ult_f, mtbf_h=an.mtbf_h, mttr_h=an.mttr_h,
    beta=an.weibull.params[0] if an.weibull else None,
    causa=(causa_top.index[0], causa_top.iloc[0]) if len(causa_top) else None,
    equipo=(equipo_top.index[0], equipo_top.iloc[0]) if len(equipo_top) and not equipos else None,
)

with st.container(border=True):
    st.markdown(f"<span class='estado' style='background:{TONO_COLOR[tono]}'>Tendencia: {etiqueta}</span>",
                unsafe_allow_html=True)
    st.markdown("### Resumen ejecutivo")
    st.markdown(texto)

if metodo == "renovacion" and an.ajuste and an.ajuste.aic - an.ajustes[0].aic > 10:
    st.warning(f"La distribución {an.ajuste.nombre}, elegida en Ajustes avanzados, describe mucho peor los datos que "
               f"{an.ajustes[0].nombre}; el pronóstico puede estar sesgado. Se recomienda volver a «Auto (AIC)».",
               icon=":material/warning:")

reciente = an.mensual[~an.mensual["parcial"]].tail(24)
neutro = dict(delta_color="off", delta_arrow="off", border=True)
k = st.columns(5)
k[0].metric("Fallas esperadas", num(tot_f.mean()),
            f"Rango {num(np.percentile(tot_f, LO))} a {num(np.percentile(tot_f, HI))}", **neutro,
            chart_data=reciente["fallas"].tolist(), chart_type="bar",
            help=f"Número total de fallas pronosticadas en los próximos {horizonte} meses. El minigráfico muestra las fallas reales de los últimos 24 meses.")
k[1].metric("Horas de parada", f"{num(tot_h.mean())} h",
            f"Peor caso {num(np.percentile(tot_h, HI))} h", **neutro,
            chart_data=reciente["horas"].round(1).tolist(), chart_type="bar",
            help=f"Tiempo total que el proceso estaría detenido por fallas en {horizonte} meses.")
k[2].metric("Una falla cada", f"{num(an.mtbf_h / 24, 1)} días", f"MTBF = {num(an.mtbf_h, 1)} h", **neutro,
            help="Tiempo medio entre fallas (MTBF). Más alto es mejor.")
k[3].metric("Cada falla detiene", f"{num(an.mttr_h, 1)} h", f"MTTR · mediana {num(np.median(an.paradas), 1)} h", **neutro,
            help="Tiempo medio de reparación (MTTR). Más bajo es mejor. La mediana muestra el caso típico.")
k[4].metric("Disponibilidad", pct(an.disponibilidad, 1), "Operando sin fallas", **neutro,
            help="Porcentaje del tiempo sin paradas por falla: MTBF / (MTBF + MTTR).")


# ── Gráficos reutilizables ─────────────────────────────────────────────────

def abanico(col: str, matriz: np.ndarray, titulo: str, eje: str, color: str) -> go.Figure:
    hist = an.mensual
    q = np.percentile(matriz, [LO, 25, 50, 75, HI], axis=0)
    x = sim.meses
    fig = go.Figure()
    completo, parcial = hist[~hist["parcial"]], hist[hist["parcial"]]
    fig.add_bar(x=completo.index, y=completo[col], name="Real", marker_color=rgba(GRIS, 0.55),
                hovertemplate="Real: %{y:,.1f}<extra></extra>")
    if len(parcial):
        fig.add_bar(x=parcial.index, y=parcial[col], name="Mes en curso (incompleto)", marker_color=rgba(GRIS, 0.25),
                    marker_pattern_shape="/", hovertemplate="Parcial: %{y:,.1f}<extra></extra>")
    fig.add_scatter(x=completo.index, y=completo[col].rolling(6, min_periods=3).mean(), name="Promedio 6 meses",
                    line=dict(color=GRIS, width=2), hovertemplate="Promedio 6 m: %{y:,.1f}<extra></extra>")
    fig.add_scatter(x=x, y=q[4], mode="lines", line=dict(width=0), showlegend=False,
                    hovertemplate=f"Escenario alto: %{{y:,.1f}}<extra></extra>")
    fig.add_scatter(x=x, y=q[0], mode="lines", fill="tonexty", fillcolor=rgba(color, 0.15), line=dict(width=0),
                    name=f"Rango probable ({confianza} %)", hovertemplate="Escenario bajo: %{y:,.1f}<extra></extra>")
    fig.add_scatter(x=x, y=q[3], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=x, y=q[1], mode="lines", fill="tonexty", fillcolor=rgba(color, 0.32), line=dict(width=0),
                    name="Rango más probable (50 %)", hoverinfo="skip")
    fig.add_scatter(x=x, y=q[2], name="Pronóstico (valor más probable)", mode="lines+markers",
                    line=dict(color=color, width=3), hovertemplate="Más probable: %{y:,.1f}<extra></extra>")
    fig.add_shape(type="line", x0=x[0], x1=x[0], y0=0, y1=1, yref="paper", line=dict(color=GRIS, dash="dash"))
    fig.add_annotation(x=x[0], y=1, yref="paper", text="  Pronóstico →", showarrow=False, xanchor="left",
                       yanchor="top", font=dict(color=GRIS))
    inicio_vista = max(completo.index[0], x[0] - pd.DateOffset(months=36)) if len(completo) else x[0]
    fig.update_layout(hovermode="x unified", bargap=0.2, yaxis_title=eje)
    fig.update_xaxes(range=[inicio_vista - pd.Timedelta(days=20), x[-1] + pd.Timedelta(days=20)])
    return estilo(fig, 430, titulo)


def histograma(valores: np.ndarray, titulo: str, eje: str, color: str) -> go.Figure:
    fig = go.Figure(go.Histogram(x=valores, nbinsx=50, marker_color=rgba(color, 0.55),
                                 marker_line=dict(color=color, width=0.5),
                                 hovertemplate="%{x}<br>%{y} escenarios<extra></extra>"))
    for p, c, d, txt in [(LO, VERDE, "dash", "Escenario bajo"), (50, AMBAR, "solid", "Más probable"),
                         (HI, ROJO, "dash", "Escenario alto")]:
        v = np.percentile(valores, p)
        fig.add_vline(x=v, line=dict(color=c, dash=d, width=2),
                      annotation=dict(text=f"{txt}: {num(v)}", font=dict(color=c), yanchor="top"))
    fig.update_layout(xaxis_title=eje, yaxis_title="Número de escenarios", showlegend=False, bargap=0.05)
    return estilo(fig, 340, titulo)


# ── Pestañas ───────────────────────────────────────────────────────────────

tabs = st.tabs([
    ":material/trending_up: ¿Cuántas fallas?",
    ":material/build: ¿Qué equipos?",
    ":material/search: ¿Por qué falla?",
    ":material/flag: ¿Cumpliré la meta?",
    ":material/compare_arrows: Comparar líneas",
    ":material/verified: ¿Es confiable?",
    ":material/science: Análisis técnico",
    ":material/menu_book: Glosario",
])

# 1. ¿Cuántas fallas vienen?
with tabs[0]:
    conclusion("info", nv.lectura_abanico(sim.meses, sim.fallas, LO, HI, confianza, "fallas"))
    st.plotly_chart(abanico("fallas", sim.fallas, "Fallas por mes: lo que pasó y lo que viene", "Fallas por mes", AZUL),
                    width="stretch")
    como_leer(
        "- **Barras grises**: fallas reales de cada mes. La barra rayada es el mes en curso, aún incompleto.\n"
        "- **Línea gris**: promedio de los últimos 6 meses; muestra si la tendencia sube o baja.\n"
        "- **Línea azul**: el número de fallas más probable para cada mes futuro.\n"
        f"- **Franja clara**: rango donde caerá el resultado real {confianza // 10} de cada 10 veces. "
        "**Franja oscura**: la mitad central de los escenarios.\n"
        "- Use los botones del gráfico para acercar, o pase el cursor sobre cada mes para ver los valores.")
    st.plotly_chart(abanico("horas", sim.horas, "Horas de parada por mes: lo que pasó y lo que viene",
                            "Horas de parada por mes", ROJO), width="stretch")
    st.markdown(":material/schedule: " + nv.lectura_abanico(sim.meses, sim.horas, LO, HI, confianza, "horas de parada", explicar=False))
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
    r1.metric(f"Fallas esperadas en {ventana} días", num(rq["Prob. falla"].sum(), 1), border=True)
    r2.metric("Equipos con más de 50 % de probabilidad", num((rq["Prob. falla"] > .5).sum()), border=True)
    r3.metric(f"Horas de parada esperadas en {ventana} días", f"{num(rq['Horas esperadas'].sum())} h", border=True)
    filtro = st.text_input("Buscar equipo", placeholder="Ej.: SOLDADOR, BOMBA, MOTOR…", key="buscar")
    vista = rq[rq["Equipo"].str.contains(filtro, case=False, regex=False)] if filtro else rq
    vista = vista[["Equipo", "Prob. falla", "Horas esperadas", "Fallas", "Días sin falla", "MTBF (d)", "MTTR (h)",
                   "Horas parada", "Causa principal", "Última falla", "Modelo"]]
    st.dataframe(vista, hide_index=True, width="stretch", height=420, column_config={
        "Prob. falla": st.column_config.ProgressColumn(f"Prob. de fallar en {ventana} d", format="percent",
                                                       min_value=0, max_value=1),
        "Horas esperadas": st.column_config.NumberColumn("Horas de parada esperadas", format="%.1f h",
                                                         help="Probabilidad de fallar × duración media de su reparación."),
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
        "- **Horas de parada esperadas**: combina probabilidad e impacto; es el mejor criterio para priorizar.\n"
        "- Un equipo puede tener probabilidad baja pero aparecer arriba si cada falla suya detiene la línea muchas horas.")
    top20 = top.head(20)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_bar(x=top20["Equipo"], y=top20["Horas parada"], name="Horas perdidas", marker_color=rgba(ROJO, .7),
                hovertemplate="%{x}<br>%{y:,.1f} h<extra></extra>")
    fig.add_scatter(x=top20["Equipo"], y=acum.head(20), name="% acumulado del total", secondary_y=True,
                    line=dict(color=AZUL, width=3), hovertemplate="%{y:.1%}<extra></extra>")
    fig.add_hline(y=0.8, line=dict(color=GRIS, dash="dash"), secondary_y=True,
                  annotation=dict(text="80 %", font=dict(color=GRIS)))
    fig.update_yaxes(title_text="Horas perdidas", secondary_y=False)
    fig.update_yaxes(title_text="% acumulado", tickformat=".0%", range=[0, 1.05], secondary_y=True)
    fig.update_xaxes(tickangle=-35, tickfont=dict(size=10))
    st.plotly_chart(estilo(fig, 480, f"Los 20 equipos con más horas perdidas ({n80} equipos suman el 80 %)"),
                    width="stretch")
    como_leer("Diagrama de Pareto. Las barras son las horas perdidas por cada equipo y la línea azul el porcentaje "
              "acumulado. Los equipos a la izquierda de donde la línea cruza el 80 % son los «pocos vitales»: "
              "atenderlos resuelve la mayor parte del problema.")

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
    fig.update_traces(insidetextorientation="radial",
                      hovertemplate="%{label}<br>%{value:,.0f}<br>%{percentParent:.1%} del grupo<extra></extra>")
    c1.plotly_chart(estilo(fig, 520, "Tipo de falla (centro) y síntoma (anillo exterior)"), width="stretch")
    c1.caption("Haga clic en un tipo de falla para ampliarlo; clic en el centro para volver.")

    est = unidad.assign(anio=unidad["inicio"].dt.year, mes=unidad["inicio"].dt.month)
    piv = est.pivot_table(index="anio", columns="mes", values="inicio", aggfunc="size", fill_value=0)
    piv = piv.reindex(columns=range(1, 13), fill_value=0)
    meses_es = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]
    fig = px.imshow(piv.values, x=meses_es, y=[str(a) for a in piv.index], text_auto=True, aspect="auto",
                    color_continuous_scale="Blues", labels=dict(color="Fallas"))
    fig.update_traces(hovertemplate="%{y} %{x}: %{z} fallas<extra></extra>")
    c2.plotly_chart(estilo(fig, 300, "¿Hay meses del año con más fallas?"), width="stretch")
    c2.caption("Cada celda es el número de fallas de ese mes. Columnas oscuras repetidas año tras año indican estacionalidad.")

    det = unidad.groupby("detalle_causa").agg(fallas=("inicio", "size"), horas=("duracion_h", "sum"))
    det = det.sort_values(metrica, ascending=True).tail(10)
    fig = go.Figure(go.Bar(y=det.index, x=det[metrica], orientation="h", marker_color=rgba(VIOLETA, .7),
                           hovertemplate="%{y}: %{x:,.0f}<extra></extra>"))
    c2.plotly_chart(estilo(fig, 320, "Las 10 causas raíz más frecuentes"), width="stretch")

    tendencia = unidad.set_index("inicio").groupby("causa").resample("QS").size().unstack(0).fillna(0)
    fig = px.area(tendencia, color_discrete_sequence=SECUENCIA,
                  labels=dict(value="Fallas por trimestre", inicio="Trimestre", causa="Tipo de falla"))
    st.plotly_chart(estilo(fig, 360, "¿Qué tipo de falla está creciendo o bajando?"), width="stretch")
    st.caption("Cada franja de color es un tipo de falla; su grosor es el número de fallas de cada trimestre.")

# 4. ¿Cumpliré mi meta?
with tabs[3]:
    st.markdown("Escriba sus metas y el modelo calcula la probabilidad de cumplirlas con miles de escenarios posibles.")
    e1, e2, e3 = st.columns(3)
    alcance = abs(hash((proceso, tuple(causas), tuple(equipos), horizonte, str(desde)))) % 10**8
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
                           hovertemplate="%{x|%b %Y}: %{y:.1%}<extra></extra>"))
    fig.update_layout(yaxis=dict(tickformat=".0%", range=[0, 1.1], title="Probabilidad"))
    c3.plotly_chart(estilo(fig, 360, f"Probabilidad de pasar de {meta_mes} fallas en cada mes"), width="stretch")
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
    c4.plotly_chart(estilo(fig, 360, "¿Qué tan probable es perder X horas o más?"), width="stretch")
    c4.caption("Lea la curva así: elija un número de horas en el eje inferior y suba hasta la curva; "
               "la altura es la probabilidad de perder esas horas o más.")

    c5, c6 = st.columns(2)
    c5.plotly_chart(histograma(tot_f, f"Todos los escenarios de fallas en {horizonte} meses", "Fallas totales", AZUL),
                    width="stretch")
    c6.plotly_chart(histograma(tot_h, f"Todos los escenarios de horas de parada en {horizonte} meses", "Horas totales", ROJO),
                    width="stretch")
    como_leer(f"Cada barra cuenta cuántos de los {num(n_sim)} futuros simulados terminaron con ese total. La línea "
              "ámbar es el resultado más probable; entre las líneas verde y roja queda el "
              f"{confianza} % de los escenarios. Una campana ancha significa más incertidumbre.")

# 5. ¿Cómo se comparan las líneas?
with tabs[4]:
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
    fig = px.scatter(comp, x="Fallas media", y="Horas media", size="Reparación media (h)", color="Proceso",
                     text="Proceso", color_discrete_sequence=SECUENCIA, size_max=38,
                     hover_data={"Disponibilidad": ":.2%", "Falla cada (días)": ":.1f", "Reparación media (h)": ":.2f"})
    fig.update_traces(textposition="top center")
    fig.add_vline(x=comp["Fallas media"].mean(), line=dict(color=GRIS, dash="dot"))
    fig.add_hline(y=comp["Horas media"].mean(), line=dict(color=GRIS, dash="dot"))
    fig.add_annotation(x=1, y=1, xref="paper", yref="paper", text="PRIORIDAD", showarrow=False,
                       font=dict(color=ROJO, size=12), xanchor="right", yanchor="top")
    fig.update_layout(showlegend=False, xaxis_title="Fallas esperadas (frecuencia)",
                      yaxis_title="Horas de parada esperadas (impacto)")
    c1.plotly_chart(estilo(fig, 430, "Matriz de riesgo: frecuencia contra impacto"), width="stretch")
    c1.caption("Cada burbuja es una línea; su tamaño es lo que tarda cada reparación. Las líneas punteadas marcan el "
               "promedio: arriba a la derecha están las líneas que fallan más y pierden más horas.")

    fig = go.Figure()
    fig.add_bar(x=comp["Proceso"], y=comp["Fallas media"], name="Fallas esperadas", marker_color=rgba(AZUL, .75),
                error_y=dict(type="data", symmetric=False, array=comp["Fallas alto"] - comp["Fallas media"],
                             arrayminus=comp["Fallas media"] - comp["Fallas bajo"], color=GRIS))
    fig.add_scatter(x=comp["Proceso"], y=comp["Últimos 12 m"], name="Fallas reales últimos 12 m", mode="markers",
                    marker=dict(symbol="diamond", size=12, color=AMBAR))
    fig.update_layout(yaxis_title="Fallas")
    c2.plotly_chart(estilo(fig, 430, f"Fallas esperadas en {horizonte} meses frente al último año"), width="stretch")
    c2.caption("La barra es el pronóstico y la línea vertical su rango probable; el rombo ámbar es lo ocurrido "
               "en los últimos 12 meses (comparable con horizonte de 12 meses).")

    tabla_comp = comp.drop(columns=["Fallas bajo", "Fallas alto", "Horas bajo", "Horas alto"])
    st.dataframe(tabla_comp, hide_index=True, width="stretch", column_config={
        "Disponibilidad": st.column_config.NumberColumn(format="percent"),
        "Fallas media": st.column_config.NumberColumn("Fallas esperadas", format="%.0f"),
        "Horas media": st.column_config.NumberColumn("Horas de parada esperadas", format="%.0f"),
        "Falla cada (días)": st.column_config.NumberColumn(format="%.2f"),
        "Reparación media (h)": st.column_config.NumberColumn(format="%.2f"),
        "β Weibull": st.column_config.NumberColumn(format="%.2f", help="< 1 fallas tempranas · ≈ 1 azar · > 1 desgaste"),
    })

# 6. ¿Es confiable el pronóstico?
with tabs[5]:
    st.markdown("Para saber si puede confiar en el pronóstico, se repitió el ejercicio **como si estuviéramos hace un año**: "
                "el modelo solo vio los datos anteriores y se comparó su pronóstico con lo que realmente pasó.")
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
        st.plotly_chart(estilo(fig, 400, "Pronóstico hecho «hace un año» frente a la realidad"), width="stretch")
        como_leer("Si los rombos ámbar (realidad) caen casi siempre dentro de la franja azul, el modelo describe bien "
                  "la variabilidad. Que algunos meses queden fuera es normal (se espera 2 de cada 10). Lo importante "
                  "para planear es que el total anual pronosticado se parezca al real.")

# 7. Análisis técnico de confiabilidad
with tabs[6]:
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
        c1.plotly_chart(estilo(fig, 380, "¿Qué probabilidad hay de seguir operando sin fallar?"), width="stretch")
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
        c2.plotly_chart(estilo(fig, 380, "¿El riesgo sube o baja con el tiempo?"), width="stretch")
        c2.caption("Tasa de falla h(t). Si la curva baja, el riesgo es mayor justo después de una falla (fallas "
                   "repetidas); si es plana, las fallas son al azar; si sube, hay desgaste.")

        st.markdown("##### Comparación de modelos matemáticos")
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
                            width="stretch")

# 8. Glosario y método
with tabs[7]:
    st.markdown("""
#### Glosario
| Término | Qué significa | Cómo usarlo |
|---|---|---|
| **Monte Carlo** | Técnica que simula miles de futuros posibles a partir del comportamiento histórico. | En lugar de un solo número, da un rango y la probabilidad de cada resultado. |
| **Escenario más probable (P50)** | La mitad de los futuros simulados quedan por debajo y la otra mitad por encima. | Valor central para planear. |
| **Rango probable (P10–P90 / P5–P95)** | Intervalo donde cae el resultado real 8 (o 9) de cada 10 veces. | Use el extremo alto para presupuestos conservadores. |
| **MTBF** | Tiempo medio entre fallas. | Más alto es mejor; mide la confiabilidad. |
| **MTTR** | Tiempo medio de reparación por falla. | Más bajo es mejor; mide la mantenibilidad. |
| **Disponibilidad** | Porcentaje del tiempo en que el proceso no está detenido por fallas: MTBF / (MTBF + MTTR). | Indicador global de desempeño de mantenimiento. |
| **β de Weibull** | Describe cómo cambia el riesgo con el tiempo: < 1 fallas tempranas, ≈ 1 al azar, > 1 desgaste. | Define la estrategia: corregir calidad de reparaciones, monitoreo de condición o preventivo por tiempo. |
| **η de Weibull** | Vida característica: tiempo en que ya falló el 63 % de las veces. | Referencia para fijar frecuencias de preventivo cuando β > 1. |
| **Pareto 80/20** | Pocos equipos causan la mayor parte de las horas perdidas. | Concentrar el esfuerzo en esos equipos. |
| **Validación retrospectiva** | Pronosticar el último año sin verlo y compararlo con la realidad. | Indica cuánto confiar en el pronóstico. |
""")
    st.markdown(rf"""
#### Cómo se calcula
1. **Datos.** Cada aviso de SAP con parada es una falla. Se combina fecha y hora de inicio; las fallas simultáneas se
   separan un minuto para no perder ninguna. Se descartan duraciones atípicas por encima del percentil elegido (hoy P{pct_parada:g}).
2. **Tiempo entre fallas.** Se mide el tiempo entre cada falla y la siguiente en la selección y se ajustan cuatro modelos
   (Weibull, Gamma, Lognormal, Exponencial). Se usa el de menor AIC.
3. **Simulación.** Desde la última falla real se encadenan tiempos aleatorios del modelo hasta cubrir el horizonte, y se
   cuentan las fallas de cada mes. A cada falla se le asigna una duración aleatoria. Se repite {num(n_sim)} veces.
4. **Métodos alternativos** (Ajustes avanzados): *bootstrap* remuestrea los tiempos reales sin suponer un modelo;
   *Poisson-Gamma* simula directamente el número de fallas de cada mes, respetando que hay meses buenos y malos.
5. **Riesgo por equipo.** Probabilidad de fallar en la ventana dado el tiempo que lleva sin fallar:
   $P = 1 - R(t+w)/R(t)$, con Weibull propio si el equipo tiene 7 o más fallas.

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
