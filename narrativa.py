"""Textos dinámicos en lenguaje sencillo a partir de los resultados del pronóstico."""
from __future__ import annotations

import numpy as np
import pandas as pd

MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
         "agosto", "septiembre", "octubre", "noviembre", "diciembre"]


def num(x: float, dec: int = 0) -> str:
    """Formato numérico en español: 1.234,5"""
    s = f"{x:,.{dec}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def pct(x: float, dec: int = 0) -> str:
    return f"{num(x * 100, dec)} %"


def mes(ts: pd.Timestamp) -> str:
    return f"{MESES[ts.month - 1]} {ts.year}"


def tendencia(pronostico_anual: float, real_12m: float) -> tuple[str, str, float]:
    """(tono, etiqueta, cambio relativo)."""
    if real_12m <= 0:
        return "info", "Sin referencia", 0.0
    cambio = pronostico_anual / real_12m - 1
    if cambio > 0.05:
        return "warning", "Empeora", cambio
    if cambio < -0.05:
        return "success", "Mejora", cambio
    return "info", "Estable", cambio


def patron_falla(beta: float) -> str:
    if beta < 0.95:
        return (f"**Muchas fallas llegan poco después de otra falla o de una reparación** (β = {num(beta, 2)}). "
                "Esto suele indicar reparaciones incompletas, ajustes mal hechos, repuestos de baja calidad o arranques "
                "difíciles, más que desgaste. Conviene revisar la calidad de las intervenciones y las fallas repetidas.")
    if beta <= 1.05:
        return (f"**Las fallas llegan al azar**, sin relación con el tiempo desde la última intervención (β = {num(beta, 2)}). "
                "Cambiar piezas por calendario aporta poco; rinde más el monitoreo de condición (vibraciones, temperatura, "
                "inspecciones) para detectar la falla antes de que ocurra.")
    return (f"**Las fallas aumentan a medida que pasa el tiempo** desde la última intervención (β = {num(beta, 2)}): "
            "hay desgaste. El mantenimiento preventivo programado es efectivo; conviene ajustar su frecuencia al "
            "tiempo característico de falla.")


def resumen_ejecutivo(nombre: str, horizonte: int, inicio: pd.Timestamp, fin: pd.Timestamp, conf: int,
                      fallas: np.ndarray, horas: np.ndarray, lo: int, hi: int, real_12m: int,
                      mtbf_h: float, mttr_h: float, beta: float | None,
                      causa: tuple[str, float] | None, equipo: tuple[str, float] | None) -> tuple[str, str, str]:
    """Devuelve (tono, etiqueta de tendencia, texto markdown)."""
    media = fallas.mean()
    anual = media * 12 / horizonte
    tono, etiqueta, cambio = tendencia(anual, real_12m)
    por_mes = media / horizonte
    h_media, h_alta = horas.mean(), np.percentile(horas, hi)

    lineas = [
        f"Entre **{mes(inicio)}** y **{mes(fin)}** se esperan **{num(media)} fallas** en {nombre}, "
        f"es decir, unas **{num(por_mes, 1)} por mes**. Con {conf} % de confianza el total quedará entre "
        f"**{num(np.percentile(fallas, lo))} y {num(np.percentile(fallas, hi))}**.",
    ]
    if etiqueta == "Estable":
        lineas.append(f"Es un ritmo **similar al último año**, cuando hubo {num(real_12m)} fallas "
                      f"({'+' if cambio >= 0 else ''}{pct(cambio)}).")
    elif etiqueta == "Empeora":
        lineas.append(f"Es un ritmo **{pct(cambio)} mayor que el último año** ({num(real_12m)} fallas): "
                      "la historia completa sugiere más fallas que las vividas recientemente. Si hubo mejoras recientes, "
                      "acorte el historial en *Ajustes avanzados* para que el modelo las tenga en cuenta.")
    elif etiqueta == "Mejora":
        lineas.append(f"Es un ritmo **{pct(-cambio)} menor que el último año** ({num(real_12m)} fallas): "
                      "el último año fue peor que el promedio histórico.")
    lineas.append(
        f"Esas fallas detendrían el proceso unas **{num(h_media)} horas** (≈ {num(h_media / 24, 1)} días de producción). "
        f"En un escenario desfavorable (P{hi}) podrían ser **{num(h_alta)} horas**.")
    lineas.append(
        f"En promedio ocurre una falla cada **{num(mtbf_h / 24, 1)} días** y cada una detiene el proceso "
        f"**{num(mttr_h, 1)} horas**.")
    if beta is not None:
        lineas.append(patron_falla(beta))
    foco = []
    if causa:
        foco.append(f"el grupo de causa más frecuente es **{causa[0]}** ({pct(causa[1])} de las fallas)")
    if equipo:
        foco.append(f"el equipo con más horas perdidas es **{equipo[0]}** ({num(equipo[1])} h en el historial)")
    if foco:
        lineas.append("**Dónde actuar:** " + " y ".join(foco) + ".")
    return tono, etiqueta, "\n\n".join(lineas)


def lectura_trayectorias(meses: pd.DatetimeIndex, matriz: np.ndarray, mensual: pd.DataFrame, lo: int, hi: int,
                         conf: int, unidad: str, n_sim: int, n_lineas: int, mes_en_curso: dict | None,
                         resumida: bool = False) -> str:
    """Explicación del gráfico de escenarios Monte Carlo."""
    col = "fallas" if unidad == "fallas" else "h"
    media = matriz.mean(0)
    reales = mensual.loc[~mensual["parcial"], col].tail(12)
    ultimo = matriz[:, -1]
    p_lo, p_hi = np.percentile(ultimo, [lo, hi])
    total = matriz.sum(1)
    t_lo, t_hi = np.percentile(total, [lo, hi])
    sufijo = " h" if unidad == "h" else " fallas"

    partes = []
    if not resumida:
        partes.append(
            f"Cada línea es **un futuro posible**: el modelo simuló {num(n_sim)} y aquí se muestran {num(n_lineas)}, "
            "escogidas para cubrir desde los escenarios más favorables hasta los más exigentes.")
    partes.append(
        f"Para planear, use la **línea punteada**: en promedio **{num(media.mean(), 1)}{sufijo} por mes**, frente a "
        f"**{num(reales.mean(), 1)}** de promedio real en los últimos 12 meses.")
    partes.append(
        f"En todo el período el total quedará entre **{num(t_lo)} y {num(t_hi)}{sufijo}** con {conf} % de confianza. "
        f"Para **{meses[-1].strftime('%m/%Y')}** (panel derecho) el intervalo es **{num(p_lo)} – {num(p_hi)}{sufijo}**: "
        f"un solo mes varía mucho más que el total, por eso conviene planear por trimestre o por año.")
    if mes_en_curso and not resumida:
        partes.append(
            f"El primer punto ({mes(mes_en_curso['mes'])}) ya incluye las **{num(mes_en_curso['fallas'])} fallas "
            f"registradas hasta el {mes_en_curso['corte']:%d/%m}**; solo se simula el resto del mes.")
    if not resumida and media.std() / max(media.mean(), 1e-9) < 0.05:
        partes.append(
            "La media es casi plana porque el modelo no supone temporadas: las subidas y bajadas de cada línea son "
            "variación aleatoria, igual que ocurre en la realidad de un mes a otro.")
    return " ".join(partes)


def lectura_escenarios(fallas_mes: np.ndarray, meta_mes: int, horas_tot: np.ndarray, presupuesto: float,
                       fallas_tot: np.ndarray, meta_total: float, horizonte: int) -> tuple[str, str]:
    meses_fuera = (fallas_mes > meta_mes).sum(1).mean()
    p_horas = (horas_tot > presupuesto).mean()
    p_total = (fallas_tot > meta_total).mean()
    peor = max(p_horas, p_total)
    tono = "error" if peor >= 0.6 else ("warning" if peor >= 0.3 else "success")
    texto = (
        f"Con una meta de **{meta_mes} fallas por mes**, se espera superarla en **{num(meses_fuera, 1)} de {horizonte} meses**. "
        f"La probabilidad de gastar más de **{num(presupuesto)} horas** de parada es **{pct(p_horas)}**, y la de pasar de "
        f"**{num(meta_total)} fallas** en el período es **{pct(p_total)}**. "
    )
    if tono == "error":
        texto += "Con el comportamiento actual **lo más probable es no cumplir** la meta: se necesitan acciones para bajar la frecuencia o la duración de las fallas."
    elif tono == "warning":
        if peor >= 0.4:
            texto += ("Cumplir o no es **prácticamente una moneda al aire**: la meta está en el valor esperado. "
                      "Para asegurarla hacen falta acciones que bajen la frecuencia o la duración de las fallas.")
        else:
            texto += "La meta es **alcanzable pero con riesgo** apreciable; conviene un plan de contingencia."
    else:
        texto += "La meta es **holgada** frente al comportamiento esperado."
    return tono, texto


def lectura_validacion(bt: pd.DataFrame) -> tuple[str, str]:
    dentro = ((bt["real"] >= bt["p10"]) & (bt["real"] <= bt["p90"])).mean()
    err = bt["media"].sum() / bt["real"].sum() - 1
    n_dentro = int(round(dentro * len(bt)))
    texto = (
        f"Si este modelo se hubiera usado hace un año, habría pronosticado **{num(bt['media'].sum())} fallas**; "
        f"ocurrieron **{num(bt['real'].sum())}** (error de {'+' if err >= 0 else ''}{pct(err, 1)}). "
        f"**{n_dentro} de {len(bt)} meses** reales cayeron dentro del rango pronosticado. "
    )
    if abs(err) <= 0.1 and dentro >= 0.6:
        return "success", texto + "El modelo es **confiable** para planear el total del año."
    if abs(err) <= 0.2:
        return "warning", texto + ("El total anual es razonable, pero los meses individuales varían más de lo previsto: "
                                   "úselo para planear el año, no para un mes puntual.")
    return "error", texto + ("El comportamiento reciente cambió respecto al histórico. Pruebe acortar el historial o "
                             "el método *Poisson-Gamma* en Ajustes avanzados.")


def lectura_confiabilidad(dist, mejor: str, usada: str | None) -> str:
    r7 = float(dist.sf(7))
    mediana = float(dist.median())
    t90 = float(dist.ppf(0.9))
    texto = (
        f"Tras cada falla, la mitad de las veces la siguiente llega en menos de **{num(mediana * 24, 1)} horas** "
        f"y 9 de cada 10 veces antes de **{num(t90, 1)} días**. La probabilidad de pasar **una semana completa sin "
        f"ninguna falla** es **{pct(r7, 1)}**. "
        f"La forma matemática que mejor describe estos tiempos es **{mejor}**"
    )
    if usada and usada != mejor:
        texto += f" (el pronóstico usa {usada}, elegida manualmente)"
    return texto + "."


def lectura_equipos(rq: pd.DataFrame, ventana: int, n80: int) -> str:
    if rq.empty:
        return "No hay equipos en la selección."
    probables = rq.sort_values("Prob. falla", ascending=False).head(3)
    impacto = rq.head(3)
    lista = lambda d, col, f: ", ".join(f"**{e}** ({f(v)})" for e, v in d[["Equipo", col]].itertuples(index=False, name=None))
    return (
        f"**Más probables de fallar en los próximos {ventana} días:** "
        f"{lista(probables, 'Prob. falla', pct)}.\n\n"
        f"**Mayor impacto esperado** (probabilidad × horas que dura su reparación): "
        f"{lista(impacto, 'Horas esperadas', lambda v: num(v, 1) + ' h esperadas')}. "
        f"La tabla está ordenada por este criterio.\n\n"
        f"Se esperan en total **{num(rq['Prob. falla'].sum(), 1)} fallas** entre todos los equipos. "
        f"Además, **{n80} equipos concentran el 80 % de las horas perdidas** en el historial: enfocar ahí el "
        "mantenimiento rinde mucho más que repartir el esfuerzo."
    )


def lectura_causas(df: pd.DataFrame) -> str:
    total = len(df)
    causas = df["causa"].value_counts()
    c, nc = causas.index[0], causas.iloc[0]
    sint = df[df["causa"] == c]["sintoma"].value_counts()
    horas = df.groupby("causa")["duracion_h"].sum().sort_values(ascending=False)
    por_mes = df.groupby(df["inicio"].dt.month).size() / df["inicio"].dt.year.nunique()
    pico = int(por_mes.idxmax())
    texto = (
        f"**{c}** explica el **{pct(nc / total)}** de las fallas; dentro de ese grupo el síntoma más común es "
        f"**{sint.index[0]}**. "
    )
    if horas.index[0] != c:
        texto += f"Sin embargo, en horas de parada pesa más **{horas.index[0]}**: falla menos, pero cada falla dura más. "
    texto += (f"Por época del año, **{MESES[pico - 1]}** es históricamente el mes con más fallas "
              f"({num(por_mes.max(), 1)} en promedio frente a {num(por_mes.mean(), 1)} de un mes típico).")
    return texto


def lectura_comparativo(comp: pd.DataFrame) -> str:
    if comp.empty:
        return ""
    mf = comp.loc[comp["Fallas media"].idxmax()]
    mh = comp.loc[comp["Horas media"].idxmax()]
    md = comp.loc[comp["Disponibilidad"].idxmin()]
    criticas = comp[(comp["Fallas media"] > comp["Fallas media"].mean()) & (comp["Horas media"] > comp["Horas media"].mean())]
    texto = (
        f"La línea con más fallas esperadas es **{mf['Proceso']}** ({num(mf['Fallas media'])}) y la que más horas perdería es "
        f"**{mh['Proceso']}** ({num(mh['Horas media'])} h). La de menor disponibilidad es **{md['Proceso']}** "
        f"({pct(md['Disponibilidad'], 2)}). "
    )
    if len(criticas):
        texto += ("En la matriz, las líneas arriba a la derecha (muchas fallas **y** muchas horas) son la prioridad: "
                  + ", ".join(f"**{p}**" for p in criticas["Proceso"]) + ".")
    else:
        texto += "Ninguna línea está a la vez por encima del promedio en fallas y en horas."
    return texto
