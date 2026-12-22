"""Textos dinámicos en lenguaje sencillo a partir de los resultados del pronóstico."""
from __future__ import annotations

import re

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


def equipo(nombre: str) -> str:
    """Nombre del equipo sin el código SAP entre corchetes, para los textos."""
    return re.sub(r"\s*\[[^\]]*\]\s*$", "", str(nombre)) or str(nombre)


def tendencia(actual: float, anterior: float | None) -> tuple[str, str, float]:
    """(tono, etiqueta, cambio relativo) de los últimos 12 meses frente a los 12 anteriores, ambos reales."""
    if not anterior:
        return "info", "Sin 12 meses previos para comparar", 0.0
    cambio = actual / anterior - 1
    if cambio > 0.10:
        return "warning", f"{pct(cambio)} más fallas que los 12 meses previos", cambio
    if cambio < -0.10:
        return "success", f"{pct(-cambio)} menos fallas que los 12 meses previos", cambio
    return "info", "Similar a los 12 meses previos", cambio


def _frente(actual: float, anterior: float, unidad: str) -> str:
    c = actual / anterior - 1 if anterior else 0.0
    rel = "igual que" if abs(c) < 0.005 else f"{pct(abs(c))} {'más' if c > 0 else 'menos'} que"
    return f"**{num(actual)} {unidad}**, {rel} en los 12 meses previos ({num(anterior)})"


def patron_falla(beta: float) -> str:
    """Describe lo que muestran los datos sobre los tiempos entre fallas, sin atribuir causas."""
    if beta < 0.95:
        return (f"**En los datos, las fallas tienden a agruparse:** la probabilidad de una nueva falla es mayor poco "
                f"después de la anterior y disminuye con el tiempo (β de Weibull = {num(beta, 2)}, menor que 1). "
                "El dato describe el patrón de los avisos; sus causas deben confirmarse con el equipo de mantenimiento.")
    if beta <= 1.05:
        return (f"**En los datos, el tiempo entre fallas no cambia el riesgo:** la probabilidad de falla es similar "
                f"sin importar cuánto tiempo pasó desde la anterior (β de Weibull = {num(beta, 2)}, cercano a 1).")
    return (f"**En los datos, el riesgo de falla aumenta con el tiempo** transcurrido desde la falla anterior "
            f"(β de Weibull = {num(beta, 2)}, mayor que 1).")


def resumen_ejecutivo(nombre: str, horizonte: int, inicio: pd.Timestamp, fin: pd.Timestamp, conf: int,
                      fallas: np.ndarray, horas: np.ndarray, lo: int, hi: int, actual: dict, anterior: dict | None,
                      base: str, rq: pd.DataFrame, ventana: int, causa: tuple[str, float] | None) -> dict:
    """tono y etiqueta de tendencia, titular, tres bloques cortos y el texto corrido para los informes."""
    tono, etiqueta, _ = tendencia(actual["fallas"], anterior["fallas"] if anterior else None)
    f_lo, f_hi = np.percentile(fallas, [lo, hi])
    h_lo, h_hi = np.percentile(horas, [lo, hi])
    titular = (f"Entre {mes(inicio)} y {mes(fin)} se esperan **{num(fallas.mean())} fallas** y "
               f"**{num(horas.mean())} horas de parada** en {nombre}.")

    if anterior:
        viene = (f"En los últimos 12 meses hubo {_frente(actual['fallas'], anterior['fallas'], 'fallas')} y "
                 f"{_frente(actual['horas'], anterior['horas'], 'horas de parada')}.")
    else:
        viene = (f"En los últimos {num(actual['dias'] / 30.44)} meses hubo **{num(actual['fallas'])} fallas** y "
                 f"**{num(actual['horas'])} horas de parada**. Aún no hay 12 meses previos para comparar.")
    ritmo = "de los últimos 12 meses" if base == "reciente" else "de todo el historial elegido"
    espera = (f"El pronóstico parte del ritmo {ritmo}. En {conf} de cada 100 escenarios el total queda entre "
              f"**{num(f_lo)} y {num(f_hi)} fallas** y entre **{num(h_lo)} y {num(h_hi)} horas**. "
              f"El promedio es de **{num(fallas.mean() / horizonte, 1)} fallas por mes**.")
    if len(rq):
        eq = rq.nlargest(3, "Horas esperadas")
        parte = eq["Horas esperadas"].sum() / max(rq["Horas esperadas"].sum(), 1e-9)
        concentra = (f"En los próximos {ventana} días, los equipos con más horas de parada esperadas son "
                     + ", ".join(f"**{equipo(e)}** ({num(h, 1)} h)" for e, h in zip(eq["Equipo"], eq["Horas esperadas"]))
                     + f": suman el {pct(parte)} de las horas esperadas.")
    else:
        concentra = "No hay equipos en la selección."
    if causa:
        concentra += f" En los avisos del último año, el grupo de causa más frecuente es **{causa[0].lower()}** ({pct(causa[1])})."
    bloques = [("Cómo viene", viene), ("Qué se espera", espera), ("Dónde se concentra", concentra)]
    return {"tono": tono, "etiqueta": etiqueta, "titular": titular, "bloques": bloques,
            "texto": "\n\n".join([titular, viene, espera, concentra])}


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
            f"escogidas para cubrir desde los escenarios con menos hasta los de más {'horas' if unidad == 'h' else 'fallas'}.")
    partes.append(
        f"Para planear, use la **línea punteada**: en promedio **{num(media.mean(), 1)}{sufijo} por mes**, frente a "
        f"**{num(reales.mean(), 1)}** de promedio real en los últimos 12 meses.")
    partes.append(
        f"En todo el período el total quedará entre **{num(t_lo)} y {num(t_hi)}{sufijo}** con {conf} % de confianza. "
        f"Para **{meses[-1].strftime('%m/%Y')}** el intervalo es **{num(p_lo)} – {num(p_hi)}{sufijo}**: "
        f"un solo mes varía mucho más que el total del período.")
    if mes_en_curso and not resumida:
        partes.append(
            f"El primer punto ({mes(mes_en_curso['mes'])}) ya incluye las **{num(mes_en_curso['fallas'])} fallas "
            f"registradas hasta el {mes_en_curso['corte']:%d/%m}**; solo se simula el resto del mes.")
    if not resumida and media.std() / max(media.mean(), 1e-9) < 0.05:
        partes.append(
            "La media es casi plana porque el modelo no supone temporadas: las subidas y bajadas de cada línea son "
            "variación al azar.")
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
        texto += "Si el ritmo de referencia se mantiene, **es más probable no cumplir la meta que cumplirla**."
    elif tono == "warning":
        if peor >= 0.4:
            texto += "Cumplir o no tiene **probabilidades parecidas**: la meta está cerca del valor esperado."
        else:
            texto += "Lo más probable es **cumplir la meta**, aunque con un riesgo apreciable de no hacerlo."
    else:
        texto += "Lo más probable es **cumplir la meta** con margen frente al comportamiento esperado."
    return tono, texto


def resumen_validacion(vc: pd.DataFrame, medida: str) -> dict:
    """Cobertura del rango, error medio del modelo y de «repetir el año anterior», y sesgo."""
    real = vc[f"{medida}_real"]
    total = max(real.sum(), 1e-9)
    return {
        "n": len(vc),
        "dentro": int(((real >= vc[f"{medida}_lo"]) & (real <= vc[f"{medida}_hi"])).sum()),
        "error": float((vc[medida] - real).abs().sum() / total),
        "error_igual": float((vc[f"{medida}_igual"] - real).abs().sum() / total),
        "sesgo": float((vc[medida] - real).sum() / total),
    }


def lectura_validacion(vc: pd.DataFrame, medida: str = "fallas") -> tuple[str, str]:
    r = resumen_validacion(vc, medida)
    unidad = "fallas" if medida == "fallas" else "horas de parada"
    cobertura = r["dentro"] / r["n"]
    dif = r["error"] - r["error_igual"]
    if abs(dif) < 0.02:
        frente = "prácticamente el mismo error que suponer que se repite el año anterior"
    else:
        frente = f"un error {'menor' if dif < 0 else 'mayor'} que suponer que se repite el año anterior"
    texto = (
        f"Se repitió el pronóstico a 12 meses en **{r['n']} fechas pasadas**, usando en cada una solo los datos que existían. "
        f"El total real de {unidad} quedó dentro del rango en **{r['dentro']} de {r['n']}** (lo esperado son 8 de cada 10). "
        f"El promedio pronosticado se desvió **{pct(r['error'])}** del valor real: {frente} ({pct(r['error_igual'])}). ")
    if abs(r["sesgo"]) >= 0.05:
        texto += (f"En conjunto pronosticó {pct(abs(r['sesgo']))} {'más' if r['sesgo'] > 0 else 'menos'} "
                  f"{unidad} de las que ocurrieron.")
    else:
        texto += "En conjunto no tendió a pronosticar de más ni de menos."
    return ("success" if cobertura >= 0.7 else "warning"), texto


def lectura_cambios(ce: pd.DataFrame, meses: int = 12) -> str:
    if ce.empty:
        return f"No hay avisos suficientes en los últimos {2 * meses} meses para comparar equipos entre un año y otro."
    claros = ce[ce["Señal"] == "Clara"]
    dudosos = int((ce["Señal"] == "Por confirmar").sum())
    if len(claros):
        texto = "**Cambios que superan la variación normal:** " + "; ".join(
            f"**{equipo(e)}** pasó de {a} a {b} fallas" for e, a, b in claros[["Equipo", "Antes", "Ahora"]].itertuples(index=False)) + "."
    else:
        texto = (f"De los {len(ce)} equipos con avisos suficientes para comparar, **ninguno muestra un cambio que supere "
                 "claramente la variación normal**.")
    if dudosos:
        texto += (f" Otros **{dudosos}** muestran un cambio por confirmar: puede ser real o casualidad." if dudosos > 1 else
                  " Otro muestra un cambio por confirmar: puede ser real o casualidad.")
    return texto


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


def lectura_equipos(rq: pd.DataFrame, ventana: int, n80: int, por_dia: float | None = None) -> str:
    if rq.empty:
        return "No hay equipos en la selección."
    extra = (por_dia or 0) * ventana - rq["Fallas esperadas"].sum()
    resto = f", y cerca de {num(extra, 1)} más en equipos que aún no tienen avisos registrados" if extra >= 0.5 else ""
    probables = rq.sort_values("Prob. falla", ascending=False).head(3)
    impacto = rq.nlargest(3, "Horas esperadas")
    lista = lambda d, col, f: ", ".join(f"**{equipo(e)}** ({f(v)})" for e, v in d[["Equipo", col]].itertuples(index=False, name=None))
    return (
        f"**Más probables de fallar en los próximos {ventana} días:** "
        f"{lista(probables, 'Prob. falla', pct)}.\n\n"
        f"**Más horas de parada esperadas** (fallas esperadas × horas por falla): "
        f"{lista(impacto, 'Horas esperadas', lambda v: num(v, 1) + ' h')}.\n\n"
        f"Entre todos los equipos de la lista se esperan **{num(rq['Fallas esperadas'].sum(), 1)} fallas**{resto}. "
        f"En el historial, **{n80} de {num(len(rq))} equipos** reúnen el 80 % de las horas perdidas."
    )


def lectura_causas(df: pd.DataFrame) -> str:
    total = len(df)
    causas = df["causa"].value_counts()
    c, nc = causas.index[0], causas.iloc[0]
    sint = df[df["causa"] == c]["sintoma"].value_counts()
    horas = df.groupby("causa")["duracion_h"].sum().sort_values(ascending=False)
    # promedio por mes del año: fallas de ese mes / veces que ese mes aparece en el período observado
    observados = pd.period_range(df["inicio"].min(), df["inicio"].max(), freq="M").month
    veces = pd.Series(observados).value_counts()
    por_mes = (df.groupby(df["inicio"].dt.month).size() / veces).dropna()
    pico = int(por_mes.idxmax())
    texto = (
        f"**{c}** reúne el **{pct(nc / total)}** de las fallas del historial; dentro de ese grupo el síntoma más común es "
        f"**{sint.index[0]}**. "
    )
    if horas.index[0] != c:
        texto += f"En horas de parada, en cambio, pesa más **{horas.index[0]}**: tiene menos avisos, pero cada uno detiene más tiempo. "
    texto += (f"Por época del año, **{MESES[pico - 1]}** es el mes con más fallas en promedio "
              f"({num(por_mes.max(), 1)} frente a {num(por_mes.mean(), 1)} de un mes típico).")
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
        texto += ("Por encima del promedio a la vez en fallas **y** en horas de parada están: "
                  + ", ".join(f"**{p}**" for p in criticas["Proceso"]) + ".")
    else:
        texto += "Ninguna línea está a la vez por encima del promedio en fallas y en horas."
    return texto
