"""Textos dinámicos en lenguaje sencillo a partir de los resultados del pronóstico."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from motor_fallas import SIN_EQUIPO, _sin_tildes, con_equipo

MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
         "agosto", "septiembre", "octubre", "noviembre", "diciembre"]


def num(x: float, dec: int = 0) -> str:
    """Formato numérico en español: 1.234,5"""
    s = f"{x:,.{dec}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def cuanto(x: float) -> str:
    """Promedios: con menos de 10, un decimal («0,5 fallas» dice más que «1 fallas»)."""
    return num(x, 1) if x < 10 else num(x)


def pct(x: float, dec: int = 0) -> str:
    return f"{num(x * 100, dec)}\u00a0%"      # espacio que no se parte al final del renglón


def mes(ts: pd.Timestamp) -> str:
    return f"{MESES[ts.month - 1]} {ts.year}"


_MENORES = {"DE", "DEL", "LA", "EL", "LOS", "LAS", "Y", "A", "AL", "EN", "CON", "PARA", "POR"}
_TILDES = {_sin_tildes(w): w.capitalize() for w in """
HIDRÁULICAS NEUMÁTICAS GALVANIZACIÓN HIDRÁULICO HIDRÁULICA NEUMÁTICO NEUMÁTICA LÍNEA LÁMINA TUBERÍA MÁQUINA AUTOMÁTICO AUTÓMATA FORMACIÓN MAGNÉTICO HIDRÓGENO MÓDULO TRASLACIÓN
ESTACIÓN TÉRMICO MÓVIL DEFORMACIÓN MECÁNICAS ELÉCTRICAS ELECTRÓNICAS ELÉCTRICA ELÉCTRICO ELECTROLÍTICA ALIMENTACIÓN APLICACIÓN ARMÓNICO CAÍDA CÁMARA CÓDIGO COMBUSTIÓN COMUNICACIÓN CORROSIÓN DISTRIBUCIÓN
ELONGACIÓN EMULSIÓN ENERGÉTICA EVACUACIÓN EXPANSIÓN EXTRACCIÓN FRÍO GRÚA GRÚAS GUÍA INSPECCIÓN INSTRUMENTACIÓN LÍQUIDO LUBRICACIÓN NITRÓGENO NIVELACIÓN ÓSMOSIS PARTÍCULA PÓRTICO POSICIÓN PREPARACIÓN QUÍMICO
RECIRCULACIÓN REFRIGERACIÓN REPOSICIÓN ROCÍO RODILLERÍA SECCIÓN SOLUCIÓN SUBESTACIÓN SUPERVISIÓN TENSIÓN TRANSLACIÓN TRANSMISIÓN TÚNEL VESTÍBULO
""".split()}


def _palabra(w: str, primera: bool) -> str:
    if any(c.isdigit() for c in w) or (len(w) <= 2 and w not in _MENORES):
        return w                                       # códigos y siglas (LGC1, MT2, BR) quedan igual
    if w in _MENORES and not primera:
        return w.lower()
    return _TILDES.get(w, w.capitalize())


def legible(texto: str) -> str:
    """Texto de SAP en mayúsculas → escritura normal, sin tocar códigos."""
    if texto == SIN_EQUIPO:
        return "Sin equipo identificado"
    t = re.sub(r"\s*\[No\]\s*$", "", str(texto))      # «[No]» = aviso sin código de equipo
    if t != t.upper():
        return t
    n = -1

    def cambia(m):
        nonlocal n
        n += 1
        return _palabra(m.group(0), n == 0)
    return re.sub(r"[^\W_]+", cambia, t)


def tipo(texto: str) -> str:
    """Tipo de falla, síntoma o causa raíz de SAP como frase: «NO ACCIONA» → «No acciona»."""
    t = str(texto)
    t = re.sub(r"[^\W\d_]+", lambda m: _TILDES.get(m.group(0), m.group(0)).upper(), t) if t == t.upper() else t
    return re.sub(r"\b(?:lgc|lpc|tub)\d{1,2}\b", lambda m: m.group(0).upper(), t.capitalize(), flags=re.I)


def equipo(nombre: str) -> str:
    """Nombre del equipo para textos y gráficos: sin el código SAP entre corchetes y en escritura normal."""
    return legible(nombre if nombre == SIN_EQUIPO else re.sub(r"\s*\[[^\]]*\]\s*$", "", str(nombre)) or str(nombre))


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
    titular = (f"Entre {mes(inicio)} y {mes(fin)} se esperan **{cuanto(fallas.mean())} fallas** y "
               f"**{cuanto(horas.mean())} horas de parada** en {nombre}.")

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
    con = con_equipo(rq)
    if len(con):
        eq = con.nlargest(3, "Horas esperadas")
        parte = eq["Horas esperadas"].sum() / max(rq["Horas esperadas"].sum(), 1e-9)
        concentra = (f"En los próximos {ventana} días, los equipos con más horas de parada esperadas son "
                     + ", ".join(f"**{equipo(e)}** ({num(h, 1 if h >= .1 else 2)}\u00a0h)" for e, h in zip(eq["Equipo"], eq["Horas esperadas"]))
                     + f": suman el {pct(parte)} de las horas esperadas.")
    else:
        concentra = "No hay equipos en la selección."
    if causa:
        concentra += f" En los avisos del último año, el grupo de causa más frecuente es **{tipo(causa[0]).lower()}** ({pct(causa[1])})."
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
    con, sin = con_equipo(rq), rq[rq["Equipo"] == SIN_EQUIPO]
    if con.empty:
        return "Los avisos de la selección están a nombre de toda la línea: no dicen qué equipo falló."
    aparte = (f" Otras **{num(sin['Fallas esperadas'].sum(), 1)}** se esperan en avisos hechos a nombre de toda la línea, que no dicen qué equipo falló "
              f"({num(sin['Fallas'].sum())} en el historial, con {num(sin['Horas parada'].sum())}\u00a0h).") if len(sin) else ""
    probables = con.sort_values("Prob. falla", ascending=False).head(3)
    impacto = con.nlargest(3, "Horas esperadas")
    lista = lambda d, col, f: ", ".join(f"**{equipo(e)}** ({f(v)})" for e, v in d[["Equipo", col]].itertuples(index=False, name=None))
    return (
        f"**Más probables de fallar en los próximos {ventana} días:** "
        f"{lista(probables, 'Prob. falla', pct)}.\n\n"
        f"**Más horas de parada esperadas** (fallas esperadas × horas por falla): "
        f"{lista(impacto, 'Horas esperadas', lambda v: num(v, 1 if v >= .1 else 2) + '\u00a0h')}.\n\n"
        f"Entre todos los equipos de la lista se esperan **{num(con['Fallas esperadas'].sum(), 1)} fallas**{resto}.{aparte} "
        f"En el historial, **{n80} de {num(len(con))} equipos** reúnen el 80 % de las horas perdidas en equipos identificados."
    )


def lectura_alertas(t: pd.DataFrame, dias: int, umbral: float, nombre: str, val: pd.DataFrame, corte: pd.Timestamp) -> str:
    """Equipos en alerta, con su código y tipo de falla, y cuánto acertó la alerta en fechas pasadas."""
    a = t[t["Alerta"]]
    def ficha(f) -> str:
        c = re.search(r"\[([^\]]+)\]\s*$", f["Equipo"])
        return f"**{equipo(f['Equipo'])}**{f' ({c.group(1)})' if c else ''}, {pct(f['Prob. falla'])}"
    if a.empty:
        texto = (f"En {nombre}, ningún equipo llega al {pct(umbral)} de probabilidad de fallar en los próximos {dias} días. "
                 f"El más cercano es {ficha(t.iloc[0])}.")
    else:
        s = "s" if len(a) != 1 else ""
        texto = (f"En {nombre}, **{num(len(a))} equipo{s}** tiene{'n' if s else ''} {pct(umbral)} o más de probabilidad de fallar en los {dias} días siguientes al {corte:%d/%m/%Y}: "
                 + "; ".join(ficha(f) for _, f in a.head(3).iterrows()) + (f"; y {num(len(a) - 3)} más" if len(a) > 3 else "") + ".")
    n = int(val["avisados"].sum()) if len(val) else 0
    if n:
        texto += (f"\n\nAl repetir este cálculo en {num(len(val))} fechas de los últimos dos años, falló el **{pct(val['fallaron'].sum() / n)}** de los equipos en alerta. "
                  f"De todos los equipos, falló el {pct(val['todos'].sum() / val['equipos'].sum())}.")
    return texto


def lectura_causas(df: pd.DataFrame, historial: pd.DataFrame, periodo: str) -> str:
    """Tipo de falla y síntoma principales de `df`, los avisos de `periodo`; la época del año sale de todo el historial."""
    total = len(df)
    causas = df["causa"].value_counts()
    c, nc = causas.index[0], causas.iloc[0]
    sint = df[df["causa"] == c]["sintoma"].value_counts()
    horas = df.groupby("causa")["duracion_h"].sum().sort_values(ascending=False)
    # promedio por mes del año: fallas de ese mes / veces que ese mes aparece en el período observado
    observados = pd.period_range(historial["inicio"].min(), historial["inicio"].max(), freq="M").month
    veces = pd.Series(observados).value_counts()
    por_mes = (historial.groupby(historial["inicio"].dt.month).size() / veces).dropna()
    pico = int(por_mes.idxmax())
    texto = (
        f"**{tipo(c)}** reúne el **{pct(nc / total)}** de las fallas en {periodo}; dentro de ese grupo el síntoma más común es "
        f"**{tipo(sint.index[0]).lower()}**. "
    )
    if horas.index[0] != c:
        texto += f"En horas de parada, en cambio, pesa más **{tipo(horas.index[0]).lower()}**: tiene menos avisos, pero cada uno detiene más tiempo. "
    texto += (f"Por época del año, **{MESES[pico - 1]}** es el mes con más fallas en promedio "
              f"({num(por_mes.max(), 1)} frente a {num(por_mes.mean(), 1)} de un mes típico).")
    return texto


def lectura_tipo(df: pd.DataFrame, causa: str, corte: pd.Timestamp, periodo: str) -> str:
    """Explicación de un tipo de falla: cuánto pesa, cómo se presenta, qué causa raíz se registra y cómo viene."""
    d = df[df["causa"] == causa]
    if d.empty:
        return "No hay avisos de este tipo en el período elegido."
    n, h = len(d), d["duracion_h"].sum()
    sint, raiz = d["sintoma"].value_counts(), d["detalle_causa"].value_counts()
    por_falla, general = h / n, df["duracion_h"].sum() / len(df)
    dif = por_falla / general - 1 if general else 0
    frente = ("casi lo mismo que el promedio de todas las fallas" if abs(dif) < .05 else
              f"{pct(abs(dif))} {'más' if dif > 0 else 'menos'} que el promedio de todas las fallas")
    return (f"**{tipo(causa)}** suma **{num(n)} fallas** ({pct(n / len(df))} del total) y **{num(h)} horas de parada** "
            f"({pct(h / max(df['duracion_h'].sum(), 1e-9))}) en {periodo}. Cada una detiene en promedio **{num(por_falla, 1)}\u00a0h**, {frente}.\n\n"
            f"El síntoma más registrado es **{tipo(sint.index[0]).lower()}** ({num(sint.iloc[0])} avisos, {pct(sint.iloc[0] / n)}) y la causa raíz "
            f"más anotada en SAP, **{tipo(raiz.index[0]).lower()}** ({num(raiz.iloc[0])}, {pct(raiz.iloc[0] / n)}).")


def enfoque_zona(f: pd.Series, e: dict, alta_h: float) -> list[tuple[str, str]]:
    """Qué incluir en el plan de una zona y por qué, según sus avisos. Cada sugerencia lleva el dato que la respalda."""
    r = []
    if e["maduras"] >= 4 and e["repiten"] / e["maduras"] >= .5:
        r.append(("Verificar la reparación anterior", f"{num(e['repiten'])} de {num(e['maduras'])} fallas del último año tuvieron otra del mismo tipo en la zona antes de 30 días"))
    if e["n90"] >= 3 and e["n90"] >= 1.5 * e["previas"]:
        r.append(("Atender primero: va en aumento", f"{num(e['n90'])} fallas en los últimos 90 días; al ritmo de los 9 meses anteriores serían {num(e['previas'], 1)}"))
    if f["Horas por falla"] >= alta_h:
        r.append(("Tener listos repuestos y procedimiento", f"se estiman unas {num(f['Horas por falla'], 1)} h por falla"))
    if len(e["causa"]) and e["causa"].iloc[0] >= 3 and e["causa"].iloc[0] / e["n_rec"] >= .25:
        r.append((f"Buscar el origen de «{tipo(e['causa'].index[0]).lower()}»", f"es la causa anotada en {num(e['causa'].iloc[0])} de {num(e['n_rec'])} avisos recientes"))
    if f["Crítico"]:
        r.append(("Revisar el efecto en seguridad y calidad", f"{equipo(f['Equipo líder'])} tiene nivel alto en la matriz ABC"))
    return r or [("Inspeccionar en ruta", f"{num(e['n12'])} falla{'s' if e['n12'] != 1 else ''} en 12 meses, sin un patrón que se destaque en los avisos")]


def lectura_prioridades(t: pd.DataFrame, dias: int, nombre: str, val: pd.DataFrame, sin_zona: float) -> str:
    uno, esp, horas = t[t["Nivel"] == 1], max(t["Fallas esperadas"].sum(), 1e-9), max(t["Horas esperadas"].sum(), 1e-9)
    if uno.empty:
        texto = f"En {nombre}, ninguna zona llega al nivel 1 para los próximos {dias} días."
    else:
        varios = len(uno) != 1
        texto = (f"En {nombre}, **{num(len(uno))} de {num(len(t))} zonas** {'son' if varios else 'es'} de **nivel 1** para los próximos {dias} días. "
                 f"Reúne{'n' if varios else ''} el **{pct(uno['Fallas esperadas'].sum() / esp)}** de las fallas y el **{pct(uno['Horas esperadas'].sum() / horas)}** de las horas esperadas. "
                 + ("Las primeras: " if varios else "Es ") + ", ".join(f"**{tipo(r['Zona'])}** ({pct(r['Prob. falla'])} de probabilidad, {num(r['Horas esperadas'], 1)} h esperadas)" for _, r in uno.head(3).iterrows()) + ".")
    if len(val) and pd.notna(val.at[1, "Fallaron"]):
        texto += (f"\n\nAl repetir este cálculo en {num(val['Fechas'].iloc[0])} fechas pasadas, falló el **{pct(val.at[1, 'Fallaron'])}** de las zonas de nivel 1 en los {dias} días siguientes"
                  + (f", frente al {pct(val.at[3, 'Fallaron'])} de las de nivel 3." if pd.notna(val.at[3, "Fallaron"]) else "."))
        casos = val.at[1, "Zonas"] * val["Fechas"].iloc[0]
        if casos < 30:
            texto += f" Son solo {num(casos)} casos de nivel 1: tome ese porcentaje como aproximado."
    if sin_zona >= .05:
        texto += f"\n\nEl {pct(sin_zona)} de los avisos del último año está a nombre de toda la línea: no se puede asignar a una zona y no entra en este orden."
    return texto


def lectura_probables(t: pd.DataFrame, dias: int, nombre: str, val: dict, sin_zona: float) -> str:
    """`t`: combinaciones de zona y tipo de falla con su probabilidad."""
    col, m = f"P{dias}", t.head(3)
    texto = (f"En {nombre}, las fallas más probables de los próximos {dias} días son: "
             + "; ".join(f"**{tipo(r['Tipo']).lower()} en {tipo(r['Zona'])}** ({pct(r[col])})" for _, r in m.iterrows()) + ".")
    if val:
        n = val["niveles"].set_index("Nivel").loc["Zona y tipo de falla"]
        texto += (f"\n\nEn {num(val['fechas'])} fechas pasadas, ocurrió el **{pct(n['Mejores'])}** de las {num(n['Elegidas'])} fallas más probables en los {dias} días siguientes; "
                  f"eligiéndolas al azar habría sido el {pct(n['Al azar'])}.")
        a = val["aciertos"]
        si = [f"el equipo ({pct(a['equipo']['primero'])} al primer intento)"] if a["equipo"]["sirve"] else []
        si += [f"la causa ({pct(a['causa']['primero'])})"] if a["causa"]["sirve"] else []
        if si:
            texto += f" Cuando la combinación tiene al menos 5 avisos, el historial también anticipa {' y '.join(si)}."
    if sin_zona >= .05:
        texto += f"\n\nEl {pct(sin_zona)} de los avisos del último año está a nombre de toda la línea y no se puede llevar a este detalle."
    return texto


def lectura_limite(val: dict) -> str:
    """Qué niveles de detalle superan a mirar solo la línea completa y cuáles no."""
    nombres = {"equipo": "Equipo", "causa": "Causa", "sintoma": "Síntoma"}
    lineas = []
    for k, a in val["aciertos"].items():
        if a["n"] < 30:
            lineas.append(f"- **{nombres[k]}**: solo {num(a['n'])} fallas para probarlo, no alcanza. No se muestra.")
            continue
        fin = ("Se muestra." if a["sirve"] else "La diferencia no basta para afirmarlo, por eso no se muestra.") if k != "sintoma" else (
            "Mejora, pero el síntoma se conoce cuando la falla ya ocurrió; no se usa." if a["sirve"] else "No mejora lo suficiente, por eso no se pronostica.")
        lineas.append(f"- **{nombres[k]}**: el más frecuente acierta el {pct(a['primero'])} de {num(a['n'])} fallas; con solo mirar la línea, el {pct(a['linea'])}. {fin}")
    return "\n".join(lineas)


def lectura_avisos(df: pd.DataFrame, periodo: str) -> str:
    """Cuánto pesan las paradas largas, dónde se concentran las horas y cuál fue la mayor."""
    n, h = len(df), df["duracion_h"].clip(lower=0).sum()
    if h <= 0:
        return f"En {periodo} hay {num(n)} avisos, sin horas de parada registradas."
    largas = df[df["duracion_h"] >= 8]
    zona = df.groupby("zona")["duracion_h"].sum().sort_values(ascending=False)
    mayor = df.loc[df["duracion_h"].idxmax()]
    texto = f"En {periodo} hay **{num(n)} avisos** y **{num(h)} horas de parada**. "
    texto += (f"Las paradas de 8 horas o más son {num(len(largas))} ({pct(len(largas) / n)} de los avisos) y suman el **{pct(largas['duracion_h'].sum() / h)}** de las horas. "
              if len(largas) else "Ninguna parada llegó a 8 horas. ")
    texto += f"La zona con más horas es **{tipo(zona.index[0])}**: {num(zona.iloc[0], 1)} h ({pct(zona.iloc[0] / h)}).\n\n"
    escrito = f", descrita en SAP como «{mayor['descripcion']}»" if mayor["descripcion"] else ""
    return texto + f"La parada más larga fue de **{num(mayor['duracion_h'], 1)} h**, el {mayor['inicio']:%d/%m/%Y}, en **{equipo(mayor['equipo'])}**{escrito}."


def lectura_costos(t: pd.DataFrame, nombre: str) -> str:
    """`t`: equipos con costo, con Equipo, Avisos con costo y Costo total."""
    total, m = t["Costo total"].sum(), t.nlargest(3, "Costo total")
    return (f"En {nombre}, **{num(len(t))} equipos** con avisos de falla aparecen en el archivo de costos y suman **{num(total / 1e6, 1)} millones de COP** en "
            f"{num(t['Avisos con costo'].sum())} avisos con costo. Los de mayor valor: "
            + ", ".join(f"**{equipo(r['Equipo'])}** ({num(r['Costo total'] / 1e6, 1)} millones)" for _, r in m.iterrows()) + ".")


def lectura_abc(t: pd.DataFrame, nombre: str) -> str:
    """Cómo se reparten equipos y horas entre las clases. `t`: un equipo por fila con Clase, Origen, Horas y Fallas."""
    a, horas = t[t["Clase"] == "A"], t["Horas"].sum()
    if a.empty:
        texto = f"En {nombre}, ningún equipo con avisos es clase A."
    else:
        varios = len(a) != 1
        texto = f"En {nombre}, **{num(len(a))} equipo{'s' if varios else ''}** {'son' if varios else 'es'} **clase A**"
        texto += f" y suma{'n' if varios else ''} el **{pct(a['Horas'].sum() / horas)}** de las horas de parada de los últimos 12 meses." if horas > 0 else "."
        mayores = a[a["Horas"] > 0].nlargest(3, "Horas")
        if len(mayores) and varios:
            texto += " Los de más horas: " + ", ".join(f"**{equipo(r['Equipo'])}** ({num(r['Horas'], 1)} h)" for _, r in mayores.iterrows()) + "."
    fuera = int((t["Origen"] != "Matriz").sum())
    if fuera:
        texto += (f" De los {num(len(t))} equipos, {num(fuera)} no está{'n' if fuera != 1 else ''} en la matriz por su código: se califica{'n' if fuera != 1 else ''} "
                  "con los niveles de su ubicación técnica o de su línea.")
    return texto


def promedio(x: float) -> str:
    """Promedio con un decimal; con dos si está casi en un entero: «3,97» deja claro que 4 lo supera, «4,0» no."""
    return num(x, 2 if 0 < abs(x - round(x)) < 0.05 else 1)


def lectura_cuadrantes(t: pd.DataFrame, mp: float, mh: float, nombre: str, periodo: str, cuadrante: str,
                       grupo: tuple[str, str, str], rotulo, referencia: str) -> str:
    """Qué muestra el gráfico de paradas y horas. `cuadrante` es el nombre del grupo por encima en ambas medidas;
    `grupo` es (singular, plural, artículo) de lo que representa cada punto y `rotulo` escribe su nombre."""
    uno, varios, articulo = grupo
    ninguno = "Ninguna" if articulo == "Las" else "Ninguno"
    paradas, horas = t["Paradas"].sum(), t["Horas"].sum()

    def cifras(r) -> str:
        return f"{num(r['Paradas'])} parada{'s' if r['Paradas'] != 1 else ''}, {num(r['Horas'], 1)} h"

    texto = (f"{periodo}, {nombre} registró **{num(paradas)} parada{'s' if paradas != 1 else ''}** y **{cuanto(horas)} horas de parada** "
             f"en **{num(len(t))} {varios if len(t) != 1 else uno}**. ")
    prom = f"el promedio por {uno} en paradas ({promedio(mp)}) y en horas ({promedio(mh)} h)"
    if t["Cuadrante"].iat[0] == "Sin comparación":
        return texto + f"Es **{rotulo(t['Nombre'].iat[0])}**. Al ser {'la única' if articulo == 'Las' else 'el único'}, no hay con qué comparar para ubicarl{'a' if articulo == 'Las' else 'o'} en un cuadrante."
    if len(t) <= 3:
        return (texto + "; ".join(f"**{rotulo(r['Nombre'])}** ({cifras(r)}) está en «{r['Cuadrante'].lower()}»" for _, r in t.iterrows())
                + f". La referencia es {prom} de {referencia}.")
    g = t[t["Cuadrante"] == cuadrante]
    if g.empty:
        return texto + (f"{ninguno} supera a la vez {prom}. {articulo} de más horas: "
                        + ", ".join(f"**{rotulo(r['Nombre'])}** ({cifras(r)})" for _, r in t.head(3).iterrows()) + ".")
    s = "" if len(g) == 1 else "n"
    texto += (f"**{num(len(g))}** supera{s} a la vez {prom}: suma{s} el **{pct(g['Paradas'].sum() / max(paradas, 1))}** de las paradas y el "
              f"**{pct(g['Horas'].sum() / max(horas, 1e-9))}** de las horas. ")
    return texto + ("Es " if len(g) == 1 else "Las de más horas en ese cuadrante son " if articulo == "Las" else "Los de más horas en ese cuadrante son ") + ", ".join(
        f"**{rotulo(r['Nombre'])}** ({cifras(r)})" for _, r in g.head(4).iterrows()) + "."


def posicion_linea(comp: pd.DataFrame, proceso: str, horizonte: int) -> str:
    """En qué cuadrante queda la línea elegida frente a las demás, con sus cifras y los promedios."""
    f = comp[comp["Proceso"] == proceso].iloc[0]
    mp, mh = comp["Fallas media"].mean(), comp["Horas media"].mean()
    lado = lambda v, m: "por encima" if v > m else "por debajo"  # noqa: E731
    a, b = lado(f["Fallas media"], mp), lado(f["Horas media"], mh)
    donde = f"{a} del promedio en ambas" if a == b else f"{a} del promedio en fallas y {b} en horas"
    return (f"Para los próximos {horizonte} meses se esperan en **{proceso}** **{num(f['Fallas media'])} fallas** y "
            f"**{num(f['Horas media'])} horas de parada**. Frente a las demás líneas queda **{donde}** "
            f"(promedio por línea: {num(mp)} fallas y {num(mh)} h).")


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
