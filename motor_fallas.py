"""Motor de pronóstico de fallas por simulación Monte Carlo."""
from __future__ import annotations

import datetime as dt
import hashlib
import unicodedata
from dataclasses import dataclass, replace

import re

import numpy as np
import pandas as pd
from scipy import stats

DISTRIBUCIONES = {
    "Weibull": stats.weibull_min,
    "Exponencial": stats.expon,
    "Lognormal": stats.lognorm,
    "Gamma": stats.gamma,
}

METODOS = {
    "renovacion": "Proceso de renovación (distribución ajustada al TBF)",
    "bootstrap": "Bootstrap empírico del TBF",
    "binomial_negativa": "Poisson-Gamma sobre conteos mensuales",
}

NOMBRES_PROCESO = {
    "LGC01": "Línea de Galvanizado Continuo 01",
    "LGC02": "Línea de Galvanizado Continuo 02",
    "LPC01": "Línea de Pintura Continua 01",
    "TUB02": "Tubería 02",
    "TUB03": "Tubería 03",
    "TUB04": "Tubería 04",
}

COLUMNAS_REQUERIDAS = {"Proceso", "Fecha_Inicio_averia", "Duracion_de_parada (Horas)"}

# Fallas registradas a la misma hora se separan un minuto para que el TBF sea positivo.
MIN_TBF_DIAS = 1 / 1440
BLOQUE_SIM = 4000

# Valores fijados con validación fuera de muestra (6 líneas, cortes mensuales 2022-2026):
DIAS_RITMO = 365          # el ritmo de fallas se mide con los últimos 12 meses
DIAS_PARADAS = 730        # la duración de las paradas, con los últimos 24 (las largas son escasas)
INCERTIDUMBRE_RITMO = 0.30  # desviación (log) con que el ritmo futuro se aparta del último año
VIDA_MEDIA_EQUIPO = 180   # días en que un aviso pierde la mitad de su peso en el riesgo por equipo
BASES = {"reciente": "Últimos 12 meses", "completo": "Todo el historial"}


def _hora_a_timedelta(v) -> pd.Timedelta:
    if isinstance(v, dt.datetime):
        v = v.time()
    if isinstance(v, dt.time):
        return pd.Timedelta(hours=v.hour, minutes=v.minute, seconds=v.second)
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return pd.Timedelta(0)
    if isinstance(v, (int, float)):
        return pd.Timedelta(days=float(v) % 1)
    try:
        return pd.to_timedelta(str(v).strip())
    except (ValueError, TypeError):
        return pd.Timedelta(0)


def _texto(serie: pd.Series) -> pd.Series:
    def limpiar(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return pd.NA
        if isinstance(v, float) and v.is_integer():
            v = int(v)
        s = str(v).strip()
        return s or pd.NA

    return serie.map(limpiar).astype("string")


def _sin_tildes(texto: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", texto) if unicodedata.category(c) != "Mn" or c == "\u0303")


def _unificar(serie: pd.Series) -> pd.Series:
    """Reúne las variantes con y sin tilde de un mismo texto («MECANICAS» y «MECÁNICAS») en la más frecuente."""
    preferida: dict[str, str] = {}
    for texto in serie.value_counts().index:
        preferida.setdefault(_sin_tildes(texto), texto)
    return serie.map({t: preferida[_sin_tildes(t)] for t in serie.unique()}).astype("string")


def cargar_fallas_rapido(contenido: bytes, csv) -> pd.DataFrame | None:
    """Los mismos datos leídos del CSV de preparar_web.py; None si el CSV no corresponde a ese Excel."""
    try:
        with open(csv, encoding="utf-8", newline="") as f:
            if f.readline().strip() != hashlib.sha256(contenido).hexdigest():
                return None
            hoja = pd.read_csv(f, dtype={"Codigo_Activo": "str"}, parse_dates=["Fecha_Inicio_averia", "Fecha_Fin_averia"])
    except (OSError, ValueError):
        return None
    for c in ("Hora_Inicio_averia", "Hora_Fin_averia"):
        hoja[c] = hoja[c].map(dt.time.fromisoformat, na_action="ignore").astype(object)
    return cargar_fallas(hoja)


def cargar_fallas(fuente) -> pd.DataFrame:
    df = fuente if isinstance(fuente, pd.DataFrame) else pd.read_excel(fuente)
    df.columns = [str(c).strip() for c in df.columns]
    faltan = COLUMNAS_REQUERIDAS - set(df.columns)
    if faltan:
        raise ValueError(f"Al archivo le faltan columnas: {', '.join(sorted(faltan))}")

    df = df[df["Proceso"].notna()].copy()
    df["Proceso"] = df["Proceso"].astype(str).str.strip()
    df = df[~df["Proceso"].str.startswith(("Total", "Filtros"))]

    fecha = pd.to_datetime(df["Fecha_Inicio_averia"], errors="coerce")
    hora = df["Hora_Inicio_averia"].map(_hora_a_timedelta) if "Hora_Inicio_averia" in df else pd.Timedelta(0)
    df["inicio"] = fecha + hora
    df = df[df["inicio"].notna()].copy()
    df["duracion_h"] = pd.to_numeric(df["Duracion_de_parada (Horas)"], errors="coerce")

    for c in ("Codigo_Activo", "Ubicacion_tecnica", "Codigo_Aviso"):              # opcionales en el archivo; la matriz ABC las consulta
        if c not in df:
            df[c] = pd.NA
    vacia = pd.Series(pd.NA, index=df.index, dtype="string")
    col = lambda nombre: _texto(df[nombre]) if nombre in df else vacia
    codigo = col("Codigo_Activo").fillna("s/c")
    nombre = col("Equipo").fillna(col("Ubicacion_tecnica")).fillna("Activo " + codigo)
    df["equipo"] = nombre.str.upper() + " [" + codigo + "]"
    df["causa"] = _unificar(
        col("Grupo_catalogo_causa").fillna("SIN CAUSA")
        .str.replace("CAUSAS ", "", regex=False)
        .str.replace(" ACESCO", "", regex=False)
        .str.strip()
    )
    df["sintoma"] = _unificar(col("Sintoma_averia").fillna("SIN SÍNTOMA").str.upper())
    df["detalle_causa"] = _unificar(col("Descripcion_causa").fillna("SIN DETALLE").str.upper())
    df["descripcion"] = col("Aviso_Descripcion").fillna("")
    df["aviso"] = col("Codigo_Aviso").str.replace(r"\.0$", "", regex=True).fillna("")
    df["zona"] = _unificar(col("Ubicacion_tecnica").fillna("Sin ubicación").str.upper())
    if "Fecha_Fin_averia" in df and "Hora_Fin_averia" in df:                     # horas entre inicio y fin, para revisar la duración
        fin = pd.to_datetime(df["Fecha_Fin_averia"], errors="coerce") + df["Hora_Fin_averia"].map(_hora_a_timedelta)
        con_hora = df["Hora_Fin_averia"].notna() & (df["Hora_Inicio_averia"].notna() if "Hora_Inicio_averia" in df else False)
        df["lapso_h"] = ((fin - df["inicio"]) / pd.Timedelta(hours=1)).where(con_hora)
    else:
        df["lapso_h"] = np.nan
    # SAP repite el aviso en una fila por cada causa o síntoma anotado: es una sola falla y una sola parada.
    clave = ["Proceso", "aviso", "equipo", "inicio"]
    df["filas"] = df.groupby(clave)["aviso"].transform("size").where(df["aviso"] != "", 1)
    df = df[(df["aviso"] == "") | ~df.duplicated(clave)]
    return df.sort_values("inicio").reset_index(drop=True)


def revision_avisos(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Avisos cuyos campos se contradicen o están incompletos, por motivo. No cambia ningún cálculo."""
    h = df["duracion_h"].fillna(0)
    casos = {
        "La duración no coincide con el inicio y el fin (más de 1 h de diferencia)": (h > 0) & ((df["lapso_h"] - h).abs() > 1),
        "Sin horas de parada": h <= 0,
        "Mismo equipo y misma hora de inicio en dos avisos": df.duplicated(["Proceso", "equipo", "inicio"], keep=False) & ~df["equipo"].str.endswith("[No]"),
        "Aviso en varias filas, con más de una causa o síntoma": df["filas"] > 1,
        "Sin código de equipo": df["equipo"].str.endswith(("[No]", "[s/c]")),
    }
    return {k: df[m].sort_values("inicio", ascending=False) for k, m in casos.items() if m.any()}


def tiempos_entre_fallas(inicios: pd.Series) -> np.ndarray:
    """TBF en días."""
    t = np.sort(inicios.to_numpy(dtype="datetime64[s]").astype(np.int64)) / 86400.0
    return np.clip(np.diff(t), MIN_TBF_DIAS, None)


@dataclass(frozen=True)
class Ajuste:
    nombre: str
    params: tuple[float, ...]
    loglik: float
    aic: float
    bic: float
    ks: float

    @property
    def dist(self):
        return DISTRIBUCIONES[self.nombre](*self.params)

    @property
    def media(self) -> float:
        return float(self.dist.mean())

    def parametros(self) -> str:
        p = self.params
        if self.nombre == "Weibull":
            return f"β = {p[0]:.3f} · η = {p[2]:.2f} d"
        if self.nombre == "Exponencial":
            return f"λ = {1 / p[1]:.3f} /d · MTBF = {p[1]:.2f} d"
        if self.nombre == "Lognormal":
            return f"σ = {p[0]:.3f} · μ = {np.log(p[2]):.3f}"
        return f"k = {p[0]:.3f} · θ = {p[2]:.2f} d"


def ajustar_distribuciones(x: np.ndarray) -> list[Ajuste]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x) & (x > 0)]
    if len(x) < 5:
        return []
    n = len(x)
    ajustes = []
    for nombre, d in DISTRIBUCIONES.items():
        with np.errstate(all="ignore"):
            try:
                params = d.fit(x, floc=0)
            except (ValueError, RuntimeError, FloatingPointError):
                continue
            ll = float(np.sum(d.logpdf(x, *params)))
        if not np.isfinite(ll):
            continue
        k = len(params) - 1
        ks = stats.kstest(x, d.cdf, args=params).statistic
        ajustes.append(Ajuste(nombre, tuple(float(p) for p in params), ll, 2 * k - 2 * ll, k * np.log(n) - 2 * ll, float(ks)))
    return sorted(ajustes, key=lambda a: a.aic)


def serie_mensual(df: pd.DataFrame, corte: pd.Timestamp) -> pd.DataFrame:
    inicio = df["inicio"].min().to_period("M").to_timestamp()
    meses = pd.date_range(inicio, corte.to_period("M").to_timestamp(), freq="MS")
    g = df.set_index("inicio")["duracion_h"].resample("MS")
    out = pd.DataFrame({"fallas": g.size(), "horas": g.sum()}).reindex(meses, fill_value=0)
    fin_mes = corte.to_period("M").to_timestamp(how="end")
    out["parcial"] = False
    if (fin_mes - corte) > pd.Timedelta(days=1):
        out.loc[out.index[-1], "parcial"] = True
    return out


@dataclass(frozen=True)
class ConfigSim:
    metodo: str = "renovacion"
    distribucion: str = "Auto (AIC)"
    n_sim: int = 5000
    horizonte: int = 12
    semilla: int = 42
    modelo_parada: str = "empirico"
    percentil_parada: float = 100.0   # 100 = usar todas las paradas registradas
    base: str = "reciente"            # período que fija el ritmo de fallas y la duración de las paradas
    incertidumbre: float = INCERTIDUMBRE_RITMO


@dataclass
class ResultadoSim:
    meses: pd.DatetimeIndex
    fallas: np.ndarray
    horas: np.ndarray

    def tabla(self, lo: int, hi: int) -> pd.DataFrame:
        f, h = self.fallas, self.horas
        return pd.DataFrame({
            "Mes": self.meses.strftime("%Y-%m"),
            f"Fallas P{lo}": np.percentile(f, lo, axis=0),
            "Fallas P50": np.percentile(f, 50, axis=0),
            "Fallas media": f.mean(axis=0),
            f"Fallas P{hi}": np.percentile(f, hi, axis=0),
            "Prob. ≥1 falla": (f >= 1).mean(axis=0),
            f"Horas P{lo}": np.percentile(h, lo, axis=0),
            "Horas P50": np.percentile(h, 50, axis=0),
            "Horas media": h.mean(axis=0),
            f"Horas P{hi}": np.percentile(h, hi, axis=0),
        })


def _muestreador_parada(paradas: np.ndarray, modelo: str, rng: np.random.Generator):
    """Duración de cada falla simulada. Respeta la fracción de avisos sin tiempo de parada (duración 0)."""
    if modelo == "empirico":
        return lambda n: rng.choice(paradas, size=n)
    positivas = paradas[paradas > 0]
    p_cero = 1 - len(positivas) / len(paradas)
    s, _, escala = stats.lognorm.fit(positivas, floc=0)
    tope = positivas.max()
    crudo = lambda n: np.minimum(rng.lognormal(np.log(escala), s, size=n), tope)
    ajuste = positivas.mean() / crudo(50000).mean()      # conserva las horas promedio observadas
    return lambda n: crudo(n) * ajuste * (rng.uniform(size=n) >= p_cero)


def _residual_parametrico(dist, edad: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Tiempo hasta la próxima falla dado que ya pasaron `edad` días sin fallar (un valor por escenario)."""
    f_edad = dist.cdf(edad)
    with np.errstate(all="ignore"):
        x = dist.ppf(f_edad + rng.uniform(size=len(edad)) * (1 - f_edad)) - edad
    malos = ~np.isfinite(x) | (x < 0)
    x[malos] = dist.rvs(size=int(malos.sum()), random_state=rng)
    return x


def _residual_empirico(tbf: np.ndarray, edad: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    orden = np.sort(tbf)
    primero = np.searchsorted(orden, edad, side="right")
    i = primero + (rng.uniform(size=len(edad)) * (len(orden) - primero)).astype(int)
    fuera = primero >= len(orden)
    return np.where(fuera, rng.choice(tbf, size=len(edad)), orden[np.minimum(i, len(orden) - 1)] - edad)


def _renovacion(muestreo, residual, edad: float, factor: np.ndarray, bordes: np.ndarray, n_sim: int, muestreo_parada):
    """Fallas sucesivas desde el corte. `factor` acelera (>1) o frena (<1) el ritmo de cada escenario."""
    n_meses = len(bordes) - 1
    horizonte = bordes[-1]
    media = float(np.mean(muestreo(20000))) / float(np.mean(factor))
    bloque = int(np.ceil(horizonte / max(media, 1e-6) * 1.3)) + 10
    fallas = np.zeros((n_sim, n_meses), dtype=np.int64)
    horas = np.zeros((n_sim, n_meses))
    for a in range(0, n_sim, BLOQUE_SIM):
        n = min(BLOQUE_SIM, n_sim - a)
        f = factor[a:a + n, None]
        tiempos = np.cumsum(np.hstack([residual(edad * f[:, 0])[:, None], muestreo((n, bloque - 1))]) / f, axis=1)
        while tiempos[:, -1].min() < horizonte:
            extra = np.cumsum(muestreo((n, max(bloque // 3, 10))) / f, axis=1) + tiempos[:, -1:]
            tiempos = np.hstack([tiempos, extra])
        idx = np.searchsorted(bordes, tiempos, side="right") - 1
        validos = (idx >= 0) & (idx < n_meses)
        celdas = np.nonzero(validos)[0] * n_meses + idx[validos]
        fallas[a:a + n] = np.bincount(celdas, minlength=n * n_meses).reshape(n, n_meses)
        horas[a:a + n] = np.bincount(celdas, weights=muestreo_parada(celdas.size), minlength=n * n_meses).reshape(n, n_meses)
    return fallas, horas


def _poisson_gamma(conteos: np.ndarray, medias: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Conteos mensuales con media `medias` y la sobredispersión observada en el historial."""
    m, v = conteos.mean(), conteos.var(ddof=1)
    if v > m > 0:
        k = m * m / (v - m)
        medias = rng.gamma(k, medias / k)
    return rng.poisson(medias)


def indicadores(df: pd.DataFrame, fin: pd.Timestamp, dias: float, n_lineas: int = 1) -> dict:
    """Fallas, horas, MTBF, MTTR y disponibilidad en los `dias` anteriores a `fin`."""
    g = df[(df["inicio"] > fin - pd.Timedelta(days=dias)) & (df["inicio"] <= fin)]
    n, horas = len(g), float(g["duracion_h"].clip(lower=0).sum())
    return {"fallas": n, "horas": horas, "dias": dias,
            "mtbf_h": dias * 24 / max(n, 1), "mttr_h": horas / n if n else 0.0,
            "disponibilidad": max(0.0, 1 - horas / (dias * 24 * max(n_lineas, 1)))}


@dataclass
class Analisis:
    n_fallas: int
    desde: pd.Timestamp
    corte: pd.Timestamp
    tbf: np.ndarray
    paradas: np.ndarray
    ajustes: list[Ajuste]
    ajuste: Ajuste | None
    mensual: pd.DataFrame
    sim: ResultadoSim
    config: ConfigSim
    mes_en_curso: dict | None = None
    actual: dict | None = None       # indicadores del período de referencia
    anterior: dict | None = None     # los mismos, en los 12 meses previos (si hay datos)
    n_lineas: int = 1
    ult12: dict | None = None        # indicadores de los últimos 365 días

    @property
    def mtbf_h(self) -> float:
        """Horas calendario por falla en el período de referencia."""
        return self.actual["mtbf_h"]

    @property
    def mttr_h(self) -> float:
        """Horas de parada promedio por falla (incluye los avisos sin parada, con duración 0)."""
        return self.actual["mttr_h"]

    @property
    def disponibilidad(self) -> float:
        """1 − horas de parada por fallas / (horas calendario × número de líneas)."""
        return self.actual["disponibilidad"]

    @property
    def ultimos_12(self) -> tuple[int, float]:
        """Fallas y horas de parada reales de los últimos 365 días."""
        return self.ult12["fallas"], self.ult12["horas"]

    @property
    def weibull(self) -> Ajuste | None:
        return next((a for a in self.ajustes if a.nombre == "Weibull"), None)


def analizar_unidad(df: pd.DataFrame, corte: pd.Timestamp, cfg: ConfigSim,
                    inicio_obs: pd.Timestamp | None = None, n_lineas: int | None = None) -> Analisis:
    """`inicio_obs`: desde cuándo se registran avisos de la línea (no la primera falla de la selección)."""
    if len(df) < 6:
        raise ValueError("Se necesitan al menos 6 fallas en la selección para pronosticar. Amplíe los filtros.")
    tbf = tiempos_entre_fallas(df["inicio"])
    dur = df["duracion_h"].to_numpy(dtype=float)
    dur = dur[np.isfinite(dur) & (dur >= 0)]
    if not (dur > 0).any():
        raise ValueError("La selección no tiene duraciones de parada válidas.")
    tope = np.inf if cfg.percentil_parada >= 100 else np.percentile(dur[dur > 0], cfg.percentil_parada)
    df = df[~(df["duracion_h"] > tope)]
    inicio_obs = df["inicio"].min() if inicio_obs is None else min(inicio_obs, df["inicio"].min())
    n_lineas = df["Proceso"].nunique() if n_lineas is None else n_lineas
    observado = max((corte - inicio_obs) / pd.Timedelta(days=1), 1.0)
    dias_ref = min(DIAS_RITMO, observado) if cfg.base == "reciente" else observado
    actual = indicadores(df, corte, dias_ref, n_lineas)
    anterior = None
    if observado >= 2 * DIAS_RITMO:
        anterior = indicadores(df, corte - pd.Timedelta(days=DIAS_RITMO), DIAS_RITMO, n_lineas)
    # Ritmo de fallas por día; con pocas fallas recientes se apoya en el historial completo (3 fallas de peso).
    tasa_total = len(df) / observado
    tasa = (actual["fallas"] + 3) / (dias_ref + 3 / tasa_total)
    recientes = df if cfg.base == "completo" else df[df["inicio"] > corte - pd.Timedelta(days=DIAS_PARADAS)]
    paradas = recientes["duracion_h"].dropna().clip(lower=0).to_numpy(dtype=float)
    if len(paradas) < 30 or not (paradas > 0).any():
        paradas = df["duracion_h"].dropna().clip(lower=0).to_numpy(dtype=float)

    ajustes = ajustar_distribuciones(tbf)
    ajuste = None
    if ajustes:
        ajuste = next((a for a in ajustes if a.nombre == cfg.distribucion), ajustes[0])
    if cfg.metodo == "renovacion" and ajuste is None:
        raise ValueError("No fue posible ajustar una distribución al TBF. Use el método bootstrap o Poisson-Gamma.")

    mensual = serie_mensual(df, corte)
    rng = np.random.default_rng(cfg.semilla)
    # Si el mes del corte está incompleto, el pronóstico arranca en él: lo ya ocurrido + lo que falta simular.
    parcial = bool(mensual["parcial"].iloc[-1])
    mes_corte = corte.to_period("M").to_timestamp()
    inicio = mes_corte if parcial else mes_corte + pd.DateOffset(months=1)
    meses = pd.date_range(inicio, periods=cfg.horizonte + 1, freq="MS")
    muestreo_parada = _muestreador_parada(paradas, cfg.modelo_parada, rng)

    # Cada escenario tiene su propio ritmo: el año próximo no repite exactamente el de referencia (media 1).
    s = cfg.incertidumbre
    ritmo = np.exp(rng.normal(0, s, cfg.n_sim) - s * s / 2) if s > 0 else np.ones(cfg.n_sim)

    if cfg.metodo == "binomial_negativa":
        conteos = mensual.loc[~mensual["parcial"], "fallas"].tail(24).to_numpy(dtype=float)
        dias = np.diff(meses.to_numpy()) / np.timedelta64(1, "D")
        fallas = _poisson_gamma(conteos, tasa * dias[None, :] * ritmo[:, None], rng)
        if parcial:
            restante = (meses[1] - corte) / (meses[1] - meses[0])
            fallas[:, 0] = rng.binomial(fallas[:, 0], restante)
        celdas = np.repeat(np.arange(fallas.size), fallas.ravel())
        horas = np.bincount(celdas, weights=muestreo_parada(celdas.size), minlength=fallas.size).reshape(fallas.shape)
    else:
        edad = max((corte - df["inicio"].max()) / pd.Timedelta(days=1), 0.0)
        if cfg.metodo == "bootstrap":
            muestreo = lambda size: rng.choice(tbf, size=size)
            residual = lambda e: _residual_empirico(tbf, e, rng)
            media_tbf = tbf.mean()
        else:
            dist = ajuste.dist
            muestreo = lambda size: dist.rvs(size=size, random_state=rng)
            residual = lambda e: _residual_parametrico(dist, e, rng)
            media_tbf = float(dist.mean())
        bordes = ((meses - corte) / pd.Timedelta(days=1)).to_numpy(dtype=float)
        # La forma (agrupamiento) sale de todo el historial; la escala se ajusta al ritmo de referencia.
        fallas, horas = _renovacion(muestreo, residual, edad, tasa * media_tbf * ritmo, bordes, cfg.n_sim, muestreo_parada)

    mes_en_curso = None
    if parcial:
        obs = mensual.iloc[-1]
        fallas[:, 0] += int(obs["fallas"])
        horas[:, 0] += float(obs["horas"])
        mes_en_curso = {"mes": meses[0], "corte": corte, "fallas": int(obs["fallas"]), "horas": float(obs["horas"])}

    return Analisis(
        n_fallas=len(df), desde=df["inicio"].min(), corte=corte, tbf=tbf, paradas=paradas,
        ajustes=ajustes, ajuste=ajuste, mensual=mensual,
        sim=ResultadoSim(meses[:-1], fallas, horas), config=cfg, mes_en_curso=mes_en_curso,
        actual=actual, anterior=anterior, n_lineas=n_lineas,
        ult12=indicadores(df, corte, min(DIAS_RITMO, observado), n_lineas),
    )


def backtest(df: pd.DataFrame, corte: pd.Timestamp, cfg: ConfigSim, meses: int = 12,
             inicio_obs: pd.Timestamp | None = None) -> pd.DataFrame:
    """Pronostica los últimos `meses` completos usando solo la historia previa y los compara con lo real."""
    real = serie_mensual(df, corte)
    real = real[~real["parcial"]].tail(meses)
    if len(real) < meses:
        raise ValueError("No hay suficientes meses completos para la validación retrospectiva.")
    inicio_prueba = real.index[0]
    a = analizar_unidad(df[df["inicio"] < inicio_prueba], inicio_prueba - pd.Timedelta(seconds=1),
                        replace(cfg, horizonte=meses), inicio_obs)
    f = a.sim.fallas
    return pd.DataFrame({
        "real": real["fallas"].to_numpy(),
        "p10": np.percentile(f, 10, axis=0),
        "p50": np.percentile(f, 50, axis=0),
        "p90": np.percentile(f, 90, axis=0),
        "media": f.mean(axis=0),
    }, index=real.index)


def validar_cortes(df: pd.DataFrame, corte: pd.Timestamp, cfg: ConfigSim, inicio_obs: pd.Timestamp | None = None,
                   meses: int = 12, n_cortes: int = 10, paso: int = 3) -> pd.DataFrame:
    """Repite el pronóstico a `meses` en varios momentos del pasado, viendo en cada uno solo los datos previos.

    Compara el total real con el rango P10–P90, con la media y con suponer que se repite el año anterior.
    """
    inicio_obs = df["inicio"].min() if inicio_obs is None else inicio_obs
    mensual = serie_mensual(df, corte)
    completos = mensual[~mensual["parcial"]]
    cfg = replace(cfg, horizonte=meses, n_sim=1500)
    filas = []
    for k in range(n_cortes):
        i = len(completos) - meses - k * paso
        if i < 0:
            break
        c = completos.index[i]
        previo = df[df["inicio"] < c]
        if (c - inicio_obs).days < 360 or len(previo) < 12:
            break
        try:
            a = analizar_unidad(previo, c - pd.Timedelta(seconds=1), cfg, inicio_obs)
        except ValueError:
            break
        real = completos.iloc[i:i + meses]
        antes = previo[previo["inicio"] >= c - pd.DateOffset(months=12)]
        f, h = a.sim.fallas.sum(1), a.sim.horas.sum(1)
        filas.append({
            "corte": c, "fallas_real": int(real["fallas"].sum()), "fallas": f.mean(),
            "fallas_lo": np.percentile(f, 10), "fallas_hi": np.percentile(f, 90), "fallas_igual": len(antes) * meses / 12,
            "horas_real": float(real["horas"].sum()), "horas": h.mean(),
            "horas_lo": np.percentile(h, 10), "horas_hi": np.percentile(h, 90),
            "horas_igual": float(antes["duracion_h"].sum()) * meses / 12,
        })
    if len(filas) < 2:
        raise ValueError("No hay suficiente historial para comprobar el pronóstico en varios momentos del pasado.")
    return pd.DataFrame(filas).iloc[::-1].reset_index(drop=True)


def _tasa_equipos(edad: np.ndarray, codigo: np.ndarray, n: int, observado: float, lista_completa: bool) -> np.ndarray:
    """Fallas por día de cada equipo; cada aviso pierde la mitad de su peso cada VIDA_MEDIA_EQUIPO días."""
    a = np.log(2) / VIDA_MEDIA_EQUIPO
    expuesto = (1 - np.exp(-a * observado)) / a
    peso = np.bincount(codigo, weights=np.exp(-a * edad), minlength=n)
    k = 0.3                                              # apoyo en la media de los equipos de la selección
    tasa = (peso + k) / (expuesto + k * n * expuesto / max(peso.sum(), 1e-9))
    # El total sale del ritmo de los últimos 12 meses, menos la parte que aportan equipos sin avisos previos:
    # esas fallas llegarán, pero no pueden asignarse a ningún equipo de la lista.
    dias = min(DIAS_RITMO, observado)
    total = ((edad <= dias).sum() + 3) / (dias + 3 * observado / len(edad))
    primera = np.full(n, -np.inf)
    np.maximum.at(primera, codigo, edad)
    nuevos = 0.0
    if lista_completa and observado >= 2 * dias:
        nuevos = min((primera <= dias).sum() / max((edad <= dias).sum(), 1), 0.6)
    return tasa * total * (1 - nuevos) / tasa.sum()


def prob_equipo(esperadas):
    """Probabilidad de al menos una falla del equipo: x / (1 + x). Las fallas llegan agrupadas; con el supuesto de que son
    independientes (1 − e^−x), las probabilidades altas quedaban por encima de lo ocurrido en fechas pasadas."""
    x = np.asarray(esperadas, dtype=float)
    return x / (1 + x)


def riesgo_equipos(df: pd.DataFrame, fecha_ref: pd.Timestamp, ventana_dias: int,
                   inicios: dict[str, pd.Timestamp] | None = None, tope_parada_h: float | None = None,
                   lista_completa: bool = True) -> pd.DataFrame:
    """Riesgo de cada equipo en la ventana, con más peso a lo reciente y coherente con el pronóstico de la línea.

    `lista_completa=False` cuando se eligieron equipos concretos: entonces no se descuenta la parte de fallas que
    aportan equipos sin avisos previos.
    Fallas esperadas = tasa × ventana. Prob. falla = `prob_equipo`.
    Horas esperadas = fallas esperadas × horas por falla del equipo, estabilizadas con la media de la línea
    (equivalente a 10 fallas) para que una sola parada larga no domine el orden.
    """
    partes = []
    for proceso, u in df.groupby("Proceso", sort=False):
        inicio = (inicios or {}).get(proceso, u["inicio"].min())
        observado = max((fecha_ref - inicio) / pd.Timedelta(days=1), 1.0)
        edad = ((fecha_ref - u["inicio"]) / pd.Timedelta(days=1)).clip(lower=0).to_numpy(dtype=float)
        codigo, nombres = pd.factorize(u["equipo"])
        n = len(nombres)
        dur = u["duracion_h"].clip(lower=0).to_numpy(dtype=float)
        valida = np.isfinite(dur) & (dur <= (np.inf if tope_parada_h is None else tope_parada_h))
        suma = np.bincount(codigo, weights=np.where(valida, dur, 0), minlength=n)
        cuenta = np.bincount(codigo, weights=valida.astype(float), minlength=n)
        media_linea = suma.sum() / max(cuenta.sum(), 1)
        esperadas = _tasa_equipos(edad, codigo, n, observado, lista_completa) * ventana_dias
        por_falla = (suma + 10 * media_linea) / (cuenta + 10)
        g = u.groupby("equipo")
        ultima = g["inicio"].max().reindex(nombres)
        fallas = np.bincount(codigo, minlength=n)
        lapso = (ultima - g["inicio"].min().reindex(nombres)) / pd.Timedelta(days=1)
        partes.append(pd.DataFrame({
            "Equipo": np.asarray(nombres, dtype=object), "Proceso": proceso, "Fallas": fallas,
            "Fallas 12 m": np.bincount(codigo, weights=(edad <= 365).astype(float), minlength=n).astype(int),
            "MTBF (d)": np.where(fallas > 1, lapso.to_numpy() / np.maximum(fallas - 1, 1), np.nan),
            "MTTR (h)": suma / np.maximum(cuenta, 1),
            "Horas parada": np.bincount(codigo, weights=np.nan_to_num(dur), minlength=n),
            "Última falla": ultima.to_numpy(),
            "Días sin falla": ((fecha_ref - ultima) / pd.Timedelta(days=1)).to_numpy(),
            "Prob. falla": prob_equipo(esperadas), "Fallas esperadas": esperadas,
            "Horas esperadas": esperadas * por_falla,
            "Causa principal": g["causa"].agg(lambda x: x.mode().iat[0]).reindex(nombres).to_numpy(),
        }))
    if not partes:
        return pd.DataFrame()
    out = pd.concat(partes, ignore_index=True)
    return out.sort_values(["Horas esperadas", "Prob. falla"], ascending=False).reset_index(drop=True)


CUADRANTES = ("Más paradas y más horas", "Menos paradas, más horas", "Más paradas, menos horas", "Menos paradas y menos horas")


def cuadrantes(df: pd.DataFrame, corte: pd.Timestamp, por: str, dias: float | None = 365,
               referencia: pd.DataFrame | None = None) -> tuple[pd.DataFrame, float, float]:
    """Paradas y horas reales de cada causa, tipo de falla o equipo (`por`) y su cuadrante frente al promedio del grupo.

    Los promedios salen de `referencia` (la línea completa) para que filtrar unos pocos no cambie su cuadrante.
    Solo cuentan los que tienen al menos una parada en el período. `dias=None` usa todo el historial.
    Devuelve (tabla, promedio de paradas, promedio de horas).
    """
    def agrupa(u: pd.DataFrame) -> pd.DataFrame:
        if dias is not None:
            u = u[(corte - u["inicio"]) <= pd.Timedelta(days=dias)]
        u = u.assign(h=u["duracion_h"].clip(lower=0).fillna(0))
        g = u.groupby(por)
        return pd.DataFrame({"Paradas": g.size(), "Horas": g["h"].sum(), "Última parada": g["inicio"].max(),
                             "Tipo": g["causa"].agg(lambda x: x.mode().iat[0]),
                             "Equipos": g["equipo"].nunique()}).reset_index(names="Nombre"), u

    (t, u), (ref, _) = agrupa(df), agrupa(df if referencia is None else referencia)
    if t.empty or ref.empty:
        return t.assign(Cuadrante=[], Principales=[]), np.nan, np.nan
    mp, mh = float(ref["Paradas"].mean()), float(ref["Horas"].mean())
    mas_p, mas_h = t["Paradas"] > mp, t["Horas"] > mh
    t["Horas por parada"] = t["Horas"] / t["Paradas"]
    e = u.groupby([por, "equipo"])["h"].agg(["size", "sum"]).reset_index() if por != "equipo" else u.groupby("equipo")["h"].agg(["size", "sum"]).reset_index()
    e = e.sort_values(["sum", "size"], ascending=False)
    tres = {k: list(g[["equipo", "size", "sum"]].head(3).itertuples(index=False, name=None)) for k, g in e.groupby(por)}
    t["Principales"] = t["Nombre"].map(tres)                                     # hasta 3 equipos: (nombre, paradas, horas)
    t["Cuadrante"] = np.select([mas_p & mas_h, ~mas_p & mas_h, mas_p & ~mas_h], CUADRANTES[:3], CUADRANTES[3])
    return t.sort_values(["Horas", "Paradas"], ascending=False, ignore_index=True), mp, mh


# Hoja 08_Umbrales_2026 de la Matriz ABC: (Alto desde, Medio desde). D: horas de parada; F: fallas; M: horas por falla.
UMBRALES_ABC = {"D": (6.76666666666667, 2.83333333333333), "F": (3.0, 1.0), "M": (3.668981481481484, 1.8555555555555565)}
REGLAS_ABC = {
    "R1": "Seguridad alta", "R2": "Calidad alta",
    "R3": "Funcionamiento alto o medio, con D, F y M altos", "R4": "Funcionamiento alto o medio, sin los tres altos",
    "R5": "Funcionamiento bajo, con D, F y M altos", "R6": "Funcionamiento bajo, sin los tres altos",
}


def regla_abc(s: str, q: str, w: str, d: str, f: str, m: str) -> tuple[str, str]:
    """Árbol de la matriz ABC: S > Q > W > (D, F y M altos a la vez). Devuelve (clase, regla)."""
    if s == "Alto":
        return "A", "R1"
    if q == "Alto":
        return "A", "R2"
    tres = d == f == m == "Alto"
    if w in ("Alto", "Medio"):
        return ("A", "R3") if tres else ("B", "R4")
    return ("B", "R5") if tres else ("C", "R6")


UMBRALES_COSTO = (3319362.5, 1255422.0)        # COP por aviso: Alto desde, Medio desde (hoja 08_Umbrales_2026)
COLUMNAS_COSTOS = ("Codigo_Equipo", "Codigo_Aviso", "Importe moneda sociedad")


def cargar_costos(fuente) -> tuple[pd.DataFrame, pd.DataFrame, int, pd.DataFrame]:
    """Lee los costos por aviso. Devuelve el nivel de costo medio por aviso de cada código, la ubicación técnica de cada equipo,
    el número de avisos y el costo de cada equipo. Acepta un libro de varias hojas: usa la primera que tenga las columnas de costos."""
    faltan = COLUMNAS_COSTOS
    for df in pd.read_excel(fuente, sheet_name=None, dtype={"Codigo_Equipo": str, "Codigo_Aviso": str}).values():
        df.columns = [str(c).strip() for c in df.columns]
        f = [c for c in COLUMNAS_COSTOS if c not in df.columns]
        if len(f) < len(faltan):
            faltan = f
        if not f:
            break
    else:
        raise ValueError(f"faltan las columnas {', '.join(faltan)}")
    limpio = lambda c: df[c].astype("string").str.strip().str.replace(r"\.0$", "", regex=True).replace("", pd.NA)
    t = pd.DataFrame({"equipo": limpio("Codigo_Equipo"), "aviso": limpio("Codigo_Aviso"), "ubicacion": pd.NA,
                      "valor": pd.to_numeric(df["Importe moneda sociedad"], errors="coerce")})
    if "Codigo_Ubicacion_tecnica" in df:
        t["ubicacion"] = limpio("Codigo_Ubicacion_tecnica")
    t["aviso"] = t["aviso"].fillna(pd.Series([f"fila {i}" for i in t.index], index=t.index))     # sin número: aviso propio
    t = t[t["valor"].notna() & (t["equipo"].notna() | t["ubicacion"].notna())]             # deja fuera filas de totales
    if t.empty:
        raise ValueError("ninguna fila tiene a la vez código de equipo e importe")
    medio = pd.concat([t.dropna(subset=[c]).groupby([c, "aviso"])["valor"].sum().groupby(level=0).mean() for c in ("equipo", "ubicacion")])
    alto, bajo = UMBRALES_COSTO
    niveles = pd.DataFrame({"codigo": medio.index.astype(str), "nivel": np.select([medio >= alto, medio >= bajo], ["Alto", "Medio"], "Bajo")})
    lugar = t.dropna(subset=["equipo", "ubicacion"]).drop_duplicates("equipo")
    lugar = pd.DataFrame({"tipo": "equipo", "clave": lugar["equipo"].astype(str), "ubicacion": lugar["ubicacion"].astype(str)})
    por_aviso = t.dropna(subset=["equipo"]).groupby(["equipo", "aviso"])["valor"].sum().groupby(level=0).agg(["size", "sum"]).reset_index()
    por_aviso.columns = ["codigo", "Avisos con costo", "Costo total"]
    por_aviso["codigo"] = por_aviso["codigo"].astype(str)
    return niveles.drop_duplicates("codigo"), lugar, t["aviso"].nunique(), por_aviso


def _nombre_ubicacion(texto: str) -> str:
    return re.sub(r"\s+", " ", _sin_tildes(str(texto)).upper()).strip()


def ubicacion_de(codigo, nombre, proceso: str, ubicaciones: pd.DataFrame) -> str | None:
    """Ubicación técnica SAP de un equipo: por su código o, si no trae, por el nombre de la ubicación escrito en el aviso."""
    codigo = "" if pd.isna(codigo) else str(codigo)
    if f"-{proceso}" in codigo:
        return codigo
    r = ubicaciones[(ubicaciones["tipo"] == "equipo") & (ubicaciones["clave"] == codigo)]["ubicacion"]
    if r.empty and pd.notna(nombre):
        r = ubicaciones[(ubicaciones["tipo"] == "nombre") & (ubicaciones["clave"] == _nombre_ubicacion(nombre))]["ubicacion"]
    r = [x.split("-") for x in r if x.split("-")[2:3] == [proceso]]
    if not r:
        return None
    comun = []                                  # si el nombre se repite en varias ubicaciones, la parte que comparten
    for partes in zip(*r):
        if len(set(partes)) > 1:
            break
        comun.append(partes[0])
    return "-".join(comun)


def niveles_ubicacion(ubicacion: str | None, proceso: str, matriz: pd.DataFrame) -> tuple[str, str, str, str]:
    """S, Q y W más frecuentes entre los equipos evaluados de la ubicación más cercana. Devuelve también de dónde salen."""
    nodo = ubicacion.split("-") if ubicacion else []
    while len(nodo) > 3:
        clave = "-".join(nodo)
        filas = matriz[(matriz["ubicacion"] == clave) | matriz["ubicacion"].str.startswith(clave + "-")]
        if len(filas):
            origen = "Ubicación"
            break
        nodo.pop()
    else:
        filas, origen = matriz[matriz["ubicacion"].str.split("-").str[2] == proceso], "Línea"
    if filas.empty:
        return "", "", "", ""
    orden = {"Alto": 0, "Medio": 1, "Bajo": 2}      # en un empate, el nivel más exigente
    moda = [min(filas[c].mode(), key=orden.get) for c in ("S", "Q", "W")]
    return (*moda, origen)


def clasificar_abc(df: pd.DataFrame, corte: pd.Timestamp, matriz: pd.DataFrame, ubicaciones: pd.DataFrame,
                   costos: pd.DataFrame) -> pd.DataFrame:
    """Clase ABC de cada equipo. D, F y M salen de los avisos de los últimos 12 meses (M, también del costo por aviso). S, Q y W, de la matriz; si el equipo no
    está en ella, de los equipos evaluados en su ubicación técnica y, si no se conoce, de su línea. `Origen` dice cuál se usó."""
    t = df.groupby(["Proceso", "equipo"])["Ubicacion_tecnica"].agg(lambda x: x.mode().iat[0] if x.notna().any() else None).reset_index()
    t["codigo"] = t["equipo"].str.extract(r"\[([^\]]*)\]\s*$")[0].str.strip()
    u = df[(corte - df["inicio"]) <= pd.Timedelta(days=365)]
    g = u.assign(h=u["duracion_h"].clip(lower=0).fillna(0)).groupby(["Proceso", "equipo"])["h"].agg(["size", "sum"]).reset_index()
    t = t.merge(g, on=["Proceso", "equipo"], how="left").fillna({"size": 0, "sum": 0.0})
    valores = {"D": t["sum"], "F": t["size"], "M": t["sum"] / t["size"].clip(lower=1)}
    for c, v in valores.items():
        alto, medio = UMBRALES_ABC[c]
        t[c] = np.select([v >= alto - 1e-9, v >= medio - 1e-9], ["Alto", "Medio"], "Bajo")
    costo = t["codigo"].map(costos.set_index("codigo")["nivel"])       # M toma el nivel mayor entre horas y costo
    t["M"] = np.select([(t["M"] == "Alto") | (costo == "Alto"), (t["M"] == "Medio") | (costo == "Medio")], ["Alto", "Medio"], "Bajo")
    t = t.merge(matriz.drop_duplicates("codigo")[["codigo", "S", "Q", "W"]], on="codigo", how="left")
    t["Origen"] = "Matriz"
    for i in t.index[t[["S", "Q", "W"]].isna().any(axis=1)]:
        f = t.loc[i]
        t.loc[i, ["S", "Q", "W", "Origen"]] = niveles_ubicacion(
            ubicacion_de(f["codigo"], f["Ubicacion_tecnica"], f["Proceso"], ubicaciones), f["Proceso"], matriz)
    r = [regla_abc(*n) if n[0] else ("Sin evaluar", "") for n in t[["S", "Q", "W", "D", "F", "M"]].itertuples(index=False)]
    t["Clase"], t["Regla"] = [a for a, _ in r], [b for _, b in r]
    return t.rename(columns={"equipo": "Equipo", "size": "Fallas ABC", "sum": "Horas ABC"})


# ── Prioridades: qué zona atender antes de que falle ───────────────────────

BANDAS_PROB = (0.25, 0.50)                  # media desde, alta desde
BANDAS_HORAS = UMBRALES_ABC["M"][::-1]      # horas por falla: media desde, alta desde (matriz ABC)
RACHAS = 0.6                                # las fallas de una zona llegan en rachas; valor ajustado con pronósticos de fechas pasadas


def zonas_generales(ubicaciones: pd.DataFrame) -> set[str]:
    """Nombres que en SAP son la línea completa: un aviso escrito así no dice en qué zona ocurrió."""
    t = ubicaciones[(ubicaciones["tipo"] == "nombre") & (ubicaciones["ubicacion"].str.count("-") == 2)]
    return set(t["clave"]) | {"SIN UBICACION", "ZONA", "NO TOCAR"}


def prob_zona(esperadas):
    """Probabilidad de al menos una falla, con conteos binomiales negativos (admiten rachas)."""
    return 1 - (1 + np.asarray(esperadas, dtype=float) / RACHAS) ** -RACHAS


def dias_hasta(fallas_dia: float, prob: float = BANDAS_PROB[0]) -> float:
    """Días en que la probabilidad acumulada de fallar llega a `prob`."""
    return RACHAS * ((1 - prob) ** (-1 / RACHAS) - 1) / max(fallas_dia, 1e-9)


def prioridades(df: pd.DataFrame, corte: pd.Timestamp, dias: int, inicios: dict, generales: set[str],
                criticos: frozenset = frozenset(), lista_completa: bool = True) -> pd.DataFrame:
    """Nivel de prioridad de cada zona según la probabilidad de fallar en `dias` y las horas que detiene cada falla.

    `criticos`: equipos con seguridad o calidad alta en la matriz ABC; si el equipo con más fallas de la zona es uno
    de ellos, la consecuencia es alta aunque la parada sea corta.
    """
    especifica = ~df["zona"].map({z: _nombre_ubicacion(z) in generales for z in df["zona"].unique()})
    if not especifica.any():
        return pd.DataFrame()
    t = riesgo_equipos(df.assign(equipo=df["zona"]), corte, dias, inicios, None, lista_completa).rename(columns={"Equipo": "Zona"})
    t = t[~t["Zona"].map(lambda z: _nombre_ubicacion(z) in generales)].copy()
    t["Prob. falla"] = prob_zona(t["Fallas esperadas"])
    t["Horas por falla"] = t["Horas esperadas"] / t["Fallas esperadas"]
    peso = 0.5 ** ((corte - df["inicio"]) / pd.Timedelta(days=VIDA_MEDIA_EQUIPO))
    lider = df.assign(w=peso)[especifica].groupby(["Proceso", "zona", "equipo"])["w"].sum().reset_index().sort_values("w").drop_duplicates(["Proceso", "zona"], keep="last")
    t = t.merge(lider.rename(columns={"zona": "Zona", "equipo": "Equipo líder"}).drop(columns="w"), on=["Proceso", "Zona"], how="left")
    t["Crítico"] = [(p, e) in criticos for p, e in zip(t["Proceso"], t["Equipo líder"])]
    p, h = np.digitize(t["Prob. falla"], BANDAS_PROB), np.where(t["Crítico"], 2, np.digitize(t["Horas por falla"], BANDAS_HORAS))
    t["Nivel"] = np.select([p + h >= 3, p + h == 2], [1, 2], 3)
    return t.sort_values(["Nivel", "Horas esperadas"], ascending=[True, False], ignore_index=True)


def validar_prioridades(df: pd.DataFrame, corte: pd.Timestamp, dias: int, inicios: dict, generales: set[str],
                        criticos: frozenset = frozenset(), cortes: int = 8, lista_completa: bool = True) -> pd.DataFrame:
    """Repite la priorización en fechas de los dos últimos años, con los datos de entonces, y mide qué pasó después."""
    filas = []
    for c in pd.date_range(corte - pd.Timedelta(days=720), corte - pd.Timedelta(days=dias), periods=cortes):
        antes, luego = df[df["inicio"] <= c], df[(df["inicio"] > c) & (df["inicio"] <= c + pd.Timedelta(days=dias))]
        antes = antes[antes["Proceso"].isin([p for p, i in inicios.items() if (c - i).days >= 365])]
        luego = luego[luego["Proceso"].isin(antes["Proceso"].unique())]
        if len(antes) < 20 or luego.empty:
            continue
        t = prioridades(antes, c, dias, inicios, generales, criticos, lista_completa)
        if t.empty:
            continue
        r = luego.assign(h=luego["duracion_h"].clip(lower=0).fillna(0)).groupby(["Proceso", "zona"])["h"].agg(["size", "sum"])
        r = r.reindex(pd.MultiIndex.from_frame(t[["Proceso", "Zona"]])).fillna(0)
        filas.append(pd.DataFrame({"corte": c, "nivel": t["Nivel"], "fallas": r["size"].to_numpy(), "horas": r["sum"].to_numpy(),
                                   "total_f": len(luego), "total_h": luego["duracion_h"].clip(lower=0).sum()}))
    if not filas:
        return pd.DataFrame()
    t = pd.concat(filas)
    tot = t.drop_duplicates("corte")[["total_f", "total_h"]].sum()
    g = t.groupby("nivel").agg(zonas=("fallas", "size"), fallaron=("fallas", lambda x: (x > 0).mean()), f=("fallas", "sum"), h=("horas", "sum"))
    g = g.reindex([1, 2, 3])
    return pd.DataFrame({"Zonas": g["zonas"].fillna(0) / len(filas), "Fallaron": g["fallaron"], "Fallas": g["f"].fillna(0) / tot["total_f"],
                         "Horas": g["h"].fillna(0) / max(tot["total_h"], 1e-9), "Fechas": len(filas)})


def evidencia_zona(df: pd.DataFrame, corte: pd.Timestamp, proceso: str, zona: str) -> dict:
    """Lo que dicen los avisos de una zona, para armar su plan: equipos, tipos, causas, repeticiones y tendencia."""
    z = df[(df["Proceso"] == proceso) & (df["zona"] == zona)].sort_values("inicio")
    edad = (corte - z["inicio"]) / pd.Timedelta(days=1)
    rec = z[edad <= 730] if (edad <= 730).sum() >= 3 else z
    con_codigo = rec[~rec["equipo"].str.endswith("[No]")]
    peso = 0.5 ** ((corte - con_codigo["inicio"]) / pd.Timedelta(days=VIDA_MEDIA_EQUIPO))
    causa = rec.loc[~rec["detalle_causa"].isin(["SIN DETALLE", "NO APLICA"]), "detalle_causa"].value_counts()
    # Una falla «se repite» si en la misma zona hay otra del mismo tipo antes de 30 días.
    ano = z[edad <= 365]
    sig = z.groupby("causa")["inicio"].shift(-1) - z["inicio"]
    maduras = ano.index[(corte - ano["inicio"]) >= pd.Timedelta(days=30)]
    return {
        "equipos": (con_codigo.assign(w=peso).groupby("equipo")["w"].sum() / max(peso.sum(), 1e-9)).sort_values(ascending=False),
        "tipos": rec["causa"].value_counts(normalize=True), "causa": causa, "n_rec": len(rec), "meses": 24 if len(rec) < len(z) or edad.max() <= 730 else None,
        "n12": len(ano), "h12": float(ano["duracion_h"].clip(lower=0).sum()),
        "repiten": int((sig.loc[maduras] <= pd.Timedelta(days=30)).sum()), "maduras": len(maduras),
        "n90": int((edad <= 90).sum()), "previas": float(((edad > 90) & (edad <= 365)).sum() * 90 / 275), "ultima": z["inicio"].max(),
    }


# ── Fallas probables: el mayor detalle que sostienen los avisos ────────────

PLAZOS = (7, 15, 30, 90)
MIN_CASOS_DETALLE = 30      # fallas de prueba mínimas para mostrar equipo o causa
MIN_AVISOS_DETALLE = 5      # avisos previos mínimos de la combinación para nombrar su equipo y su causa


def _clave(df: pd.DataFrame, columnas: list[str]) -> pd.Series:
    clave = df[columnas[0]].astype(str)
    for c in columnas[1:]:
        clave = clave + "¦" + df[c].astype(str)
    return clave


def _tasas(clave: pd.Series, df: pd.DataFrame, corte: pd.Timestamp, inicios: dict, completa: bool) -> pd.DataFrame:
    """Fallas esperadas por día de cada clave dentro de su línea, con el mismo cálculo del riesgo por equipo."""
    partes = []
    for p, idx in df.groupby("Proceso", sort=False).groups.items():
        edad = ((corte - df.loc[idx, "inicio"]) / pd.Timedelta(days=1)).clip(lower=0).to_numpy(dtype=float)
        codigo, nombres = pd.factorize(clave.loc[idx])
        observado = max((corte - inicios[p]) / pd.Timedelta(days=1), 1.0)
        partes.append(pd.DataFrame({"Proceso": p, "clave": np.asarray(nombres, dtype=object), "tasa": _tasa_equipos(edad, codigo, len(nombres), observado, completa)}))
    return pd.concat(partes, ignore_index=True)


def con_zona(df: pd.DataFrame, generales: set[str]) -> pd.Series:
    """Avisos que indican una zona concreta y no toda la línea."""
    return ~df["zona"].map({z: _nombre_ubicacion(z) in generales for z in df["zona"].unique()}).astype(bool)


def fallas_probables(df: pd.DataFrame, corte: pd.Timestamp, inicios: dict, generales: set[str], completa: bool = True) -> pd.DataFrame:
    """Probabilidad de cada tipo de falla en cada zona para los plazos de `PLAZOS`, con los avisos que la respaldan."""
    ok = con_zona(df, generales)
    if not ok.any():
        return pd.DataFrame()
    t = _tasas(_clave(df, ["zona", "causa"]), df, corte, inicios, completa)
    edad = (corte - df["inicio"]) / pd.Timedelta(days=1)
    g = df[ok].assign(n12=(edad <= 365)[ok], h=df["duracion_h"].clip(lower=0)).groupby(["Proceso", "zona", "causa"]).agg(
        Avisos=("inicio", "size"), n12=("n12", "sum"), mediana=("h", "median"), ultima=("inicio", "max")).reset_index()
    g["clave"] = _clave(g, ["zona", "causa"])
    t = g.merge(t, on=["Proceso", "clave"]).rename(columns={"zona": "Zona", "causa": "Tipo", "n12": "Fallas 12 m", "mediana": "Horas típicas", "ultima": "Última"})
    for d in PLAZOS:
        t[f"P{d}"] = prob_zona(t["tasa"] * d)
    return t.sort_values(["tasa", "Avisos"], ascending=False, ignore_index=True).drop(columns="clave")


def _aciertos(df: pd.DataFrame, columnas: list[str], objetivo: str, desde: pd.Timestamp) -> np.ndarray:
    """Para cada falla desde `desde`: ¿lo más frecuente hasta ese momento era lo que ocurrió? Columnas: primero, entre tres."""
    salida, codigo = [], pd.factorize(df[objetivo])[0]
    dia = (df["inicio"].to_numpy(dtype="datetime64[s]").astype(np.int64)) / 86400.0
    prueba = (df["inicio"] > desde).to_numpy()
    for idx in df.reset_index(drop=True).groupby(["Proceso", *columnas], sort=False).indices.values():
        if not prueba[idx].any():
            continue
        cod, _ = pd.factorize(codigo[idx])
        peso, antes = np.zeros(cod.max() + 1), dia[idx[0]]
        for n, (i, c) in enumerate(zip(idx, cod)):
            peso *= 0.5 ** ((dia[i] - antes) / VIDA_MEDIA_EQUIPO)
            antes = dia[i]
            if prueba[i] and n >= MIN_AVISOS_DETALLE:
                mejores = np.argsort(-peso, kind="stable")[:3]
                mejores = mejores[peso[mejores] > 0]
                salida.append((i, c == mejores[0], c in mejores))
            peso[c] += 1
    return np.array(salida, dtype=float).reshape(-1, 3)


def validar_detalle(df: pd.DataFrame, corte: pd.Timestamp, dias: int, inicios: dict, generales: set[str], completa: bool = True, cortes: int = 12) -> dict:
    """Prueba con fechas pasadas de cada nivel de detalle, usando en cada una solo los avisos anteriores.

    `bandas`: probabilidad anunciada y fallas ocurridas de zona + tipo. `niveles`: de la cuarta parte más probable (hasta 20
    combinaciones), cuántas fallaron, frente a elegir al azar. `aciertos`: con cuánta frecuencia se anticipa equipo, causa y síntoma de una falla.
    """
    ok, sin_codigo = con_zona(df, generales), df["equipo"].str.endswith("[No]")
    definicion = {"Zona": (["zona"], ok), "Zona y tipo de falla": (["zona", "causa"], ok), "Equipo": (["equipo"], ~sin_codigo),
                  "Equipo y tipo de falla": (["equipo", "causa"], ~sin_codigo), "Equipo, tipo y síntoma": (["equipo", "causa", "sintoma"], ~sin_codigo)}
    claves = {n: (_clave(df, c), m) for n, (c, m) in definicion.items()}
    puntos, niveles = [], {n: [] for n in claves}
    for c in pd.date_range(corte - pd.Timedelta(days=720), corte - pd.Timedelta(days=dias), periods=cortes):
        activas = df["Proceso"].map(lambda p: (c - inicios[p]).days >= 365)
        antes, luego = activas & (df["inicio"] <= c), activas & (df["inicio"] > c) & (df["inicio"] <= c + pd.Timedelta(days=dias))
        if antes.sum() < 20:
            continue
        for n, (clave, valida) in claves.items():
            t = _tasas(clave[antes], df[antes], c, inicios, completa)
            t = t[pd.MultiIndex.from_frame(t[["Proceso", "clave"]]).isin(pd.MultiIndex.from_arrays([df["Proceso"][antes & valida], clave[antes & valida]]))]
            if t.empty:
                continue
            fallo = pd.MultiIndex.from_frame(t[["Proceso", "clave"]]).isin(pd.MultiIndex.from_arrays([df["Proceso"][luego], clave[luego]]))
            orden = np.argsort(-t["tasa"].to_numpy(), kind="stable")[:max(1, min(20, len(t) // 4))]
            niveles[n].append((fallo[orden].mean(), fallo.mean(), len(t), len(orden)))
            if n == "Zona y tipo de falla":
                puntos.append(pd.DataFrame({"p": prob_zona(t["tasa"].to_numpy() * dias), "fallo": fallo}))
    if not puntos:
        return {}
    b = pd.concat(puntos)
    b = b.groupby(pd.cut(b["p"], [0, .05, .10, .25, .50, 1.0], labels=["Hasta 5 %", "5 a 10 %", "10 a 25 %", "25 a 50 %", "Más de 50 %"]), observed=True).agg(
        casos=("fallo", "size"), anunciada=("p", "mean"), ocurrio=("fallo", "mean"))
    zona, desde, aciertos = df[ok], corte - pd.Timedelta(days=730), {}
    for nombre, obj, base in (("equipo", "equipo", zona[~zona["equipo"].str.endswith("[No]")]), ("causa", "detalle_causa", zona), ("sintoma", "sintoma", zona)):
        base = base.sort_values("inicio", kind="stable")
        fino, linea = _aciertos(base, ["zona", "causa"], obj, desde), _aciertos(base, [], obj, desde)
        linea = linea[np.isin(linea[:, 0], fino[:, 0])]                          # la comparación usa las mismas fallas
        aciertos[nombre] = {"n": len(fino), "primero": float(fino[:, 1].mean()) if len(fino) else 0.0, "tres": float(fino[:, 2].mean()) if len(fino) else 0.0,
                            "linea": float(linea[:, 1].mean()) if len(linea) else 0.0, "linea3": float(linea[:, 2].mean()) if len(linea) else 0.0}
        a = aciertos[nombre]                                                     # se muestra solo si supera con holgura a mirar la línea completa
        dif = a["primero"] - a["linea"]
        a["sirve"] = a["n"] >= MIN_CASOS_DETALLE and dif > 2 * np.sqrt((a["primero"] * (1 - a["primero"]) + a["linea"] * (1 - a["linea"])) / a["n"])
    niveles = pd.DataFrame([{"Nivel": n, "Mejores": np.mean([x[0] for x in v]), "Al azar": np.mean([x[1] for x in v]), "Combinaciones": np.mean([x[2] for x in v]), "Elegidas": round(np.mean([x[3] for x in v]))}
                            for n, v in niveles.items() if v])
    return {"bandas": b, "niveles": niveles, "aciertos": aciertos, "fechas": len(puntos)}


def detalle_probable(df: pd.DataFrame, corte: pd.Timestamp, proceso: str, zona: str, causa: str) -> dict:
    """Equipos y causas de una combinación, con el peso de cada uno según sus avisos (los recientes cuentan más)."""
    a = df[(df["Proceso"] == proceso) & (df["zona"] == zona) & (df["causa"] == causa)]
    a = a.assign(w=0.5 ** ((corte - a["inicio"]) / pd.Timedelta(days=VIDA_MEDIA_EQUIPO)), n=1)
    def reparto(col, x):
        g = x.groupby(col)[["w", "n"]].sum().sort_values("w", ascending=False)
        return g.assign(peso=g["w"] / g["w"].sum())
    return {"avisos": a.sort_values("inicio", ascending=False), "equipos": reparto("equipo", a[~a["equipo"].str.endswith("[No]")]), "causas": reparto("detalle_causa", a)}


def repeticiones(df: pd.DataFrame, corte: pd.Timestamp, dias: int = 30) -> pd.DataFrame:
    """Por equipo: fallas de los últimos 12 meses que ocurrieron antes de `dias` de la anterior del mismo equipo."""
    d = df.sort_values("inicio")
    previa = d["inicio"] - d.groupby(["Proceso", "equipo"])["inicio"].shift()
    d = d.assign(rep=(previa <= pd.Timedelta(days=dias)) & ((corte - d["inicio"]) <= pd.Timedelta(days=365)))
    return d.groupby(["Proceso", "equipo"])["rep"].sum().rename("Repetidas").reset_index().rename(columns={"equipo": "Equipo"})


def cambios_equipos(df: pd.DataFrame, corte: pd.Timestamp, meses: int = 12, minimo: int = 5,
                    inicio_obs: pd.Timestamp | None = None) -> pd.DataFrame:
    """Equipos cuya cantidad de fallas cambió entre los últimos `meses` y los `meses` anteriores.

    Para que una ráfaga del mismo día no cuente como cambio, se comparan días con falla. El valor p es el de la
    prueba binomial exacta (dos períodos iguales) y se corrige por revisar muchos equipos a la vez (Benjamini-Hochberg).
    """
    medio, inicio = corte - pd.DateOffset(months=meses), corte - pd.DateOffset(months=2 * meses)
    u = df[df["inicio"] > inicio]
    if u.empty or (inicio_obs is not None and inicio_obs > inicio + pd.Timedelta(days=20)):
        return pd.DataFrame()
    reciente = u["inicio"] > medio
    t = pd.DataFrame({
        "Antes": u[~reciente].groupby("equipo").size(), "Ahora": u[reciente].groupby("equipo").size(),
        "d0": u[~reciente].groupby("equipo")["inicio"].agg(lambda x: x.dt.normalize().nunique()),
        "d1": u[reciente].groupby("equipo")["inicio"].agg(lambda x: x.dt.normalize().nunique()),
        "Horas antes": u[~reciente].groupby("equipo")["duracion_h"].sum(),
        "Horas ahora": u[reciente].groupby("equipo")["duracion_h"].sum(),
    }).fillna(0)
    t = t[t["d0"] + t["d1"] >= minimo]
    if t.empty:
        return pd.DataFrame()
    w1, w0 = (corte - medio).days, (medio - inicio).days
    p = np.array([stats.binomtest(int(b), int(a + b), w1 / (w1 + w0)).pvalue for a, b in zip(t["d0"], t["d1"])])
    orden = np.argsort(p)
    q = np.empty(len(p))
    q[orden] = np.minimum.accumulate((p[orden] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    t["Cambio"] = t["Ahora"] - t["Antes"]
    t["Señal"] = np.where(q < 0.10, "Clara", np.where(p < 0.10, "Por confirmar", "Variación normal"))
    t[["Antes", "Ahora", "Cambio"]] = t[["Antes", "Ahora", "Cambio"]].astype(int)
    t.index.name = "Equipo"
    return t.drop(columns=["d0", "d1"]).reset_index().sort_values("Cambio", ascending=False, ignore_index=True)


def movil_12m(mensual: pd.DataFrame) -> pd.DataFrame:
    """Fallas y horas acumuladas en ventanas móviles de 12 meses completos."""
    return mensual.loc[~mensual["parcial"], ["fallas", "horas"]].rolling(12).sum().dropna()


def escenarios_12m(mensual: pd.DataFrame, matriz: np.ndarray, col: str) -> np.ndarray:
    """Acumulado móvil de 12 meses de cada escenario, uniendo los últimos meses reales con los simulados."""
    real = mensual.loc[~mensual["parcial"], col]
    previos = np.tile(real.tail(11).to_numpy(dtype=float), (len(matriz), 1))
    acum = np.cumsum(np.hstack([np.zeros((len(matriz), 1)), previos, matriz]), axis=1)
    return acum[:, 12:] - acum[:, :-12]


def evolucion_12m(mensual: pd.DataFrame, matriz: np.ndarray, col: str, percentiles: tuple = (10, 25, 75, 90)
                  ) -> tuple[pd.Series, np.ndarray, dict[int, np.ndarray]]:
    """Acumulado móvil de 12 meses: serie real y, para cada mes simulado, su promedio y sus percentiles."""
    futuro = escenarios_12m(mensual, matriz, col)
    return (movil_12m(mensual)[col], futuro.mean(0), dict(zip(percentiles, np.percentile(futuro, percentiles, axis=0))))
