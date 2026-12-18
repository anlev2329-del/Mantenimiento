"""Motor de pronóstico de fallas por simulación Monte Carlo."""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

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


def cargar_fallas(fuente) -> pd.DataFrame:
    df = pd.read_excel(fuente)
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

    vacia = pd.Series(pd.NA, index=df.index, dtype="string")
    col = lambda nombre: _texto(df[nombre]) if nombre in df else vacia
    codigo = col("Codigo_Activo").fillna("s/c")
    nombre = col("Equipo").fillna(col("Ubicacion_tecnica")).fillna("Activo " + codigo)
    df["equipo"] = nombre.str.upper() + " [" + codigo + "]"
    df["causa"] = (
        col("Grupo_catalogo_causa").fillna("SIN CAUSA")
        .str.replace("CAUSAS ", "", regex=False)
        .str.replace(" ACESCO", "", regex=False)
        .str.strip()
    )
    df["sintoma"] = col("Sintoma_averia").fillna("SIN SÍNTOMA").str.upper()
    df["detalle_causa"] = col("Descripcion_causa").fillna("SIN DETALLE").str.upper()
    return df.sort_values("inicio").reset_index(drop=True)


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
    modelo_parada: str = "lognormal"
    percentil_parada: float = 100.0   # 100 = usar todas las paradas registradas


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
    return lambda n: np.minimum(rng.lognormal(np.log(escala), s, size=n), tope) * (rng.uniform(size=n) >= p_cero)


def _residual_parametrico(dist, edad: float, rng: np.random.Generator):
    """Tiempo hasta la próxima falla dado que ya pasaron `edad` días sin fallar."""
    f_edad = float(dist.cdf(edad))

    def muestrear(n: int) -> np.ndarray:
        with np.errstate(all="ignore"):
            x = dist.ppf(f_edad + rng.uniform(size=n) * (1 - f_edad)) - edad
        malos = ~np.isfinite(x) | (x < 0)
        x[malos] = dist.rvs(size=int(malos.sum()), random_state=rng)
        return x

    return muestrear


def _residual_empirico(tbf: np.ndarray, edad: float, rng: np.random.Generator):
    candidatos = tbf[tbf > edad] - edad
    if len(candidatos) == 0:
        return lambda n: rng.choice(tbf, size=n)
    return lambda n: rng.choice(candidatos, size=n)


def _renovacion(muestreo, primero, bordes: np.ndarray, n_sim: int, muestreo_parada):
    """Tiempos medidos desde el corte de datos; `primero` muestrea la vida residual."""
    n_meses = len(bordes) - 1
    horizonte = bordes[-1]
    media = float(np.mean(muestreo(20000)))
    bloque = int(np.ceil(horizonte / max(media, 1e-6) * 1.3)) + 10
    fallas = np.zeros((n_sim, n_meses), dtype=np.int64)
    horas = np.zeros((n_sim, n_meses))
    for a in range(0, n_sim, BLOQUE_SIM):
        n = min(BLOQUE_SIM, n_sim - a)
        tiempos = np.cumsum(np.hstack([primero(n)[:, None], muestreo((n, bloque - 1))]), axis=1)
        while tiempos[:, -1].min() < horizonte:
            extra = np.cumsum(muestreo((n, bloque)), axis=1) + tiempos[:, -1:]
            tiempos = np.hstack([tiempos, extra])
        idx = np.searchsorted(bordes, tiempos, side="right") - 1
        validos = (idx >= 0) & (idx < n_meses)
        celdas = np.nonzero(validos)[0] * n_meses + idx[validos]
        fallas[a:a + n] = np.bincount(celdas, minlength=n * n_meses).reshape(n, n_meses)
        horas[a:a + n] = np.bincount(celdas, weights=muestreo_parada(celdas.size), minlength=n * n_meses).reshape(n, n_meses)
    return fallas, horas


def _binomial_negativa(conteos: np.ndarray, n_sim: int, n_meses: int, rng: np.random.Generator) -> np.ndarray:
    m, v = conteos.mean(), conteos.var(ddof=1)
    forma = (n_sim, n_meses)
    if v > m > 0:
        lam = rng.gamma(m * m / (v - m), (v - m) / m, size=forma)
    else:
        lam = np.full(forma, m)
    return rng.poisson(lam)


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

    @property
    def mtbf_h(self) -> float:
        return float(self.tbf.mean() * 24)

    @property
    def mttr_h(self) -> float:
        """Horas de parada promedio por falla (incluye los avisos sin parada, con duración 0)."""
        return float(self.paradas.mean())

    @property
    def disponibilidad(self) -> float:
        """Fracción del tiempo calendario (24 h × 365 d) sin parada por fallas registradas.

        El MTBF se mide de inicio a inicio de avería, así que ya incluye la reparación: 1 − MTTR / MTBF.
        """
        return max(0.0, 1 - self.mttr_h / self.mtbf_h) if self.mtbf_h > 0 else float("nan")

    @property
    def ultimos_12(self) -> tuple[int, float]:
        completos = self.mensual[~self.mensual["parcial"]].tail(12)
        return int(completos["fallas"].sum()), float(completos["horas"].sum())

    @property
    def weibull(self) -> Ajuste | None:
        return next((a for a in self.ajustes if a.nombre == "Weibull"), None)


def analizar_unidad(df: pd.DataFrame, corte: pd.Timestamp, cfg: ConfigSim) -> Analisis:
    if len(df) < 6:
        raise ValueError("Se necesitan al menos 6 fallas en la selección para pronosticar. Amplíe los filtros.")
    tbf = tiempos_entre_fallas(df["inicio"])
    dur = df["duracion_h"].to_numpy(dtype=float)
    dur = dur[np.isfinite(dur) & (dur >= 0)]
    if not (dur > 0).any():
        raise ValueError("La selección no tiene duraciones de parada válidas.")
    paradas = dur if cfg.percentil_parada >= 100 else dur[dur <= np.percentile(dur[dur > 0], cfg.percentil_parada)]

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

    if cfg.metodo == "binomial_negativa":
        conteos = mensual.loc[~mensual["parcial"], "fallas"].to_numpy(dtype=float)
        fallas = _binomial_negativa(conteos, cfg.n_sim, cfg.horizonte, rng)
        if parcial:
            restante = (meses[1] - corte) / (meses[1] - meses[0])
            fallas[:, 0] = rng.binomial(fallas[:, 0], restante)
        celdas = np.repeat(np.arange(fallas.size), fallas.ravel())
        horas = np.bincount(celdas, weights=muestreo_parada(celdas.size), minlength=fallas.size).reshape(fallas.shape)
    else:
        edad = max((corte - df["inicio"].max()) / pd.Timedelta(days=1), 0.0)
        if cfg.metodo == "bootstrap":
            muestreo = lambda size: rng.choice(tbf, size=size)
            primero = _residual_empirico(tbf, edad, rng)
        else:
            dist = ajuste.dist
            muestreo = lambda size: dist.rvs(size=size, random_state=rng)
            primero = _residual_parametrico(dist, edad, rng)
        bordes = ((meses - corte) / pd.Timedelta(days=1)).to_numpy(dtype=float)
        fallas, horas = _renovacion(muestreo, primero, bordes, cfg.n_sim, muestreo_parada)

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
    )


def backtest(df: pd.DataFrame, corte: pd.Timestamp, cfg: ConfigSim, meses: int = 12) -> pd.DataFrame:
    """Pronostica los últimos `meses` completos usando solo la historia previa y los compara con lo real."""
    real = serie_mensual(df, corte)
    real = real[~real["parcial"]].tail(meses)
    if len(real) < meses:
        raise ValueError("No hay suficientes meses completos para la validación retrospectiva.")
    inicio_prueba = real.index[0]
    entrenamiento = df[df["inicio"] < inicio_prueba]
    corte_ent = inicio_prueba - pd.Timedelta(seconds=1)
    a = analizar_unidad(entrenamiento, corte_ent, ConfigSim(**{**cfg.__dict__, "horizonte": meses}))
    f = a.sim.fallas
    return pd.DataFrame({
        "real": real["fallas"].to_numpy(),
        "p10": np.percentile(f, 10, axis=0),
        "p50": np.percentile(f, 50, axis=0),
        "p90": np.percentile(f, 90, axis=0),
        "media": f.mean(axis=0),
    }, index=real.index)


def _fallas_esperadas_weibull(c: float, eta: float, edad: float, ventana: float, rng: np.random.Generator,
                              n: int = 4000, max_pasos: int = 500) -> float:
    """Número esperado de fallas en la ventana para un proceso de renovación Weibull que lleva `edad` días sin fallar."""
    u = rng.uniform(size=n)
    t = eta * ((edad / eta) ** c - np.log(u)) ** (1 / c) - edad      # vida residual
    cuenta = np.zeros(n)
    vivos = t <= ventana
    for _ in range(max_pasos):
        if not vivos.any():
            break
        cuenta += vivos
        t = np.where(vivos, t + eta * rng.weibull(c, size=n), t)
        vivos = vivos & (t <= ventana)
    return float(cuenta.mean())


def riesgo_equipos(df: pd.DataFrame, fecha_ref: pd.Timestamp, ventana_dias: int,
                   desde: pd.Timestamp | None = None, min_weibull: int = 6, tope_parada_h: float | None = None,
                   semilla: int = 42) -> pd.DataFrame:
    """Riesgo de cada equipo en la ventana, dado el tiempo que lleva sin fallar.

    Prob. falla: probabilidad de al menos una falla. Fallas esperadas: número medio de fallas en la ventana.
    Horas esperadas: fallas esperadas × horas de parada promedio por falla del equipo.
    """
    desde = df["inicio"].min() if desde is None else desde
    rng = np.random.default_rng(semilla)
    filas = []
    for equipo, g in df.groupby("equipo", sort=False):
        n = len(g)
        ultima, primera = g["inicio"].max(), g["inicio"].min()
        t = max((fecha_ref - ultima) / pd.Timedelta(days=1), 0.0)
        tbf = tiempos_entre_fallas(g["inicio"]) if n > 1 else np.array([])
        modelo, prob, esperadas = None, None, None
        if len(tbf) >= min_weibull:
            with np.errstate(all="ignore"):
                c, _, eta = stats.weibull_min.fit(tbf, floc=0)
            if np.isfinite(c) and 0.2 <= c <= 10:
                r_t = stats.weibull_min.sf(t, c, scale=eta)
                prob = 1.0 if r_t < 1e-12 else 1 - stats.weibull_min.sf(t + ventana_dias, c, scale=eta) / r_t
                esperadas = _fallas_esperadas_weibull(c, eta, t, ventana_dias, rng)
                modelo = f"Weibull β={c:.2f}"
        if prob is None:
            periodo = max((fecha_ref - min(desde, primera)) / pd.Timedelta(days=1), ventana_dias)
            tasa = n / periodo
            prob = 1 - np.exp(-tasa * ventana_dias)
            esperadas = tasa * ventana_dias
            modelo = "Exponencial"
        dur = g["duracion_h"].clip(lower=0).dropna()
        if tope_parada_h is not None:
            dur = dur[dur <= tope_parada_h]
        mttr = float(dur.mean()) if len(dur) else 0.0
        filas.append({
            "Equipo": equipo,
            "Proceso": ", ".join(sorted(g["Proceso"].unique())),
            "Fallas": n,
            "MTBF (d)": float(tbf.mean()) if len(tbf) else np.nan,
            "MTTR (h)": mttr,
            "Horas parada": float(g["duracion_h"].clip(lower=0).sum()),
            "Última falla": ultima,
            "Días sin falla": t,
            "Modelo": modelo,
            "Prob. falla": float(prob),
            "Fallas esperadas": float(esperadas),
            "Horas esperadas": float(esperadas) * mttr,
            "Causa principal": g["causa"].mode().iat[0],
        })
    out = pd.DataFrame(filas)
    if out.empty:
        return out
    return out.sort_values(["Horas esperadas", "Prob. falla"], ascending=False).reset_index(drop=True)
