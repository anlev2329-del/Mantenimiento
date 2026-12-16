"""
Pronóstico de Fallas por Proceso - Simulación Monte Carlo
==========================================================
Ajusta distribución Weibull al Tiempo Entre Fallas (TBF) por proceso/línea,
ejecuta N simulaciones Monte Carlo y genera reportes con bandas de confianza.
"""

import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import matplotlib.ticker as mticker
import warnings
warnings.filterwarnings('ignore')

# ── Configuración ──────────────────────────────────────────────────────────
ARCHIVO_DATOS = Path(__file__).parent / "Datos_Pronostico_Fallas.xlsx"
CARPETA_SALIDA = Path(__file__).parent / "resultados_montecarlo"
N_SIMULACIONES = 5000
HORIZONTE_MESES = 12
SEED = 42
INICIO_PRONOSTICO = "2027-01"

NOMBRES_PROCESO = {
    "LGC01": "Línea Galvanizado Continuo 01",
    "LGC02": "Línea Galvanizado Continuo 02",
    "LPC01": "Línea Pintura Continuo 01",
    "TUB02": "Tubería 02",
    "TUB03": "Tubería 03",
    "TUB04": "Tubería 04",
}

COLORES = {
    "p10": "#10b981",
    "p50": "#f59e0b",
    "p90": "#ef4444",
    "mean": "#2563eb",
    "hist": "#2563eb",
    "banda": "#2563eb",
    "causas": ["#2563eb", "#7c3aed", "#0891b2", "#059669", "#d97706", "#dc2626"],
}

MESES_ES = [
    "Ene", "Feb", "Mar", "Abr", "May", "Jun",
    "Jul", "Ago", "Sep", "Oct", "Nov", "Dic",
]


def cargar_datos(ruta: Path) -> pd.DataFrame:
    """Carga y limpia el archivo Excel de fallas."""
    df = pd.read_excel(ruta)
    df = df[
        df["Proceso"].notna()
        & ~df["Proceso"].astype(str).str.startswith("Total")
        & ~df["Proceso"].astype(str).str.startswith("Filtros")
    ].copy()
    df = df[df["Fecha_Inicio_averia"].notna()]
    df["Fecha_Inicio_averia"] = pd.to_datetime(df["Fecha_Inicio_averia"], errors="coerce")
    df["Duracion_de_parada (Horas)"] = pd.to_numeric(
        df["Duracion_de_parada (Horas)"], errors="coerce"
    )
    df = df[df["Fecha_Inicio_averia"].notna()]
    return df


def calcular_tbf(fechas: pd.Series) -> np.ndarray:
    """Calcula Tiempo Entre Fallas en días a partir de fechas ordenadas."""
    vals = fechas.sort_values().values
    tbf = np.diff(vals).astype("timedelta64[h]").astype(float) / 24.0
    return tbf[tbf > 0]


def ajustar_weibull(tbf: np.ndarray) -> dict:
    """Ajusta distribución Weibull y retorna parámetros + test KS."""
    c, loc, scale = stats.weibull_min.fit(tbf, floc=0)
    ks_stat, ks_pval = stats.kstest(tbf, "weibull_min", args=(c, loc, scale))
    return {
        "shape": c,
        "scale": scale,
        "ks_stat": ks_stat,
        "ks_pval": ks_pval,
    }


def ajustar_lognormal(duraciones: np.ndarray) -> dict:
    """Ajusta distribución Lognormal a las duraciones de parada."""
    dur = duraciones[duraciones > 0]
    cap = np.percentile(dur, 99)
    dur = dur[dur <= cap]
    s, loc, scale = stats.lognorm.fit(dur, floc=0)
    return {"s": s, "scale": scale, "data_cap": cap}


def simulacion_montecarlo(
    weib_shape: float,
    weib_scale: float,
    logn_s: float,
    logn_scale: float,
    n_sim: int,
    horizonte_meses: int,
    seed: int,
) -> dict:
    """Ejecuta simulación Monte Carlo y retorna matrices de resultados."""
    rng = np.random.default_rng(seed)
    sim_fallas = np.zeros((n_sim, horizonte_meses))
    sim_parada = np.zeros((n_sim, horizonte_meses))

    for s in range(n_sim):
        dia = 0.0
        for m in range(horizonte_meses):
            fin_mes = (m + 1) * 30.44
            count = 0
            total_dt = 0.0
            while dia < fin_mes:
                tbf_sample = rng.weibull(weib_shape) * weib_scale
                if tbf_sample <= 0:
                    tbf_sample = 0.1
                dia += tbf_sample
                if dia < fin_mes:
                    count += 1
                    dt_sample = rng.lognormal(
                        np.log(logn_scale), logn_s
                    )
                    total_dt += dt_sample
            sim_fallas[s, m] = count
            sim_parada[s, m] = total_dt
            dia = fin_mes

    percentiles = [10, 25, 50, 75, 90]
    result = {"raw_fallas": sim_fallas, "raw_parada": sim_parada}
    for p in percentiles:
        result[f"p{p}_fallas"] = np.percentile(sim_fallas, p, axis=0)
        result[f"p{p}_parada"] = np.percentile(sim_parada, p, axis=0)
    result["mean_fallas"] = np.mean(sim_fallas, axis=0)
    result["mean_parada"] = np.mean(sim_parada, axis=0)
    result["anual_fallas"] = np.sum(sim_fallas, axis=1)
    result["anual_parada"] = np.sum(sim_parada, axis=1)
    return result


def etiqueta_mes(ym: str) -> str:
    y, m = ym.split("-")
    return f"{MESES_ES[int(m)-1]} {y[2:]}"


def generar_meses_pronostico(inicio: str, n: int) -> list[str]:
    y, m = map(int, inicio.split("-"))
    meses = []
    for i in range(n):
        meses.append(f"{y}-{m:02d}")
        m += 1
        if m > 12:
            m = 1
            y += 1
    return meses


def interpretar_beta(beta: float) -> str:
    if beta < 1:
        return "Mortalidad infantil (tasa decreciente)"
    elif beta <= 1.05:
        return "Fallas aleatorias (tasa constante)"
    else:
        return "Desgaste progresivo (tasa creciente)"


# ── Gráficos ───────────────────────────────────────────────────────────────

def configurar_estilo():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linewidth": 0.5,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "figure.dpi": 150,
    })


def graficar_pronostico_fallas(ax, meses_label, sim_result):
    ax.fill_between(
        range(len(meses_label)),
        sim_result["p10_fallas"],
        sim_result["p90_fallas"],
        alpha=0.12, color=COLORES["banda"], label="Banda P10–P90",
    )
    ax.fill_between(
        range(len(meses_label)),
        sim_result["p25_fallas"],
        sim_result["p75_fallas"],
        alpha=0.2, color=COLORES["banda"], label="Banda P25–P75",
    )
    ax.plot(sim_result["p50_fallas"], color=COLORES["p50"], lw=2.2, marker="o",
            markersize=4, label="P50 (Mediana)", zorder=5)
    ax.plot(sim_result["p90_fallas"], color=COLORES["p90"], lw=1.2, ls="--",
            marker="s", markersize=3, label="P90")
    ax.plot(sim_result["p10_fallas"], color=COLORES["p10"], lw=1.2, ls="--",
            marker="^", markersize=3, label="P10")
    ax.set_xticks(range(len(meses_label)))
    ax.set_xticklabels(meses_label, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Fallas / mes")
    ax.set_title("Pronóstico de fallas mensuales")
    ax.legend(fontsize=7, loc="upper right")
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))


def graficar_pronostico_parada(ax, meses_label, sim_result):
    ax.fill_between(
        range(len(meses_label)),
        sim_result["p10_parada"],
        sim_result["p90_parada"],
        alpha=0.12, color=COLORES["p90"], label="Banda P10–P90",
    )
    ax.plot(sim_result["p50_parada"], color=COLORES["p50"], lw=2.2, marker="o",
            markersize=4, label="P50 (Mediana)", zorder=5)
    ax.plot(sim_result["p90_parada"], color=COLORES["p90"], lw=1.2, ls="--",
            marker="s", markersize=3, label="P90")
    ax.plot(sim_result["p10_parada"], color=COLORES["p10"], lw=1.2, ls="--",
            marker="^", markersize=3, label="P10")
    ax.set_xticks(range(len(meses_label)))
    ax.set_xticklabels(meses_label, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Horas de parada / mes")
    ax.set_title("Pronóstico de horas de parada")
    ax.legend(fontsize=7, loc="upper right")


def graficar_historico(ax, meses, fallas, titulo, color, ylabel):
    labels = [etiqueta_mes(m) for m in meses]
    n = len(labels)
    step = max(1, n // 20)
    ax.bar(range(n), fallas, color=color, alpha=0.5, edgecolor=color, linewidth=0.5, width=0.7)
    media = np.mean(fallas)
    ax.axhline(media, color=color, lw=1.5, ls=":", alpha=0.7, label=f"Media: {media:.1f}")
    ax.set_xticks(range(0, n, step))
    ax.set_xticklabels([labels[i] for i in range(0, n, step)], rotation=45, ha="right", fontsize=6)
    ax.set_ylabel(ylabel)
    ax.set_title(titulo)
    ax.legend(fontsize=7)


def graficar_causas(ax, causas: dict, titulo: str):
    items = list(causas.items())[:6]
    labels = [k.replace("CAUSAS ", "").replace(" ACESCO", "") for k, _ in items]
    vals = [v for _, v in items]
    colors = COLORES["causas"][: len(vals)]
    y_pos = range(len(vals) - 1, -1, -1)
    ax.barh(list(y_pos), vals, color=colors, height=0.6, edgecolor="white", linewidth=0.5)
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Cantidad")
    ax.set_title(titulo)
    for i, v in enumerate(vals):
        ax.text(v + max(vals) * 0.02, len(vals) - 1 - i, str(v), va="center", fontsize=7, fontweight="bold")


def graficar_distribucion_anual(ax, anual_data, titulo, xlabel):
    ax.hist(anual_data, bins=40, color=COLORES["mean"], alpha=0.4, edgecolor=COLORES["mean"], linewidth=0.5)
    media = np.mean(anual_data)
    p10 = np.percentile(anual_data, 10)
    p90 = np.percentile(anual_data, 90)
    ax.axvline(media, color=COLORES["mean"], lw=2, ls="-", label=f"Media: {media:.0f}")
    ax.axvline(p10, color=COLORES["p10"], lw=1.5, ls="--", label=f"P10: {p10:.0f}")
    ax.axvline(p90, color=COLORES["p90"], lw=1.5, ls="--", label=f"P90: {p90:.0f}")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Frecuencia (simulaciones)")
    ax.set_title(titulo)
    ax.legend(fontsize=7)


def generar_dashboard_proceso(
    proceso: str,
    df_proc: pd.DataFrame,
    weibull: dict,
    lognorm_params: dict,
    sim_result: dict,
    meses_forecast: list[str],
    carpeta: Path,
):
    configurar_estilo()
    fig = plt.figure(figsize=(18, 22))
    fig.suptitle(
        f"Pronóstico Monte Carlo de Fallas — {proceso} ({NOMBRES_PROCESO.get(proceso, proceso)})",
        fontsize=16, fontweight="bold", y=0.98,
    )

    # Info texto
    ax_info = fig.add_axes([0.05, 0.93, 0.9, 0.04])
    ax_info.axis("off")
    beta_txt = interpretar_beta(weibull["shape"])
    info = (
        f"Weibull β={weibull['shape']:.4f}  η={weibull['scale']:.2f} días  |  "
        f"Interpretación: {beta_txt}  |  "
        f"KS={weibull['ks_stat']:.4f}  |  "
        f"Simulaciones: {N_SIMULACIONES:,}  |  Horizonte: {HORIZONTE_MESES} meses"
    )
    ax_info.text(0.5, 0.5, info, ha="center", va="center", fontsize=9,
                 bbox=dict(boxstyle="round,pad=0.4", facecolor="#dbeafe", edgecolor="#2563eb", alpha=0.8))

    # KPI
    anual_f = sim_result["anual_fallas"]
    anual_p = sim_result["anual_parada"]
    tbf = calcular_tbf(df_proc["Fecha_Inicio_averia"])
    dur = df_proc["Duracion_de_parada (Horas)"].dropna().values
    dur = dur[dur > 0]

    ax_kpi = fig.add_axes([0.05, 0.885, 0.9, 0.035])
    ax_kpi.axis("off")
    kpis = [
        ("Fallas históricas", f"{len(df_proc)}"),
        ("TBF promedio", f"{tbf.mean():.1f} días"),
        ("TBF mediana", f"{np.median(tbf):.1f} días"),
        ("Pronóstico anual", f"{np.mean(anual_f):.0f} (P10:{np.percentile(anual_f,10):.0f} P90:{np.percentile(anual_f,90):.0f})"),
        ("Parada anual (hrs)", f"{np.mean(anual_p):.0f} (P10:{np.percentile(anual_p,10):.0f} P90:{np.percentile(anual_p,90):.0f})"),
        ("Parada prom/falla", f"{np.mean(dur):.1f} h"),
    ]
    for i, (label, val) in enumerate(kpis):
        x = i / len(kpis) + 0.01
        ax_kpi.text(x, 0.7, label, fontsize=7, color="#5a6070", transform=ax_kpi.transAxes)
        ax_kpi.text(x, 0.1, val, fontsize=9, fontweight="bold", transform=ax_kpi.transAxes)

    meses_label = [etiqueta_mes(m) for m in meses_forecast]
    hist = df_proc.copy()
    hist["YM"] = hist["Fecha_Inicio_averia"].dt.to_period("M").astype(str)
    hist_monthly = hist.groupby("YM").agg(
        fallas=("Codigo_Aviso", "count"),
        horas=("Duracion_de_parada (Horas)", "sum"),
    ).reset_index()

    # Pronóstico fallas
    ax1 = fig.add_subplot(4, 2, 1)
    graficar_pronostico_fallas(ax1, meses_label, sim_result)

    # Pronóstico parada
    ax2 = fig.add_subplot(4, 2, 2)
    graficar_pronostico_parada(ax2, meses_label, sim_result)

    # Histórico fallas
    ax3 = fig.add_subplot(4, 2, 3)
    graficar_historico(
        ax3, hist_monthly["YM"].tolist(), hist_monthly["fallas"].tolist(),
        "Fallas mensuales históricas", COLORES["hist"], "Fallas / mes"
    )

    # Histórico parada
    ax4 = fig.add_subplot(4, 2, 4)
    graficar_historico(
        ax4, hist_monthly["YM"].tolist(), hist_monthly["horas"].tolist(),
        "Horas de parada históricas", COLORES["p90"], "Horas / mes"
    )

    # Distribución anual fallas
    ax5 = fig.add_subplot(4, 2, 5)
    graficar_distribucion_anual(ax5, anual_f, "Distribución de fallas anuales (MC)", "Fallas totales año")

    # Distribución anual parada
    ax6 = fig.add_subplot(4, 2, 6)
    graficar_distribucion_anual(ax6, anual_p, "Distribución de horas parada anuales (MC)", "Horas totales año")

    # Causas
    causas = df_proc["Grupo_catalogo_causa"].value_counts().head(6).to_dict()
    ax7 = fig.add_subplot(4, 2, 7)
    graficar_causas(ax7, causas, "Principales grupos de causa")

    # Síntomas
    sintomas = df_proc["Sintoma_averia"].dropna().value_counts().head(8).to_dict()
    ax8 = fig.add_subplot(4, 2, 8)
    graficar_causas(ax8, sintomas, "Principales síntomas de avería")

    fig.subplots_adjust(top=0.88, bottom=0.04, hspace=0.45, wspace=0.3, left=0.07, right=0.97)
    ruta = carpeta / f"pronostico_{proceso}.png"
    fig.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return ruta


def generar_resumen_comparativo(resultados: dict, carpeta: Path) -> Path:
    """Genera gráfico comparativo de todos los procesos."""
    configurar_estilo()
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(
        "Resumen comparativo — Pronóstico Monte Carlo por proceso",
        fontsize=15, fontweight="bold",
    )

    procs = list(resultados.keys())
    x = range(len(procs))

    # Fallas anuales
    ax = axes[0, 0]
    means = [np.mean(resultados[p]["sim"]["anual_fallas"]) for p in procs]
    p10s = [np.percentile(resultados[p]["sim"]["anual_fallas"], 10) for p in procs]
    p90s = [np.percentile(resultados[p]["sim"]["anual_fallas"], 90) for p in procs]
    errs = [[m - lo for m, lo in zip(means, p10s)], [hi - m for m, hi in zip(means, p90s)]]
    bars = ax.bar(x, means, color=COLORES["causas"], edgecolor="white", linewidth=0.5, width=0.6)
    ax.errorbar(x, means, yerr=errs, fmt="none", ecolor="#333", capsize=5, capthick=1.5, zorder=10)
    ax.set_xticks(list(x))
    ax.set_xticklabels(procs, fontweight="bold")
    ax.set_ylabel("Fallas / año")
    ax.set_title("Pronóstico de fallas anuales (media ± P10/P90)")
    for bar, v in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2,
                f"{v:.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Parada anual
    ax = axes[0, 1]
    means = [np.mean(resultados[p]["sim"]["anual_parada"]) for p in procs]
    p10s = [np.percentile(resultados[p]["sim"]["anual_parada"], 10) for p in procs]
    p90s = [np.percentile(resultados[p]["sim"]["anual_parada"], 90) for p in procs]
    errs = [[m - lo for m, lo in zip(means, p10s)], [hi - m for m, hi in zip(means, p90s)]]
    bars = ax.bar(x, means, color=COLORES["causas"], edgecolor="white", linewidth=0.5, width=0.6)
    ax.errorbar(x, means, yerr=errs, fmt="none", ecolor="#333", capsize=5, capthick=1.5, zorder=10)
    ax.set_xticks(list(x))
    ax.set_xticklabels(procs, fontweight="bold")
    ax.set_ylabel("Horas / año")
    ax.set_title("Pronóstico de horas parada anuales (media ± P10/P90)")
    for bar, v in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                f"{v:.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # TBF comparativo
    ax = axes[1, 0]
    tbf_means = [resultados[p]["tbf_mean"] for p in procs]
    tbf_meds = [resultados[p]["tbf_median"] for p in procs]
    w = 0.3
    ax.bar([i - w/2 for i in x], tbf_means, w, color=COLORES["mean"], alpha=0.7, label="Media")
    ax.bar([i + w/2 for i in x], tbf_meds, w, color=COLORES["p50"], alpha=0.7, label="Mediana")
    ax.set_xticks(list(x))
    ax.set_xticklabels(procs, fontweight="bold")
    ax.set_ylabel("Días")
    ax.set_title("Tiempo Entre Fallas (TBF) por proceso")
    ax.legend(fontsize=8)

    # Weibull β
    ax = axes[1, 1]
    betas = [resultados[p]["weibull"]["shape"] for p in procs]
    bars = ax.bar(x, betas, color=COLORES["causas"], edgecolor="white", width=0.6)
    ax.axhline(1.0, color="#999", ls="--", lw=1, label="β=1 (aleatorio)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(procs, fontweight="bold")
    ax.set_ylabel("β (forma)")
    ax.set_title("Parámetro de forma Weibull por proceso")
    ax.legend(fontsize=8)
    for bar, v in zip(bars, betas):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{v:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    ruta = carpeta / "resumen_comparativo.png"
    fig.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return ruta


def generar_reporte_csv(resultados: dict, meses_forecast: list[str], carpeta: Path):
    """Genera CSV con pronósticos mensuales por proceso."""
    rows = []
    for proc, data in resultados.items():
        sim = data["sim"]
        for i, mes in enumerate(meses_forecast):
            rows.append({
                "Proceso": proc,
                "Mes": mes,
                "Fallas_P10": sim["p10_fallas"][i],
                "Fallas_P25": sim["p25_fallas"][i],
                "Fallas_P50": sim["p50_fallas"][i],
                "Fallas_Media": round(sim["mean_fallas"][i], 1),
                "Fallas_P75": sim["p75_fallas"][i],
                "Fallas_P90": sim["p90_fallas"][i],
                "Parada_hrs_P10": round(sim["p10_parada"][i], 1),
                "Parada_hrs_P50": round(sim["p50_parada"][i], 1),
                "Parada_hrs_Media": round(sim["mean_parada"][i], 1),
                "Parada_hrs_P90": round(sim["p90_parada"][i], 1),
            })

    df_out = pd.DataFrame(rows)
    ruta = carpeta / "pronostico_mensual.csv"
    df_out.to_csv(ruta, index=False, encoding="utf-8-sig")

    # Resumen anual
    rows_anual = []
    for proc, data in resultados.items():
        sim = data["sim"]
        af = sim["anual_fallas"]
        ap = sim["anual_parada"]
        rows_anual.append({
            "Proceso": proc,
            "Nombre": NOMBRES_PROCESO.get(proc, proc),
            "Fallas_hist_total": data["total_fallas"],
            "TBF_medio_dias": data["tbf_mean"],
            "TBF_mediana_dias": data["tbf_median"],
            "Weibull_beta": round(data["weibull"]["shape"], 4),
            "Weibull_eta_dias": round(data["weibull"]["scale"], 2),
            "Interpretacion_beta": interpretar_beta(data["weibull"]["shape"]),
            "Fallas_anual_media": round(np.mean(af)),
            "Fallas_anual_P10": round(np.percentile(af, 10)),
            "Fallas_anual_P90": round(np.percentile(af, 90)),
            "Parada_anual_hrs_media": round(np.mean(ap), 1),
            "Parada_anual_hrs_P10": round(np.percentile(ap, 10), 1),
            "Parada_anual_hrs_P90": round(np.percentile(ap, 90), 1),
        })

    df_anual = pd.DataFrame(rows_anual)
    ruta_anual = carpeta / "resumen_anual.csv"
    df_anual.to_csv(ruta_anual, index=False, encoding="utf-8-sig")

    return ruta, ruta_anual


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("  PRONÓSTICO DE FALLAS POR PROCESO — SIMULACIÓN MONTE CARLO")
    print("=" * 70)

    CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)

    print(f"\n  Cargando datos desde: {ARCHIVO_DATOS}")
    df = cargar_datos(ARCHIVO_DATOS)
    procesos = sorted(df["Proceso"].unique())
    print(f"  Registros válidos: {len(df):,}")
    print(f"  Procesos: {', '.join(procesos)}")
    print(f"  Simulaciones: {N_SIMULACIONES:,}")
    print(f"  Horizonte: {HORIZONTE_MESES} meses desde {INICIO_PRONOSTICO}")

    meses_forecast = generar_meses_pronostico(INICIO_PRONOSTICO, HORIZONTE_MESES)
    resultados = {}

    for proc in procesos:
        print(f"\n{'─' * 50}")
        print(f"  Proceso: {proc} — {NOMBRES_PROCESO.get(proc, '')}")
        print(f"{'─' * 50}")

        df_proc = df[df["Proceso"] == proc].copy()
        print(f"  Fallas registradas: {len(df_proc)}")

        # TBF
        tbf = calcular_tbf(df_proc["Fecha_Inicio_averia"])
        print(f"  TBF: media={tbf.mean():.2f} días, mediana={np.median(tbf):.2f} días, std={tbf.std():.2f}")

        # Weibull
        weibull = ajustar_weibull(tbf)
        print(f"  Weibull: β={weibull['shape']:.4f}, η={weibull['scale']:.2f} días")
        print(f"  → {interpretar_beta(weibull['shape'])}")
        print(f"  KS test: stat={weibull['ks_stat']:.4f}, p-value={weibull['ks_pval']:.4f}")

        # Lognormal para duraciones
        duraciones = df_proc["Duracion_de_parada (Horas)"].dropna().values
        duraciones = duraciones[duraciones > 0]
        logn = ajustar_lognormal(duraciones)
        print(f"  Parada: media={duraciones.mean():.2f} h, mediana={np.median(duraciones):.2f} h")

        # Monte Carlo
        print(f"  Ejecutando {N_SIMULACIONES:,} simulaciones...", end=" ", flush=True)
        sim = simulacion_montecarlo(
            weibull["shape"], weibull["scale"],
            logn["s"], logn["scale"],
            N_SIMULACIONES, HORIZONTE_MESES, SEED,
        )
        anual_f = sim["anual_fallas"]
        anual_p = sim["anual_parada"]
        print("OK")
        print(f"  Pronóstico anual fallas:  media={np.mean(anual_f):.0f}  P10={np.percentile(anual_f,10):.0f}  P90={np.percentile(anual_f,90):.0f}")
        print(f"  Pronóstico anual parada:  media={np.mean(anual_p):.0f}h  P10={np.percentile(anual_p,10):.0f}h  P90={np.percentile(anual_p,90):.0f}h")

        resultados[proc] = {
            "sim": sim,
            "weibull": weibull,
            "lognorm": logn,
            "total_fallas": len(df_proc),
            "tbf_mean": round(tbf.mean(), 2),
            "tbf_median": round(np.median(tbf), 2),
        }

        # Dashboard individual
        ruta_img = generar_dashboard_proceso(
            proc, df_proc, weibull, logn, sim, meses_forecast, CARPETA_SALIDA
        )
        print(f"  Dashboard guardado: {ruta_img}")

    # Resumen comparativo
    print(f"\n{'=' * 50}")
    print("  Generando resumen comparativo...")
    ruta_comp = generar_resumen_comparativo(resultados, CARPETA_SALIDA)
    print(f"  Resumen guardado: {ruta_comp}")

    # CSV
    print("  Generando CSVs de pronóstico...")
    ruta_csv, ruta_anual = generar_reporte_csv(resultados, meses_forecast, CARPETA_SALIDA)
    print(f"  CSV mensual: {ruta_csv}")
    print(f"  CSV anual:   {ruta_anual}")

    print(f"\n{'=' * 70}")
    print(f"  COMPLETADO — Resultados en: {CARPETA_SALIDA.resolve()}")
    print(f"{'=' * 70}")

    # Tabla resumen final
    print("\n  RESUMEN POR PROCESO:")
    print(f"  {'Proceso':<8} {'Fallas hist':>12} {'TBF medio':>10} {'Weibull β':>10} {'Fallas/año':>12} {'Parada/año':>12}")
    print(f"  {'─'*8} {'─'*12} {'─'*10} {'─'*10} {'─'*12} {'─'*12}")
    for proc in procesos:
        r = resultados[proc]
        af = r["sim"]["anual_fallas"]
        ap = r["sim"]["anual_parada"]
        print(
            f"  {proc:<8} {r['total_fallas']:>12,} {r['tbf_mean']:>8.1f} d "
            f"{r['weibull']['shape']:>10.4f} {np.mean(af):>10.0f} f "
            f"{np.mean(ap):>10.0f} h"
        )


if __name__ == "__main__":
    main()
