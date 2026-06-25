"""
Interpretación de Ensayo de Bombeo a Caudal Variable (EBCV)
Ecuación de pozo: s = BQ + CQⁿ
Modelos: Rorabaugh (n libre) · Jacob (n = 2)
"""

import io
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import streamlit as st
from scipy.optimize import curve_fit, OptimizeWarning
from scipy.stats import t as t_dist

warnings.filterwarnings("ignore", category=OptimizeWarning)

# ══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="EBCV — Ensayo de Bombeo",
    page_icon="🔩",
    layout="wide",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');
html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }
h1, h2, h3 { font-family: 'IBM Plex Mono', monospace; letter-spacing: -0.03em; }
section[data-testid="stSidebar"] { background-color: #0d1b2a; color: #e8f4f8; }
section[data-testid="stSidebar"] * { color: #e8f4f8 !important; }
section[data-testid="stSidebar"] .stMarkdown h3 {
    color: #5bc8e8 !important; font-size: 0.85rem;
    text-transform: uppercase; letter-spacing: 0.12em;
}
[data-testid="stMetric"] {
    background: #f0f7fb; border-left: 3px solid #1a7fa8;
    padding: 0.6rem 1rem; border-radius: 2px;
}
button[data-baseweb="tab"] {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.82rem; letter-spacing: 0.06em; text-transform: uppercase;
}
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# MODELOS Y MÉTRICAS
# ══════════════════════════════════════════════════════════════════════════════
def modelo_libre(Q, B, C, n):
    return B * Q + C * Q**n

def modelo_n2(Q, B, C):
    return B * Q + C * Q**2

def calcular_metricas(s_obs, s_pred, n_params):
    gdl    = len(s_obs) - n_params
    mae    = np.mean(np.abs(s_obs - s_pred))
    rmse   = np.sqrt(np.mean((s_obs - s_pred)**2))
    ss_res = np.sum((s_obs - s_pred)**2)
    ss_tot = np.sum((s_obs - np.mean(s_obs))**2)
    r2     = (1 - ss_res / ss_tot) if ss_tot > 0 else np.nan
    return gdl, mae, rmse, r2

def calc_ic(pcov, n_datos, n_params, alpha=0.05):
    gdl = n_datos - n_params
    if gdl <= 0:
        return None
    t_val = t_dist.ppf(1 - alpha / 2, gdl)
    return t_val * np.sqrt(np.diag(pcov))

def es_coherente(B, C, n):
    if B < 1e-6:
        return False, f"B = {B:.2e} ≈ 0 (pérdidas de acuífero nulas o negativas)"
    if C <= 0:
        return False, "C ≤ 0 (pérdidas de pozo nulas o negativas)"
    if n >= 8:
        return False, f"n = {n:.2f} ≥ 8 (exponente físicamente irrazonable)"
    return True, "OK"

def ajustar_modelos(Q_data, s_data):
    """Ajusta ambos modelos. Devuelve dict con resultados."""
    res = {}
    n_pts = len(Q_data)

    # ── Modelo I — Rorabaugh (n libre) ─────────────────────────
    try:
        p0 = [s_data[0] / Q_data[0], 1e-5, 2.0]
        popt, pcov = curve_fit(
            modelo_libre, Q_data, s_data,
            p0=p0, bounds=([1e-9, 1e-12, 1.0], [np.inf, np.inf, 7.99]),
            maxfev=20000
        )
        B_L, C_L, n_L = popt
        s_pred_L = modelo_libre(Q_data, *popt)
        gdl_L, mae_L, rmse_L, r2_L = calcular_metricas(s_data, s_pred_L, 3)
        ic_L  = calc_ic(pcov, n_pts, 3)
        coh_L, msg_L = es_coherente(B_L, C_L, n_L)
        res["libre"] = dict(
            ok=True, B=B_L, C=C_L, n=n_L,
            gdl=gdl_L, mae=mae_L, rmse=rmse_L, r2=r2_L,
            ic=ic_L, coherente=coh_L, msg_coh=msg_L,
            label_ec=f"s = {B_L:.4f}·Q + {C_L:.3e}·Q^{n_L:.2f}",
            label_modelo=f"Modelo I — Rorabaugh (n = {n_L:.3f})",
        )
    except Exception as e:
        res["libre"] = dict(ok=False, error=str(e))

    # ── Modelo II — Jacob (n = 2) ───────────────────────────────
    try:
        p0 = [s_data[0] / Q_data[0], 1e-5]
        popt2, pcov2 = curve_fit(
            modelo_n2, Q_data, s_data,
            p0=p0, bounds=([1e-9, 1e-12], [np.inf, np.inf]),
            maxfev=20000
        )
        B_N2, C_N2 = popt2
        s_pred_N2 = modelo_n2(Q_data, *popt2)
        gdl_N2, mae_N2, rmse_N2, r2_N2 = calcular_metricas(s_data, s_pred_N2, 2)
        ic_N2 = calc_ic(pcov2, n_pts, 2)
        coh_N2, msg_N2 = es_coherente(B_N2, C_N2, 2.0)
        res["n2"] = dict(
            ok=True, B=B_N2, C=C_N2, n=2.0,
            gdl=gdl_N2, mae=mae_N2, rmse=rmse_N2, r2=r2_N2,
            ic=ic_N2, coherente=coh_N2, msg_coh=msg_N2,
            label_ec=f"s = {B_N2:.4f}·Q + {C_N2:.3e}·Q²",
            label_modelo="Modelo II — Jacob (n = 2)",
        )
    except Exception as e:
        res["n2"] = dict(ok=False, error=str(e))

    return res

# ══════════════════════════════════════════════════════════════════════════════
# GRÁFICOS
# ══════════════════════════════════════════════════════════════════════════════
COLOR_M1 = "royalblue"
COLOR_M2 = "tomato"

def fig_ajuste(Q_data, s_data, mod, nombre_pozo):
    B, C, n = mod["B"], mod["C"], mod["n"]
    Q_teo = np.linspace(0, Q_data.max() * 1.08, 400)
    if n == 2.0:
        s_teo = modelo_n2(Q_teo, B, C)
    else:
        s_teo = modelo_libre(Q_teo, B, C, n)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(Q_teo, s_teo, color=COLOR_M1, lw=2.5, label=mod["label_ec"], zorder=2)
    ax.scatter(Q_data, s_data, color="black", zorder=5, s=70,
               label="Datos observados", edgecolors="black")
    for qi, si in zip(Q_data, s_data):
        ax.annotate(f"({qi:.1f}, {si:.2f})", xy=(qi, si),
                    xytext=(6, -14), textcoords="offset points",
                    fontsize=8.5, color="#333333")
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ax.set_title(f"Ajuste de la Ecuación de Pozo\n{nombre_pozo} · {mod['label_modelo']}",
                 fontsize=12, pad=10)
    ax.set_xlabel("Caudal Q (m³/h)")
    ax.set_ylabel("Descenso s (m)")
    ax.legend(fontsize=9, loc="lower left", framealpha=0.9)
    ax.grid(True, linestyle="--", alpha=0.45, lw=0.7)
    fig.tight_layout()
    return fig


def fig_comparacion(Q_data, s_data, resultados):
    Q_teo = np.linspace(0, Q_data.max() * 1.08, 400)
    fig, ax = plt.subplots(figsize=(8, 5))

    if resultados["libre"]["ok"]:
        m = resultados["libre"]
        s_t = modelo_libre(Q_teo, m["B"], m["C"], m["n"])
        ax.plot(Q_teo, s_t, color=COLOR_M1, lw=2.5,
                label=f"Modelo I  R²={m['r2']:.5f}")
    if resultados["n2"]["ok"]:
        m = resultados["n2"]
        s_t = modelo_n2(Q_teo, m["B"], m["C"])
        ax.plot(Q_teo, s_t, color=COLOR_M2, lw=2.5, linestyle="--",
                label=f"Modelo II  R²={m['r2']:.5f}")

    ax.scatter(Q_data, s_data, color="black", zorder=5, s=70,
               label="Datos observados", edgecolors="black")
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ax.set_title("Comparación de modelos", fontsize=12, pad=10)
    ax.set_xlabel("Caudal Q (m³/h)")
    ax.set_ylabel("Descenso s (m)")
    ax.legend(fontsize=9, loc="lower left", framealpha=0.9)
    ax.grid(True, linestyle="--", alpha=0.45, lw=0.7)
    fig.tight_layout()
    return fig


def fig_curva_teorica(Q_curva, Q_data, s_data, mod, nivel_estatico, nombre_pozo):
    B, C, n = mod["B"], mod["C"], mod["n"]
    if n == 2.0:
        s_curva = modelo_n2(Q_curva, B, C)
    else:
        s_curva = modelo_libre(Q_curva, B, C, n)
    nivel_din = nivel_estatico + s_curva

    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax2 = ax1.twinx()

    s_max  = s_curva.max() * 1.15
    nd_min = nivel_estatico
    nd_max = nivel_estatico + s_max

    ax1.plot(Q_curva, nivel_din, color="tab:blue", lw=2.5,
             label="Nivel dinámico teórico (mbbp)")
    ax1.set_ylim(nd_max, nd_min)
    ax1.set_ylabel("Nivel dinámico (m bajo boca de pozo)", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")

    ax2.plot(Q_curva, s_curva, color="tab:red", lw=2.5, linestyle="--",
             label="Descenso teórico (m)")
    ax2.scatter(Q_data, s_data, color="black", marker="o",
                zorder=5, s=65, label="Descenso observado", edgecolors="black")
    ax2.set_ylim(s_max, 0)
    ax2.set_ylabel("Descenso s (m)", color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")

    ax1.set_xlabel("Caudal Q (m³/h)")
    ax1.set_xlim(left=0)
    ax1.grid(True, linestyle="--", alpha=0.4, lw=0.7)
    ax1.set_title(f"Curva Teórica de Pozo\n{nombre_pozo} · {mod['label_ec']}",
                  fontsize=12, pad=10)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=9)
    fig.tight_layout()
    return fig


def fig_curvas_caracteristicas(Q_data, s_data, mod, nombre_pozo):
    B, C, n = mod["B"], mod["C"], mod["n"]
    perd_acuifero = B * Q_data
    perd_pozo     = C * Q_data**n
    perd_total    = perd_acuifero + perd_pozo
    caudal_esp    = Q_data / s_data
    eficiencia    = (perd_acuifero / perd_total) * 100

    fig, ax1 = plt.subplots(figsize=(10, 6), constrained_layout=True)
    ax2 = ax1.twinx()

    ax1.plot(Q_data, perd_pozo,     "ro-", lw=2, ms=6, label="Pérdidas de pozo  CQⁿ (m)")
    ax1.plot(Q_data, perd_acuifero, "bo-", lw=2, ms=6, label="Pérdidas de acuífero  BQ (m)")
    ax1.plot(Q_data, s_data,        "ms--", lw=1.5, ms=5, label="Descenso observado (m)")

    for i in range(len(Q_data)):
        ax1.annotate(f"{perd_pozo[i]:.2f}", xy=(Q_data[i], perd_pozo[i]),
                     xytext=(0, 9), textcoords="offset points",
                     ha="center", fontsize=8.5, color="firebrick")
        ax1.annotate(f"{perd_acuifero[i]:.2f}", xy=(Q_data[i], perd_acuifero[i]),
                     xytext=(0, 9), textcoords="offset points",
                     ha="center", fontsize=8.5, color="steelblue")

    y_max_izq = max(perd_total.max(), s_data.max()) * 1.3
    y_max_izq = max(y_max_izq, 10)
    step_izq  = round(y_max_izq / 9, 1)
    ax1.set_ylim(0, y_max_izq)
    ax1.yaxis.set_major_locator(ticker.MultipleLocator(step_izq))
    ax1.set_xlabel("Caudal Q (m³/h)")
    ax1.set_ylabel("Pérdidas: pozo, acuífero y descenso observado (m)")
    ax1.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)

    ax2.plot(Q_data, caudal_esp, "go-",  lw=2, ms=6, label="Caudal específico (m³/h/m)")
    ax2.plot(Q_data, eficiencia, "ko--", lw=2, ms=6, label="Eficiencia hidráulica (%)")

    for i in range(len(Q_data)):
        ax2.annotate(f"{caudal_esp[i]:.2f}", xy=(Q_data[i], caudal_esp[i]),
                     xytext=(0, 9), textcoords="offset points",
                     ha="center", fontsize=8.5, color="green")
        ax2.annotate(f"{eficiencia[i]:.1f}%", xy=(Q_data[i], eficiencia[i]),
                     xytext=(0, 9), textcoords="offset points",
                     ha="center", fontsize=8.5, color="#222222")

    ax2.set_ylim(0, 100)
    ax2.yaxis.set_major_locator(ticker.MultipleLocator(20))
    ax2.set_ylabel("Caudal específico (m³/h/m) — Eficiencia hidráulica (%)")

    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=8.5)
    ax1.set_title(f"Curvas Características del Pozo — {nombre_pozo}", fontsize=13, pad=10)
    return fig


def png_buf(fig, dpi=300):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    buf.seek(0)
    return buf

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR — identificación y datos
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("### 🔩 EBCV")
    st.markdown("---")
    st.markdown("### Identificación del ensayo")
    nombre_pozo    = st.text_input("Nombre / código del pozo", value="Pozo XXX")
    fecha_ensayo   = st.text_input("Fecha del ensayo", value="dd/mm/aaaa")
    ubicacion      = st.text_input("Ubicación", value="Salta, Argentina")
    nivel_estatico = st.number_input("Nivel estático (mbbp)", value=5.96, step=0.01, format="%.2f")

    st.markdown("---")
    st.markdown("### Datos del ensayo")
    modo_ingreso = st.radio(
        "Modo de ingreso",
        ["Manual", "Excel"],
        horizontal=True
    )

# ══════════════════════════════════════════════════════════════════════════════
# INGRESO DE DATOS
# ══════════════════════════════════════════════════════════════════════════════
Q_data = None
s_data = None

if modo_ingreso == "Manual":
    st.title("Ensayo de Bombeo a Caudal Variable")
    st.caption("Ecuación de pozo: s = BQ + CQⁿ  ·  Rorabaugh (1953) · Jacob (1947)")

    st.subheader("Ingreso de datos")
    n_esc = st.number_input("Número de escalones", min_value=3, max_value=10,
                             value=3, step=1)

    col_q, col_s = st.columns(2)
    Q_vals, s_vals = [], []
    with col_q:
        st.markdown("**Caudal Q (m³/h)**")
        for i in range(int(n_esc)):
            v = st.number_input(f"Q{i+1}", min_value=0.0, value=0.0,
                                step=0.1, format="%.2f", key=f"q{i}")
            Q_vals.append(v)
    with col_s:
        st.markdown("**Descenso s (m)**")
        for i in range(int(n_esc)):
            v = st.number_input(f"s{i+1}", min_value=0.0, value=0.0,
                                step=0.01, format="%.3f", key=f"s{i}")
            s_vals.append(v)

    if all(q > 0 for q in Q_vals) and all(s > 0 for s in s_vals):
        Q_data = np.array(Q_vals)
        s_data = np.array(s_vals)

else:
    st.title("Ensayo de Bombeo a Caudal Variable")
    st.caption("Ecuación de pozo: s = BQ + CQⁿ  ·  Rorabaugh (1953) · Jacob (1947)")

    uploaded = st.file_uploader(
        "Subí el Excel del ensayo",
        type=["xlsx", "xls"],
        help="El archivo debe tener encabezado en fila 4 con columnas: tiempo_manual_m, descenso_manual_m, escalon_manual, caudal_m3h"
    )

    if uploaded:
        try:
            df_ensayo = pd.read_excel(uploaded, header=3)
            df_ensayo.columns = [c.strip() for c in df_ensayo.columns]

            cols_oblig = ["tiempo_manual_m", "descenso_manual_m", "escalon_manual", "caudal_m3h"]
            faltantes  = [c for c in cols_oblig if c not in df_ensayo.columns]
            if faltantes:
                st.error(f"Columnas obligatorias no encontradas: {faltantes}")
            else:
                # Leer caudales por escalón desde col caudal_m3h
                col_g = df_ensayo["caudal_m3h"].dropna().values
                caudal_esc = {}
                for val in col_g:
                    s_str = str(val).strip()
                    if not s_str.lower().startswith("trecu"):
                        import re
                        nums = re.findall(r"[0-9]+\.?[0-9]*", s_str.replace(",", "."))
                        if nums:
                            caudal_esc[len(caudal_esc) + 1] = float(nums[-1])

                # Descensos estabilizados por escalón
                df_esc = df_ensayo.dropna(subset=["tiempo_manual_m", "descenso_manual_m"]).copy()
                escalones_disponibles = sorted(df_esc["escalon_manual"].dropna().unique())

                Q_list, s_list = [], []
                for esc in escalones_disponibles:
                    bloque = df_esc[df_esc["escalon_manual"] == esc]
                    s_est  = bloque["descenso_manual_m"].iloc[-1]
                    q_esc  = caudal_esc.get(int(esc), None)
                    if q_esc is not None:
                        Q_list.append(q_esc)
                        s_list.append(s_est)

                if len(Q_list) >= 3:
                    Q_data = np.array(Q_list)
                    s_data = np.array(s_list)
                    st.success(f"Datos leídos: {len(Q_list)} escalones")
                    df_preview = pd.DataFrame({
                        "Escalón": escalones_disponibles[:len(Q_list)],
                        "Q (m³/h)": Q_data, "s (m)": s_data
                    })
                    st.dataframe(df_preview, hide_index=True, use_container_width=True)
                else:
                    st.error("No se pudieron extraer al menos 3 escalones del archivo.")
        except Exception as e:
            st.error(f"Error al leer el archivo: {e}")

# ══════════════════════════════════════════════════════════════════════════════
# PROCESAMIENTO Y RESULTADOS
# ══════════════════════════════════════════════════════════════════════════════
if Q_data is None or s_data is None:
    st.info("⬅️ Ingresá los datos del ensayo para comenzar el análisis.")
    st.stop()

# Validaciones
errores = []
if not np.all(Q_data > 0):   errores.append("Todos los caudales deben ser > 0")
if not np.all(s_data > 0):   errores.append("Todos los descensos deben ser > 0")
if not np.all(np.diff(Q_data) > 0): errores.append("Los caudales deben ser estrictamente crecientes")
if errores:
    for e in errores:
        st.error(e)
    st.stop()

# Ajuste
resultados = ajustar_modelos(Q_data, s_data)

# Grilla teórica
Q_max_curva = np.ceil(Q_data.max() * 1.10 / 10) * 10
Q_curva = np.unique(np.concatenate([
    np.arange(0, Q_max_curva + 1, 10), Q_data
]))

n_esc_actual = len(Q_data)
cols_esc     = [f"Q{i+1}" for i in range(n_esc_actual)]

# ── Métricas rápidas ──────────────────────────────────────────────────────
st.divider()
mc1, mc2, mc3, mc4 = st.columns(4)
mc1.metric("Escalones", n_esc_actual)
mc2.metric("Q máximo (m³/h)", f"{Q_data.max():.1f}")
mc3.metric("s máximo (m)", f"{s_data.max():.2f}")
mc4.metric("Nivel estático (mbbp)", f"{nivel_estatico:.2f}")

st.divider()

# ══════════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════════
tab_mod, tab_sel, tab_curva, tab_caract, tab_tabla, tab_resumen = st.tabs([
    "📊  Modelos", "✅  Selección", "📈  Curva teórica",
    "⚙️  Características", "📋  Tabla", "📄  Resumen"
])

# ─────────────────────────────────────────────────────────────────────────────
# TAB MODELOS
# ─────────────────────────────────────────────────────────────────────────────
with tab_mod:
    st.subheader("Comparación de modelos de ajuste")

    # Tabla comparativa
    filas = []
    for key, label in [("libre", "Modelo I — Rorabaugh"), ("n2", "Modelo II — Jacob")]:
        m = resultados[key]
        if m["ok"]:
            filas.append({
                "Modelo": label,
                "B": f"{m['B']:.4f}",
                "C": f"{m['C']:.3e}",
                "n": f"{m['n']:.3f}",
                "MAE (m)": f"{m['mae']:.5f}",
                "RMSE (m)": f"{m['rmse']:.5f}" if m["gdl"] > 0 else "n/a",
                "R²": f"{m['r2']:.6f}" if m["gdl"] > 0 else "n/a",
                "gdl": m["gdl"],
                "Coherencia": "✅ OK" if m["coherente"] else f"⚠️ {m['msg_coh']}",
            })
        else:
            filas.append({
                "Modelo": label, "B": "—", "C": "—", "n": "—",
                "MAE (m)": "—", "RMSE (m)": "—", "R²": "—",
                "gdl": "—", "Coherencia": f"❌ No convergió: {m.get('error','')}",
            })

    st.dataframe(pd.DataFrame(filas), hide_index=True, use_container_width=True)

    # Gráfico comparativo
    fig_comp = fig_comparacion(Q_data, s_data, resultados)
    st.pyplot(fig_comp, use_container_width=True)
    st.download_button("⬇️ Descargar PNG comparación",
                       data=png_buf(fig_comp), file_name="comparacion_modelos.png",
                       mime="image/png")
    plt.close(fig_comp)

    # Intervalos de confianza
    st.subheader("Intervalos de confianza (α = 0.05)")
    for key, label in [("libre", "Modelo I"), ("n2", "Modelo II")]:
        m = resultados[key]
        if m["ok"] and m["ic"] is not None:
            params = ["B", "C", "n"] if key == "libre" else ["B", "C"]
            vals   = [m["B"], m["C"], m["n"]] if key == "libre" else [m["B"], m["C"]]
            ic_df  = pd.DataFrame({
                "Parámetro": params,
                "Valor": [f"{v:.4e}" for v in vals],
                "± IC": [f"{ic:.4e}" for ic in m["ic"]],
            })
            st.markdown(f"**{label}**")
            st.dataframe(ic_df, hide_index=True, use_container_width=False)

# ─────────────────────────────────────────────────────────────────────────────
# TAB SELECCIÓN
# ─────────────────────────────────────────────────────────────────────────────
with tab_sel:
    st.subheader("Selección del modelo definitivo")

    opciones = []
    if resultados["libre"]["ok"]:
        opciones.append("Modelo I — Rorabaugh (n libre)")
    if resultados["n2"]["ok"]:
        opciones.append("Modelo II — Jacob (n = 2)")

    if not opciones:
        st.error("Ningún modelo convergió. Revisá los datos ingresados.")
        st.stop()

    # Sugerir el de mejor R²
    mejor = None
    if resultados["libre"]["ok"] and resultados["n2"]["ok"]:
        r2_l  = resultados["libre"]["r2"] if not np.isnan(resultados["libre"]["r2"]) else -np.inf
        r2_n2 = resultados["n2"]["r2"]    if not np.isnan(resultados["n2"]["r2"])    else -np.inf
        mejor = "Modelo I — Rorabaugh (n libre)" if r2_l >= r2_n2 else "Modelo II — Jacob (n = 2)"
        st.info(f"💡 Sugerencia automática por mayor R²: **{mejor}**")

    modelo_elegido = st.radio("Seleccioná el modelo a usar:", opciones,
                               index=opciones.index(mejor) if mejor in opciones else 0)

    key_sel = "libre" if "Rorabaugh" in modelo_elegido else "n2"
    mod_sel = resultados[key_sel]

    st.success(f"**Modelo seleccionado:** {mod_sel['label_modelo']}")
    st.markdown(f"**Ecuación de pozo:** `{mod_sel['label_ec']}`")

    c1, c2, c3 = st.columns(3)
    c1.metric("B", f"{mod_sel['B']:.4f}")
    c2.metric("C", f"{mod_sel['C']:.3e}")
    c3.metric("n", f"{mod_sel['n']:.3f}")

    fig_aj = fig_ajuste(Q_data, s_data, mod_sel, nombre_pozo)
    st.pyplot(fig_aj, use_container_width=True)
    st.download_button("⬇️ Descargar PNG ajuste",
                       data=png_buf(fig_aj), file_name="ajuste_modelo.png",
                       mime="image/png")
    plt.close(fig_aj)

    # Guardar selección en session_state
    st.session_state["mod_sel"] = mod_sel

# ─────────────────────────────────────────────────────────────────────────────
# TAB CURVA TEÓRICA
# ─────────────────────────────────────────────────────────────────────────────
with tab_curva:
    st.subheader("Curva Teórica de Pozo")

    mod_cur = st.session_state.get("mod_sel", mod_sel)
    B, C, n = mod_cur["B"], mod_cur["C"], mod_cur["n"]

    if n == 2.0:
        s_curva = modelo_n2(Q_curva, B, C)
    else:
        s_curva = modelo_libre(Q_curva, B, C, n)
    nivel_din = nivel_estatico + s_curva

    df_curva = pd.DataFrame({
        "Q (m³/h)":               Q_curva,
        "Descenso teórico s (m)": np.round(s_curva, 3),
        "Nivel dinámico (mbbp)":  np.round(nivel_din, 3),
    })
    st.dataframe(df_curva.style.format(precision=3),
                 hide_index=True, use_container_width=True)

    csv_curva = io.StringIO()
    df_curva.to_csv(csv_curva, index=False)
    st.download_button("⬇️ Descargar tabla (CSV)",
                       data=csv_curva.getvalue().encode("utf-8"),
                       file_name="curva_teorica.csv", mime="text/csv")

    fig_ct = fig_curva_teorica(Q_curva, Q_data, s_data, mod_cur,
                                nivel_estatico, nombre_pozo)
    st.pyplot(fig_ct, use_container_width=True)
    st.download_button("⬇️ Descargar PNG curva teórica",
                       data=png_buf(fig_ct), file_name="curva_teorica.png",
                       mime="image/png")
    plt.close(fig_ct)

# ─────────────────────────────────────────────────────────────────────────────
# TAB CURVAS CARACTERÍSTICAS
# ─────────────────────────────────────────────────────────────────────────────
with tab_caract:
    st.subheader("Curvas Características del Pozo")

    mod_cc = st.session_state.get("mod_sel", mod_sel)
    fig_cc = fig_curvas_caracteristicas(Q_data, s_data, mod_cc, nombre_pozo)
    st.pyplot(fig_cc, use_container_width=True)
    st.download_button("⬇️ Descargar PNG características",
                       data=png_buf(fig_cc), file_name="curvas_caracteristicas.png",
                       mime="image/png")
    plt.close(fig_cc)

# ─────────────────────────────────────────────────────────────────────────────
# TAB TABLA
# ─────────────────────────────────────────────────────────────────────────────
with tab_tabla:
    st.subheader("Tabla de Resultados Hidráulicos")

    mod_tb = st.session_state.get("mod_sel", mod_sel)
    B, C, n = mod_tb["B"], mod_tb["C"], mod_tb["n"]

    perd_ac  = B * Q_data
    perd_poz = C * Q_data**n
    perd_tot = perd_ac + perd_poz
    caud_esp = Q_data / s_data
    efic     = (perd_ac / perd_tot) * 100

    filas_t = {
        "Caudal (m³/h)":               Q_data,
        "Descenso (m)":                 s_data,
        "Caudal específico (m³/h/m)":  caud_esp,
        "B":                            np.full(n_esc_actual, B),
        "C":                            np.full(n_esc_actual, C),
        "BQ — Pérdida acuífero (m)":   perd_ac,
        "CQⁿ — Pérdida pozo (m)":      perd_poz,
        "Pérdida total (m)":            perd_tot,
        "Eficiencia hidráulica (%)":    efic,
    }
    tabla = pd.DataFrame(filas_t, index=cols_esc).T
    st.dataframe(
        tabla.style.format(lambda x: f"{x:.3e}" if abs(x) < 0.001 else f"{x:.4f}"
                           if isinstance(x, float) else x),
        use_container_width=True
    )

    csv_tabla = io.StringIO()
    tabla.to_csv(csv_tabla)
    st.download_button("⬇️ Descargar tabla (CSV)",
                       data=csv_tabla.getvalue().encode("utf-8"),
                       file_name="resultados_hidraulicos.csv", mime="text/csv")

# ─────────────────────────────────────────────────────────────────────────────
# TAB RESUMEN
# ─────────────────────────────────────────────────────────────────────────────
with tab_resumen:
    st.subheader("Resumen del análisis")

    mod_rs = st.session_state.get("mod_sel", mod_sel)
    B, C, n = mod_rs["B"], mod_rs["C"], mod_rs["n"]

    perd_ac  = B * Q_data
    perd_poz = C * Q_data**n
    perd_tot = perd_ac + perd_poz
    efic     = (perd_ac / perd_tot) * 100

    rmse_str = f"{mod_rs['rmse']:.5f} m" if mod_rs["gdl"] > 0 else "n/a (gdl=0)"
    r2_str   = f"{mod_rs['r2']:.6f}"     if mod_rs["gdl"] > 0 else "n/a (gdl=0)"

    resumen_txt = f"""{'='*62}
  RESUMEN HIDRÁULICO — {nombre_pozo}
{'='*62}
  Ubicación        : {ubicacion}
  Fecha del ensayo : {fecha_ensayo}
  Escalones        : {n_esc_actual}
  Caudales (m³/h)  : {Q_data}
  Descensos (m)    : {s_data}
{'-'*62}
  {mod_rs['label_modelo']}
  Ecuación de pozo : {mod_rs['label_ec']}
  B = {B:.4f}  |  C = {C:.4e}  |  n = {n:.3f}
{'-'*62}
  MAE  = {mod_rs['mae']:.5f} m
  RMSE = {rmse_str}
  R²   = {r2_str}
  gdl  = {mod_rs['gdl']}
{'-'*62}
  Nivel estático: {nivel_estatico} mbbp
"""
    for i in range(n_esc_actual):
        resumen_txt += (f"  Q{i+1} = {Q_data[i]:.2f} m³/h | "
                        f"s = {s_data[i]:.2f} m | "
                        f"Eficiencia = {efic[i]:.1f}%\n")
    resumen_txt += "=" * 62

    st.code(resumen_txt, language=None)
    st.download_button(
        "⬇️ Descargar resumen (.txt)",
        data=resumen_txt.encode("utf-8"),
        file_name=f"resumen_{nombre_pozo.replace(' ','_')}.txt",
        mime="text/plain"
    )
