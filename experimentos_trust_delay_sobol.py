#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MOTOR SSOT v2 — RK4 + PARIDAD .ISDB + DOBLE ESCENARIO HYPERGROWTH (1C) + BARLAS + SOBOL + FIGURAS 300 DPI
Proyecto: `2026_trust_delay_servicios_pymes` (*Navigating the Trust Delay*, IJOPM, Emerald, USD 0)

Decisiones Human-in-the-Loop implementadas (`1C, 2A, 3A`):
  - 1C: Doble experimento de Hipercrecimiento:
        * Scenario 2a (`04_Hypergrowth_2a_Filtered_Prospects`): +45 prospects/mes (Meses 0-18) filtrado por Trust Delay.
        * Scenario 2b (`05_Hypergrowth_2b_Direct_Bypass_Homejoy`): +25 clientes directos/mes (Meses 0-12) saltando el Trust Delay.
  - 2A: Paridad exacta contra `TrustTebal2julio2026.isdb` (Run 1 y Run 3), umbral salarial `w* = 1.20`,
        barrido 1D de service recovery, Sobol global (N = 2,304, IC 95%) y curación de literatura IJOPM (2020-2026).
  - 3A: Exportación de 4 figuras cuantitativas independientes en `figuras_publicacion/` (`300 DPI PNG` + `PDF` vectorial)
        con leyendas externas limpias listas para carga individual en Emerald/IJOPM y para LaTeX/Word.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import re
import shutil
import sqlite3
import statistics
import struct
import sys
import urllib.parse
import urllib.request
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    TIENE_MPL = True
except ImportError:
    TIENE_MPL = False

try:
    from SALib.analyze import sobol as sobol_analyze
    try:
        from SALib.sample import sobol as sobol_sample
    except ImportError:
        from SALib.sample import saltelli as sobol_sample
    TIENE_SALIB = True
except ImportError:
    TIENE_SALIB = False


# ==============================================================================
# 1. PARÁMETROS EXACTOS Y LOOKUPS DE `TrustTebal2julio2026.stmx`
# ==============================================================================
STOCK_NAMES: List[str] = [
    "Prospects",
    "Active_Clients",
    "Staff_in_Training",
    "Active_Staff",
    "Dano_Acumulado_Calidad",
]

PARAMS_BASE: Dict[str, float] = {
    "init_Prospects": 100.0,
    "init_Active_Clients": 50.0,
    "init_Staff_in_Training": 2.0,
    "init_Active_Staff": 10.0,
    "init_Dano_Acumulado_Calidad": 0.0,
    "trust_delay_time": 24.0,
    "referral_rate": 0.30,
    "normal_clients_per_staff": 5.0,
    "hiring_adjustment_time": 3.0,
    "training_time": 6.0,
    "relative_wage_ratio": 1.30,
    "damage_threshold": 1.20,
    "damage_sensitivity": 0.05,
    "damage_recovery_time": 48.0,
    # Escenario 2a (shock filtrado vía Prospects)
    "exogenous_marketing_rate": 0.0,
    "marketing_shock_end_month": 18.0,
    # Escenario 2b (shock subsidiado directo a Active_Clients saltando el Trust Delay)
    "exogenous_direct_client_rate": 0.0,
    "direct_shock_end_month": 12.0,
    "hiring_enabled": 1.0,
}

GF_PERMANENCIA_X = np.array([0.5, 1.0, 1.3, 1.5], dtype=float)
GF_PERMANENCIA_Y = np.array([6.0, 18.0, 36.0, 48.0], dtype=float)

GF_QUALITY_LOAD_X = np.array([0.2, 0.6, 1.0, 1.2, 1.5, 1.8, 2.2, 2.5], dtype=float)
GF_QUALITY_LOAD_Y = np.array([1.0, 1.0, 0.95, 0.85, 0.50, 0.25, 0.10, 0.05], dtype=float)

GF_CHURN_X = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0], dtype=float)
GF_CHURN_Y = np.array([0.40, 0.35, 0.25, 0.12, 0.05, 0.02], dtype=float)

W_STRESS_ISDB = 1.01007234634531

ESCENARIOS: Dict[str, Dict[str, float]] = {
    "01_Base_Premium_Wage_130": {"relative_wage_ratio": 1.30},
    "02_Stress_Market_Wage_101_isdb": {"relative_wage_ratio": W_STRESS_ISDB},
    "03_Stress_Market_Wage_100": {"relative_wage_ratio": 1.00},
    "04_Hypergrowth_2a_Filtered_Prospects": {
        "relative_wage_ratio": 1.00,
        "exogenous_marketing_rate": 45.0,
        "marketing_shock_end_month": 18.0,
    },
    "05_Hypergrowth_2b_Direct_Bypass_Homejoy": {
        "relative_wage_ratio": 1.00,
        "exogenous_direct_client_rate": 25.0,
        "direct_shock_end_month": 12.0,
    },
    "06_Barlas_Extreme1_ZeroStaff": {
        "init_Active_Staff": 0.0,
        "init_Staff_in_Training": 0.0,
        "hiring_enabled": 0.0,
        "relative_wage_ratio": 1.00,
    },
    "07_Barlas_Extreme2_ZeroClients": {
        "init_Active_Clients": 0.0,
        "init_Prospects": 0.0,
        "relative_wage_ratio": 1.30,
    },
}


def lookup_stella(val: float, xpts: np.ndarray, ypts: np.ndarray) -> float:
    """Interpolación lineal por tramos con saturación en extremos (estándar Stella)."""
    return float(np.interp(val, xpts, ypts))


def derivadas(t: float, y: np.ndarray, p: Dict[str, float], aplicar_clamp: bool = True) -> Tuple[np.ndarray, Dict[str, float]]:
    """Evalúa las 5 EDOs exactas de `TrustTebal2julio2026.stmx` (+ flujos opcionales 2a y 2b)."""
    if aplicar_clamp:
        prospects = max(0.0, float(y[0]))
        clients = max(0.0, float(y[1]))
        trainees = max(0.0, float(y[2]))
        staff = max(0.0, float(y[3]))
        damage = max(0.0, min(1.0, float(y[4])))
    else:
        prospects, clients, trainees, staff, damage = [float(v) for v in y]

    permanencia = lookup_stella(p["relative_wage_ratio"], GF_PERMANENCIA_X, GF_PERMANENCIA_Y)
    desired_staff = clients / p["normal_clients_per_staff"]
    slr = clients / max(1.0, staff * p["normal_clients_per_staff"])
    q_load = lookup_stella(slr, GF_QUALITY_LOAD_X, GF_QUALITY_LOAD_Y)
    calidad_op = q_load * (1.0 - damage)
    churn_frac = lookup_stella(calidad_op, GF_CHURN_X, GF_CHURN_Y)

    exo_mkt = p["exogenous_marketing_rate"] if (p["exogenous_marketing_rate"] > 0.0 and t < p["marketing_shock_end_month"]) else 0.0
    exo_dir = p["exogenous_direct_client_rate"] if (p["exogenous_direct_client_rate"] > 0.0 and t < p["direct_shock_end_month"]) else 0.0

    wom_rec = max(0.0, clients * p["referral_rate"] * calidad_op)
    conv_rate = max(0.0, prospects / p["trust_delay_time"])
    churn_rate = max(0.0, clients * churn_frac)

    if p.get("hiring_enabled", 1.0) > 0.5:
        hiring_rate = max(0.0, desired_staff - (staff + trainees)) / p["hiring_adjustment_time"]
    else:
        hiring_rate = 0.0
    train_comp = max(0.0, trainees / p["training_time"])
    turnover = max(0.0, staff / permanencia)

    dmg_acc = max(0.0, slr - p["damage_threshold"]) * p["damage_sensitivity"] * max(0.0, 1.0 - damage)
    dmg_rec = max(0.0, damage / p["damage_recovery_time"])

    dy = np.array([
        (wom_rec + exo_mkt) - conv_rate,
        (conv_rate + exo_dir) - churn_rate,
        hiring_rate - train_comp,
        train_comp - turnover,
        dmg_acc - dmg_rec,
    ], dtype=float)

    aux = {
        "supervision_load_ratio": slr,
        "quality_from_supervision_load": q_load,
        "calidad_operativa": calidad_op,
        "churn_fraction": churn_frac,
        "permanencia_del_personal": permanencia,
        "word_of_mouth_recruitment": wom_rec,
        "conversion_rate": conv_rate,
        "churn_rate": churn_rate,
        "hiring_rate": hiring_rate,
        "staff_turnover_rate": turnover,
        "damage_accumulation_rate": dmg_acc,
        "damage_recovery_rate": dmg_rec,
    }
    return dy, aux


def simular(
    overrides: Optional[Dict[str, float]] = None,
    t0: float = 0.0,
    tf: float = 60.0,
    dt: float = 0.03125,
    metodo: str = "RK4",
    aplicar_clamp: bool = True,
) -> pd.DataFrame:
    """Integra el modelo en RK4 o Euler guardando exactamente en cada mes entero."""
    p = dict(PARAMS_BASE)
    if overrides:
        p.update(overrides)

    y = np.array([
        p["init_Prospects"],
        p["init_Active_Clients"],
        p["init_Staff_in_Training"],
        p["init_Active_Staff"],
        p["init_Dano_Acumulado_Calidad"],
    ], dtype=float)

    n_steps = int(round((tf - t0) / dt))
    pasos_mes = max(1, int(round(1.0 / dt)))
    filas: List[Dict[str, float]] = []

    for step in range(n_steps + 1):
        t = t0 + step * dt
        k1, aux = derivadas(t, y, p, aplicar_clamp=aplicar_clamp)
        if step % pasos_mes == 0 or step == n_steps:
            fila = {"Month": round(t, 4)}
            for idx, nm in enumerate(STOCK_NAMES):
                fila[nm] = round(float(y[idx]), 6)
            for k, v in aux.items():
                fila[k] = round(float(v), 6)
            filas.append(fila)
        if step == n_steps:
            break

        if metodo.lower() == "rk4":
            y2 = y + 0.5 * dt * k1
            k2, _ = derivadas(t + 0.5 * dt, y2, p, aplicar_clamp=aplicar_clamp)
            y3 = y + 0.5 * dt * k2
            k3, _ = derivadas(t + 0.5 * dt, y3, p, aplicar_clamp=aplicar_clamp)
            y4 = y + dt * k3
            k4, _ = derivadas(t + dt, y4, p, aplicar_clamp=aplicar_clamp)
            y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        else:
            y = y + dt * k1

        if aplicar_clamp:
            y = np.maximum(0.0, y)
            y[4] = min(1.0, y[4])

    return pd.DataFrame(filas)


# ==============================================================================
# 2. LECTOR SQLITE `.isdb` DE STELLA ARCHITECT Y PARIDAD EXACTA
# ==============================================================================
def _desempaquetar_floats(blob: bytes, numvals: int) -> List[float]:
    if not blob or numvals <= 0:
        return []
    if len(blob) == numvals * 8:
        return list(struct.unpack(f"<{numvals}d", blob))
    if len(blob) == numvals * 4:
        return list(struct.unpack(f"<{numvals}f", blob))
    try:
        dec = zlib.decompress(blob)
        if len(dec) == numvals * 8:
            return list(struct.unpack(f"<{numvals}d", dec))
        if len(dec) == numvals * 4:
            return list(struct.unpack(f"<{numvals}f", dec))
    except Exception:
        pass
    return []


def _norm_var(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.strip().lower()).strip("_")


def leer_corridas_isdb(ruta_isdb: Path) -> Dict[str, Dict[int, Dict[str, float]]]:
    """Extrae Run 1, Run 2 y Run 3 de `TrustTebal2julio2026.isdb` en meses enteros 0..60."""
    conn = sqlite3.connect(str(ruta_isdb))
    out: Dict[str, Dict[int, Dict[str, float]]] = {}
    try:
        cur = conn.cursor()
        corridas = cur.execute("SELECT id, name, starttime, stoptime FROM runs ORDER BY id ASC").fetchall()
        for run_id, run_name, t0, tf in corridas:
            row_t = cur.execute("SELECT numvals, times FROM run_time WHERE run = ? ORDER BY id DESC LIMIT 1", (run_id,)).fetchone()
            t_glob = _desempaquetar_floats(row_t[1], int(row_t[0])) if (row_t and row_t[1]) else []
            regs = cur.execute(
                "SELECT v.name, rd.numvals, rd.data FROM run_data rd JOIN variables v ON v.id = rd.variable WHERE rd.run = ?",
                (run_id,),
            ).fetchall()
            mapa_mes: Dict[int, Dict[str, float]] = {}
            for vname, nv, blob in regs:
                var = _norm_var(str(vname).split(".")[-1])
                vals = _desempaquetar_floats(blob, int(nv))
                if not vals:
                    continue
                if nv == 1:
                    for m in range(int(round(t0)), int(round(tf)) + 1):
                        mapa_mes.setdefault(m, {})[var] = float(vals[0])
                    continue
                t_vec = t_glob if len(t_glob) == nv else [float(t0) + i * (float(tf) - float(t0)) / max(1, nv - 1) for i in range(nv)]
                for tv, vv in zip(t_vec, vals):
                    if abs(tv - round(tv)) < 1e-4:
                        mapa_mes.setdefault(int(round(tv)), {})[var] = float(vv)
            if mapa_mes:
                out[str(run_name)] = mapa_mes
    finally:
        conn.close()
    return out


def tabla_paridad_isdb(df_py: pd.DataFrame, mapa_stella: Dict[int, Dict[str, float]], etiqueta: str) -> str:
    py_map = {int(round(float(r["Month"]))): r for _, r in df_py.iterrows()}
    comunes = sorted(set(py_map.keys()) & set(mapa_stella.keys()))
    lines = [
        f"| Stock (`{etiqueta}` vs. Python RK4; {len(comunes)} meses) | Mes 60 Stella | Mes 60 Python | MAE | Error Rel. Máx. (%) | Estado |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for st in STOCK_NAMES:
        st_key = _norm_var(st)
        pares = [(float(mapa_stella[m][st_key]), float(py_map[m][st])) for m in comunes if st_key in mapa_stella[m]]
        if not pares:
            lines.append(f"| `{st}` | — | — | — | — | No presente |")
            continue
        mae = statistics.mean(abs(a - b) for a, b in pares)
        max_rel = max(100.0 * abs(a - b) / max(1e-6, abs(a), abs(b)) for a, b in pares)
        s60 = mapa_stella.get(60, {}).get(st_key, float("nan"))
        p60 = float(py_map.get(60, {}).get(st, float("nan")))
        lines.append(f"| `{st}` | {s60:.4f} | {p60:.4f} | {mae:.5f} | {max_rel:.4f}% | **{'PASS' if max_rel < 0.5 else 'REVISAR'}** |")
    return "\n".join(lines)


# ==============================================================================
# 3. BARRIDOS 1D Y SOBOL GLOBAL
# ==============================================================================
def ejecutar_barrido_salario() -> Tuple[pd.DataFrame, float]:
    filas = []
    w_bif = float("nan")
    for w_int in range(80, 155, 5):
        w = round(w_int / 100.0, 2)
        u60 = simular({"relative_wage_ratio": w}, tf=60.0).iloc[-1]
        u120 = simular({"relative_wage_ratio": w}, tf=120.0).iloc[-1]
        sostenible = float(u60["Active_Clients"]) >= 50.0 and float(u120["Active_Clients"]) >= float(u60["Active_Clients"])
        if math.isnan(w_bif) and sostenible:
            w_bif = w
        filas.append({
            "Wage_Ratio_w": w,
            "Tenure_mo": round(float(u60["permanencia_del_personal"]), 1),
            "Clients_M60": round(float(u60["Active_Clients"]), 2),
            "Clients_M120": round(float(u120["Active_Clients"]), 2),
            "SLR_M60": round(float(u60["supervision_load_ratio"]), 3),
            "Damage_D_M60": round(float(u60["Dano_Acumulado_Calidad"]), 3),
            "OpQuality_M60": round(float(u60["calidad_operativa"]), 3),
            "Regime": "Growth (R2)" if sostenible else "Erosion (B1)",
        })
    return pd.DataFrame(filas), w_bif


def ejecutar_barrido_recuperacion() -> pd.DataFrame:
    filas = []
    for tau_rec in (6.0, 12.0, 24.0, 48.0, 96.0):
        u60 = simular({"relative_wage_ratio": W_STRESS_ISDB, "damage_recovery_time": tau_rec}, tf=60.0).iloc[-1]
        u120 = simular({"relative_wage_ratio": W_STRESS_ISDB, "damage_recovery_time": tau_rec}, tf=120.0).iloc[-1]
        filas.append({
            "Tau_Recovery_mo": int(tau_rec),
            "Clients_M60": round(float(u60["Active_Clients"]), 2),
            "Clients_M120": round(float(u120["Active_Clients"]), 2),
            "Damage_D_M60": round(float(u60["Dano_Acumulado_Calidad"]), 3),
            "OpQuality_M60": round(float(u60["calidad_operativa"]), 3),
            "Avoids_Contraction_M60": "YES" if float(u60["Active_Clients"]) >= 50.0 else "NO",
        })
    return pd.DataFrame(filas)


def ejecutar_sobol(n_base: int = 256) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    if not TIENE_SALIB:
        return pd.DataFrame(), {"ejecutado": False}

    nombres = [
        "relative_wage_ratio",
        "trust_delay_time",
        "training_time",
        "referral_rate",
        "damage_threshold",
        "damage_sensitivity",
        "damage_recovery_time",
    ]
    bounds = [
        [0.95, 1.45] if k == "relative_wage_ratio" else [PARAMS_BASE[k] * 0.75, PARAMS_BASE[k] * 1.25]
        for k in nombres
    ]
    problem = {"num_vars": len(nombres), "names": nombres, "bounds": bounds}
    X = sobol_sample.sample(problem, n_base, calc_second_order=False)
    n_tot = len(X)

    y_cli, y_dmg, y_qual = np.zeros(n_tot), np.zeros(n_tot), np.zeros(n_tot)
    for i, row in enumerate(X):
        ov = {nombres[j]: float(row[j]) for j in range(len(nombres))}
        u = simular(ov, tf=60.0, dt=0.0625).iloc[-1]
        y_cli[i] = float(u["Active_Clients"])
        y_dmg[i] = float(u["Dano_Acumulado_Calidad"])
        y_qual[i] = float(u["calidad_operativa"])

    sc = sobol_analyze.analyze(problem, y_cli, calc_second_order=False, conf_level=0.95, print_to_console=False)
    sd = sobol_analyze.analyze(problem, y_dmg, calc_second_order=False, conf_level=0.95, print_to_console=False)
    sq = sobol_analyze.analyze(problem, y_qual, calc_second_order=False, conf_level=0.95, print_to_console=False)

    df_s = pd.DataFrame({
        "Parametro": nombres,
        "S1_ClientsM60": np.round(sc["S1"], 3),
        "ST_ClientsM60": np.round(sc["ST"], 3),
        "ST_ClientsM60_conf": np.round(sc["ST_conf"], 3),
        "ST_ClientsM60_CI95": [f"{v:.3f} ± {c:.3f}" for v, c in zip(sc["ST"], sc["ST_conf"])],
        "ST_DamageM60": np.round(sd["ST"], 3),
        "ST_DamageM60_conf": np.round(sd["ST_conf"], 3),
        "ST_DamageM60_CI95": [f"{v:.3f} ± {c:.3f}" for v, c in zip(sd["ST"], sd["ST_conf"])],
        "ST_QualityM60_CI95": [f"{v:.3f} ± {c:.3f}" for v, c in zip(sq["ST"], sq["ST_conf"])],
    }).sort_values("ST_ClientsM60", ascending=False)

    meta = {
        "ejecutado": True,
        "n_base": n_base,
        "n_corridas": int(n_tot),
        "clients_m60_p10_p90": [round(float(np.percentile(y_cli, 10)), 2), round(float(np.percentile(y_cli, 90)), 2)],
        "damage_m60_p10_p90": [round(float(np.percentile(y_dmg, 10)), 3), round(float(np.percentile(y_dmg, 90)), 3)],
    }
    return df_s, meta


# ==============================================================================
# 4. GENERADOR DE 4 FIGURAS INDEPENDIENTES DE ALTA RESOLUCIÓN (300 DPI PNG + PDF)
# ==============================================================================
def generar_figuras_publicacion(
    fig_dir: Path,
    trajs_120: Dict[str, pd.DataFrame],
    df_w: pd.DataFrame,
    w_bif: float,
    df_rec: pd.DataFrame,
    df_sobol: pd.DataFrame,
) -> List[str]:
    """Genera 4 figuras limpias (300 DPI PNG + PDF vectorial) con leyendas fuera del área de curvas."""
    if not TIENE_MPL:
        return []

    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
    })

    creadas: List[str] = []

    # ---- FIGURA 1: Trayectorias 4 Regímenes (0-120 meses, leyenda externa superior) ----
    estilos = [
        ("01_Base_Premium_Wage_130", "Base: Premium Wage (w = 1.30)", "#008080", "-", 2.3),
        ("02_Stress_Market_Wage_101_isdb", "Scenario 1: Market Wage Stress (w = 1.01)", "#0f2648", "--", 2.0),
        ("04_Hypergrowth_2a_Filtered_Prospects", "Scenario 2a: Filtered Marketing (+45 prosp/mo)", "#c47c10", "-.", 2.0),
        ("05_Hypergrowth_2b_Direct_Bypass_Homejoy", "Scenario 2b: Direct Subsidy Bypass (Homejoy)", "#c02e26", ":", 2.3),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6), sharex=True)
    paneles = [
        ("Active_Clients", "(a) Active Recurring Clients (Clients)"),
        ("supervision_load_ratio", "(b) Supervision Load Ratio (SLR, dmnl)"),
        ("Dano_Acumulado_Calidad", "(c) Accumulated Reputational Damage (D, 0–1)"),
        ("calidad_operativa", "(d) Overall Operational Quality (0–1)"),
    ]
    handles_leg, labels_leg = [], []
    for ax, (col, tit) in zip(axes.flat, paneles):
        for key, lbl, color, ls, lw in estilos:
            df = trajs_120[key]
            line, = ax.plot(df["Month"], df[col], label=lbl, color=color, linestyle=ls, linewidth=lw)
            if col == "Active_Clients":
                handles_leg.append(line)
                labels_leg.append(lbl)
        if col == "supervision_load_ratio":
            ax.axhline(1.20, color="#64748b", linestyle=":", linewidth=1.2)
        ax.axvline(60, color="#94a3b8", linestyle="--", linewidth=1.0)
        ax.set_title(tit, pad=7)
        ax.grid(True, alpha=0.8)
        ax.set_xlim(0, 120)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[1, 0].set_xlabel("Simulation Time (Months)")
    axes[1, 1].set_xlabel("Simulation Time (Months)")
    fig.legend(
        handles_leg, labels_leg,
        loc="upper center", bbox_to_anchor=(0.5, 0.995),
        ncol=2, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=9.0,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.90])
    for ext in ("png", "pdf"):
        out = fig_dir / f"Figure_1_Dynamic_Regimes_120m.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        creadas.append(out.name)
    plt.close(fig)

    # ---- FIGURA 2: Umbral de Bifurcación Salarial w* = 1.20 ----
    fig, ax1 = plt.subplots(figsize=(8.6, 4.9))
    l1, = ax1.plot(df_w["Wage_Ratio_w"], df_w["Clients_M60"], marker="o", color="#008080", lw=2.2, label="Active Clients at Month 60")
    l2, = ax1.plot(df_w["Wage_Ratio_w"], df_w["Clients_M120"], marker="s", color="#0f2648", lw=2.0, ls="--", label="Active Clients at Month 120")
    ax1.axhline(50.0, color="#64748b", ls=":", lw=1.2)
    if not math.isnan(w_bif):
        ax1.axvline(w_bif, color="#c02e26", ls="--", lw=1.6)
        ax1.axvspan(0.80, w_bif, color="#fee2e2", alpha=0.35)
        ax1.axvspan(w_bif, 1.50, color="#ccfbf1", alpha=0.30)
    ax1.set_xlabel("Relative Wage Ratio (w)")
    ax1.set_ylabel("Active Recurring Clients")
    ax1.set_title(f"Wage-Driven Regime Bifurcation Threshold (w* = {w_bif:.2f})", pad=26)
    ax1.grid(True, alpha=0.8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(handles=[l1, l2], loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=2, frameon=True, facecolor="#f8fafc")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        out = fig_dir / f"Figure_2_Wage_Bifurcation_Threshold.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        creadas.append(out.name)
    plt.close(fig)

    # ---- FIGURA 3: Límites de Service Recovery (Barrido tau_recovery) ----
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    x = np.arange(len(df_rec))
    w_bar = 0.36
    b1 = ax.bar(x - w_bar / 2, df_rec["Clients_M60"], width=w_bar, color="#008080", label="Active Clients (Month 60)")
    b2 = ax.bar(x + w_bar / 2, df_rec["Clients_M120"], width=w_bar, color="#0f2648", label="Active Clients (Month 120)")
    ax.axhline(50.0, color="#c02e26", ls="--", lw=1.4, label="Initial Baseline (50 Clients)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(v)} mo" for v in df_rec["Tau_Recovery_mo"]])
    ax.set_xlabel("Reputational Damage Recovery Time (months)")
    ax.set_ylabel("Active Recurring Clients")
    ax.set_title("Limits of Service Recovery Under Market-Parity Wages (w = 1.01)", pad=26)
    ax.grid(True, axis="y", alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=3, frameon=True, facecolor="#f8fafc", fontsize=8.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        out = fig_dir / f"Figure_3_Service_Recovery_Limits.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        creadas.append(out.name)
    plt.close(fig)

    # ---- FIGURA 4: Sensibilidad Global Sobol (N = 2,304, IC 95%) ----
    if not df_sobol.empty:
        df_plot = df_sobol.iloc[::-1].copy()
        fig, ax = plt.subplots(figsize=(8.8, 4.9))
        y_pos = np.arange(len(df_plot))
        h = 0.36
        ax.barh(y_pos + h / 2, df_plot["ST_ClientsM60"], xerr=df_plot["ST_ClientsM60_conf"], height=h, color="#008080", capsize=3, label="Total-Order Sobol ST (Active Clients M60)")
        ax.barh(y_pos - h / 2, df_plot["ST_DamageM60"], xerr=df_plot["ST_DamageM60_conf"], height=h, color="#c02e26", capsize=3, label="Total-Order Sobol ST (Accumulated Damage M60)")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(df_plot["Parametro"])
        ax.set_xlabel("Total-Order Sobol Index (ST ± 95% CI)")
        ax.set_title("Global Sensitivity Analysis Across 7 Structural Parameters (N = 2,304)", pad=26)
        ax.grid(True, axis="x", alpha=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=2, frameon=True, facecolor="#f8fafc", fontsize=8.5)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            out = fig_dir / f"Figure_4_Sobol_Global_Sensitivity.{ext}"
            fig.savefig(out, dpi=300, bbox_inches="tight")
            creadas.append(out.name)
        plt.close(fig)

    return creadas


def main() -> None:
    parser = argparse.ArgumentParser(description="Motor SSOT v2 (1C + Paridad .isdb + Barlas + Sobol + Figuras 300 DPI).")
    parser.add_argument("--n-sobol", type=int, default=256)
    args = parser.parse_args()

    try:
        mod_dir = Path(__file__).resolve().parent
        proy_dir = mod_dir.parent
        csv_dir = mod_dir / "corridas_csv"
        ssot_dir = proy_dir / "ssot"
        fig_dir = proy_dir / "figuras_publicacion"
        csv_dir.mkdir(parents=True, exist_ok=True)
        ssot_dir.mkdir(parents=True, exist_ok=True)

        print("=========================================================================")
        print(" 🚀 METIS LAB — MOTOR SSOT v2 (1C DOBLE HYPERGROWTH + .ISDB + FIGURAS)")
        print("=========================================================================")

        isdb_path = mod_dir / "TrustTebal2julio2026.isdb"

        # 1. Los 7 escenarios (60m y 120m)
        res_rows = []
        trajs_60: Dict[str, pd.DataFrame] = {}
        trajs_120: Dict[str, pd.DataFrame] = {}
        for nom, ov in ESCENARIOS.items():
            df60 = simular(ov, tf=60.0, dt=0.03125, metodo="RK4")
            df120 = simular(ov, tf=120.0, dt=0.03125, metodo="RK4")
            df60.to_csv(csv_dir / f"{nom}_60m.csv", index=False)
            df120.to_csv(csv_dir / f"{nom}_120m.csv", index=False)
            trajs_60[nom] = df60
            trajs_120[nom] = df120
            u60, u120 = df60.iloc[-1], df120.iloc[-1]
            res_rows.append({
                "Escenario": nom,
                "Peak_Clients_60m": round(float(df60["Active_Clients"].max()), 2),
                "Clients_M60": round(float(u60["Active_Clients"]), 2),
                "Clients_M120": round(float(u120["Active_Clients"]), 2),
                "Staff_M60": round(float(u60["Active_Staff"]), 2),
                "Peak_SLR_60m": round(float(df60["supervision_load_ratio"].max()), 3),
                "Max_Damage_D": round(float(df60["Dano_Acumulado_Calidad"].max()), 3),
                "Min_OpQuality": round(float(df60["calidad_operativa"].min()), 3),
                "Max_ChurnFrac": round(float(df60["churn_fraction"].max()), 3),
            })
        df_res = pd.DataFrame(res_rows)

        # 2. Paridad directa contra `.isdb`
        bloque_paridad = "> No se encontró `TrustTebal2julio2026.isdb` en `modelo_stella/`."
        if isdb_path.exists():
            print(f"1. [PARIDAD .ISDB] Verificando paridad directa contra `{isdb_path.name}`...")
            corr_stella = leer_corridas_isdb(isdb_path)
            partes_p = []
            if "Run 1" in corr_stella:
                partes_p.append(tabla_paridad_isdb(trajs_60["01_Base_Premium_Wage_130"], corr_stella["Run 1"], "Stella Run 1 (w=1.30)"))
            if "Run 3" in corr_stella:
                partes_p.append(tabla_paridad_isdb(trajs_60["02_Stress_Market_Wage_101_isdb"], corr_stella["Run 3"], "Stella Run 3 (w=1.0101)"))
            if partes_p:
                bloque_paridad = "\n\n".join(partes_p)

        # 3. Barridos 1D y Sobol
        print("2. [BARRIDOS 1D] Calculando umbral de bifurcación salarial w* y límites de service recovery...")
        df_w, w_bif = ejecutar_barrido_salario()
        df_rec = ejecutar_barrido_recuperacion()
        df_w.to_csv(ssot_dir / "barrido_1d_salario_bifurcacion.csv", index=False)
        df_rec.to_csv(ssot_dir / "barrido_1d_service_recovery.csv", index=False)

        print(f"3. [SOBOL GLOBAL] Ejecutando sensibilidad global (n={args.n_sobol}, N={args.n_sobol*9}, IC 95%)...")
        df_sobol, meta_sob = ejecutar_sobol(n_base=args.n_sobol)
        if not df_sobol.empty:
            df_sobol.to_csv(ssot_dir / "sobol_trust_delay_ijopm.csv", index=False)

        # 4. Figuras independientes 300 DPI PNG + PDF
        print("4. [FIGURAS 300 DPI] Generando 4 figuras independientes (PNG + PDF) para Emerald/IJOPM...")
        figs_creadas = generar_figuras_publicacion(fig_dir, trajs_120, df_w, w_bif, df_rec, df_sobol)

        # Guardar reporte SSOT v2 consolidado
        cols_sob_md = ["Parametro", "S1_ClientsM60", "ST_ClientsM60_CI95", "ST_DamageM60_CI95", "ST_QualityM60_CI95"]
        md = [
            "# SSOT Verificado v2 (`1C, 2A, 3A`) — `2026_trust_delay_servicios_pymes` (IJOPM)",
            f"**Generado:** {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')} | **SSOT:** `TrustTebal2julio2026.stmx` + `.isdb` (RK4, DT=0.03125)\n",
            "## 1. Matriz Comparativa de 7 Escenarios (Incluye Doble Hypergrowth 2a vs. 2b y Barlas)",
            df_res.to_markdown(index=False),
            "\n## 2. Paridad Numérica Exacta Stella Architect (`.isdb`) vs. Testigo Python RK4",
            bloque_paridad,
            f"\n## 3. Barrido 1D de Salario Relativo (`w` en [0.80, 1.50]) — Umbral de Bifurcación `w* = {w_bif}`",
            df_w.to_markdown(index=False),
            "\n## 4. Barrido 1D de Recuperación Reputacional (`damage_recovery_time` en Estrés `w = 1.01`)",
            df_rec.to_markdown(index=False),
            f"\n## 5. Análisis de Sensibilidad Global Sobol (N = {meta_sob.get('n_corridas', 0)}, ±25%, IC 95%)",
            f"- **Metadatos:** `{json.dumps(meta_sob, ensure_ascii=False)}`\n",
            df_sobol[cols_sob_md].to_markdown(index=False) if not df_sobol.empty else "> Sin SALib.",
            "\n## 6. Figuras Independientes de Publicación (`figuras_publicacion/`, 300 DPI PNG + PDF)",
            *[f"- `{fn}`" for fn in figs_creadas],
        ]
        rep_path = ssot_dir / "resumen_experimentos_trust_delay_ijopm.md"
        rep_path.write_text("\n".join(md) + "\n", encoding="utf-8")

        print("\n✅ PARIDAD STELLA (`.isdb`) VS. PYTHON RK4:")
        print(bloque_paridad)
        print("\n✅ RESUMEN DE ESCENARIOS (INCLUYENDO 2a FILTRADO VS. 2b DIRECT BYPASS HOMEJOY):")
        print(df_res[["Escenario", "Peak_Clients_60m", "Clients_M60", "Clients_M120", "Peak_SLR_60m", "Max_Damage_D", "Min_OpQuality"]].to_string(index=False))
        print(f"\n✅ {len(figs_creadas)} archivos de figuras (300 DPI PNG + PDF) guardados en: {fig_dir}")
        print(f"✅ REPORTE SSOT v2 COMPLETO: {rep_path}")
        print("=========================================================================")
    except Exception as exc:
        print(f"[Error] Fallo en experimentos_trust_delay_sobol: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()