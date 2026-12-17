import os
import glob
import shutil
import webbrowser
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import plotly
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from model_tcn import TCN, N_INPUTS, N_HORIZONS, N_QUANTILES
from tcn_train import BATCH_SIZE
from data_pipeline import (
    metadata_from_filename,
    load_raw_data,
    compute_features,
    MultiHorizonDataset,
    WINDOW_SIZE,
    HORIZONS,
    HORIZON_MAX,
)
from evaluation import (
    compute_safety_threshold,
    compute_failure_threshold,
    packet_loss_rate,
    compute_frequency_risk,
    compute_packet_loss_risk,
    compute_latency_risk,
    compute_composite_risk_index,
    compute_true_failures,
    compute_TRF,
    compute_RER,
    compute_fail_coverage,
    compute_warning_reliability,
    compute_mean_detection_delay,
    compute_msis,
    compute_horizon_scaling_law,
    compute_lead_time,
    compute_realized_lead_time,
    compute_trustworthiness_score,
    compute_pareto,
    lead_time_efficiency,
    compute_weighted_utility,
    compute_optimal_horizon,
    compute_userful_horizon,
    compute_cv,
    compute_time_averaged_cv,
    compute_p95_cv,
    compute_lsi,
)

# ================= CONFIGURAÇÕES =================
TEST_DIR = "../../data/test"
MODEL_PATH = "saved_models/tcn_model_v9.pth"
OUTPUT_DIR = "../../results/thesis_complete_dashboard"

os.makedirs(OUTPUT_DIR, exist_ok=True)

THETA_EVAL = 0.7
W_WINDOW = 100
U_MIN = 0.70

TOPOLOGY_LABELS = {
    0.0: "H2H",
    0.2: "M2M",
    0.6: "RTT_M2H",
    0.4: "RTT_H2M",
    0.3: "H2M",
    0.5: "M2H",
}
QOS_LABELS = {0.0: "Best Effort", 1.0: "Reliable"}

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available()
    else "cpu"
)


def ensure_local_plotly_js(output_dir):
    """Copia o plotly.min.js local para a pasta do dashboard (offline e cacheável)."""
    pkg_dir = os.path.dirname(plotly.__file__)
    src_js = os.path.join(pkg_dir, "package_data", "plotly.min.js")
    dst_js = os.path.join(output_dir, "plotly.min.js")
    if os.path.exists(src_js) and not os.path.exists(dst_js):
        shutil.copyfile(src_js, dst_js)


def compute_deadline(latency_data):
    """Eq. 4 (atualizada): Deadline baseado no P99 da latência medida (ms)."""
    return float(np.percentile(latency_data, 99))


def compute_effective_frequency_fixed(a_t_ms, W):
    """Eq. 13: Frequência efetiva calculada estritamente sobre a janela window_ms."""
    window_ms = a_t_ms[-W:]
    elapsed_s = np.sum(window_ms) / 1000.0
    if elapsed_s <= 0:
        return 0.0
    return len(window_ms) / elapsed_s


def process_all_scenarios():
    """Roda inferência uma única vez e extrai séries temporais e métricas agregadas."""
    print(f"Carregando modelo em {DEVICE}...")
    model = TCN().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
    model.eval()

    csv_files = sorted(glob.glob(os.path.join(TEST_DIR, "*.csv")))
    if not csv_files:
        raise ValueError(f"Nenhum CSV encontrado em {TEST_DIR}")

    grouped_scenarios = {label: [] for label in ["H2H", "M2M", "RTT_M2H", "RTT_H2M"]}
    summary_records = []

    for fp in csv_files:
        print(f"Processando: {os.path.basename(fp)}")
        qos, freq_hz, topology = metadata_from_filename(fp)
        topo_name = TOPOLOGY_LABELS.get(topology, f"Topo_{topology}")
        qos_name = QOS_LABELS.get(qos, str(qos))

        seq_raw, tx_raw, rx_raw = load_raw_data(fp)
        features = compute_features(seq_raw, rx_raw, tx_raw, qos=qos, topology=topology, freq=freq_hz)

        dataset = MultiHorizonDataset(features_array=features, window_size=WINDOW_SIZE, max_horizon=HORIZON_MAX)
        if len(dataset) == 0:
            continue

        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
        preds_list = []
        with torch.no_grad():
            for Xb, _ in loader:
                preds_list.append(model(Xb.to(DEVICE)).cpu().numpy())
        preds = np.concatenate(preds_list, axis=0)

        N = preds.shape[0]
        start_offset = WINDOW_SIZE - 1
        end_offset = start_offset + N

        latency_now = features[start_offset:end_offset, 0]
        a_t_aligned = features[start_offset:end_offset, 1]
        delta_seq_aligned = features[start_offset:end_offset, 2]

        a_t_full = features[:, 1]
        delta_full = features[:, 2]

        D_ms = compute_deadline(latency_now)
        tau = compute_safety_threshold(D_ms)
        F = compute_failure_threshold(D_ms)
        true_failures = compute_true_failures(latency_now, D_ms)

        r_F_arr = np.zeros(N)
        r_P_arr = np.zeros(N)
        p_loss_arr = np.zeros(N)
        curr_r_F, curr_r_P, curr_p_loss = 0.0, 0.0, 0.0

        for t in range(N):
            if t >= W_WINDOW and (t % W_WINDOW == 0 or t == W_WINDOW):
                idx_end = t + start_offset
                idx_start = max(0, idx_end - W_WINDOW)
                f_eff = compute_effective_frequency_fixed(a_t_full[idx_start:idx_end], W_WINDOW)
                if f_eff > 0:
                    curr_r_F = compute_frequency_risk(freq_hz, f_eff)
                curr_p_loss = packet_loss_rate(delta_full[idx_start:idx_end], W_WINDOW)
                curr_r_P = compute_packet_loss_risk(curr_p_loss, p_fail=0.10)
            r_F_arr[t] = curr_r_F
            r_P_arr[t] = curr_r_P
            p_loss_arr[t] = curr_p_loss * 100.0

        horizons_data = {}
        msis_h, trust_h, lead_nom_h, utility_05_h = {}, {}, {}, {}
        temp_rows = []

        for h_idx, h in enumerate(HORIZONS):
            p05 = preds[:, h_idx, 0]
            p50 = preds[:, h_idx, 1]
            p95 = preds[:, h_idx, 2]
            y_true_h = features[start_offset + h : end_offset + h, 0]

            r_L = compute_latency_risk(p95, tau, F)
            RI = compute_composite_risk_index(r_L, r_F_arr, r_P_arr, w_F=0.2, w_P=0.2)

            trf = compute_TRF(RI, THETA_EVAL)
            rer = compute_RER(RI, true_failures, h, THETA_EVAL)
            c_fail = compute_fail_coverage(RI, true_failures, h, THETA_EVAL)
            r_warn = compute_warning_reliability(RI, true_failures, THETA_EVAL, h)
            det_delay = compute_mean_detection_delay(RI, true_failures, h, THETA_EVAL)
            msis = compute_msis(y_true_h, p05, p95)

            lt_nom = compute_lead_time(h, freq_hz)
            lt_real_arr = compute_realized_lead_time(a_t_full, h)[start_offset:end_offset]
            lt_real_mean = float(np.nanmean(lt_real_arr))
            u_trust = compute_trustworthiness_score(c_fail, r_warn)

            cv_series = compute_cv(RI, W_WINDOW).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            cv_mean = float(compute_time_averaged_cv(cv_series, W_WINDOW))
            cv_p95 = float(compute_p95_cv(cv_series, W_WINDOW))
            lsi = float(compute_lsi(RI))

            msis_h[h] = max(msis, 1e-6)
            trust_h[h] = u_trust
            lead_nom_h[h] = lt_nom

            horizons_data[h] = {
                "p05": p05,
                "p50": p50,
                "p95": p95,
                "y_true": y_true_h,
                "r_L": r_L,
                "RI": RI,
                "msis": msis,
                "c_fail": c_fail,
                "r_warn": r_warn,
                "u_trust": u_trust,
                "trf": trf,
                "rer": rer,
                "lsi": lsi,
                "lead_ms": lt_nom,
            }

            temp_rows.append({
                "file": os.path.basename(fp),
                "Topology": topo_name,
                "QoS": qos_name,
                "Freq_Hz": freq_hz,
                "Horizon": h,
                "Deadline_P99_ms": D_ms,
                "Lead_Time_Nom_ms": lt_nom,
                "Lead_Time_Real_ms": lt_real_mean,
                "MSIS": msis,
                "U_trust": u_trust,
                "C_fail": c_fail,
                "R_warn": r_warn,
                "TRF": trf,
                "RER": rer,
                "Mean_Det_Delay_steps": float(det_delay),
                "CV_mean": cv_mean,
                "CV_p95": cv_p95,
                "LSI": lsi,
            })

        gamma, _ = compute_horizon_scaling_law(msis_h, HORIZONS)
        h_max = max(HORIZONS)
        lt_max = lead_nom_h[h_max]
        trust_max = trust_h[h_max]

        for h in HORIZONS:
            utility_05_h[h] = compute_weighted_utility(trust_h[h], lead_nom_h[h], lt_max, alpha=0.5)

        h_opt_05 = compute_optimal_horizon(utility_05_h)
        h_useful = compute_userful_horizon(msis_h, trust_h, u_min=U_MIN)

        for row in temp_rows:
            h = row["Horizon"]
            row["Gamma_Scaling"] = float(gamma)
            row["Eta_Efficiency"] = float(lead_time_efficiency(trust_h[h], trust_max, lead_nom_h[h]))
            row["Utility_alpha05"] = float(utility_05_h[h])
            row["Optimal_H_alpha05"] = int(h_opt_05)
            row["Useful_H"] = int(h_useful)
            summary_records.append(row)

        grouped_scenarios.setdefault(topo_name, []).append({
            "basename": os.path.basename(fp),
            "topo_name": topo_name,
            "qos": qos,
            "qos_name": qos_name,
            "freq_hz": freq_hz,
            "N": N,
            "D_ms": D_ms,
            "tau": tau,
            "a_t": a_t_aligned,
            "delta_seq": delta_seq_aligned,
            "p_loss": p_loss_arr,
            "r_F": r_F_arr,
            "r_P": r_P_arr,
            "total_losses": int(np.sum(delta_seq_aligned)),
            "gamma": float(gamma),
            "horizons": horizons_data,
        })

    df_summary = pd.DataFrame(summary_records)
    df_summary.to_csv(os.path.join(OUTPUT_DIR, "summary_all_metrics.csv"), index=False)
    grouped_scenarios = {k: v for k, v in grouped_scenarios.items() if len(v) > 0}
    return df_summary, grouped_scenarios


def _navbar_html(topo_names, first_scen_map, active_page):
    links = [f'<a class="nav-link {"active" if active_page == "GLOBAL" else ""}" href="index.html">📊 Visão Global (QP1–QP4)</a>']
    for t in topo_names:
        target_href = first_scen_map.get(t, "index.html")
        links.append(f'<a class="nav-link {"active" if active_page == t else ""}" href="{target_href}">📈 {t.replace("_", " ")} (Temporal)</a>')
    return " ".join(links)


def build_global_index_page(df, topo_names, first_scen_map):
    """Gera index.html com as 4 abas globais (MSIS, Pareto, Alertas QP3, Estabilidade LSI)."""
    agg_df = df.groupby(["Topology", "QoS", "Freq_Hz", "Horizon"], as_index=False).mean(numeric_only=True)

    fig1 = px.line(
        agg_df, x="Horizon", y="MSIS", color="Freq_Hz", line_dash="QoS",
        facet_col="Topology", facet_col_wrap=2, markers=True,
        title="QP1/QP2: Acurácia Probabilística (MSIS) por Horizonte, Frequência e Topologia",
        labels={"Horizon": "Horizonte (passos)", "MSIS": "MSIS (menor = melhor)", "Freq_Hz": "Freq (Hz)"},
        template="plotly_white", height=700,
    )
    fig1.add_hline(y=1.0, line_dash="dash", line_color="#dc2626", annotation_text="Baseline Naive (1.0)")

    trust_map = {i: agg_df.loc[i, "U_trust"] for i in agg_df.index}
    lt_map = {i: agg_df.loc[i, "Lead_Time_Nom_ms"] for i in agg_df.index}
    pareto_indices = set(compute_pareto(trust_map, lt_map))
    agg_df["Is_Pareto"] = ["Pareto Ótimo" if i in pareto_indices else "Dominado" for i in agg_df.index]

    fig2 = px.scatter(
        agg_df, x="Lead_Time_Nom_ms", y="U_trust", color="Topology", symbol="Is_Pareto", size="Freq_Hz",
        hover_data=["QoS", "Freq_Hz", "Horizon", "MSIS", "C_fail", "R_warn"],
        title="QP2: Fronteira de Pareto — Lead-Time Físico (ms) vs. Trustworthiness (U_trust)",
        labels={"Lead_Time_Nom_ms": "Lead-Time Nominal (ms)", "U_trust": "U_trust [0, 1]"},
        template="plotly_white", height=640,
    )

    fig3 = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            "Cobertura de Falhas (C_fail) — Maior é melhor",
            "Precisão dos Alertas (R_warn) — Maior é melhor",
            "Taxa de Falso Alarme (RER) — Menor é melhor",
            "Tempo em Estado de Risco (TRF)",
        ),
        vertical_spacing=0.14, horizontal_spacing=0.08,
    )
    topo_agg = agg_df.groupby(["Topology", "Horizon"], as_index=False).mean(numeric_only=True)
    colors = {"H2H": "#2563eb", "M2M": "#16a34a", "RTT_H2M": "#f59e0b", "RTT_M2H": "#dc2626"}
    for topo in topo_agg["Topology"].unique():
        sub = topo_agg[topo_agg["Topology"] == topo]
        c = colors.get(topo, "#334155")
        fig3.add_trace(go.Scatter(x=sub["Horizon"], y=sub["C_fail"], mode="lines+markers", name=topo, line=dict(color=c), legendgroup=topo), row=1, col=1)
        fig3.add_trace(go.Scatter(x=sub["Horizon"], y=sub["R_warn"], mode="lines+markers", name=topo, line=dict(color=c), legendgroup=topo, showlegend=False), row=1, col=2)
        fig3.add_trace(go.Scatter(x=sub["Horizon"], y=sub["RER"], mode="lines+markers", name=topo, line=dict(color=c), legendgroup=topo, showlegend=False), row=2, col=1)
        fig3.add_trace(go.Scatter(x=sub["Horizon"], y=sub["TRF"], mode="lines+markers", name=topo, line=dict(color=c), legendgroup=topo, showlegend=False), row=2, col=2)
    fig3.update_layout(title="QP3: Detecção Antecipada e Falsos Alarmes por Topologia e Horizonte", template="plotly_white", height=700)

    stab_df = agg_df[agg_df["Horizon"] == 5]
    fig4 = px.bar(
        stab_df, x="Freq_Hz", y="LSI", color="QoS", barmode="group",
        facet_col="Topology", facet_col_wrap=2, hover_data=["CV_mean", "CV_p95"],
        title="QP4: Longitudinal Stability Index (LSI) por Topologia, Frequência e QoS (h=5)",
        labels={"Freq_Hz": "Frequência (Hz)", "LSI": "LSI (ideal ≈ 1.0)"},
        template="plotly_white", height=660,
    )
    fig4.add_hline(y=0.8, line_dash="dash", line_color="#dc2626", annotation_text="Limiar Estabilidade (0.8)")

    tabs = [
        ("1. Acurácia & Lei de Escala (MSIS)", fig1),
        ("2. Fronteira de Pareto (Lead-Time vs U_trust)", fig2),
        ("3. Alertas & Falsos Alarmes (QP3)", fig3),
        ("4. Estabilidade Longitudinal (LSI - QP4)", fig4),
    ]
    btns_html, divs_html = [], []
    for idx, (label, fig) in enumerate(tabs):
        div_html = fig.to_html(full_html=False, include_plotlyjs=False)
        btns_html.append(f'<button class="tab-btn {"active" if idx == 0 else ""}" onclick="openTab(event, \'t{idx}\')">{label}</button>')
        divs_html.append(f'<div id="t{idx}" class="tab-content" style="display:{"block" if idx == 0 else "none"};">{div_html}</div>')

    page = f"""<!DOCTYPE html>
<html lang="pt-br">
<head>
    <meta charset="UTF-8">
    <title>Dissertação ROS 2 — Painel Global & Temporal</title>
    <script src="plotly.min.js"></script>
    <style>
        * {{ box-sizing: border-box; }}
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #f1f5f9; }}
        .topbar {{ background: #0f172a; color: white; padding: 12px 24px; display: flex; flex-wrap: wrap; align-items: center; gap: 8px; position: sticky; top: 0; z-index: 1000; }}
        .nav-link {{ color: #cbd5e1; text-decoration: none; padding: 8px 14px; border-radius: 6px; background: #1e293b; font-weight: 600; font-size: 0.9rem; }}
        .nav-link:hover {{ background: #334155; color: white; }}
        .nav-link.active {{ background: #2563eb; color: white; }}
        .tab-bar {{ display: flex; gap: 8px; background: #e2e8f0; padding: 10px 24px 0 24px; border-bottom: 2px solid #cbd5e1; }}
        .tab-btn {{ padding: 10px 18px; border: none; border-radius: 6px 6px 0 0; background: #cbd5e1; color: #334155; font-weight: 600; cursor: pointer; font-size: 0.9rem; }}
        .tab-btn.active {{ background: white; color: #0f172a; }}
        .tab-content {{ background: white; padding: 20px 24px; margin: 16px 24px; border-radius: 8px; box-shadow: 0 1px 4px rgba(0,0,0,0.08); }}
    </style>
</head>
<body>
    <div class="topbar">{_navbar_html(topo_names, first_scen_map, "GLOBAL")}</div>
    <div class="tab-bar">{"".join(btns_html)}</div>
    {"".join(divs_html)}
    <script>
        function openTab(evt, id) {{
            document.querySelectorAll(".tab-content").forEach(e => e.style.display = "none");
            document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
            document.getElementById(id).style.display = "block";
            evt.currentTarget.classList.add("active");
            window.dispatchEvent(new Event('resize'));
        }}
    </script>
</body>
</html>"""

    index_path = os.path.join(OUTPUT_DIR, "index.html")
    with open(index_path, "w", encoding="utf-8") as f:
        f.write(page)
    return index_path


def _clean_layout(title_text, y_title, height=280, y_range=None):
    layout = dict(
        title=dict(text=f"<b>{title_text}</b>", font=dict(size=13), x=0.01, y=0.95),
        height=height,
        template="plotly_white",
        hovermode="closest",
        margin=dict(l=60, r=45, t=60, b=38),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, font=dict(size=11)),
        yaxis=dict(title=y_title, gridcolor="#f1f5f9"),
        xaxis=dict(showgrid=True, gridcolor="#f1f5f9"),
    )
    if y_range is not None:
        layout["yaxis"]["range"] = y_range
    return layout


def build_topology_temporal_pages(grouped_scenarios, topo_names, first_scen_map):
    """
    Gera 1 HTML ultrarrápido por cenário com alinhamento rígido entre os painéis,
    botões de horizonte posicionados à esquerda e legendas limpas sem sobreposição.
    """
    h_colors = {1: "#2563eb", 5: "#16a34a", 10: "#f59e0b", 20: "#dc2626"}

    # Margem esquerda fixa em 115px em TODOS os gráficos temporais para alinhar o eixo X perfeitamente
    FIXED_MARGIN_L = 115
    FIXED_MARGIN_R = 35

    for topo_name, items in grouped_scenarios.items():
        items.sort(key=lambda x: (x["qos"], x["freq_hz"]))

        scen_files = []
        for idx, it in enumerate(items):
            fname = f"scen_{topo_name}_{idx}.html"
            qos_short = "BE" if it["qos"] == 0.0 else "REL"
            tab_label = f"{qos_short} {it['freq_hz']:.0f}Hz"
            scen_files.append((fname, tab_label, it["qos"]))

        for idx, it in enumerate(items):
            current_fname, _, _ = scen_files[idx]
            x_idx = np.arange(it["N"])
            D_ms = it["D_ms"]
            tau_ms = it["tau"]

            # =========================================================================
            # ABA INTERNA 1A: PAINEL DE 3 SUBPLOTS (LATÊNCIA -> RISK INDEX -> ESTADOS)
            # =========================================================================
            fig_antecipacao = make_subplots(
                rows=3,
                cols=1,
                shared_xaxes=True,
                vertical_spacing=0.06,
                row_heights=[0.42, 0.36, 0.22],
                subplot_titles=(
                    "Latência Real vs. Predição P95 e Limiares",
                    "Risk Index Contínuo (RI) e Marcadores de Evento",
                    "Linha do Tempo de Estados Operacionais",
                ),
            )

            # Linhas de referência na legenda (evita texto colidindo dentro do gráfico)
            fig_antecipacao.add_trace(
                go.Scatter(
                    x=[x_idx[0], x_idx[-1]], y=[tau_ms, tau_ms], mode="lines",
                    line=dict(color="#16a34a", width=1.2, dash="dot"),
                    name=f"τ Safety ({tau_ms:.2f}ms)",
                ),
                row=1, col=1,
            )
            fig_antecipacao.add_trace(
                go.Scatter(
                    x=[x_idx[0], x_idx[-1]], y=[D_ms, D_ms], mode="lines",
                    line=dict(color="#dc2626", width=1.2, dash="dash"),
                    name=f"F Failure ({D_ms:.2f}ms)",
                ),
                row=1, col=1,
            )

            traces_per_h_panel = 8
            for h in HORIZONS:
                hd = it["horizons"][h]
                vis = (h == 5)

                y_true = hd["y_true"]
                p95 = hd["p95"]
                ri = hd["RI"]

                is_warn = ri >= 0.4
                is_fail = y_true >= D_ms
                is_norm = (~is_warn) & (~is_fail)

                warn_x = x_idx[is_warn]
                fail_x = x_idx[is_fail]

                # Subplot 1: Actual Latency vs P95 Prediction
                fig_antecipacao.add_trace(
                    go.Scatter(
                        x=x_idx, y=y_true, mode="lines",
                        line=dict(color="#1e293b", width=1.15),
                        name="Actual Latency", visible=vis,
                    ),
                    row=1, col=1,
                )
                fig_antecipacao.add_trace(
                    go.Scatter(
                        x=x_idx, y=p95, mode="lines",
                        line=dict(color="#2563eb", width=1.15),
                        name="P95 Prediction", visible=vis,
                    ),
                    row=1, col=1,
                )

                # Subplot 2: Risk Index + Marcadores
                fig_antecipacao.add_trace(
                    go.Scatter(
                        x=x_idx, y=ri, mode="lines",
                        line=dict(color="#dc2626", width=1.3),
                        name="Risk Index (RI)", visible=vis,
                    ),
                    row=2, col=1,
                )
                fig_antecipacao.add_trace(
                    go.Scatter(
                        x=warn_x, y=np.full(len(warn_x), 0.04), mode="markers",
                        marker=dict(symbol="triangle-up", size=6, color="#16a34a"),
                        name="Warning (RI≥0.4)", visible=vis,
                    ),
                    row=2, col=1,
                )
                fig_antecipacao.add_trace(
                    go.Scatter(
                        x=fail_x, y=np.full(len(fail_x), 1.05), mode="markers",
                        marker=dict(symbol="triangle-down", size=7, color="#dc2626"),
                        name="Failure (L≥F)", visible=vis,
                    ),
                    row=2, col=1,
                )

                # Subplot 3: Timeline de Estados
                fig_antecipacao.add_trace(
                    go.Scatter(
                        x=x_idx, y=np.where(is_norm, 1.0, np.nan), mode="markers",
                        marker=dict(symbol="square", size=5, color="#4ade80"),
                        name="Normal", visible=vis,
                    ),
                    row=3, col=1,
                )
                fig_antecipacao.add_trace(
                    go.Scatter(
                        x=x_idx, y=np.where(is_warn, 2.0, np.nan), mode="markers",
                        marker=dict(symbol="square", size=5, color="#facc15"),
                        name="Warning (Pred)", visible=vis,
                    ),
                    row=3, col=1,
                )
                fig_antecipacao.add_trace(
                    go.Scatter(
                        x=x_idx, y=np.where(is_fail, 3.0, np.nan), mode="markers",
                        marker=dict(symbol="square", size=6, color="#ef4444"),
                        name="Failure (Actual)", visible=vis,
                    ),
                    row=3, col=1,
                )

            # Faixas de risco no Subplot 2
            fig_antecipacao.add_hrect(y0=0.0, y1=0.4, fillcolor="#22c55e", opacity=0.07, line_width=0, row=2, col=1)
            fig_antecipacao.add_hrect(y0=0.4, y1=0.7, fillcolor="#f97316", opacity=0.08, line_width=0, row=2, col=1)
            fig_antecipacao.add_hrect(y0=0.7, y1=1.0, fillcolor="#ef4444", opacity=0.09, line_width=0, row=2, col=1)
            fig_antecipacao.add_hline(y=0.4, line_dash="dash", line_color="#f59e0b", line_width=1.0, row=2, col=1)
            fig_antecipacao.add_hline(y=0.7, line_dash="dash", line_color="#dc2626", line_width=1.0, row=2, col=1)

            # Botões de horizonte (2 traços fixos sempre visíveis + 8 do horizonte escolhido)
            buttons_panel = []
            for idx_h, h in enumerate(HORIZONS):
                mask = [True, True] + [False] * (len(HORIZONS) * traces_per_h_panel)
                for k in range(traces_per_h_panel):
                    mask[2 + idx_h * traces_per_h_panel + k] = True
                hd = it["horizons"][h]
                n_warns = int(np.sum(hd["RI"] >= 0.4))
                n_fails = int(np.sum(hd["y_true"] >= D_ms))
                buttons_panel.append(dict(
                    label=f"h={h} ({hd['lead_ms']:.0f}ms)",
                    method="update",
                    args=[
                        {"visible": mask},
                        {
                            "title.text": (
                                f"<b>1A. Correlação Latência × Risk Index × Antecipação — h={h} ({hd['lead_ms']:.0f} ms)</b> "
                                f"<span style='font-size:12px; color:#475569;'>| Warnings: {n_warns} | Failures: {n_fails} | C_fail: {hd['c_fail']:.2f} | R_warn: {hd['r_warn']:.2f}</span>"
                            )
                        },
                    ],
                ))

            hd5 = it["horizons"][5]
            n_w5 = int(np.sum(hd5["RI"] >= 0.4))
            n_f5 = int(np.sum(hd5["y_true"] >= D_ms))
            fig_antecipacao.update_layout(
                title=dict(
                    text=(
                        f"<b>1A. Correlação Latência × Risk Index × Antecipação — h=5 ({hd5['lead_ms']:.0f} ms)</b> "
                        f"<span style='font-size:12px; color:#475569;'>| Warnings: {n_w5} | Failures: {n_f5} | C_fail: {hd5['c_fail']:.2f} | R_warn: {hd5['r_warn']:.2f}</span>"
                    ),
                    font=dict(size=13),
                    x=0.0,
                    xref="paper",
                    y=0.985,
                ),
                height=760,
                template="plotly_white",
                hovermode="closest",
                margin=dict(l=FIXED_MARGIN_L, r=FIXED_MARGIN_R, t=115, b=45),
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="right",
                    x=1.0,
                    font=dict(size=10.5),
                    bgcolor="rgba(255,255,255,0.9)",
                ),
                updatemenus=[dict(
                    type="buttons",
                    direction="right",
                    x=0.0,
                    xanchor="left",
                    y=1.095,
                    yanchor="bottom",
                    buttons=buttons_panel,
                    active=1,
                    bgcolor="#f1f5f9",
                    font=dict(size=11),
                )],
            )
            fig_antecipacao.update_yaxes(title_text="Latência (ms)", row=1, col=1)
            fig_antecipacao.update_yaxes(title_text="Risk Index", range=[-0.05, 1.15], row=2, col=1)
            fig_antecipacao.update_yaxes(
                tickmode="array",
                tickvals=[1.0, 2.0, 3.0],
                ticktext=["Normal", "Warning", "Failure"],
                range=[0.5, 3.5],
                row=3,
                col=1,
            )
            fig_antecipacao.update_xaxes(title_text="Passo Temporal t (amostras)", row=3, col=1)

            # =========================================================================
            # ABA INTERNA 1B: GRÁFICO EXTRA PARA PERCENTIL P05, P50 E P95
            # =========================================================================
            fig_quantis = go.Figure()
            fig_quantis.add_trace(
                go.Scatter(
                    x=[x_idx[0], x_idx[-1]], y=[D_ms, D_ms], mode="lines",
                    line=dict(color="#dc2626", width=1.2, dash="dash"),
                    name=f"Deadline F ({D_ms:.2f}ms)",
                )
            )

            traces_q = 6
            for h in HORIZONS:
                hd = it["horizons"][h]
                vis = (h == 5)
                fig_quantis.add_trace(go.Scatter(x=x_idx, y=hd["p95"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip", visible=vis))
                fig_quantis.add_trace(go.Scatter(
                    x=x_idx, y=hd["p05"], mode="lines", line=dict(width=0),
                    fill="tonexty", fillcolor="rgba(37, 99, 235, 0.16)",
                    name="Faixa [P05, P95]", visible=vis,
                ))
                fig_quantis.add_trace(go.Scatter(
                    x=x_idx, y=hd["y_true"], mode="lines",
                    line=dict(color="#0f172a", width=1.1), name="Latência Medida", visible=vis,
                ))
                fig_quantis.add_trace(go.Scatter(
                    x=x_idx, y=hd["p05"], mode="lines",
                    line=dict(color="#0284c7", width=1.0, dash="dot"), name="P05 (Inferior)", visible=vis,
                ))
                fig_quantis.add_trace(go.Scatter(
                    x=x_idx, y=hd["p50"], mode="lines",
                    line=dict(color="#16a34a", width=1.1), name="P50 (Mediana)", visible=vis,
                ))
                fig_quantis.add_trace(go.Scatter(
                    x=x_idx, y=hd["p95"], mode="lines",
                    line=dict(color="#f97316", width=1.0, dash="dash"), name="P95 (Superior)", visible=vis,
                ))

            buttons_q = []
            for idx_h, h in enumerate(HORIZONS):
                mask = [True] + [False] * (len(HORIZONS) * traces_q)
                for k in range(traces_q):
                    mask[1 + idx_h * traces_q + k] = True
                hd = it["horizons"][h]
                buttons_q.append(dict(
                    label=f"h={h} ({hd['lead_ms']:.0f}ms)",
                    method="update",
                    args=[{"visible": mask}, {"title.text": f"<b>1B. Calibração Probabilística: Latência Real vs. Quantis P05, P50 e P95 — h={h} (MSIS: {hd['msis']:.2f})</b>"}],
                ))

            fig_quantis.update_layout(
                title=dict(
                    text=f"<b>1B. Calibração Probabilística: Latência Real vs. Quantis P05, P50 e P95 — h=5 (MSIS: {hd5['msis']:.2f})</b>",
                    font=dict(size=13),
                    x=0.0,
                    xref="paper",
                    y=0.96,
                ),
                height=340,
                template="plotly_white",
                hovermode="closest",
                margin=dict(l=FIXED_MARGIN_L, r=FIXED_MARGIN_R, t=95, b=45),
                yaxis=dict(title="Latência (ms)", gridcolor="#f1f5f9"),
                xaxis=dict(title="Passo Temporal t (amostras)", showgrid=True, gridcolor="#f1f5f9"),
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="right",
                    x=1.0,
                    font=dict(size=10.5),
                    bgcolor="rgba(255,255,255,0.9)",
                ),
                updatemenus=[dict(
                    type="buttons",
                    direction="right",
                    x=0.0,
                    xanchor="left",
                    y=1.13,
                    yanchor="bottom",
                    buttons=buttons_q,
                    active=1,
                    bgcolor="#f1f5f9",
                    font=dict(size=11),
                )],
            )

            # ================= ABA INTERNA 2: RISK INDEX & DECOMPOSIÇÃO =================
            fig2 = go.Figure()
            for h in HORIZONS:
                hd = it["horizons"][h]
                fig2.add_trace(go.Scatter(x=x_idx, y=hd["RI"], mode="lines", line=dict(color=h_colors[h], width=1.2), name=f"RI (h={h} | {hd['lead_ms']:.0f}ms)"))
            fig2.add_hline(y=THETA_EVAL, line_dash="dash", line_color="#334155", line_width=1.1)
            fig2.update_layout(**_clean_layout("2A. Composite Risk Index RI(t, h) — Comparação entre Horizontes", "Risk Index [0, 1]", height=310, y_range=[-0.05, 1.05]))
            fig2.update_layout(margin=dict(l=FIXED_MARGIN_L, r=FIXED_MARGIN_R, t=65, b=40))

            fig3 = go.Figure()
            fig3.add_trace(go.Scatter(x=x_idx, y=it["horizons"][5]["r_L"], mode="lines", line=dict(color="#f97316", width=1.1), name="r_L (Latência P95, h=5)"))
            fig3.add_trace(go.Scatter(x=x_idx, y=it["r_F"], mode="lines", line=dict(color="#16a34a", width=1.2), name="r_F (Déficit Frequência)"))
            fig3.add_trace(go.Scatter(x=x_idx, y=it["r_P"], mode="lines", line=dict(color="#9333ea", width=1.2), name="r_P (Perda de Pacotes)"))
            fig3.update_layout(**_clean_layout("2B. Decomposição dos Riscos Individuais: r_L(t), r_F(t) e r_P(t)", "Risco [0, 1]", height=280, y_range=[-0.05, 1.05]))
            fig3.update_layout(margin=dict(l=FIXED_MARGIN_L, r=FIXED_MARGIN_R, t=65, b=40))

            # ================= ABA INTERNA 3: SINAIS RAW & PERDA DE PACOTES =================
            fig4_iat = go.Figure()
            fig4_iat.add_trace(go.Scatter(x=x_idx, y=it["a_t"], mode="lines", line=dict(color="#0284c7", width=1.0), name="Inter-Arrival Time a(t) [ms]"))
            fig4_iat.update_layout(**_clean_layout("3A. Inter-Arrival Time Bruto a(t) [ms]", "a(t) [ms]", height=290))
            fig4_iat.update_layout(margin=dict(l=FIXED_MARGIN_L, r=FIXED_MARGIN_R, t=65, b=40))

            fig4_loss = make_subplots(specs=[[{"secondary_y": True}]])
            fig4_loss.add_trace(go.Bar(x=x_idx, y=it["delta_seq"], marker_color="#dc2626", opacity=0.75, name="Saltos Δσ(t) [pacotes perdidos]"), secondary_y=False)
            fig4_loss.add_trace(go.Scatter(x=x_idx, y=it["p_loss"], mode="lines", line=dict(color="#7c3aed", width=1.2), name="Taxa Deslizante de Perda p(t) [%]"), secondary_y=True)
            fig4_loss.update_layout(**_clean_layout("3B. Perda de Pacotes: Saltos Δσ(t) e Taxa p(t) [%]", "Δσ (pacotes)", height=280))
            fig4_loss.update_layout(margin=dict(l=FIXED_MARGIN_L, r=55, t=65, b=40))
            fig4_loss.update_yaxes(title_text="Perda [%]", secondary_y=True, showgrid=False)

            # ================= ABA INTERNA 4: RESUMO POR HORIZONTE =================
            fig5 = make_subplots(rows=1, cols=2, subplot_titles=(f"MSIS por Horizonte (γ = {it['gamma']:.3f})", "Confiabilidade (U_trust, C_fail, R_warn)"), horizontal_spacing=0.10)
            h_labels = [f"h={h}<br>({it['horizons'][h]['lead_ms']:.0f}ms)" for h in HORIZONS]
            msis_list = [it["horizons"][h]["msis"] for h in HORIZONS]
            fig5.add_trace(go.Bar(x=h_labels, y=msis_list, marker_color=[h_colors[h] for h in HORIZONS], text=[f"{v:.2f}" for v in msis_list], textposition="auto", showlegend=False), row=1, col=1)
            fig5.add_hline(y=1.0, line_dash="dash", line_color="#dc2626", row=1, col=1)
            fig5.add_trace(go.Scatter(x=h_labels, y=[it["horizons"][h]["u_trust"] for h in HORIZONS], mode="lines+markers", line=dict(color="#0f172a", width=2.2), name="U_trust"), row=1, col=2)
            fig5.add_trace(go.Scatter(x=h_labels, y=[it["horizons"][h]["c_fail"] for h in HORIZONS], mode="lines+markers", line=dict(color="#16a34a", dash="dash"), name="C_fail"), row=1, col=2)
            fig5.add_trace(go.Scatter(x=h_labels, y=[it["horizons"][h]["r_warn"] for h in HORIZONS], mode="lines+markers", line=dict(color="#2563eb", dash="dot"), name="R_warn"), row=1, col=2)
            fig5.update_yaxes(title_text="MSIS", row=1, col=1)
            fig5.update_yaxes(title_text="Score [0, 1]", range=[-0.05, 1.08], row=1, col=2)
            fig5.update_layout(title=dict(text="<b>4. Desempenho Comparativo por Horizonte neste Cenário</b>", font=dict(size=13), x=0.0, xref="paper", y=0.96), height=360, template="plotly_white", margin=dict(l=70, r=40, t=75, b=45), legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1.0))

            h1, h20 = it["horizons"][1], it["horizons"][20]
            kpi_bar = f"""
            <div class="kpi-header">
                <div>
                    <h3>{topo_name.replace('_', ' ')} &bull; {it['qos_name']} &bull; {it['freq_hz']:.0f} Hz</h3>
                    <span class="file-tag">{it['basename']} ({it['N']} amostras)</span>
                </div>
                <div class="kpi-grid">
                    <div class="kpi-card"><span>Deadline F (P99)</span><b>{it['D_ms']:.2f} ms</b></div>
                    <div class="kpi-card"><span>MSIS (h=1 → 20)</span><b>{h1['msis']:.2f} → {h20['msis']:.2f}</b></div>
                    <div class="kpi-card"><span>Escala γ</span><b>{it['gamma']:.3f}</b></div>
                    <div class="kpi-card"><span>U_trust (h=1 → 20)</span><b>{h1['u_trust']:.2f} → {h20['u_trust']:.2f}</b></div>
                    <div class="kpi-card"><span>LSI (h=5)</span><b>{it['horizons'][5]['lsi']:.3f}</b></div>
                    <div class="kpi-card"><span>Pacotes Perdidos</span><b>{it['total_losses']}</b></div>
                </div>
            </div>
            """

            sub_tabs = [
                ("1. Latência × Risk Index & Quantis [P05, P95]", [fig_antecipacao, fig_quantis], True),
                ("2. Risk Index (Horizontes) & Decomposição", [fig2, fig3], True),
                ("3. Sinais Raw (a(t) & Perdas)", [fig4_iat, fig4_loss], True),
                ("4. Comparação entre Horizontes", [fig5], False),
            ]

            sub_btns, sub_divs = [], []
            for t_idx, (t_label, figs_list, is_sync) in enumerate(sub_tabs):
                active_cls = "active" if t_idx == 0 else ""
                disp_st = "block" if t_idx == 0 else "none"
                sub_btns.append(f'<button class="subtab-btn {active_cls}" onclick="openSubTab(event, \'st_{t_idx}\')">{t_label}</button>')

                inner_cards = []
                for f_i, fg in enumerate(figs_list):
                    sync_c = "sync-time-plot" if is_sync else ""
                    part = fg.to_html(full_html=False, include_plotlyjs=False, div_id=f"p_{t_idx}_{f_i}")
                    inner_cards.append(f'<div class="plot-card {sync_c}">{part}</div>')

                sub_divs.append(f'<div id="st_{t_idx}" class="subtab-panel" style="display:{disp_st};">{"".join(inner_cards)}</div>')

            be_tabs = [
                f'<a class="scen-tab {"active" if fn == current_fname else ""}" href="{fn}">{lbl}</a>'
                for fn, lbl, q in scen_files if q == 0.0
            ]
            rel_tabs = [
                f'<a class="scen-tab {"active" if fn == current_fname else ""}" href="{fn}">{lbl}</a>'
                for fn, lbl, q in scen_files if q == 1.0
            ]

            scen_bar_html = f"""
            <div class="scen-tabs-bar">
                <div class="scen-group">
                    <span class="group-badge be">Best Effort:</span>
                    {"".join(be_tabs)}
                </div>
                <div class="scen-group">
                    <span class="group-badge rel">Reliable:</span>
                    {"".join(rel_tabs)}
                </div>
            </div>
            """

            page = f"""<!DOCTYPE html>
<html lang="pt-br">
<head>
    <meta charset="UTF-8">
    <title>{topo_name} | {it['qos_name']} {it['freq_hz']:.0f}Hz</title>
    <script src="plotly.min.js"></script>
    <style>
        * {{ box-sizing: border-box; }}
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #f1f5f9; color: #0f172a; }}
        .topbar {{ background: #0f172a; color: white; padding: 10px 24px; display: flex; flex-wrap: wrap; align-items: center; gap: 8px; position: sticky; top: 0; z-index: 1000; }}
        .nav-links {{ display: flex; gap: 8px; flex-wrap: wrap; }}
        .nav-link {{ color: #cbd5e1; text-decoration: none; padding: 7px 14px; border-radius: 6px; background: #1e293b; font-weight: 600; font-size: 0.9rem; }}
        .nav-link:hover {{ background: #334155; color: white; }}
        .nav-link.active {{ background: #2563eb; color: white; }}

        .scen-tabs-bar {{ background: #e2e8f0; padding: 8px 24px; display: flex; flex-wrap: wrap; gap: 16px; align-items: center; border-bottom: 1px solid #cbd5e1; }}
        .scen-group {{ display: flex; flex-wrap: wrap; gap: 5px; align-items: center; }}
        .group-badge {{ font-size: 0.78rem; font-weight: 700; text-transform: uppercase; padding: 3px 8px; border-radius: 4px; }}
        .group-badge.be {{ background: #ede9fe; color: #6d28d9; }}
        .group-badge.rel {{ background: #dbeafe; color: #1d4ed8; }}
        .scen-tab {{ text-decoration: none; padding: 5px 11px; border-radius: 5px; font-size: 0.84rem; font-weight: 600; background: #f8fafc; color: #334155; border: 1px solid #cbd5e1; transition: 0.12s; }}
        .scen-tab:hover {{ background: #ffffff; border-color: #94a3b8; }}
        .scen-tab.active {{ background: #0f172a; color: #ffffff; border-color: #0f172a; }}

        .scenario-container {{ max-width: 1550px; margin: 14px auto; padding: 0 20px; }}
        .kpi-header {{ background: white; padding: 14px 20px; border-radius: 8px; margin-bottom: 12px; display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 16px; box-shadow: 0 1px 3px rgba(0,0,0,0.08); }}
        .kpi-header h3 {{ margin: 0 0 4px 0; font-size: 1.15rem; }}
        .file-tag {{ font-size: 0.82rem; color: #64748b; font-family: monospace; }}
        .kpi-grid {{ display: flex; flex-wrap: wrap; gap: 10px; }}
        .kpi-card {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; padding: 8px 14px; min-width: 120px; }}
        .kpi-card span {{ display: block; font-size: 0.74rem; color: #64748b; }}
        .kpi-card b {{ display: block; font-size: 1.0rem; color: #0f172a; margin-top: 2px; }}
        .subtab-bar {{ display: flex; gap: 6px; margin-bottom: 12px; flex-wrap: wrap; }}
        .subtab-btn {{ padding: 9px 16px; border: 1px solid #cbd5e1; border-radius: 6px; background: #e2e8f0; color: #334155; font-weight: 600; cursor: pointer; font-size: 0.88rem; }}
        .subtab-btn:hover {{ background: #f8fafc; }}
        .subtab-btn.active {{ background: #2563eb; color: white; border-color: #2563eb; }}
        .plot-card {{ background: white; border-radius: 8px; padding: 8px 10px; margin-bottom: 12px; box-shadow: 0 1px 3px rgba(0,0,0,0.08); }}
    </style>
</head>
<body>
    <div class="topbar">
        <div class="nav-links">{_navbar_html(topo_names, first_scen_map, topo_name)}</div>
    </div>
    {scen_bar_html}
    <div class="scenario-container">
        {kpi_bar}
        <div class="subtab-bar">{"".join(sub_btns)}</div>
        {"".join(sub_divs)}
    </div>
    <script>
        function openSubTab(evt, panelId) {{
            document.querySelectorAll(".subtab-panel").forEach(el => el.style.display = "none");
            document.querySelectorAll(".subtab-btn").forEach(btn => btn.classList.remove("active"));
            document.getElementById(panelId).style.display = "block";
            evt.currentTarget.classList.add("active");
            window.dispatchEvent(new Event('resize'));
        }}

        let isSyncing = false;
        document.addEventListener("DOMContentLoaded", function() {{
            document.querySelectorAll(".subtab-panel").forEach(panel => {{
                const plots = Array.from(panel.querySelectorAll(".sync-time-plot .plotly-graph-div"));
                plots.forEach(plot => {{
                    plot.on('plotly_relayout', function(ev) {{
                        if (isSyncing) return;
                        const x0 = ev['xaxis.range[0]'] || ev['xaxis3.range[0]'];
                        const x1 = ev['xaxis.range[1]'] || ev['xaxis3.range[1]'];
                        const auto = ev['xaxis.autorange'] || ev['xaxis3.autorange'];
                        if (x0 !== undefined && x1 !== undefined) {{
                            isSyncing = true;
                            plots.forEach(t => {{
                                if (t !== plot) {{
                                    Plotly.relayout(t, {{'xaxis.range': [x0, x1], 'xaxis3.range': [x0, x1]}});
                                }}
                            }});
                            isSyncing = false;
                        }} else if (auto) {{
                            isSyncing = true;
                            plots.forEach(t => {{
                                if (t !== plot) {{
                                    Plotly.relayout(t, {{'xaxis.autorange': true, 'xaxis3.autorange': true}});
                                }}
                            }});
                            isSyncing = false;
                        }}
                    }});
                }});
            }});
        }});
    </script>
</body>
</html>"""

            with open(os.path.join(OUTPUT_DIR, current_fname), "w", encoding="utf-8") as f:
                f.write(page)


def save_summary_csvs(df_summary, output_dir):
    """
    Salva dois arquivos CSV na pasta de saída:
      1. summary_all_metrics.csv: resultados completos por arquivo/cenário e horizonte.
      2. summary_by_topology_horizon.csv: tabela resumida (média ± desvio-padrão)
         agrupada por Topologia, QoS e Horizonte, pronta para análise e LaTeX.
    """
    # 1. CSV completo (granularidade por arquivo e horizonte)
    full_csv_path = os.path.join(output_dir, "summary_all_metrics.csv")
    df_summary.to_csv(full_csv_path, index=False, float_format="%.4f")

    # 2. CSV resumido agrupado por Topologia, QoS e Horizonte
    metrics_cols = [
        "Deadline_P99_ms",
        "Lead_Time_Nom_ms",
        "Lead_Time_Real_ms",
        "MSIS",
        "Gamma_Scaling",
        "U_trust",
        "C_fail",
        "R_warn",
        "TRF",
        "RER",
        "Mean_Det_Delay_steps",
        "LSI",
        "CV_mean",
        "Useful_H",
    ]
    # Filtra apenas as colunas existentes no DataFrame
    valid_cols = [c for c in metrics_cols if c in df_summary.columns]

    grouped_summary = (
        df_summary.groupby(["Topology", "QoS", "Horizon"], as_index=False)[valid_cols]
        .agg(["mean", "std"])
    )

    # Achata os nomes das colunas (ex: MSIS_mean, MSIS_std)
    grouped_summary.columns = [
        f"{col[0]}_{col[1]}" if col[1] else col[0]
        for col in grouped_summary.columns.to_flat_index()
    ]
    grouped_summary = grouped_summary.reset_index()

    summary_csv_path = os.path.join(output_dir, "summary_by_topology_horizon.csv")
    grouped_summary.to_csv(summary_csv_path, index=False, float_format="%.4f")

    print(f"[CSV] Resultados completos salvos em: {full_csv_path}")
    print(f"[CSV] Resumo agregado salvo em:      {summary_csv_path}")
    return full_csv_path, summary_csv_path



if __name__ == "__main__":
    ensure_local_plotly_js(OUTPUT_DIR)
    df_all, grouped = process_all_scenarios()

    # Salva o CSV completo e o CSV resumido agregado
    save_summary_csvs(df_all, OUTPUT_DIR)

    topo_names = list(grouped.keys())
    first_scen_map = {t: f"scen_{t}_0.html" for t in topo_names}

    index_file = build_global_index_page(df_all, topo_names, first_scen_map)
    build_topology_temporal_pages(grouped, topo_names, first_scen_map)

    abs_index = os.path.abspath(index_file)
    print(f"\nDashboard unificado gerado em: {abs_index}")
    webbrowser.open(f"file://{abs_index}")