import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Configuração estética para a dissertação (fonte maior, grade)
sns.set_theme(style="whitegrid", font_scale=1.2)

def generate_final_report(results_dict, output_dir="../../results"):
    """
    Consolida todas as métricas em um DataFrame Pandas e salva em CSV.
    
    Arguments:
        - results_dict: Dicionário contendo as listas de métricas por horizonte.
                        Ex: {'msis': {1: [2.9, 3.0], 5: [...]}, 'lead_time': {...}, ...}
        - output_dir: Pasta onde o CSV será salvo.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    rows = []
    horizons = list(results_dict['msis'].keys())
    
    for h in horizons:
        row = {
            "Horizon": h,
            "MSIS": np.mean(results_dict['msis'][h]),
            "U_trust": np.mean(results_dict['utrust'][h]),
            "C_fail": np.mean(results_dict['c_fail'][h]),
            "R_warn": np.mean(results_dict['r_warn'][h]),
            "Lead_Time_ms": np.mean(results_dict['lead_time'][h]),
        }
        rows.append(row)
        
    df = pd.DataFrame(rows)
    
    # Salva o CSV
    csv_path = os.path.join(output_dir, "final_metrics_report.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n[REPORT] Relatório final salvo em: {csv_path}")
    
    # Imprime uma tabela formatada no terminal
    print("\n" + "="*85)
    print("RESUMO FINAL DAS MÉTRICAS (Média Global dos Cenários)".center(85))
    print("="*85)
    print(df.to_string(index=False))
    print("="*85)
    
    return df

def plot_trade_off(df, output_dir="../../results"):
    """
    Gera o gráfico de trade-off entre MSIS (Acurácia) e Lead Time (Tempo).
    """
    os.makedirs(output_dir, exist_ok=True)
    plt.figure(figsize=(10, 6))
    
    # Plota a linha conectando os horizontes
    plt.plot(df["Lead_Time_ms"], df["MSIS"], marker='o', linestyle='-', linewidth=2, markersize=10, color='b')
    
    # Adiciona os rótulos de cada horizonte (h=1, h=5, etc)
    for i, row in df.iterrows():
        plt.annotate(f"h={int(row['Horizon'])}", 
                     (row['Lead_Time_ms'], row['MSIS']), 
                     textcoords="offset points", xytext=(0,10), ha='center', fontweight='bold')
        
    plt.title("Trade-off: Erro de Previsão (MSIS) vs. Lead Time Físico")
    plt.xlabel("Lead Time (ms)")
    plt.ylabel("Mean Scaled Interval Score (MSIS)")
    plt.grid(True, linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "tradeoff_msis_leadtime.png"), dpi=300)
    plt.close()

def plot_pareto(df, pareto_set, output_dir="../../results"):
    """
    Gera o gráfico de Pareto (U_trust vs Lead Time).
    """
    os.makedirs(output_dir, exist_ok=True)
    plt.figure(figsize=(10, 6))
    
    # Plota todos os horizontes
    plt.scatter(df["Lead_Time_ms"], df["U_trust"], color='gray', s=100, label="Horizontes Avaliados")
    
    # Destaca os horizontes que estão no Pareto Set
    df_pareto = df[df["Horizon"].isin(pareto_set)]
    plt.scatter(df_pareto["Lead_Time_ms"], df_pareto["U_trust"], color='r', s=150, label="Pareto Ótimo", zorder=5)
    
    # Conecta os pontos do Pareto
    df_pareto = df_pareto.sort_values(by="Lead_Time_ms")
    plt.plot(df_pareto["Lead_Time_ms"], df_pareto["U_trust"], color='r', linestyle='--', alpha=0.5)
    
    for i, row in df.iterrows():
        plt.annotate(f"h={int(row['Horizon'])}", 
                     (row['Lead_Time_ms'], row['U_trust']), 
                     textcoords="offset points", xytext=(0,10), ha='center')
        
    plt.title("Fronteira de Pareto: Confiabilidade (U_trust) vs. Lead Time")
    plt.xlabel("Lead Time (ms)")
    plt.ylabel("Trustworthiness Score (U_trust)")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "pareto_front.png"), dpi=300)
    plt.close()

def plot_horizon_scaling(msis_dict, output_dir="../../results"):
    """
    Gera o gráfico da Lei de Escala (MSIS em log vs Horizonte em log).
    """
    os.makedirs(output_dir, exist_ok=True)
    horizons = list(msis_dict.keys())
    msis_values = [msis_dict[h] for h in horizons]
    
    # Evitar log(0)
    if any(m <= 0 for m in msis_values):
        print("[WARNING] MSIS contém valores <= 0. Gráfico de escala não pode ser gerado.")
        return
        
    plt.figure(figsize=(8, 5))
    
    # Plota os pontos reais
    plt.plot(horizons, msis_values, marker='s', linestyle='None', label="Dados Reais", color='teal')
    
    # Ajuste linear para a lei de escala
    log_h = np.log(horizons)
    log_msis = np.log(msis_values)
    coeffs = np.polyfit(log_h, log_msis, 1)
    gamma = coeffs[0]
    log_msis_1 = coeffs[1]
    
    # Plota a linha de regressão
    h_fit = np.linspace(min(horizons), max(horizons), 100)
    msis_fit = np.exp(log_msis_1) * (h_fit ** gamma)
    
    plt.plot(h_fit, msis_fit, linestyle='--', color='red', label=f"Ajuste: $\\gamma$ = {gamma:.3f}")
    
    plt.xscale('log')
    plt.yscale('log')
    
    plt.title("Lei de Escala do Horizonte (Degradação do MSIS)")
    plt.xlabel("Horizonte $h$ (log)")
    plt.ylabel("MSIS (log)")
    plt.xticks(horizons, labels=[str(h) for h in horizons])
    plt.legend()
    plt.grid(True, which="both", linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "horizon_scaling_law.png"), dpi=300)
    plt.close()

def plot_time_series_analysis(latency_real, preds_p95, RI, r_L, true_failures, D_ms, filename, output_dir="../../results"):
    """
    Gera um gráfico de 4 painéis mostrando a dinâmica temporal (janela a janela).
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Para não travar o PC com 10.000 pontos, plotamos apenas um trecho (ex: 1000 pontos)
    # Vamos pegar o trecho onde ocorre a primeira falha para ficar mais interessante
    failure_indices = np.where(true_failures)[0]
    if len(failure_indices) > 0:
        start_idx = max(0, failure_indices[0] - 100)
        end_idx = min(len(latency_real), failure_indices[0] + 300)
    else:
        start_idx = 0
        end_idx = min(1000, len(latency_real))

    # Fatiando os dados para plotagem
    t = np.arange(start_idx, end_idx)
    lat_slice = latency_real[start_idx:end_idx]
    pred_slice = preds_p95[start_idx:end_idx]
    ri_slice = RI[start_idx:end_idx]
    rl_slice = r_L[start_idx:end_idx]
    fail_slice = true_failures[start_idx:end_idx]

    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    
    # --- Painel 1: Latência Real vs Previsão P95 ---
    axes[0].plot(t, lat_slice, label="Latência Real", color='black', alpha=0.7)
    axes[0].plot(t, pred_slice, label="Previsão P95 (Pior Caso)", color='orange', linestyle='--')
    axes[0].axhline(y=D_ms, color='red', linestyle=':', label=f"Deadline ({D_ms:.1f} ms)")
    
    # Marca onde houve falha real
    axes[0].scatter(t[fail_slice], lat_slice[fail_slice], color='red', marker='x', s=50, label="Falha Real (Violação)")
    axes[0].set_ylabel("Latência (ms)")
    axes[0].set_title(f"Análise Temporal do Arquivo: {filename}")
    axes[0].legend(loc="upper right", fontsize='small')
    
    # --- Painel 2: Risco de Latência (r_L) ---
    axes[1].plot(t, rl_slice, color='blue')
    axes[1].set_ylabel("Risco de Latência (\(r_L\))")
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].axhline(y=0.0, color='green', linestyle='--', alpha=0.5)
    axes[1].axhline(y=1.0, color='red', linestyle='--', alpha=0.5)
    
    # --- Painel 3: Risk Index Composto (RI) ---
    axes[2].plot(t, ri_slice, color='purple')
    axes[2].set_ylabel("Risk Index (RI)")
    axes[2].set_ylim(-0.05, 1.05)
    # Limiar de alarme (theta_eval)
    axes[2].axhline(y=0.7, color='red', linestyle='--', label="Alarme (0.7)")
    axes[2].legend(loc="upper right", fontsize='small')
    
    # --- Painel 4: Falhas Reais (Binário) ---
    axes[3].fill_between(t, 0, fail_slice.astype(int), color='red', alpha=0.5)
    axes[3].set_ylabel("Falha Real")
    axes[3].set_xlabel("Passos (Mensagens / Pacotes)")
    axes[3].set_yticks([0, 1])
    axes[3].set_yticklabels(["Não", "Sim"])
    
    plt.tight_layout()
    plot_path = os.path.join(output_dir, f"timeseries_analysis_{filename.replace('.csv', '')}.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"[PLOT] Gráfico temporal salvo em: {plot_path}")