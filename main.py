# monte_carlo_streamlit.py
"""
Streamlit Monte Carlo Trading Simulator
- Save as monte_carlo_streamlit.py
- Run: pip install streamlit numpy pandas matplotlib
       streamlit run monte_carlo_streamlit.py
"""
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import io
import json

st.set_page_config(page_title="Monte Carlo Trading Simulator", layout="wide")
st.title("Monte Carlo Trading Simulator")

st.markdown(
    "Simulasi Monte Carlo untuk strategi sizing dynamic berdasarkan tabel risk% per bracket equity. "
    "Default disesuaikan dengan skenario: start $50 → target $62,000, RR=1:2,1, WR=55%."
)

# --------------------------
# Sidebar: input parameters
# --------------------------
st.sidebar.header("Parameter utama")
initial_equity = st.sidebar.number_input("Initial equity (USD)", value=50.0, min_value=0.01, step=1.0, format="%.2f")
target_equity = st.sidebar.number_input("Target equity (USD)", value=62000.0, min_value=initial_equity + 1.0, step=100.0, format="%.2f")
RR = st.sidebar.number_input("Reward-to-Risk (RR)", value=2.0, min_value=0.1, step=0.1, format="%.2f")
win_rate = st.sidebar.slider("Win rate (WR)", min_value=0.01, max_value=0.99, value=0.55, step=0.01)

years_horizon = st.sidebar.number_input("Horizon (years)", value=1, min_value=1, max_value=20, step=1)
trading_days_per_year = st.sidebar.number_input("Trading days per year", value=360, min_value=60, max_value=365, step=1)

trials = st.sidebar.number_input("Monte Carlo trials", value=45000, min_value=100, max_value=50000, step=100)
random_seed = st.sidebar.number_input("Random seed (0 = random)", value=12345, step=1)

st.sidebar.markdown("---")
st.sidebar.subheader("Trades-per-day distribution")

p2 = st.sidebar.number_input("P(2 trades)", value=0.60, min_value=0.0, max_value=1.0, step=0.01, format="%.2f")
p3 = st.sidebar.number_input("P(3 trades)", value=0.37, min_value=0.0, max_value=1.0, step=0.01, format="%.2f")
p4 = st.sidebar.number_input("P(4 trades)", value=0.01, min_value=0.0, max_value=1.0, step=0.01, format="%.2f")
p5 = st.sidebar.number_input("P(5 trades)", value=0.01, min_value=0.0, max_value=1.0, step=0.01, format="%.2f")

probs = np.array([p2, p3, p4, p5], dtype=float)
if probs.sum() <= 0:
    st.sidebar.error("Probabilitas harus > 0. Reset ke default.")
    probs = np.array([0.6, 0.37, 0.01, 0.01])
else:
    probs = probs / probs.sum()

st.sidebar.markdown(f"Normalized distribution: 2:{probs[0]:.2f}, 3:{probs[1]:.2f}, 4:{probs[2]:.2f}, 5:{probs[3]:.2f}")

st.sidebar.markdown("---")
st.sidebar.subheader("Risk schedule (edit risk_pct col, e.g. 0.07 = 7%)")

default_table = pd.DataFrame([
    {"min_equity": 50, "max_equity": 70, "risk_pct": 0.073},
    {"min_equity": 70, "max_equity": 300, "risk_pct": 0.065},
    {"min_equity": 300, "max_equity": 600, "risk_pct": 0.055},
    {"min_equity": 600, "max_equity": 3000, "risk_pct": 0.045},
    {"min_equity": 3000, "max_equity": 6100, "risk_pct": 0.045},
    {"min_equity": 61000, "max_equity": 620000, "risk_pct": 0.045},
    {"min_equity": 562000, "max_equity": 100000, "risk_pct": 0.045},
    {"min_equity": 100000, "max_equity": 1e12, "risk_pct": 0.035},
])

risk_table_df = st.data_editor(default_table, num_rows="dynamic")

# validate
try:
    risk_table_df["min_equity"] = risk_table_df["min_equity"].astype(float)
    risk_table_df["max_equity"] = risk_table_df["max_equity"].astype(float)
    risk_table_df["risk_pct"] = risk_table_df["risk_pct"].astype(float)
except Exception:
    st.sidebar.error("Risk table harus numeric: min_equity, max_equity, risk_pct")

# --------------------------
# Helper & simulation
# --------------------------
def _risk_table_to_sorted_list(df):
    l = []
    for _, row in df.sort_values("min_equity").iterrows():
        l.append((float(row["min_equity"]), float(row["max_equity"]), float(row["risk_pct"])))
    return l

risk_table_list = _risk_table_to_sorted_list(risk_table_df)

@st.cache_data(show_spinner=False)
def run_monte_carlo_cached(initial_equity, target_equity, RR, win_rate,
                           trading_days_per_year, years_horizon, trials,
                           trades_probs, risk_table_json, seed):
    nprandom = np.random.RandomState(seed if seed != 0 else None)
    trades_choices = np.array([2,3,4,5])
    trades_probs = np.array(trades_probs, dtype=float)
    trades_probs = trades_probs / trades_probs.sum()
    days = int(trading_days_per_year * years_horizon)
    trials = int(trials)
    initial_equity = float(initial_equity)
    target_equity = float(target_equity)
    RR = float(RR)
    win_rate = float(win_rate)
    risk_table = json.loads(risk_table_json)

    def risk_pct_for_equity(equity):
        if equity < risk_table[0][0]:
            return float(risk_table[0][2])
        for lo, hi, pct in risk_table:
            if lo <= equity <= hi:
                return float(pct)
        return float(risk_table[-1][2])

    results = []
    sample_paths = []
    for i in range(trials):
        equity = initial_equity
        peak = equity
        max_dd = 0.0
        reached = False
        day_of_target = None
        daily_equity = []
        for d in range(days):
            n_trades = nprandom.choice(trades_choices, p=trades_probs)
            for t in range(int(n_trades)):
                pct = risk_pct_for_equity(equity)
                risk_nominal = pct * equity
                if nprandom.rand() < win_rate:
                    equity += RR * risk_nominal
                else:
                    equity -= risk_nominal
                if equity <= 0.0:
                    equity = 0.0
                    break
            daily_equity.append(equity)
            if equity > peak:
                peak = equity
            dd = (peak - equity) / peak if peak > 0 else 0.0
            if dd > max_dd:
                max_dd = dd
            if (not reached) and (equity >= target_equity):
                reached = True
                day_of_target = d + 1
                break
            if equity == 0.0:
                break
        final_equity = equity
        elapsed_days = day_of_target if reached else len(daily_equity)
        if elapsed_days > 0:
            annual_return = (final_equity / initial_equity) ** (trading_days_per_year / max(1, elapsed_days)) - 1
        else:
            annual_return = -1.0
        results.append({
            "trial": i+1,
            "final_equity": final_equity,
            "reached_target": reached,
            "days_to_target": int(day_of_target) if reached else None,
            "years_to_target": float(day_of_target)/trading_days_per_year if reached else None,
            "max_drawdown": -max_dd,
            "annual_return": annual_return
        })
        if i < 20:
            sample_paths.append(daily_equity)
    df = pd.DataFrame(results)
    return df, sample_paths

# --------------------------
# UI: Run simulation
# --------------------------
st.header("Run simulation")

if st.button("🚀 Run Simulation"):
    df, sample_paths = run_monte_carlo_cached(
        initial_equity, target_equity, RR, win_rate,
        trading_days_per_year, years_horizon, trials,
        probs.tolist(), json.dumps(risk_table_list), random_seed
    )

    st.subheader("Summary Results")
    st.write(df.describe())

    reached_pct = 100.0 * df["reached_target"].mean()
    st.markdown(f"**Probabilitas mencapai target: {reached_pct:.2f}%**")

    st.subheader("Equity Sample Paths (20 trials)")
    fig, ax = plt.subplots(figsize=(10,6))
    for path in sample_paths:
        ax.plot(path, alpha=0.6)
    ax.axhline(target_equity, color="red", linestyle="--", label="Target")
    ax.set_xlabel("Days")
    ax.set_ylabel("Equity (USD)")
    ax.legend()
    st.pyplot(fig)

    # download CSV
    csv_buffer = io.StringIO()
    df.to_csv(csv_buffer, index=False)
    st.download_button(
        label="💾 Download Results CSV",
        data=csv_buffer.getvalue(),
        file_name="monte_carlo_results.csv",
        mime="text/csv"
    )

    # --------------------------
    # Tambahan: Analisis Drawdown, Distribusi, dan simpan PNG
    # --------------------------
    st.subheader("Analisis Drawdown & Visualisasi Tambahan")

    # Persiapkan drawdown sebagai nilai positif (mengambil negatif dari kolom max_drawdown)
    dd = -df["max_drawdown"].fillna(0.0)

    # Statistik drawdown ringkas
    dd_stats = {
        "median_drawdown": dd.median(),
        "mean_drawdown": dd.mean(),
        "95th_pct_drawdown": dd.quantile(0.95),
        "max_drawdown": dd.max()
    }
    st.write(pd.Series(dd_stats).apply(lambda x: f"{x:.6f}"))

    # Histogram drawdown
    fig_dd, ax_dd = plt.subplots(figsize=(8,5))
    ax_dd.hist(dd, bins=50)
    ax_dd.set_title("Distribusi Maximum Drawdown (positif)")
    ax_dd.set_xlabel("Max Drawdown (fraction)")
    ax_dd.set_ylabel("Frekuensi")
    st.pyplot(fig_dd)

    # Histogram final equity
    fig_fe, ax_fe = plt.subplots(figsize=(8,5))
    ax_fe.hist(df["final_equity"], bins=100)
    ax_fe.axvline(target_equity, color="red", linestyle="--", label="Target")
    ax_fe.set_title("Distribusi Final Equity")
    ax_fe.set_xlabel("Final Equity (USD)")
    ax_fe.set_ylabel("Frekuensi")
    ax_fe.legend()
    st.pyplot(fig_fe)

    # Simpan figure sample paths, drawdown, dan final equity ke PNG dan sediakan tombol unduh
    buf_paths = io.BytesIO()
    fig.savefig(buf_paths, format="png", bbox_inches="tight")
    buf_paths.seek(0)
    st.download_button(
        label="💾 Download Sample Paths (PNG)",
        data=buf_paths,
        file_name="sample_paths.png",
        mime="image/png"
    )

    buf_dd = io.BytesIO()
    fig_dd.savefig(buf_dd, format="png", bbox_inches="tight")
    buf_dd.seek(0)
    st.download_button(
        label="💾 Download Drawdown Histogram (PNG)",
        data=buf_dd,
        file_name="drawdown_histogram.png",
        mime="image/png"
    )

    buf_fe = io.BytesIO()
    fig_fe.savefig(buf_fe, format="png", bbox_inches="tight")
    buf_fe.seek(0)
    st.download_button(
        label="💾 Download Final Equity Histogram (PNG)",
        data=buf_fe,
        file_name="final__histogram.png",
        mime="image/png"
    )

    # ---------------------------------------------------------------------
    # ADDITION: Extra analytics section (tidak menghapus kode lama)
    # - Simulasikan batch kecil terpisah untuk merekam return harian
    # - Hitung VaR / CVaR, geometric mean, skew/kurtosis, annualized geom return
    # - Plot & export PNG/CSV
    # ---------------------------------------------------------------------
    st.markdown("---")
    st.subheader("Extra Analytics (opsional)")

    st.markdown(
        "Jika ingin distribusi return harian & metrik risiko (VaR/CVaR/geom-mean), aktifkan di bawah dan jalankan."
    )

    extra_analytics = st.checkbox("Enable Extra Analytics: daily returns, VaR, CVaR, geom-mean")
    extra_trials = st.number_input("Analytic simulation trials (smaller batch)", value=2000, min_value=100, max_value=20000, step=100)
    risk_free = st.number_input("Risk-free annual rate (for Sharpe %)", value=0.03, step=0.01, format="%.3f")

    @st.cache_data(show_spinner=False)
    def run_returns_cached(initial_equity, RR, win_rate, trading_days_per_year, years_horizon,
                           trials_returns, trades_probs, risk_table_json, seed):
        """
        Run separate simulations to collect per-day returns across multiple trials.
        Returns a flattened array of daily returns (fraction), and per-trial summary.
        """
        npr = np.random.RandomState(seed if seed != 0 else None)
        trades_choices = np.array([2,3,4,5])
        trades_probs = np.array(trades_probs, dtype=float)
        trades_probs = trades_probs / trades_probs.sum()
        days = int(trading_days_per_year * years_horizon)
        initial_equity = float(initial_equity)
        RR = float(RR)
        win_rate = float(win_rate)
        risk_table = json.loads(risk_table_json)

        def risk_pct_for_equity_inner(equity):
            if equity < risk_table[0][0]:
                return float(risk_table[0][2])
            for lo, hi, pct in risk_table:
                if lo <= equity <= hi:
                    return float(pct)
            return float(risk_table[-1][2])

        all_daily_returns = []
        per_trial_metrics = []
        for i in range(int(trials_returns)):
            equity = initial_equity
            daily_returns = []
            for d in range(days):
                before = equity
                n_trades = npr.choice(trades_choices, p=trades_probs)
                for t in range(int(n_trades)):
                    pct = risk_pct_for_equity_inner(equity)
                    risk_nominal = pct * equity
                    if npr.rand() < win_rate:
                        equity += RR * risk_nominal
                    else:
                        equity -= risk_nominal
                    if equity <= 0.0:
                        equity = 0.0
                        break
                after = equity
                if before > 0:
                    r = (after - before) / before
                    daily_returns.append(r)
                    all_daily_returns.append(r)
                if equity >= 1e12:  # safety cap if exploding
                    break
                if equity == 0.0:
                    break
            # trial-level
            per_trial_metrics.append({
                "trial": i+1,
                "final_equity": equity,
                "days_simulated": len(daily_returns),
                "mean_daily_return": np.mean(daily_returns) if len(daily_returns)>0 else 0.0,
                "geom_daily_return": (np.prod([1+x for x in daily_returns])**(1/max(1,len(daily_returns)))) - 1 if len(daily_returns)>0 else 0.0
            })
        return np.array(all_daily_returns), pd.DataFrame(per_trial_metrics)

    if extra_analytics:
        with st.spinner("Running extra analytics simulations..."):
            all_daily_returns, per_trial_df = run_returns_cached(
                initial_equity, RR, win_rate, trading_days_per_year, years_horizon,
                extra_trials, probs.tolist(), json.dumps(risk_table_list), random_seed
            )

        st.markdown("### Daily returns summary (pooled across analytic trials)")
        if len(all_daily_returns) == 0:
            st.write("Tidak ada return tercatat (mungkin karena trials terlalu kecil atau equity langsung nol).")
        else:
            rr_mean = np.mean(all_daily_returns)
            rr_median = np.median(all_daily_returns)
            rr_std = np.std(all_daily_returns, ddof=1)
            rr_skew = pd.Series(all_daily_returns).skew()
            rr_kurt = pd.Series(all_daily_returns).kurtosis()
            geom_mean_daily = np.exp(np.log1p(all_daily_returns).mean()) - 1
            annual_geom = (1 + geom_mean_daily) ** trading_days_per_year - 1
            # VaR 95% (loss at 95% conf) and CVaR
            var95 = np.percentile(all_daily_returns, 5)
            cvar95 = np.mean(all_daily_returns[all_daily_returns <= var95]) if np.any(all_daily_returns <= var95) else var95

            stats_table = pd.Series({
                "mean_daily_return": rr_mean,
                "median_daily_return": rr_median,
                "std_daily_return": rr_std,
                "skew": rr_skew,
                "kurtosis": rr_kurt,
                "geom_mean_daily": geom_mean_daily,
                "annualized_geom_return": annual_geom,
                "VaR_95_daily": var95,
                "CVaR_95_daily": cvar95
            }).apply(lambda x: f"{x:.6f}")
            st.write(stats_table)

            # approximate Sharpe using per-trial annualized mean/std (use pooled)
            rf_daily = (1 + risk_free) ** (1.0 / trading_days_per_year) - 1
            ann_mean = rr_mean * trading_days_per_year
            ann_std = rr_std * np.sqrt(trading_days_per_year)
            sharpe_approx = (ann_mean - risk_free) / ann_std if ann_std > 0 else np.nan
            st.write(f"Approx Sharpe (ann mean/std): {sharpe_approx:.4f}")

            # Plot histogram daily returns
            fig_dr, ax_dr = plt.subplots(figsize=(8,4))
            ax_dr.hist(all_daily_returns, bins=200)
            ax_dr.axvline(var95, color="red", linestyle="--", label=f"VaR95 = {var95:.4f}")
            ax_dr.set_title("Histogram Daily Returns (pooled)")
            ax_dr.set_xlabel("Daily return (fraction)")
            ax_dr.set_ylabel("Frequency")
            ax_dr.legend()
            st.pyplot(fig_dr)

            # ECDF for days-to-target from main df (if available)
            if "days_to_target" in df.columns:
                dtt = df["days_to_target"].dropna().astype(float)
                if len(dtt) > 0:
                    sorted_dtt = np.sort(dtt)
                    ecdf = np.arange(1, len(sorted_dtt)+1) / len(sorted_dtt)
                    fig_ecdf, ax_ecdf = plt.subplots(figsize=(8,4))
                    ax_ecdf.step(sorted_dtt, ecdf, where="post")
                    ax_ecdf.set_xlabel("Days to target")
                    ax_ecdf.set_ylabel("Cumulative probability")
                    ax_ecdf.set_title("ECDF: Days to Target (from main simulation)")
                    st.pyplot(fig_ecdf)
                else:
                    st.write("Tidak ada ID days_to_target tercatat.")
            else:
                st.write("Kolom days_to_target tidak tersedia di hasil utama.")

            # Boxplot final equity (per_trial_df) vs main df
            fig_box, ax_box = plt.subplots(figsize=(8,4))
            ax_box.boxplot([df["final_equity"].values, per_trial_df["final_equity"].values], labels=["main_df", "analytic_batch"])
            ax_box.set_yscale("log")
            ax_box.set_title("Boxplot Final Equity (log scale)")
            st.pyplot(fig_box)

            # Exports: PNG and CSV
            buf_dr = io.BytesIO()
            fig_dr.savefig(buf_dr, format="png", bbox_inches="tight")
            buf_dr.seek(0)
            st.download_button("💾 Download Daily Returns Histogram (PNG)", data=buf_dr, file_name="daily_returns_histogram.png", mime="image/png")

            buf_ecdf = io.BytesIO()
            if 'fig_ecdf' in locals():
                fig_ecdf.savefig(buf_ecdf, format="png", bbox_inches="tight")
                buf_ecdf.seek(0)
                st.download_button("💾 Download Days-to-Target ECDF (PNG)", data=buf_ecdf, file_name="days_to_target_ecdf.png", mime="image/png")

            # CSV of pooled daily returns
            csv_buf_returns = io.StringIO()
            pd.Series(all_daily_returns, name="daily_return").to_csv(csv_buf_returns, index=False)
            st.download_button("💾 Download pooled_daily_returns.csv", data=csv_buf_returns.getvalue(), file_name="pooled_daily_returns.csv", mime="text/csv")

            # CSV of per-trial analytic batch
            csv_buf_pt = io.StringIO()
            per_trial_df.to_csv(csv_buf_pt, index=False)
            st.download_button("💾 Download analytic_batch_per_trial.csv", data=csv_buf_pt.getvalue(), file_name="analytic_batch_per_trial.csv", mime="text/csv")

    st.markdown("**Catatan:** fitur Extra Analytics menjalankan batch simulasi terpisah (tidak mengubah hasil utama). Ini berguna untuk mengestimasi distribusi return harian dan metrik risiko tanpa menambah beban pada run utama.")
