"""
ORIJINS Memory Scoring Playground — Streamlit App
Interactive simulation of the Integrity Score model.
"""

import streamlit as st
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from dataclasses import dataclass

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ORIJINS Memory Scoring",
    page_icon="🧠",
    layout="wide",
)

# ── Dataclass ────────────────────────────────────────────────────────────────
@dataclass
class SimConfig:
    horizon_days: int
    n_paths: int
    arrival_rate: float
    cold_pct: float
    moderate_pct: float
    cold_freq_max: float
    moderate_freq_min: float
    moderate_freq_max: float
    hot_freq_min: float
    hot_freq_max: float
    half_life_base_hours: float
    reinforcement_factor: float
    alpha: float
    beta: float
    gamma: float
    shock_prob_per_month: float
    shock_accesses_min: int
    shock_accesses_max: int
    shock_duration_min: int
    shock_duration_max: int
    forgetting_threshold: float
    seed: int

    @property
    def lambda_base(self) -> float:
        return np.log(2) / self.half_life_base_hours

    @property
    def hot_pct(self) -> float:
        return max(0.0, 1.0 - self.cold_pct - self.moderate_pct)


# ── Simulation engine ────────────────────────────────────────────────────────
def run_simulation(cfg: SimConfig):
    rng = np.random.default_rng(cfg.seed)

    # Poisson arrivals over horizon
    rate_per_day = cfg.n_paths / cfg.horizon_days
    inter_arrivals = rng.exponential(1.0 / rate_per_day, size=cfg.n_paths * 3)
    arrival_days_raw = np.cumsum(inter_arrivals)
    arrival_days_raw = arrival_days_raw[arrival_days_raw < cfg.horizon_days]
    n_actual = min(cfg.n_paths, len(arrival_days_raw))
    arrival_days = arrival_days_raw[:n_actual].astype(int)

    # Access frequencies (mixture)
    n_cold = int(n_actual * cfg.cold_pct)
    n_mod = int(n_actual * cfg.moderate_pct)
    n_hot = n_actual - n_cold - n_mod
    freqs = np.concatenate([
        rng.uniform(0.0, cfg.cold_freq_max, size=n_cold),
        rng.uniform(cfg.moderate_freq_min, cfg.moderate_freq_max, size=n_mod),
        rng.uniform(cfg.hot_freq_min, cfg.hot_freq_max, size=n_hot),
    ])
    rng.shuffle(freqs)
    relevances = rng.uniform(0.4, 1.0, size=n_actual)

    # Pre-generate shocks
    shocks_map = []
    for i in range(n_actual):
        shocks = []
        birth = arrival_days[i]
        for month in range(12):
            ms = month * 30
            if ms < birth:
                continue
            if rng.random() < cfg.shock_prob_per_month:
                sd = ms + rng.integers(0, 30)
                if birth <= sd < cfg.horizon_days:
                    na = rng.integers(cfg.shock_accesses_min, cfg.shock_accesses_max + 1)
                    dur = rng.integers(cfg.shock_duration_min, cfg.shock_duration_max + 1)
                    shocks.append((sd, na, dur))
        shocks_map.append(shocks)

    # Simulate day by day
    days = np.arange(cfg.horizon_days)
    integrity = np.full((n_actual, cfg.horizon_days), np.nan)
    shock_events = np.zeros((n_actual, cfg.horizon_days), dtype=bool)
    forgetting_days = []

    for i in range(n_actual):
        freq = freqs[i]
        rel = relevances[i]
        stability = 1.0
        acc_count = 0
        birth = arrival_days[i]
        last_acc_h = birth * 24.0
        forgotten = False

        # Shock map
        dsa = np.zeros(cfg.horizon_days)
        for (sd, na, dur) in shocks_map[i]:
            ed = min(sd + dur, cfg.horizon_days)
            apd = na / dur
            for d in range(sd, ed):
                dsa[d] += apd
                shock_events[i, d] = True

        for d in range(birth, cfg.horizon_days):
            t_now = d * 24.0
            n_reg = rng.poisson(freq)
            n_shk = int(round(dsa[d]))
            n_tot = n_reg + n_shk

            if n_tot > 0:
                acc_count += n_tot
                stability *= (1 + cfg.reinforcement_factor) ** n_tot
                last_acc_h = t_now + rng.uniform(0, 24)

            t_el = max(0.001, (t_now + 24) - last_acc_h)
            eff_lam = cfg.lambda_base / stability
            recency = np.exp(-eff_lam * t_el)
            strength = min(1.0, np.log1p(acc_count) / np.log1p(50))
            score = (rel ** cfg.alpha) * (recency ** cfg.beta) * (max(strength, 1e-10) ** cfg.gamma)
            integrity[i, d] = score

            if score < cfg.forgetting_threshold and not forgotten:
                forgetting_days.append(d)
                forgotten = True

    return {
        "days": days,
        "integrity": integrity,
        "freqs": freqs,
        "arrival_days": arrival_days,
        "n_actual": n_actual,
        "forgetting_days": forgetting_days,
        "shock_events": shock_events,
    }


# ── Charts ───────────────────────────────────────────────────────────────────
def chart_100_paths(result, cfg):
    fig, ax = plt.subplots(figsize=(14, 7))
    norm = Normalize(vmin=0, vmax=cfg.hot_freq_max)
    cmap = plt.cm.coolwarm_r

    order = np.argsort(result["freqs"])
    for idx in order:
        c = cmap(norm(result["freqs"][idx]))
        valid = ~np.isnan(result["integrity"][idx])
        ax.plot(result["days"][valid], result["integrity"][idx][valid],
                color=c, alpha=0.5, linewidth=0.8)

    # Shock markers
    for idx in range(result["n_actual"]):
        sd = np.where(result["shock_events"][idx])[0]
        if len(sd) > 0:
            gaps = np.diff(sd, prepend=-10)
            starts = sd[gaps > 1]
            vals = result["integrity"][idx, starts]
            valid_mask = ~np.isnan(vals)
            ax.scatter(starts[valid_mask], vals[valid_mask],
                      color='black', s=14, zorder=5, edgecolors='gold',
                      linewidths=0.7, marker='D', alpha=0.8)

    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    plt.colorbar(sm, ax=ax, label='Access freq (per day)', pad=0.02)

    ax.scatter([], [], color='black', edgecolors='gold', s=30, marker='D',
              label='⚡ Shock')
    ax.axhline(y=cfg.forgetting_threshold, color='#c0392b', linestyle='--',
              alpha=0.7, linewidth=1.5, label=f'Forgetting threshold ({cfg.forgetting_threshold})')

    ax.set_xlabel('Day')
    ax.set_ylabel('Integrity Score')
    ax.set_title(f'Integrity Score — {result["n_actual"]} Paths ({cfg.horizon_days} days)')
    ax.set_xlim(0, cfg.horizon_days)
    ax.set_ylim(-0.02, 1.02)
    ax.set_yticks(np.arange(0, 1.05, 0.05))
    ax.grid(alpha=0.2)
    ax.legend(loc='lower left', fontsize=9)
    ax.set_facecolor('#f8f9fa')
    fig.patch.set_facecolor('white')
    plt.tight_layout()
    return fig


def chart_percentiles(result, cfg):
    integrity = result["integrity"]
    days = result["days"]

    p5 = np.nanpercentile(integrity, 5, axis=0)
    p25 = np.nanpercentile(integrity, 25, axis=0)
    median = np.nanpercentile(integrity, 50, axis=0)
    p75 = np.nanpercentile(integrity, 75, axis=0)
    p95 = np.nanpercentile(integrity, 95, axis=0)

    fig, (ax_up, ax_lo) = plt.subplots(2, 1, figsize=(14, 10), gridspec_kw={'hspace': 0.3})

    # Upper
    ax_up.fill_between(days, median, p95, alpha=0.15, color='#27ae60')
    ax_up.fill_between(days, median, p75, alpha=0.30, color='#27ae60')
    ax_up.plot(days, p95, color='#2ecc71', linewidth=2, label='P95')
    ax_up.plot(days, p75, color='#27ae60', linewidth=1.5, linestyle='--', alpha=0.8, label='P75')
    ax_up.plot(days, median, color='#2c3e50', linewidth=2.5, label='Median')
    ax_up.set_xlim(0, cfg.horizon_days)
    med_min = max(0, np.nanmin(median) - 0.05)
    ax_up.set_ylim(med_min, 1.02)
    ax_up.grid(alpha=0.2)
    ax_up.set_ylabel('Integrity Score')
    ax_up.set_title('UPPER — Median to P95')
    ax_up.legend(loc='lower right', fontsize=9)
    ax_up.set_facecolor('#f8f9fa')

    # Lower
    ax_lo.fill_between(days, p5, median, alpha=0.15, color='#e74c3c')
    ax_lo.fill_between(days, p25, median, alpha=0.30, color='#e67e22')
    ax_lo.plot(days, median, color='#2c3e50', linewidth=2.5, label='Median')
    ax_lo.plot(days, p25, color='#e67e22', linewidth=1.5, linestyle='--', alpha=0.8, label='P25')
    ax_lo.plot(days, p5, color='#c0392b', linewidth=2, label='P5')
    ax_lo.axhline(y=cfg.forgetting_threshold, color='#c0392b', linestyle=':',
                  alpha=0.7, linewidth=1.5, label=f'Forgetting ({cfg.forgetting_threshold})')
    ax_lo.set_xlim(0, cfg.horizon_days)
    ax_lo.set_ylim(-0.02, np.nanmax(median) + 0.05)
    ax_lo.grid(alpha=0.2)
    ax_lo.set_xlabel('Day')
    ax_lo.set_ylabel('Integrity Score')
    ax_lo.set_title('LOWER — P5 to Median')
    ax_lo.legend(loc='upper right', fontsize=9)
    ax_lo.set_facecolor('#f8f9fa')

    fig.patch.set_facecolor('white')
    plt.tight_layout()
    return fig


def chart_forgetting(result, cfg):
    forgetting_days = result["forgetting_days"]
    n_actual = result["n_actual"]

    n_bins = 12
    bin_edges = np.linspace(0, cfg.horizon_days, n_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    bw = (bin_edges[1] - bin_edges[0]) * 0.35

    forget_counts = np.histogram(forgetting_days, bins=bin_edges)[0]
    birth_counts = np.histogram(result["arrival_days"], bins=bin_edges)[0]

    fig, ax1 = plt.subplots(figsize=(14, 7))

    bars_f = ax1.bar(bin_centers - bw/2, forget_counts, width=bw,
                     color='#e67e22', alpha=0.85, edgecolor='#d35400',
                     label='Memories forgotten')
    for bar, c in zip(bars_f, forget_counts):
        if c > 0:
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                    str(int(c)), ha='center', va='bottom', fontsize=10,
                    fontweight='bold', color='#d35400')

    ax1.set_ylabel('Memories forgotten', color='#d35400')
    ax1.tick_params(axis='y', labelcolor='#d35400')

    ax2 = ax1.twinx()
    bars_b = ax2.bar(bin_centers + bw/2, birth_counts, width=bw,
                     color='#3498db', alpha=0.5, edgecolor='#2980b9',
                     label='New arrivals')
    for bar, c in zip(bars_b, birth_counts):
        if c > 0:
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                    str(int(c)), ha='center', va='bottom', fontsize=9, color='#2980b9')

    ax2.set_ylabel('New memories arriving', color='#2980b9')
    ax2.tick_params(axis='y', labelcolor='#2980b9')

    month_labels = [f'M{m+1}' for m in range(n_bins)]
    ax1.set_xticks(bin_centers)
    ax1.set_xticklabels(month_labels)
    ax1.set_xlabel('Monthly clusters')

    total_f = len(forgetting_days)
    pct = total_f / n_actual * 100 if n_actual > 0 else 0
    ax1.set_title(f'Forgetting Distribution — {total_f}/{n_actual} forgotten ({pct:.0f}%)')

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=10)

    ax1.grid(axis='y', alpha=0.15)
    ax1.set_facecolor('#f8f9fa')
    fig.patch.set_facecolor('white')
    plt.tight_layout()
    return fig


# ── Sidebar ──────────────────────────────────────────────────────────────────
st.sidebar.title("🧠 ORIJINS Memory Scoring")
st.sidebar.markdown("---")

st.sidebar.header("Horizon & Population")
horizon = st.sidebar.slider("Horizon (days)", 30, 730, 365, step=30)
n_paths = st.sidebar.slider("Memories to track", 20, 500, 100, step=10)

st.sidebar.header("Ebbinghaus Decay")
half_life = st.sidebar.slider("Half-life base (hours)", 4.0, 168.0, 24.0, step=4.0)
reinf = st.sidebar.slider("Reinforcement factor", 0.1, 2.0, 0.5, step=0.1)

st.sidebar.header("Scoring Exponents")
alpha = st.sidebar.slider("α (relevance)", 0.1, 2.0, 1.0, step=0.1)
beta = st.sidebar.slider("β (recency)", 0.1, 2.0, 0.7, step=0.1)
gamma = st.sidebar.slider("γ (strength)", 0.1, 2.0, 0.3, step=0.1)

st.sidebar.header("Access Frequency Mixture")
cold_pct = st.sidebar.slider("Cold %", 0, 80, 30, step=5) / 100
mod_pct = st.sidebar.slider("Moderate %", 0, 80, 40, step=5) / 100
if cold_pct + mod_pct > 1.0:
    st.sidebar.error("Cold + Moderate > 100%")
    mod_pct = 1.0 - cold_pct
cold_fmax = st.sidebar.slider("Cold freq max (/day)", 0.001, 0.1, 0.02, step=0.005, format="%.3f")
mod_fmin = st.sidebar.slider("Moderate freq min", 0.01, 0.5, 0.05, step=0.01)
mod_fmax = st.sidebar.slider("Moderate freq max", 0.1, 2.0, 0.5, step=0.1)
hot_fmin = st.sidebar.slider("Hot freq min", 0.1, 2.0, 0.5, step=0.1)
hot_fmax = st.sidebar.slider("Hot freq max", 0.5, 10.0, 3.0, step=0.5)

st.sidebar.header("Random Shocks")
shock_prob = st.sidebar.slider("Shock prob (per month)", 0.0, 0.30, 0.08, step=0.02)
shock_acc_min = st.sidebar.slider("Shock accesses min", 1, 30, 8)
shock_acc_max = st.sidebar.slider("Shock accesses max", 5, 50, 25)
shock_dur_min = st.sidebar.slider("Shock duration min (days)", 1, 7, 1)
shock_dur_max = st.sidebar.slider("Shock duration max (days)", 1, 14, 3)

st.sidebar.header("Thresholds")
forget_thresh = st.sidebar.slider("Forgetting threshold", 0.01, 0.5, 0.1, step=0.01)

st.sidebar.header("Seed")
seed = st.sidebar.number_input("Random seed", min_value=0, max_value=99999, value=42)

# ── Build config ─────────────────────────────────────────────────────────────
cfg = SimConfig(
    horizon_days=horizon,
    n_paths=n_paths,
    arrival_rate=n_paths / horizon,
    cold_pct=cold_pct,
    moderate_pct=mod_pct,
    cold_freq_max=cold_fmax,
    moderate_freq_min=mod_fmin,
    moderate_freq_max=mod_fmax,
    hot_freq_min=hot_fmin,
    hot_freq_max=hot_fmax,
    half_life_base_hours=half_life,
    reinforcement_factor=reinf,
    alpha=alpha,
    beta=beta,
    gamma=gamma,
    shock_prob_per_month=shock_prob,
    shock_accesses_min=shock_acc_min,
    shock_accesses_max=shock_acc_max,
    shock_duration_min=shock_dur_min,
    shock_duration_max=shock_dur_max,
    forgetting_threshold=forget_thresh,
    seed=seed,
)

# ── Run ──────────────────────────────────────────────────────────────────────
st.title("🧠 ORIJINS Memory Scoring Playground")
st.markdown(
    "**Integrity(t) = relevance^α × recency(t)^β × strength(t)^γ**  \n"
    f"`λ_base = ln(2)/{cfg.half_life_base_hours}h = {cfg.lambda_base:.4f}` · "
    f"`reinforcement = ×{1+cfg.reinforcement_factor}` · "
    f"`α={cfg.alpha} β={cfg.beta} γ={cfg.gamma}`"
)

with st.spinner("Running simulation..."):
    result = run_simulation(cfg)

# Stats
n_act = result["n_actual"]
final_scores = result["integrity"][:, -1]
valid_final = final_scores[~np.isnan(final_scores)]
n_forgotten = len(result["forgetting_days"])

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Memories", n_act)
col2.metric("Forgotten", f"{n_forgotten} ({n_forgotten/n_act*100:.0f}%)" if n_act else "0")
col3.metric("P5 final", f"{np.nanpercentile(valid_final, 5):.3f}" if len(valid_final) else "—")
col4.metric("Median final", f"{np.nanmedian(valid_final):.3f}" if len(valid_final) else "—")
col5.metric("P95 final", f"{np.nanpercentile(valid_final, 95):.3f}" if len(valid_final) else "—")

# Charts
tab1, tab2, tab3 = st.tabs(["📈 100 Paths", "📊 Percentiles (Upper/Lower)", "🔻 Forgetting Distribution"])

with tab1:
    st.pyplot(chart_100_paths(result, cfg))

with tab2:
    st.pyplot(chart_percentiles(result, cfg))

with tab3:
    st.pyplot(chart_forgetting(result, cfg))

# Formula reference
with st.expander("📐 Formula Reference"):
    st.markdown("""
**Integrity Score:**
```
I(t) = relevance^α × recency(t)^β × strength(t)^γ
```

**Recency (Ebbinghaus decay with reinforcement):**
```
recency(t) = exp(−λ × Δt / S)
  λ = ln(2) / half_life_base
  Δt = hours since last access
  S = (1 + reinforcement_factor)^k  (k = total accesses)
```

**Strength (log-scaled access count):**
```
strength = min(1.0, ln(1 + n) / ln(51))
  n = cumulative access count
```

**Random Shocks:**
```
P(shock in month) = shock_prob_per_month
Shock = burst of [min, max] accesses over [1, max_dur] days
Effect: resets Δt, boosts S and n → integrity spikes back up
```
    """)
