# 🧠 ORIJINS Memory Scoring Playground

Interactive simulation of the **Integrity Score** model for ORIJINS memory layer.

## Formula

```
Integrity(t) = relevance^α × recency(t)^β × strength(t)^γ
```

Where:
- **recency(t)** = `exp(−λ × Δt / S)` — Ebbinghaus decay with reinforcement
- **strength(t)** = `min(1, ln(1+n) / ln(51))` — log-scaled access count
- **S** = `(1 + reinforcement_factor)^k` — stability grows with each access

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run
streamlit run app.py
```

Opens at `http://localhost:8501`

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| streamlit | ≥1.30.0 | Web UI |
| numpy | ≥1.24.0 | Simulation engine |
| matplotlib | ≥3.7.0 | Charts |

## Parameters (sidebar)

### Horizon & Population
- **Horizon** — simulation length in days (30–730)
- **Memories to track** — number of simulated memories (20–500)

### Ebbinghaus Decay
- **Half-life base** — hours for 50% recency loss when unreinforced (4–168h)
- **Reinforcement factor** — S multiplier per access (0.1–2.0)

### Scoring Exponents
- **α** — relevance weight (0.1–2.0)
- **β** — recency weight (0.1–2.0)
- **γ** — strength weight (0.1–2.0)

### Access Frequency Mixture
Controls the distribution of memory access patterns:
- **Cold %** — rarely accessed memories (default 30%)
- **Moderate %** — moderately accessed (default 40%)
- **Hot %** — frequently accessed (computed as remainder)
- Frequency ranges configurable per tier

### Random Shocks
- **Shock probability** — chance per memory per month (0–30%)
- **Accesses min/max** — burst intensity
- **Duration min/max** — burst length in days

### Thresholds
- **Forgetting threshold** — score below which a memory is considered forgotten

## Charts

1. **100 Paths** — individual integrity trajectories, colored by access frequency, shock events marked as diamonds
2. **Percentiles (Upper/Lower)** — P5/P25/Median/P75/P95 envelope split into two zoomed views
3. **Forgetting Distribution** — monthly bar chart of forgetting events vs new arrivals

## Project Context

Part of the **ORIJINS Memory Layer** — VersionedMemory + RetrievalScorer architecture.
Simulation validates the scoring formula before production implementation.

Built by Léo (scoring) + GAIA (specs & simulation) — April 2026.
