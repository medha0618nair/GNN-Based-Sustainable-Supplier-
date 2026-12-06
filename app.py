"""Streamlit frontend for the supplier selection pipeline."""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from supplier_gnn import (
    CriteriaConfig,
    GNNTrainer,
    MCDMRanker,
    ModelConfig,
    SupplierGNN,
    SupplierGraphBuilder,
    load_suppliers,
)


REGIONS = ["South Asia", "East Asia", "EU", "North America", "MENA"]
CATEGORIES = ["Raw Materials", "Components", "Packaging", "Logistics", "Services"]
ARCHETYPES = {
    "green_premium": (1.30, 0.9, 0.92, 0.8, 0.70, 0.20),
    "low_cost_carbon": (0.75, 1.3, 0.80, 2.8, 0.15, 0.30),
    "balanced": (1.00, 1.0, 0.88, 1.6, 0.40, 0.35),
    "unreliable": (0.90, 1.6, 0.70, 2.2, 0.20, 0.15),
}


def generate_sample_data(n_suppliers: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    names = list(ARCHETYPES)
    probs = np.array([ARCHETYPES[a][5] for a in names])
    rows = []
    for i in range(n_suppliers):
        archetype = names[rng.choice(len(names), p=probs / probs.sum())]
        cost_mu, lead_mu, q_mu, co2_mu, ren_mu, _ = ARCHETYPES[archetype]
        quality = np.clip(rng.normal(q_mu, 0.05), 0.5, 0.999)
        rows.append({
            "supplier_id": f"SUP-{i + 1:04d}",
            "region": rng.choice(REGIONS),
            "category": rng.choice(CATEGORIES),
            "unit_cost": round(max(rng.normal(100 * cost_mu, 12), 20), 2),
            "logistics_cost": round(max(rng.normal(12 * cost_mu, 3), 1), 2),
            "lead_time_days": round(max(rng.normal(21 * lead_mu, 5), 2), 1),
            "on_time_rate": round(np.clip(rng.normal(quality, 0.06), 0.4, 1.0), 3),
            "acceptance_rate": round(quality, 3),
            "defect_ppm": round(max(rng.normal((1 - quality) * 20000, 800), 10), 0),
            "iso9001": int(rng.random() < quality),
            "fill_rate": round(np.clip(rng.normal(quality, 0.05), 0.4, 1.0), 3),
            "financial_score": round(np.clip(rng.normal(65 + 20 * (quality - 0.8) * 5, 10), 10, 100), 1),
            "geo_risk": round(np.clip(rng.beta(2, 5), 0, 1), 3),
            "co2e_per_unit": round(max(rng.normal(co2_mu, 0.35), 0.1), 3),
            "renewable_share": round(np.clip(rng.normal(ren_mu, 0.12), 0, 1), 3),
            "iso14001": int(rng.random() < ren_mu + 0.15),
            "sbti": int(rng.random() < ren_mu),
            "scope3_disclosed": int(rng.random() < ren_mu + 0.10),
        })
    return pd.DataFrame(rows)


def to_csv_download(df: pd.DataFrame) -> bytes:
    buffer = io.StringIO()
    df.to_csv(buffer, index=False)
    return buffer.getvalue().encode("utf-8")


@st.cache_data(show_spinner=False)
def run_pipeline(
    df: pd.DataFrame,
    layer: str,
    epochs: int,
    top_k: int,
    carbon_ceiling: float | None,
    net_zero_weight: float,
):
    graph = SupplierGraphBuilder(knn_k=8).build(df)
    model = SupplierGNN(in_dim=graph.x.shape[1], cfg=ModelConfig(layer_type=layer))
    trainer = GNNTrainer(model, epochs=epochs)
    scores = trainer.fit_predict(graph)

    rest = 1 - net_zero_weight
    config = CriteriaConfig(
        weights={
            "cost": rest * 0.33,
            "time": rest * 0.20,
            "quality": rest * 0.27,
            "reliability": rest * 0.20,
            "net_zero": net_zero_weight,
        },
        carbon_intensity_ceiling=carbon_ceiling,
    )
    ranker = MCDMRanker(config)
    ranking = ranker.rank(df, scores)
    return ranking, ranker.report(ranking, top_k=top_k)


st.set_page_config(
    page_title="Supplier Selection Dashboard",
    page_icon="📊",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .hero {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 45%, #334155 100%);
        padding: 1.5rem 1.75rem;
        border-radius: 1.25rem;
        color: white;
        box-shadow: 0 18px 45px rgba(15, 23, 42, 0.18);
        margin-bottom: 1rem;
    }
    .hero h1 { margin: 0; font-size: 2.1rem; }
    .hero p { margin: 0.4rem 0 0; opacity: 0.9; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="hero"><h1>Supplier Selection Dashboard</h1>'
    '<p>Upload a supplier CSV or generate a synthetic dataset, then rank suppliers with the GNN + entropy-TOPSIS pipeline.</p></div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Controls")
    data_mode = st.radio("Data source", ["Upload CSV", "Generate sample"], index=1)
    uploaded_file = st.file_uploader("Supplier CSV", type=["csv"])
    n_suppliers = st.slider("Sample size", 20, 300, 100, 10)
    seed = st.number_input("Random seed", value=42, step=1)
    layer = st.selectbox("GNN layer", ["sage", "gat"], index=0)
    epochs = st.slider("Training epochs", 1, 200, 25, 1)
    top_k = st.slider("Top suppliers to show", 5, 25, 10, 1)
    carbon_ceiling = st.number_input(
        "Carbon ceiling (kg CO2e/unit)",
        value=2.5,
        min_value=0.0,
        step=0.1,
        help="Set to 0 to effectively enforce a very strict cap.",
    )
    use_ceiling = st.checkbox("Apply carbon ceiling", value=True)
    net_zero_weight = st.slider("Net-zero weight", 0.0, 1.0, 0.25, 0.05)
    run_button = st.button("Run ranking", type="primary")


if data_mode == "Upload CSV" and uploaded_file is not None:
    df = load_suppliers(uploaded_file)
elif data_mode == "Generate sample":
    df = generate_sample_data(n_suppliers=n_suppliers, seed=int(seed))
else:
    df = None


if df is None:
    st.info("Upload a CSV or switch to sample data, then click Run ranking.")
    st.stop()

st.subheader("Input Data")
st.dataframe(df.head(10), use_container_width=True)

if run_button:
    with st.spinner("Running supplier ranking..."):
        ranking, report = run_pipeline(
            df=df,
            layer=layer,
            epochs=epochs,
            top_k=top_k,
            carbon_ceiling=carbon_ceiling if use_ceiling else None,
            net_zero_weight=net_zero_weight,
        )

    top = ranking[ranking["eligible"]].head(top_k)
    eligible_count = int(ranking["eligible"].sum())
    excluded_count = int((~ranking["eligible"]).sum())

    c1, c2, c3 = st.columns(3)
    c1.metric("Eligible suppliers", eligible_count)
    c2.metric("Excluded suppliers", excluded_count)
    c3.metric("Top rank closeness", f"{top['topsis_closeness'].iloc[0]:.3f}" if not top.empty else "n/a")

    tab1, tab2, tab3, tab4 = st.tabs(["Ranking", "Report", "Chart", "Download"])

    with tab1:
        st.dataframe(top, use_container_width=True)

    with tab2:
        st.text(report)

    with tab3:
        if not top.empty:
            chart_df = top[["supplier_id", "topsis_closeness"]].set_index("supplier_id")
            st.bar_chart(chart_df)
        else:
            st.info("No eligible suppliers to chart.")

    with tab4:
        st.download_button(
            "Download full ranking CSV",
            data=to_csv_download(ranking),
            file_name="supplier_ranking.csv",
            mime="text/csv",
        )
else:
    st.caption("Choose your settings in the sidebar and click Run ranking.")