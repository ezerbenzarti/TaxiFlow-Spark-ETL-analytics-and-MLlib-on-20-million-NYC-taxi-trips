"""TaxiFlow dashboard: `streamlit run dashboard/app.py` (reads the Parquet tables written by phase 2)."""
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
A, R = ROOT / "data" / "analytics", ROOT / "reports"
DOW = {1: "Dim", 2: "Lun", 3: "Mar", 4: "Mer", 5: "Jeu", 6: "Ven", 7: "Sam"}
st.set_page_config(page_title="TaxiFlow", page_icon=":material/local_taxi:", layout="wide")


@st.cache_data
def table(name):
    return pd.read_parquet(A / name)


@st.cache_data
def report(name):
    p = R / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


st.title("TaxiFlow : taxis jaunes de New York, janvier à juin 2024", anchor=False)
q = report("phase1_quality")
daily = table("daily_kpis").sort_values("pickup_date")
daily["pickup_date"] = pd.to_datetime(daily.pickup_date)

with st.container(horizontal=True):
    st.metric("Courses brutes", f"{q.get('rows_raw', 0):,}".replace(",", " "), border=True)
    st.metric("Courses valides", f"{q.get('rows_clean', 0):,}".replace(",", " "), border=True)
    st.metric("Chiffre d'affaires", f"{daily.revenue.sum() / 1e6:,.0f} M$".replace(",", " "), border=True)
    st.metric("Durée médiane", f"{q.get('valid_profile', {}).get('dur_p50_p95', [0])[0]:.1f} min", border=True)

t1, t2, t3, t4 = st.tabs(["Tendances", "Demande et vitesse", "Zones", "Qualité, ML et performance"])
with t1:
    metric = st.segmented_control("Indicateur", ["trips", "revenue", "avg_duration_min", "avg_speed_mph"], default="trips",
                                  format_func={"trips": "Courses", "revenue": "Chiffre d'affaires", "avg_duration_min": "Durée moyenne",
                                               "avg_speed_mph": "Vitesse moyenne"}.get)
    st.line_chart(daily.set_index("pickup_date")[[metric]], alt=f"Évolution quotidienne : {metric}")
    air = table("airport_trips")
    st.subheader("Courses liées aux aéroports par mois", anchor=False)
    st.bar_chart(air, x="source_month", y="trips", color="airport", stack=False, alt="Courses aéroport par mois")

with t2:
    hd = table("hourly_demand").assign(jour=lambda d: d.pickup_dow.map(DOW))
    c1, c2 = st.columns(2)
    for col, field, title, scheme in [(c1, "trips", "Courses par jour et par heure", "blues"),
                                      (c2, "avg_speed_mph", "Vitesse moyenne (mph)", "redyellowgreen")]:
        chart = alt.Chart(hd).mark_rect().encode(
            x=alt.X("pickup_hour:O", title="Heure"), y=alt.Y("jour:N", sort=list(DOW.values()), title=None),
            color=alt.Color(f"{field}:Q", scale=alt.Scale(scheme=scheme), title=None), tooltip=["jour", "pickup_hour", field])
        col.subheader(title, anchor=False)
        col.altair_chart(chart, alt=title)
    pt = table("payment_tips")
    st.subheader("Pourboire moyen (paiements par carte) selon l'heure", anchor=False)
    st.line_chart(pt[pt.payment_name == "Credit card"].sort_values("pickup_hour"), x="pickup_hour", y="avg_tip_pct",
                  y_label="% du tarif", alt="Pourboire moyen par heure")

with t3:
    z = table("zone_pickups").sort_values("trips", ascending=False)
    boroughs = st.pills("Arrondissements", sorted(z.pu_borough.dropna().unique()), selection_mode="multi",
                        default=["Manhattan", "Queens"])
    zz = z[z.pu_borough.isin(boroughs)].head(20)
    st.bar_chart(zz, x="pu_zone", y="trips", horizontal=True, sort="-trips", alt="Zones de prise en charge les plus actives")
    st.subheader("Flux entre arrondissements", anchor=False)
    flows = table("borough_flows").pivot_table(index="pu_borough", columns="do_borough", values="trips").fillna(0).astype(int)
    st.dataframe(flows, alt="Matrice des flux entre arrondissements")

with t4:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Règles de qualité (lignes rejetées)", anchor=False)
        rv = pd.Series(q.get("rule_violations", {})).sort_values()
        st.bar_chart(rv, horizontal=True, alt="Lignes rejetées par règle de qualité")
    with c2:
        st.subheader("Prévision de durée (test, juin)", anchor=False)
        ml = report("phase3_ml")
        if ml:
            st.dataframe(pd.DataFrame({k: v["test"] for k, v in ml["results"].items()}).T, alt="Erreurs des modèles de durée")
    b = report("phase4_benchmark")
    if b:
        st.subheader("Spark contre Pandas (temps médian total, s)", anchor=False)
        bs = pd.DataFrame(b["summary_median_s"])
        st.line_chart(bs, x="rows", y="total_s", color="engine", alt="Temps total selon la taille des données")
