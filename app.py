import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

# ── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Tourism Experience Analytics",
    page_icon="🌍",
    layout="wide"
)

# ── Load Models ──────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    models_dir = os.path.join(os.path.dirname(__file__), 'models')
    clf          = joblib.load(f'{models_dir}/visit_mode_classifier.pkl')
    reg          = joblib.load(f'{models_dir}/rating_predictor.pkl')
    item_sim     = joblib.load(f'{models_dir}/item_similarity.pkl')
    att_lookup   = joblib.load(f'{models_dir}/attraction_lookup.pkl')
    type_lookup  = joblib.load(f'{models_dir}/type_lookup.pkl')
    features     = joblib.load(f'{models_dir}/features.pkl')
    scaler       = joblib.load(f'{models_dir}/scaler.pkl')
    meta_df      = pd.read_csv(f'{models_dir}/attractions_meta.csv')
    return clf, reg, item_sim, att_lookup, type_lookup, features, scaler, meta_df

try:
    clf, reg, item_sim, att_lookup, type_lookup, features, scaler, meta_df = load_models()
    models_loaded = True
except Exception as e:
    models_loaded = False
    load_error = str(e)

# ── Header ───────────────────────────────────────────────────────────────────
st.title("🌍 Tourism Experience Analytics")
st.markdown("**Classification · Prediction · Recommendation · Analytics**")
st.markdown("---")

if not models_loaded:
    st.error(f"❌ Could not load models: {load_error}")
    st.info("👉 Run all notebook cells first, download `models.zip`, extract it, and place the `models/` folder next to `app.py`.")
    st.stop()

# ── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 Visit Mode Prediction",
    "⭐ Rating Prediction",
    "🔍 Attraction Recommendations",
    "📊 Analytics Dashboard"
])

CONTINENT_MAP = {"Africa": 1, "America": 2, "Asia": 3, "Australia & Oceania": 4, "Europe": 5}
MONTH_NAMES   = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]

def build_input(year, month, cont_id, region_id, country_id, att_id, type_id, user_avg_rating=4.0, user_visit_count=3):
    raw = pd.DataFrame([[year, month, cont_id, region_id, country_id, att_id, type_id, user_avg_rating, user_visit_count]],
                       columns=features)
    return scaler.transform(raw)

# ───────────────────────────────────────────────────────────────────────────
# TAB 1 — Visit Mode Classification
# ───────────────────────────────────────────────────────────────────────────
with tab1:
    st.header("🎯 Predict Visit Mode")
    st.markdown("Enter trip details to predict whether the visit is *Business, Couples, Family, Friends,* or *Solo*.")

    col1, col2 = st.columns(2)
    with col1:
        visit_year    = st.selectbox("Visit Year", [2021, 2022, 2023, 2024], index=1)
        visit_month   = st.selectbox("Visit Month", range(1, 13), index=5, format_func=lambda m: MONTH_NAMES[m-1])
        continent     = st.selectbox("Visitor's Continent", list(CONTINENT_MAP.keys()))
        cont_id       = CONTINENT_MAP[continent]
    with col2:
        region_id     = st.slider("Region ID",  1, 22,  10)
        country_id    = st.slider("Country ID", 1, 165, 50)
        attraction_id = st.number_input("Attraction ID", min_value=1, max_value=1698, value=640)
        type_id       = st.slider("Attraction Type ID", 1, 63, 13)
        user_avg      = st.slider("Your Avg Past Rating", 1.0, 5.0, 4.0, 0.1)
        user_count    = st.slider("Number of Past Visits", 1, 50, 5)

    if st.button("🔮 Predict Visit Mode", use_container_width=True):
        input_scaled = build_input(visit_year, visit_month, cont_id, region_id,
                                   country_id, attraction_id, type_id, user_avg, user_count)
        prediction = clf.predict(input_scaled)[0]
        proba      = clf.predict_proba(input_scaled)[0]
        classes    = clf.classes_

        st.success(f"### Predicted Visit Mode: **{prediction}**")
        prob_df = pd.DataFrame({'Visit Mode': classes, 'Probability': proba}).sort_values('Probability', ascending=False)
        st.bar_chart(prob_df.set_index('Visit Mode')['Probability'])
        mode_icons = {"Business": "💼", "Couples": "💑", "Family": "👨‍👩‍👧", "Friends": "👫", "Solo": "🧍"}
        st.markdown(f"## {mode_icons.get(prediction, '🌍')} {prediction}")

# ───────────────────────────────────────────────────────────────────────────
# TAB 2 — Rating Regression
# ───────────────────────────────────────────────────────────────────────────
with tab2:
    st.header("⭐ Predict Attraction Rating")
    st.markdown("Predict the expected rating (1–5) a visitor is likely to give.")

    col1, col2 = st.columns(2)
    with col1:
        r_year    = st.selectbox("Visit Year",  [2021, 2022, 2023, 2024], index=1, key="r_year")
        r_month   = st.selectbox("Visit Month", range(1, 13), index=5, format_func=lambda m: MONTH_NAMES[m-1], key="r_month")
        r_cont    = st.selectbox("Visitor's Continent", list(CONTINENT_MAP.keys()), key="r_cont")
        r_cont_id = CONTINENT_MAP[r_cont]
    with col2:
        r_region  = st.slider("Region ID",  1, 22,  10, key="r_reg")
        r_country = st.slider("Country ID", 1, 165, 50, key="r_cou")
        r_att     = st.number_input("Attraction ID", min_value=1, max_value=1698, value=640, key="r_att")
        r_type    = st.slider("Attraction Type ID", 1, 63, 13, key="r_typ")
        r_avg     = st.slider("Your Avg Past Rating", 1.0, 5.0, 4.0, 0.1, key="r_avg")
        r_count   = st.slider("Number of Past Visits", 1, 50, 5, key="r_cnt")

    if st.button("⭐ Predict Rating", use_container_width=True):
        input_scaled = build_input(r_year, r_month, r_cont_id, r_region,
                                   r_country, r_att, r_type, r_avg, r_count)
        pred_rating = float(np.clip(reg.predict(input_scaled)[0], 1, 5))

        st.success(f"### Predicted Rating: **{pred_rating:.2f} / 5.0**")
        stars = "⭐" * int(round(pred_rating))
        st.markdown(f"## {stars}")
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Predicted Rating", f"{pred_rating:.2f}")
        col_b.metric("Rounded Stars",    f"{round(pred_rating):.0f} / 5")
        col_c.metric("Satisfaction",     "High 😊" if pred_rating >= 4 else ("Medium 😐" if pred_rating >= 3 else "Low 😞"))

# ───────────────────────────────────────────────────────────────────────────
# TAB 3 — Attraction Recommendations
# ───────────────────────────────────────────────────────────────────────────
with tab3:
    st.header("🔍 Attraction Recommendations")
    st.markdown("Find similar attractions using **Item-Based Collaborative Filtering** (cosine similarity on user rating patterns).")

    available_ids   = [aid for aid in item_sim.index if aid in att_lookup]
    available_names = [f"{att_lookup[aid]} (ID: {aid})" for aid in available_ids[:500]]

    selected_label = st.selectbox("Select an Attraction", available_names)
    selected_id    = int(selected_label.split("ID: ")[1].rstrip(")"))
    top_n          = st.slider("Number of Recommendations", 3, 15, 5)

    if st.button("🔍 Get Recommendations", use_container_width=True):
        similar = item_sim[selected_id].drop(selected_id).nlargest(top_n)
        results = pd.DataFrame({
            'Attraction':       [att_lookup.get(aid, f'ID {aid}') for aid in similar.index],
            'Type':             [type_lookup.get(aid, 'Unknown')  for aid in similar.index],
            'Similarity Score':  similar.values.round(4)
        })
        sel_name = att_lookup.get(selected_id, str(selected_id))
        sel_type = type_lookup.get(selected_id, 'Unknown')
        st.info(f"**Selected:** {sel_name} | **Type:** {sel_type}")
        st.markdown(f"### Top {top_n} Similar Attractions")
        st.dataframe(results, use_container_width=True, hide_index=True)
        st.bar_chart(results.set_index('Attraction')['Similarity Score'])

# ───────────────────────────────────────────────────────────────────────────
# TAB 4 — Analytics Dashboard
# ───────────────────────────────────────────────────────────────────────────
with tab4:
    st.header("📊 Tourism Analytics Dashboard")
    st.markdown("Explore patterns in popular attractions, regions, and visitor segments.")

    # Summary metrics
    st.subheader("Dataset Overview")
    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("Total Attractions", f"{meta_df['AttractionId'].nunique():,}")
    col_b.metric("Attraction Types",  f"{meta_df['AttractionType'].nunique()}")
    col_c.metric("Countries",         f"{meta_df['Country'].nunique()}")
    col_d.metric("Visit Modes",       f"{meta_df['VisitModeLabel'].nunique()}")

    st.markdown("---")

    # Visit Mode distribution
    st.subheader("Visit Mode Distribution")
    mode_counts = meta_df['VisitModeLabel'].value_counts()
    fig1, ax1 = plt.subplots(figsize=(8, 3))
    colors = ['#4E79A7','#F28E2B','#E15759','#76B7B2','#59A14F']
    ax1.bar(mode_counts.index, mode_counts.values, color=colors[:len(mode_counts)], edgecolor='black')
    ax1.set_title('Visitor Count by Visit Mode', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Count')
    st.pyplot(fig1)
    plt.close()

    col1, col2 = st.columns(2)

    # Top Attraction Types
    with col1:
        st.subheader("Top Attraction Types")
        type_counts = meta_df['AttractionType'].value_counts().head(10)
        fig2, ax2 = plt.subplots(figsize=(6, 5))
        type_counts.sort_values().plot(kind='barh', ax=ax2, color='tomato', edgecolor='black')
        ax2.set_title('Top 10 Attraction Types')
        ax2.set_xlabel('Count')
        st.pyplot(fig2)
        plt.close()

    # Visitors by Continent (pie chart)
    with col2:
        st.subheader("Visitors by Continent")
        cont_counts = meta_df['Continent'].value_counts()
        fig3, ax3 = plt.subplots(figsize=(6, 5))
        ax3.pie(cont_counts.values, labels=cont_counts.index, autopct='%1.1f%%',
                colors=['#4E79A7','#F28E2B','#E15759','#76B7B2','#59A14F','#B07AA1'])
        ax3.set_title('Visitor Distribution by Continent')
        st.pyplot(fig3)
        plt.close()

    # Top 10 Countries
    st.subheader("Top 10 Visitor Countries")
    top_countries = meta_df['Country'].value_counts().head(10)
    fig4, ax4 = plt.subplots(figsize=(10, 4))
    top_countries.sort_values().plot(kind='barh', ax=ax4, color='mediumpurple', edgecolor='black')
    ax4.set_title('Top 10 Countries by Visit Count')
    ax4.set_xlabel('Number of Visits')
    st.pyplot(fig4)
    plt.close()

# ── Footer ───────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption("Tourism Experience Analytics | Built with Streamlit · scikit-learn · pandas")
