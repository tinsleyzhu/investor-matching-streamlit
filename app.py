# app.py

import streamlit as st
import pandas as pd

from recommender_core import (
    find_company_id_by_name,
    recommend_investors_for_company,
)

st.set_page_config(page_title="Investor–Startup Matching", layout="wide")

st.title("🔍 Investor–Startup Matching Engine")
st.write(
    "Type a startup name, select the company, and see a ranked list of investors "
    "who are most likely to be a fit based on historical investment patterns."
)

# Input: company search
query = st.text_input("Startup name", placeholder="e.g., Airbnb, Stripe, etc.")

selected_company_id = None
selected_company_name = None

if query:
    matches = find_company_id_by_name(query, top_k=10)
    if matches.empty:
        st.warning("No companies found matching that name.")
    else:
        # Let user pick one company from a dropdown
        options = [
            f"{row['name']}  ({row['id']})"
            for _, row in matches.iterrows()
        ]
        choice = st.selectbox("Select a company:", options)

        if choice:
            # Extract id from the selected option
            # format: "Name  (c:1234)"
            cid = choice.split("(")[-1].strip(")")
            selected_company_id = cid
            selected_company_name = choice.split("  (")[0]

if selected_company_id:
    st.markdown(f"### Recommended Investors for **{selected_company_name}**")

    top_n = st.slider("Number of investors to show", min_value=5, max_value=50, value=15, step=5)

    if st.button("Generate recommendations"):
        with st.spinner("Calculating investor fit..."):
            recs = recommend_investors_for_company(selected_company_id, top_n=top_n)

        if recs.empty:
            st.info("No recommendations available for this company.")
        else:
            # Show a nice table
            display_df = recs.copy()
            display_df["similarity"] = display_df["similarity"].round(3)
            display_df = display_df.rename(columns={
                "investor_name": "Investor",
                "similarity": "Fit Score",
                "category_code": "Category",
                "country_code": "Country",
                "city": "City",
            })
            st.dataframe(display_df[["Investor", "Fit Score", "Category", "Country", "City"]])
