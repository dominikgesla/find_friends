import streamlit as st
import pandas as pd
from pycaret.clustering import load_model, predict_model
import plotly.express as px
import json

MODEL_NAME = 'welcome_survey_clustering_pipeline_v3'
DATA = 'welcome_survey_simple_v3.csv'
CLUSTER_NAMES_AND_DESCRIPTIONS = 'welcome_survey_cluster_names_and_descriptions_v3.json'

@st.cache_data
def get_model():
    return load_model(MODEL_NAME)

@st.cache_data
def get_cluster_names_and_descriptions():
    with open(CLUSTER_NAMES_AND_DESCRIPTIONS, "r", encoding='utf-8') as f:
        return json.loads(f.read())

@st.cache_data
def get_all_participants():
    model = get_model()
    all_df = pd.read_csv(DATA, sep=';')
    df_with_clusters = predict_model(model, data=all_df)

    if 'name' not in df_with_clusters.columns:
        df_with_clusters['name'] = all_df['name']

    return df_with_clusters

with st.sidebar:
    st.header("powiedz nam cos o sobie")
    st.markdown("pomozemy Ci znalezdz osoby, które mają podobne zainteresowania")
    age = st.selectbox("Wiek", ['<18', '25-34', '45-54','35-44','18-24','>=65'])
    edu_level = st.selectbox("Wykształcenie", ['Podstawowe', 'Średnie', 'Wyższe'])
    fav_animals = st.selectbox("Ulubione zwierzęta", ['Brak ulubionych', 'Psy', 'Koty', 'Inne', 'Koty i Psy'])
    fav_place = st.selectbox("Ulubione miejsce",['Nad wodą', 'W lesie', 'W górach', 'Inne'])
    gender = st.radio("Płeć",['Mężczyzna','Kobieta'])

    person_df = pd.DataFrame([
        {
            'age': age,
            'edu_level': edu_level,
            'fav_animals': fav_animals,
            'fav_place': fav_place,
            'gender': gender
        }
    ])

model = get_model()
all_df_with_clusters = get_all_participants()
cluster_names_and_descriptions = get_cluster_names_and_descriptions()

prediction = predict_model(model, data=person_df)
predicted_cluster_id = prediction["Cluster"].values[0]
cluster_info = cluster_names_and_descriptions[predicted_cluster_id]

st.title("Twoja nowa społeczność")
st.header(f"Grupa: {cluster_info['name']}")
st.info(cluster_info['description'])

same_cluster_df = all_df_with_clusters[all_df_with_clusters["Cluster"] == predicted_cluster_id]

tab1, tab2 = st.tabs(["👥 Twoi Znajomi", "📊 Analiza Grupy"])

with tab1:
    st.subheader("Oto osoby, z którymi złapiesz wspólny język:")
    display_cols = ['name', 'age', 'edu_level', 'fav_animals', 'fav_place']
    df_to_show = (
        same_cluster_df[display_cols]
        .astype(str)
        .replace('nan', '-')
        .replace('None', '-')
        .fillna("-")  
        .rename(columns={
            'name': 'Imię i nazwisko',
            'age': 'Wiek',
            'edu_level': 'Wykształcenie',
            'fav_animals': 'Ulubione zwierzęta',
            'fav_place': 'Ulubione miejsce'
        })
    )
    sample_size = min(len(same_cluster_df), 5)
    st.dataframe(df_to_show.sample(sample_size), width='stretch', hide_index=True)
    st.caption("Przykładowe profile osób z Twojej grupy.")

with tab2:
    st.subheader("Kim są ludzie w Twojej grupie?")
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig_age = px.histogram(same_cluster_df.sort_values("age"), x="age", color="gender", title="Rozkład wieku")
        st.plotly_chart(fig_age, width='stretch')
        
        fig_edu = px.histogram(same_cluster_df, x="edu_level", color="gender", title="Wykształcenie")
        st.plotly_chart(fig_edu, width='stretch')

    with col2:
        fig_gender = px.histogram(same_cluster_df, x="gender", color="gender", title="Płeć (rozkład)")
        st.plotly_chart(fig_gender, width='stretch')
        
        fig_place = px.histogram(same_cluster_df, x="fav_place", color="gender", title="Ulubione miejsca")
        st.plotly_chart(fig_place, width='stretch')

    fig_animals = px.histogram(same_cluster_df, x="fav_animals", color="gender", title="Zwierzęta vs Płeć")
    st.plotly_chart(fig_animals, width='stretch')