import pickle
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Stay or Leave?", page_icon="🪑", layout="centered")

# Label encoding used for text columns (alphabetical order)
EDUCATION = {"Bachelors": 0, "Masters": 1, "PHD": 2}
CITY = {"Bangalore": 0, "New Delhi": 1, "Pune": 2}
GENDER = {"Female": 0, "Male": 1}
BENCHED = {"No": 0, "Yes": 1}

STAY, LEAVE = "#1f9d8a", "#e0567a"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500;800&display=swap');
h1, h2, h3, .verdict {font-family:'Bricolage Grotesque', sans-serif !important;}
.table {display:flex; flex-wrap:wrap; gap:10px; justify-content:center; margin:18px 0;}
.seat {width:82px; padding:12px 4px; border-radius:41px 41px 12px 12px; color:#fff;
       text-align:center; line-height:1.35; font-size:13px;}
.seat b {display:block; font-size:28px;}
.verdict {font-size:34px; font-weight:800; text-align:center;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    with open(Path(__file__).parent / "day01_KNN.pkl", "rb") as f:
        return pickle.load(f)


model = load_model()

st.title("Stay or leave?")
st.write("Describe an employee. The 7 most similar people in the training data "
         "vote on what happens next.")

with st.form("employee"):
    left, right = st.columns(2)
    with left:
        education = st.selectbox("Education", EDUCATION)
        city = st.selectbox("City", CITY, index=2)
        gender = st.radio("Gender", GENDER, horizontal=True)
        benched = st.radio("Ever benched?", BENCHED, horizontal=True)
    with right:
        year = st.slider("Joining year", 2012, 2018, 2016)
        age = st.slider("Age", 22, 41, 27)
        tier = st.select_slider("Payment tier", [1, 2, 3], value=3)
        experience = st.slider("Years of experience in current domain", 0, 7, 2)
    go = st.form_submit_button("Ask the neighbours", type="primary",
                               use_container_width=True)

if go:
    row = pd.DataFrame([{
        "Education": EDUCATION[education],
        "JoiningYear": year,
        "City": CITY[city],
        "PaymentTier": tier,
        "Age": age,
        "Gender": GENDER[gender],
        "EverBenched": BENCHED[benched],
        "ExperienceInCurrentDomain": experience,
    }])[list(model.feature_names_in_)]

    prediction = model.predict(row)[0]
    _, index = model.kneighbors(row)
    votes = model.classes_[model._y[index[0]]]

    seats = "".join(
        f'<div class="seat" style="background:{LEAVE if v == 1 else STAY}">'
        f'<b>{"🚪" if v == 1 else "🪑"}</b>{"Left" if v == 1 else "Stayed"}</div>'
        for v in votes
    )
    st.markdown(f'<div class="table">{seats}</div>', unsafe_allow_html=True)

    leaving = int((votes == 1).sum())
    text = "Likely to leave" if prediction == 1 else "Likely to stay"
    color = LEAVE if prediction == 1 else STAY
    st.markdown(f'<div class="verdict" style="color:{color}">{text}</div>',
                unsafe_allow_html=True)
    st.caption(f"{leaving} of {len(votes)} neighbours left, closest first from the left. "
               "This is a learning project, not a basis for HR decisions.")
