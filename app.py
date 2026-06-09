import os
import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(
    page_title="Predykcja choroby serca",
    layout="wide",
)

@st.cache_resource
def wczytaj_model():
    sciezka = "model.pkl"
    if not os.path.exists(sciezka):
        return None
    return joblib.load(sciezka)

@st.cache_data
def wczytaj_dane():
    return pd.read_csv("heart.csv")

model_data = wczytaj_model()
df = wczytaj_dane()


pipeline   = model_data["pipeline"]
cat_cols   = model_data["categorical_cols"]
num_cols   = model_data["numeric_cols"]

with st.sidebar:
    st.header("Dane pacjenta")

    age = st.slider("Wiek", 18, 90, 52)

    sex = st.selectbox("Płeć", ["M", "F"], format_func=lambda x: "Mężczyzna" if x == "M" else "Kobieta")

    chest_pain = st.selectbox(
        "Typ bólu w klatce piersiowej",
        ["ATA", "NAP", "ASY", "TA"],
        format_func=lambda x: {
            "ATA": "Atypowa dusznica",
            "NAP": "Ból niewysiłkowy",
            "ASY": "Bezobjawowy",
            "TA":  "Typowa dusznica",
        }[x],
        index=2,
    )

    resting_bp  = st.number_input("Ciśnienie spoczynkowe [mm Hg]", 60, 250, 130)
    cholesterol = st.number_input("Cholesterol [mg/dl]", 0, 700, 200)

    fasting_bs = st.selectbox(
        "Cukier na czczo > 120 mg/dl?",
        [0, 1],
        format_func=lambda x: "Tak" if x == 1 else "Nie",
    )

    resting_ecg = st.selectbox(
        "Wynik EKG w spoczynku",
        ["Normal", "ST", "LVH"],
        format_func=lambda x: {
            "Normal": "Prawidłowe",
            "ST":     "Zmiany ST-T",
            "LVH":   "Przerost lewej komory",
        }[x],
    )

    max_hr = st.slider("Maks. tętno [bpm]", 50, 220, 140)

    ex_angina = st.selectbox(
        "Dławica wysiłkowa?",
        ["N", "Y"],
        format_func=lambda x: "Tak" if x == "Y" else "Nie",
    )

    oldpeak  = st.slider("Oldpeak (obniżenie ST)", -3.0, 8.0, 0.0, 0.1)

    st_slope = st.selectbox(
        "Nachylenie odcinka ST",
        ["Up", "Flat", "Down"],
        format_func=lambda x: {"Up": "Wznoszące", "Flat": "Płaskie", "Down": "Opadające"}[x],
    )

    st.divider()
    predict_btn = st.button("Wykonaj predykcję", use_container_width=True, type="primary")

pacjent = {
    "Sex": sex, "ChestPainType": chest_pain, "RestingECG": resting_ecg,
    "ExerciseAngina": ex_angina, "ST_Slope": st_slope,
    "Age": age, "RestingBP": resting_bp, "Cholesterol": cholesterol,
    "FastingBS": fasting_bs, "MaxHR": max_hr, "Oldpeak": oldpeak,
}
pacjent_df = pd.DataFrame([pacjent])

st.title("Predykcja choroby serca")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Pacjentów w zbiorze", len(df))
c2.metric("Z chorobą serca", int(df["HeartDisease"].sum()))
c3.metric("Dokładność modelu", f"{model_data['accuracy']*100:.1f}%")
c4.metric("AUC-ROC", f"{model_data['auc']:.3f}")

st.divider()

tab1, tab2, tab3 = st.tabs(["Predykcja", "Analiza danych", "Informacje"])

with tab1:
    col_left, col_right = st.columns([1, 1.2])

    with col_left:
        st.subheader("Wprowadzone dane")

        dane_opis = pd.DataFrame({
            "Parametr": [
                "Wiek", "Płeć", "Typ bólu", "Ciśnienie spoczynkowe",
                "Cholesterol", "Cukier na czczo", "EKG",
                "Maks. tętno", "Dławica wysiłkowa", "Oldpeak", "Nachylenie ST"
            ],
            "Wartość": [
                f"{age} lat",
                "Mężczyzna" if sex == "M" else "Kobieta",
                chest_pain, f"{resting_bp} mm Hg", f"{cholesterol} mg/dl",
                "Tak" if fasting_bs else "Nie", resting_ecg,
                f"{max_hr} bpm", "Tak" if ex_angina == "Y" else "Nie",
                f"{oldpeak:.1f}", st_slope,
            ]
        })
        st.dataframe(dane_opis, hide_index=True, use_container_width=True)

    with col_right:
        st.subheader("Wynik predykcji")

        if predict_btn:
            input_df = pacjent_df[cat_cols + num_cols]
            proba    = pipeline.predict_proba(input_df)[0]
            pred     = pipeline.predict(input_df)[0]
            p_choroba = proba[1]
            p_zdrowy  = proba[0]

            if pred == 1:
                st.error(f"Podwyższone ryzyko choroby serca  —  prawdopodobieństwo: {p_choroba*100:.1f}%")
            else:
                st.success(f"Niskie ryzyko choroby serca  —  prawdopodobieństwo choroby: {p_choroba*100:.1f}%")

            fig_bar = go.Figure(go.Bar(
                x=[p_zdrowy * 100, p_choroba * 100],
                y=["Brak choroby", "Choroba serca"],
                orientation="h",
                marker_color=["seagreen", "crimson"],
                text=[f"{p_zdrowy*100:.1f}%", f"{p_choroba*100:.1f}%"],
                textposition="inside",
            ))
            fig_bar.update_layout(
                height=120, margin=dict(t=5, b=5, l=5, r=5),
                xaxis=dict(visible=False), showlegend=False,
            )
            st.plotly_chart(fig_bar, use_container_width=True)

            st.subheader("Porównanie z populacją")
            podobni = df[(df["Sex"] == sex) & (df["Age"].between(age - 5, age + 5))]
            if len(podobni) > 0:
                pop_risk = podobni["HeartDisease"].mean() * 100
                mc1, mc2 = st.columns(2)
                mc1.metric(f"Ryzyko w populacji ({sex}, +-5 lat)", f"{pop_risk:.1f}%")
                mc2.metric("Osoby w grupie porównawczej", len(podobni))
            else:
                st.info("Za mało danych w zbiorze do porównania.")

        else:
            st.info("Uzupełnij dane pacjenta w panelu bocznym i kliknij wykonaj predykcję.")

with tab2:
    st.subheader("Ważność cech w modelu")
    fi = model_data["feature_importance"]

    grouped = {}
    for feat, val in fi.items():
        if feat in num_cols:
            grouped[feat] = grouped.get(feat, 0) + val
        else:
            base = feat.split("_")[0]
            grouped[base] = grouped.get(base, 0) + val

    fi_series = pd.Series(grouped).sort_values(ascending=True)

    fig_fi = go.Figure(go.Bar(
        x=fi_series.values, y=fi_series.index, orientation="h",
        marker_color="royalblue",
    ))
    fig_fi.update_layout(height=350, margin=dict(t=10, b=10, l=10, r=10),
                         xaxis_title="Ważność")
    st.plotly_chart(fig_fi, use_container_width=True)

    st.subheader("Rozkłady wybranych cech")

    wybrana_cecha = st.selectbox("Wybierz cechę", ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"])

    d0 = df[df["HeartDisease"] == 0][wybrana_cecha]
    d1 = df[df["HeartDisease"] == 1][wybrana_cecha]

    fig_hist = go.Figure()
    fig_hist.add_trace(go.Histogram(x=d0, name="Brak choroby", marker_color="seagreen",
                                    opacity=0.7, nbinsx=25))
    fig_hist.add_trace(go.Histogram(x=d1, name="Choroba serca", marker_color="crimson",
                                    opacity=0.7, nbinsx=25))
    fig_hist.update_layout(barmode="overlay", height=300,
                           margin=dict(t=10, b=30, l=10, r=10))
    st.plotly_chart(fig_hist, use_container_width=True)

    st.subheader("Wiek vs maks. tętno")
    fig_sc = px.scatter(
        df, x="Age", y="MaxHR",
        color=df["HeartDisease"].map({0: "Zdrowy", 1: "Chory"}),
        color_discrete_map={"Zdrowy": "seagreen", "Chory": "crimson"},
        opacity=0.6,
    )
    fig_sc.update_layout(height=350, margin=dict(t=10, b=30, l=10, r=10),
                         legend_title_text="")
    st.plotly_chart(fig_sc, use_container_width=True)

    st.subheader("Korelacje między cechami")
    cols_corr = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak", "HeartDisease"]
    corr = df[cols_corr].corr()
    fig_heat = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                         zmin=-1, zmax=1)
    fig_heat.update_layout(height=400, margin=dict(t=10, b=10, l=10, r=10))
    st.plotly_chart(fig_heat, use_container_width=True)

    st.subheader("Podgląd danych")
    st.dataframe(df.head(30), use_container_width=True, hide_index=True)


with tab3:
    st.subheader("O aplikacji")
    st.write("""
    Aplikacja służy do predykcji ryzyka choroby serca na podstawie danych klinicznych pacjenta.
    Wykorzystuje model Random Forest Classifier wytrenowany na zbiorze danych
    zawierającym dane 918 pacjentów.
    """)

    st.subheader("Opis zmiennych")
    opis = pd.DataFrame({
        "Zmienna": ["Age", "Sex", "ChestPainType", "RestingBP", "Cholesterol",
                     "FastingBS", "RestingECG", "MaxHR", "ExerciseAngina",
                     "Oldpeak", "ST_Slope", "HeartDisease"],
        "Opis": [
            "Wiek pacjenta w latach",
            "Płeć: M = mężczyzna, F = kobieta",
            "Typ bólu w klatce piersiowej (TA, ATA, NAP, ASY)",
            "Ciśnienie tętnicze spoczynkowe [mm Hg]",
            "Cholesterol w surowicy [mg/dl]",
            "Cukier we krwi na czczo > 120 mg/dl (1 = tak, 0 = nie)",
            "Wynik EKG: Normal, ST, LVH",
            "Maks. tętno osiągnięte podczas testu wysiłkowego",
            "Dławica wywołana wysiłkiem (Y/N)",
            "Obniżenie odcinka ST względem spoczynku",
            "Nachylenie szczytowego ST (Up, Flat, Down)",
            "Zmienna docelowa: 1 = choroba, 0 = brak",
        ]
    })
    st.dataframe(opis, hide_index=True, use_container_width=True)

    st.subheader("Parametry modelu")
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Dokładność", f"{model_data['accuracy']*100:.1f}%")
    p2.metric("AUC-ROC", f"{model_data['auc']:.3f}")
    p3.metric("Algorytm", "Random Forest")
    p4.metric("Liczba drzew", "300")