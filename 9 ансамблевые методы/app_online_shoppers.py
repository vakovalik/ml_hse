
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title="Online Shoppers Purchasing Intention", layout="centered")
st.title("🛍️ Прогнозирование покупок в интернет-магазине")
st.caption("Прототип на открытом датасете Online Shoppers Purchasing Intention (UCI).")

@st.cache_resource
def load_artifact():
    return joblib.load("online_shoppers_model.joblib")

try:
    artifact = load_artifact()
    model = artifact["pipeline"]
    threshold = artifact["threshold"]
    features = artifact["feature_columns"]
    model_name = artifact.get("model_name", "Ансамблевая модель")
    st.info(f"Модель: **{model_name}** | Оптимальный рабочий порог: **{threshold:.2f}**")
except Exception as e:
    st.error(f"Не удалось загрузить модель: {e}. Убедитесь, что online_shoppers_model.joblib находится в той же папке.")
    st.stop()

with st.form("session_form"):
    st.subheader("Характеристики сессии посетителя")

    col1, col2 = st.columns(2)
    with col1:
        admin_pages = st.number_input("Administrative (админ. страниц)", min_value=0, max_value=50, value=2)
        admin_duration = st.number_input("Administrative Duration (сек)", min_value=0.0, max_value=5000.0, value=60.0)
        info_pages = st.number_input("Informational (инфо. страниц)", min_value=0, max_value=30, value=1)
        info_duration = st.number_input("Informational Duration (сек)", min_value=0.0, max_value=5000.0, value=20.0)
        prod_pages = st.number_input("ProductRelated (товарных страниц)", min_value=0, max_value=500, value=25)
        prod_duration = st.number_input("ProductRelated Duration (сек)", min_value=0.0, max_value=50000.0, value=850.0)
        month = st.selectbox("Месяц (Month)", ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], index=8)
        visitor = st.selectbox("Тип посетителя (VisitorType)", ["Returning_Visitor", "New_Visitor", "Other"])

    with col2:
        bounce_rate = st.slider("BounceRates (доля отказов)", 0.0, 0.2, 0.01, step=0.001)
        exit_rate = st.slider("ExitRates (доля выходов)", 0.0, 0.2, 0.02, step=0.001)
        special_day = st.slider("Близость праздника (SpecialDay)", 0.0, 1.0, 0.0, step=0.2)
        os = st.selectbox("Операционная система (OperatingSystems)", ["1", "2", "3", "4", "5", "6", "7", "8"], index=1)
        browser = st.selectbox("Браузер (Browser)", ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10"], index=1)
        region = st.selectbox("Регион (Region)", ["1", "2", "3", "4", "5", "6", "7", "8", "9"], index=0)
        traffic = st.selectbox("Источник трафика (TrafficType)", [str(i) for i in range(1, 21)], index=1)
        weekend = st.selectbox("Выходной день (Weekend)", ["False", "True"])

    submitted = st.form_submit_button("Оценить вероятность покупки", type="primary")

if submitted:
    row = pd.DataFrame([{
        "Administrative": admin_pages,
        "Administrative_Duration": admin_duration,
        "Informational": info_pages,
        "Informational_Duration": info_duration,
        "ProductRelated": prod_pages,
        "ProductRelated_Duration": prod_duration,
        "BounceRates": bounce_rate,
        "ExitRates": exit_rate,
        "SpecialDay": special_day,
        "Month": month,
        "OperatingSystems": str(os),
        "Browser": str(browser),
        "Region": str(region),
        "TrafficType": str(traffic),
        "VisitorType": visitor,
        "Weekend": str(weekend)
    }])[features]

    probability = float(model.predict_proba(row)[:, 1][0])
    st.subheader("Результат оценки")
    st.metric("Вероятность покупки", f"{probability:.1%}")
    st.progress(min(1.0, probability))

    if probability >= threshold:
        st.success(f"🎯 Покупка вероятна (вероятность {probability:.1%} ≥ порога {threshold:.2f}). "
                   "Рекомендовано: онлайн-подсказка, помощь консультанта или персональная рекомендация.")
    else:
        st.info(f"Сессия ниже порога покупки (вероятность {probability:.1%} < порога {threshold:.2f}). "
                "Стандартный сценарий обслуживания.")
