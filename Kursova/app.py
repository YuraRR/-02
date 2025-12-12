import streamlit as st
from data_loader import load_from_kaggle
from ml_forecast import forecast_sales
from ml_classification import classify_customers, plot_customer_segments, plot_spending_distribution
from ml_recommender import recommend_products
from report_generator import generate_sales_report, generate_sales_summary


st.title("Аналітика інтернет-магазину")

# --- Завантаження даних ---
if st.button("🔄 Завантажити дані та оновити БД"):
    msg = load_from_kaggle()
    st.success(msg)

# --- Звіт ---
st.header("Звіт з продажів")
if st.button("📘 Створити звіт"):

    summary_df = generate_sales_summary()
    st.subheader("Таблиця ключових метрик продажів")
    st.dataframe(summary_df)
    image_paths = generate_sales_report()
    for img_path in image_paths:
        st.image(img_path, width=900)
        st.markdown("<hr>", unsafe_allow_html=True)

# --- Вкладки ---
st.header("ML-моделі")

tab1, tab2, tab3 = st.tabs([
    "📈 Прогноз продажів",
    "🧩 Класифікація покупців",
    "🎯 Рекомендації товарів"
])

# --- Прогноз ---
with tab1:
    st.subheader("📈 Прогноз продажів")
    fig = forecast_sales()
    st.pyplot(fig)

# --- Класифікація ---
with tab2:
    st.subheader("🧩 Класифікація покупців")
    features, model, scaler = classify_customers()
    plot = plot_customer_segments(features)
    st.pyplot(plot)

    features, kmeans, scaler = classify_customers()
    plt_obj = plot_spending_distribution(features)
    st.pyplot(plt_obj)

# --- Рекомендації ---
with tab3:
    st.subheader("🎯 Рекомендації товарів")


    customer_id = st.number_input("Введіть ID клієнта", min_value=1)

    if st.button("Отримати рекомендації"):
     result = recommend_products(customer_id)
    
    if result and "error" in result:
        st.error(result["error"])
    else:
        st.info("Товари, які клієнт уже купував:")
        for name in result["customer_purchases"]:
            st.markdown(f"- {name}")

        st.success("Рекомендовані товари:")
        for name in result["products"]:
            st.markdown(f"- {name}")

