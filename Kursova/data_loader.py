import pandas as pd
import kagglehub
from kagglehub import KaggleDatasetAdapter
from db import get_engine


def load_from_kaggle():
    engine = get_engine()

    # --- Функція завантаження CSV ---
    def load_dataset(file_name):
        return kagglehub.dataset_load(
            KaggleDatasetAdapter.PANDAS,
            "marthadimgba/online-shop-2024",
            file_name,
        )

    # --- 1. Завантаження сирих даних ---
    customers = load_dataset("customers.csv")
    products = load_dataset("products.csv")
    orders = load_dataset("orders.csv")
    order_items = load_dataset("order_items.csv")

    # --- 2. Очищення ---
    customers = customers.drop_duplicates(subset=["customer_id"])
    products = products.drop_duplicates(subset=["product_id"])
    orders = orders.dropna(subset=["order_id", "customer_id", "order_date", "total_price"])
    order_items = order_items.dropna(subset=["order_item_id", "order_id", "product_id", "quantity", "price_at_purchase"])

    # --- 3. Вимір клієнтів ---
    customers["full_name"] = customers["first_name"].str.strip() + " " + customers["last_name"].str.strip()
    d_customer = customers[["customer_id", "full_name", "address", "email", "phone_number"]]

    # --- 4. Вимір продуктів ---
    d_product = products.rename(columns={"price": "base_price"})

    # --- 5. Конвертація дат ---
    orders["order_date"] = pd.to_datetime(orders["order_date"])

    # --- 6. Обрізання даних до 31.10.2024 ---
    cutoff_date = pd.Timestamp("2024-10-31")

    # Фільтруємо orders
    orders = orders[orders["order_date"] <= cutoff_date]

    # Фільтруємо order_items відповідно до order_id
    order_items = order_items[order_items["order_id"].isin(orders["order_id"])]

    # --- 7. Вимір дат (тільки до cutoff_date) ---
    date_range = pd.date_range(orders["order_date"].min(), cutoff_date, freq="D")

    d_date = pd.DataFrame({"date_id": date_range})
    d_date["day"] = d_date["date_id"].dt.day
    d_date["month"] = d_date["date_id"].dt.month
    d_date["quarter"] = d_date["date_id"].dt.quarter
    d_date["year"] = d_date["date_id"].dt.year
    d_date["weekday"] = d_date["date_id"].dt.day_name()
    d_date["is_weekend"] = d_date["date_id"].dt.weekday >= 5

    # --- 8. Факт продажів ---
    oi = order_items.merge(orders, on="order_id", how="inner")
    oi["line_amount"] = oi["quantity"] * oi["price_at_purchase"]

    f_sales = oi[[
        "order_id",
        "customer_id",
        "product_id",
        "order_date",
        "quantity",
        "price_at_purchase",
        "line_amount",
        "total_price"
    ]].copy()

    f_sales.rename(columns={"order_date": "date_id"}, inplace=True)

    # --- 9. Завантаження в PostgreSQL ---
    d_customer.to_sql("d_customer", engine, if_exists="replace", index=False)
    d_product.to_sql("d_product", engine, if_exists="replace", index=False)
    d_date.to_sql("d_date", engine, if_exists="replace", index=False)
    orders.to_sql("orders", engine, if_exists="replace", index=False)
    order_items.to_sql("order_items", engine, if_exists="replace", index=False)
    f_sales.to_sql("f_sales", engine, if_exists="replace", index=False)

    return "✅ Дані успішно завантажено в PostgreSQL (до 31.10.2024)"