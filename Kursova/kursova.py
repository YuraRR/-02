from sqlalchemy import create_engine, text
import pandas as pd
import kagglehub
from kagglehub import KaggleDatasetAdapter
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import calendar

# --- Підключення до PostgreSQL ---
engine = create_engine("postgresql+psycopg2://postgres:kursova@localhost:5432/shop_dwh")
with engine.connect() as conn:
    result = conn.execute(text("SELECT 1;"))

# --- Завантаження даних з Kaggle ---
def load_dataset(file_name: str) -> pd.DataFrame:
    return kagglehub.dataset_load(
        KaggleDatasetAdapter.PANDAS,
        "marthadimgba/online-shop-2024",
        file_name,
    )

customers = load_dataset("customers.csv")
products = load_dataset("products.csv")
orders = load_dataset("orders.csv")
order_items = load_dataset("order_items.csv")

# --- Очищення даних ---
customers = customers.drop_duplicates(subset=["customer_id"])
products = products.drop_duplicates(subset=["product_id"])
orders = orders.dropna(subset=["order_id", "customer_id", "order_date"])
order_items = order_items.dropna(subset=["order_item_id", "order_id", "product_id", "quantity", "price_at_purchase"])

# --- Формування вимірів ---
d_customer = customers[["customer_id", "first_name", "last_name", "address", "email", "phone_number"]].copy()
d_customer["full_name"] = d_customer["first_name"].str.strip() + " " + d_customer["last_name"].str.strip()
d_customer = d_customer[["customer_id", "full_name", "address", "email", "phone_number"]]

d_product = products[["product_id", "product_name", "category", "price"]].copy()
d_product.rename(columns={"price": "base_price"}, inplace=True)

# --- Вимір дати ---
date_range = pd.date_range(orders["order_date"].min(), orders["order_date"].max(), freq="D")
d_date = pd.DataFrame({"date_id": date_range})
d_date["day"] = d_date["date_id"].dt.day
d_date["month"] = d_date["date_id"].dt.month
d_date["quarter"] = d_date["date_id"].dt.quarter
d_date["year"] = d_date["date_id"].dt.year
d_date["week_of_year"] = d_date["date_id"].dt.isocalendar().week.astype(int)
d_date["is_weekend"] = d_date["date_id"].dt.weekday >= 5

# --- Факт таблиця продажів ---
oi = order_items.merge(orders[["order_id", "customer_id", "order_date"]], on="order_id", how="inner")
oi = oi.merge(products[["product_id"]], on="product_id", how="inner")
oi["date_id"] = pd.to_datetime(oi["order_date"]).dt.date
oi["line_amount"] = oi["quantity"] * oi["price_at_purchase"]

f_sales = oi[["order_id", "customer_id", "product_id", "date_id", "quantity", "price_at_purchase", "line_amount"]].copy()
f_sales["date_id"] = pd.to_datetime(f_sales["date_id"])

# --- Завантаження у PostgreSQL ---
d_customer.to_sql("d_customer", engine, if_exists="replace", index=False)
d_product.to_sql("d_product", engine, if_exists="replace", index=False)
d_date.to_sql("d_date", engine, if_exists="replace", index=False)
f_sales.to_sql("f_sales", engine, if_exists="replace", index=False)

# --- Форматування чисел для графіків ---
def sum_format(x, _pos):
    if x >= 1_000_000:
        return f"${x/1_000_000:.1f}M"
    elif x >= 1_000:
        return f"${x/1_000:.0f}K"
    else:
        return f"${x:.0f}"

# --- KPI Dashboard ---
total_revenue = f_sales["line_amount"].sum()
total_orders = f_sales["order_id"].nunique()
avg_order_value = f_sales["line_amount"].mean()
unique_customers = f_sales["customer_id"].nunique()

kpi = pd.DataFrame({
    "Metric": ["Total Revenue", "Total Orders", "Average Order Value", "Unique Customers"],
    "Value": [total_revenue, total_orders, avg_order_value, unique_customers]
})
print(kpi)

# --- Продажі по містах ---
d_customer["city"] = d_customer["address"].str.split(",").str[1].str.strip()
sales_by_city = f_sales.merge(d_customer, on="customer_id") \
    .groupby("city")["line_amount"].sum().reset_index().sort_values("line_amount", ascending=False)

plt.figure(figsize=(12,9))
plt.bar(sales_by_city["city"], sales_by_city["line_amount"], color="purple")
plt.title("Продажі по містах")
plt.xlabel("Місто")
plt.ylabel("Сума продажів")
plt.gca().yaxis.set_major_formatter(mticker.FuncFormatter(sum_format))
plt.xticks(rotation=45, fontsize=6)
plt.tight_layout()
plt.savefig("sales_by_city.png")
plt.close()

# --- Топ-10 продуктів ---
top_products = f_sales.merge(d_product, on="product_id") \
    .groupby("product_name")["line_amount"].sum().reset_index() \
    .sort_values("line_amount", ascending=False).head(10)

plt.figure(figsize=(8,5))
plt.barh(top_products["product_name"], top_products["line_amount"], color="teal")
plt.title("Топ-10 продуктів за продажами")
plt.xlabel("Сума продажів")
plt.gca().xaxis.set_major_formatter(mticker.FuncFormatter(sum_format))
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig("top_products.png")
plt.close()

# --- Продажі по днях тижня ---
f_sales["weekday"] = f_sales["date_id"].dt.day_name()
sales_by_weekday = f_sales.groupby("weekday")["line_amount"].sum().reset_index()

plt.figure(figsize=(8,5))
plt.bar(sales_by_weekday["weekday"], sales_by_weekday["line_amount"], color="brown")
plt.title("Продажі по днях тижня")
plt.xlabel("День тижня")
plt.ylabel("Сума продажів")
plt.xticks(rotation=45)
plt.gca().yaxis.set_major_formatter(mticker.FuncFormatter(sum_format))
plt.tight_layout()
plt.savefig("sales_by_weekday.png")
plt.close()

# --- Продажі по кварталах ---
f_sales["quarter"] = f_sales["date_id"].dt.quarter
sales_by_quarter = f_sales.groupby("quarter")["line_amount"].sum().reset_index()

plt.figure(figsize=(8,5))
plt.plot(sales_by_quarter["quarter"], sales_by_quarter["line_amount"], marker="o", color="red")
plt.title("Продажі по кварталах")
plt.xlabel("Квартал")
plt.ylabel("Сума продажів")
plt.gca().yaxis.set_major_formatter(mticker.FuncFormatter(sum_format))
plt.grid(True)
plt.tight_layout()
plt.savefig("sales_by_quarter.png")
plt.close()

# --- Продажі по категоріях ---
sales_by_category = f_sales.merge(d_product, on="product_id") \
    .groupby("category")["line_amount"].sum().reset_index()

plt.figure(figsize=(8,5))
plt.bar(sales_by_category["category"], sales_by_category["line_amount"], color="skyblue")
plt.title("Продажі по категоріях")
plt.xlabel("Категорія")
plt.ylabel("Сума продажів")
plt.gca().yaxis.set_major_formatter(mticker.FuncFormatter(sum_format))
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("sales_by_category.png")
plt.close()

# --- Продажі по місяцях ---
f_sales["month"] = f_sales["date_id"].dt.month
f_sales["month_name"] = f_sales["date_id"].dt.month.apply(lambda x: calendar.month_name[x])

sales_by_month = f_sales.groupby("month_name")["line_amount"].sum().reset_index()

month_order = list(calendar.month_name)[1:] 
sales_by_month["month_name"] = pd.Categorical(sales_by_month["month_name"], categories=month_order, ordered=True)
sales_by_month = sales_by_month.sort_values("month_name")

plt.figure(figsize=(10,6))
plt.plot(sales_by_month["month_name"], sales_by_month["line_amount"], marker="o", color="green")
plt.title("Динаміка продажів по місяцях")
plt.xlabel("Місяць")
plt.ylabel("Сума продажів")
plt.gca().yaxis.set_major_formatter(mticker.FuncFormatter(sum_format)) 
plt.grid(True)
plt.tight_layout()
plt.savefig("sales_by_month.png")
plt.close()


# --- Топ-10 клієнтів ---
top_customers = f_sales.merge(d_customer, on="customer_id") \
    .groupby("full_name")["line_amount"].sum().reset_index() \
    .sort_values("line_amount", ascending=False).head(10)

plt.figure(figsize=(8,5))
plt.barh(top_customers["full_name"], top_customers["line_amount"], color="orange")
plt.title("Топ-10 клієнтів за витратами")
plt.xlabel("Сума продажів")
plt.gca().invert_yaxis()
plt.gca().xaxis.set_major_formatter(mticker.FuncFormatter(sum_format))
plt.tight_layout()
plt.savefig("top_customers.png")
plt.close()

