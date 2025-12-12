import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from db import get_engine
from utils import sum_format, money_format

def save_plot(fig, filename, output_dir, image_paths):
    path = os.path.join(output_dir, filename)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    image_paths.append(path)

def plot_bar(x, y, title, xlabel, ylabel, rotation=0, fontsize = 8, color="blue"):
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x, y, color=color)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    plt.xticks(rotation=rotation, fontsize=fontsize)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(sum_format))
    return fig

def plot_barh(x, y, title, xlabel, color="blue"):
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(x, y, color=color)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(sum_format))
    return fig

def plot_line(x, y, title, xlabel, ylabel, color="blue"):
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x, y, marker="o", color=color)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(sum_format))
    return fig

# --- Основна функція генерації звіту ---
def generate_sales_report():
    engine = get_engine()
    f_sales = pd.read_sql("SELECT * FROM f_sales", engine)
    d_customer = pd.read_sql("SELECT * FROM d_customer", engine)
    d_product = pd.read_sql("SELECT * FROM d_product", engine)

    output_dir = "sales_report"
    os.makedirs(output_dir, exist_ok=True)
    image_paths = []

    # --- KPI Dashboard ---
    kpi = pd.DataFrame({
        "Metric": ["Total Revenue", "Total Orders", "Average Order Value", "Unique Customers"],
        "Value": [
            f_sales["line_amount"].sum(),
            f_sales["order_id"].nunique(),
            f_sales["line_amount"].mean(),
            f_sales["customer_id"].nunique()
        ]
    })
    print(kpi)

    # --- Продажі по містах ---
    d_customer["city"] = d_customer["address"].str.split(",").str[1].str.strip()
    sales_by_city = (
        f_sales.merge(d_customer, on="customer_id")
        .groupby("city")["line_amount"].sum()
        .reset_index()
        .sort_values("line_amount", ascending=False)
    )
    fig = plot_bar(sales_by_city["city"], sales_by_city["line_amount"],
                   "Продажі по містах", "Місто", "Сума продажів", rotation=60, fontsize=6, color="purple")
    save_plot(fig, "sales_by_city.png", output_dir, image_paths)

    # --- Топ-10 продуктів ---
    top_products = (
        f_sales.merge(d_product, on="product_id")
        .groupby("product_name")["line_amount"].sum()
        .reset_index()
        .sort_values("line_amount", ascending=False)
        .head(10)
    )
    fig = plot_barh(top_products["product_name"], top_products["line_amount"],
                    "Топ-10 продуктів за продажами", "Сума продажів", color="teal")
    save_plot(fig, "top_products.png", output_dir, image_paths)

    # --- Продажі по днях тижня ---
    f_sales["weekday"] = f_sales["date_id"].dt.day_name()
    sales_by_weekday = f_sales.groupby("weekday")["line_amount"].sum().reset_index()
    fig = plot_bar(sales_by_weekday["weekday"], sales_by_weekday["line_amount"],
                   "Продажі по днях тижня", "День тижня", "Сума продажів", color="brown")
    save_plot(fig, "sales_by_weekday.png", output_dir, image_paths)

    # --- Продажі по кварталах ---
    f_sales["quarter"] = f_sales["date_id"].dt.quarter
    sales_by_quarter = f_sales.groupby("quarter")["line_amount"].sum().reset_index()
    fig = plot_line(sales_by_quarter["quarter"], sales_by_quarter["line_amount"],
                    "Продажі по кварталах", "Квартал", "Сума продажів", color="red")
    save_plot(fig, "sales_by_quarter.png", output_dir, image_paths)

    # --- Продажі по категоріях ---
    sales_by_category = (
        f_sales.merge(d_product, on="product_id")
        .groupby("category")["line_amount"].sum()
        .reset_index()
    )
    fig = plot_bar(sales_by_category["category"], sales_by_category["line_amount"],
                   "Продажі по категоріях", "Категорія", "Сума продажів", color="skyblue")
    save_plot(fig, "sales_by_category.png", output_dir, image_paths)

    # --- Продажі по місяцях ---
    f_sales["month_label"] = f_sales["date_id"].dt.strftime("%B %Y")

    sales_by_month = (
        f_sales.groupby("month_label")["line_amount"]
        .sum()
        .reset_index()
    )
    print(sales_by_month)
    sales_by_month["month_dt"] = pd.to_datetime(
        sales_by_month["month_label"], format="%B %Y"
    )

    sales_by_month = sales_by_month.sort_values("month_dt")

    fig = plot_line(
        sales_by_month["month_label"],
        sales_by_month["line_amount"],
        "Динаміка продажів по місяцях",
        "Місяць",
        "Сума продажів",
        color="green"
    )

    ax = fig.gca()
    ax.set_xticks(range(len(sales_by_month)))
    ax.set_xticklabels(sales_by_month["month_label"], rotation=45)

    save_plot(fig, "sales_by_month.png", output_dir, image_paths)

    # --- Топ-10 клієнтів ---
    top_customers = (
        f_sales.merge(d_customer, on="customer_id")
        .groupby("full_name")["line_amount"].sum()
        .reset_index()
        .sort_values("line_amount", ascending=False)
        .head(10)
    )
    fig = plot_barh(top_customers["full_name"], top_customers["line_amount"],
                    "Топ-10 клієнтів за витратами", "Сума продажів", color="orange")
    save_plot(fig, "top_customers.png", output_dir, image_paths)

    return image_paths


def generate_sales_summary():
    engine = get_engine()
    df = pd.read_sql("SELECT * FROM f_sales", engine)

    total_sales = money_format(df["line_amount"].sum())
    total_orders = df["order_id"].nunique()
    avg_order = money_format(df.groupby("order_id")["line_amount"].sum().mean())
    unique_customers = df["customer_id"].nunique()
    total_products = df["product_id"].nunique()

    summary = pd.DataFrame({
        "Метрика": [
            "Загальна сума продажів",
            "Кількість замовлень",
            "Середній чек",
            "Кількість унікальних клієнтів",
            "Кількість проданих товарів"
        ],
        "Значення": [
            total_sales,
            total_orders,
            avg_order,
            unique_customers,
            total_products
        ]
    })

    return summary