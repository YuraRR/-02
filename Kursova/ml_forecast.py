import pandas as pd
from prophet import Prophet
from db import get_engine
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from utils import sum_format


def forecast_sales():
    engine = get_engine()

    query = """
        SELECT 
            order_date::date AS date,
            SUM(total_price) AS daily_sales
        FROM orders
        GROUP BY order_date::date
        ORDER BY date;
    """
    df = pd.read_sql(query, engine)

    df = df.rename(columns={"date": "ds", "daily_sales": "y"})

    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False
    )
    model.fit(df)

    future = model.make_future_dataframe(periods=365)
    forecast = model.predict(future)

    fig = model.plot(forecast)
    ax = fig.axes[0]

    # Форматування осі Y
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(sum_format))

    # Підписи осей
    ax.set_ylabel("Сума продажів", fontsize=12)
    ax.set_xlabel("Дата", fontsize=12)

    # Позначка початку прогнозу
    cutoff_date = df["ds"].max()
    ax.axvline(cutoff_date, color="red", linestyle="--", linewidth=2, label="Початок прогнозу")
    ax.legend(loc="upper left")

    # Заголовок і layout
    plt.title("Прогноз продажів на 365 днів")
    plt.tight_layout()

    return fig