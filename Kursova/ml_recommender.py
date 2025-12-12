import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from db import get_engine


def recommend_products(customer_id):
    engine = get_engine()
    df = pd.read_sql("SELECT * FROM f_sales", engine)

    products = pd.read_sql("SELECT product_id, product_name FROM d_product", engine)

    matrix = df.pivot_table(
        index="customer_id",
        columns="product_id",
        values="line_amount",
        fill_value=0
    )

    if customer_id not in matrix.index:
        return {"error": f"Клієнта з ID {customer_id} не знайдено"}

    # ✅ Покупки цього клієнта
    customer_row = matrix.loc[customer_id]
    purchased_ids = customer_row[customer_row > 0].index.tolist()

    purchased_df = (
        pd.DataFrame({"product_id": purchased_ids})
        .merge(products, on="product_id", how="left")
    )
    purchased_names = purchased_df["product_name"].tolist()

    # ✅ Схожість клієнтів
    similarity = cosine_similarity(matrix)
    sim_df = pd.DataFrame(similarity, index=matrix.index, columns=matrix.index)

    sims = sim_df[customer_id].sort_values(ascending=False)

    if len(sims) < 2:
        return {"error": "Недостатньо даних для рекомендацій"}

    similar_customers = sims[1:6].index

    recommended = (
        matrix.loc[similar_customers]
        .sum()
        .sort_values(ascending=False)
        .head(5)
    )

    rec_df = pd.DataFrame({"product_id": recommended.index})
    rec_df = rec_df.merge(products, on="product_id", how="left")

    recommended_names = rec_df["product_name"].tolist()

    return {
        "products": recommended_names,
        "customer_purchases": purchased_names
    }