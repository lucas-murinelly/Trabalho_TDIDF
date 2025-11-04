import os
import math
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ================================
# 1. Carregar o dataset
# ================================
dataset_path = os.path.join("dataset", "data_200K.csv")

print("Carregando dataset...")
df = pd.read_csv(dataset_path)

# Filtrar apenas jogos com resumo (summary)
df_summary = df[df["summary"].notna()].copy()
print(f"Total de jogos com summary: {len(df_summary)}")

# ================================
# 2. Vetorização TF-IDF
# ================================
print("Gerando matriz TF-IDF...")
vectorizer = TfidfVectorizer(stop_words="english", max_features=15000)
tfidf_matrix = vectorizer.fit_transform(df_summary["summary"])

# ================================
# 3. Função para buscar jogos semelhantes
# ================================
def buscar_jogos_similares(query_summary, top_k=10):
    query_vector = vectorizer.transform([query_summary])

    cosine_sim = cosine_similarity(query_vector, tfidf_matrix).flatten()

    top_indices = cosine_sim.argsort()[-top_k:][::-1]

    resultados = df_summary.iloc[top_indices][["name", "summary"]].copy()
    resultados["similaridade"] = cosine_sim[top_indices]

    # ================================
    # 4. Cálculo dos ângulos
    # ================================
    resultados["angulo_rad"] = resultados["similaridade"].apply(lambda s: math.acos(s))
    resultados["angulo_graus"] = resultados["angulo_rad"] * 180 / math.pi

    # ================================
    # 5. Exibir resultados no console
    # ================================
    print("\nTop jogos semelhantes:\n")
    for i, row in resultados.iterrows():
        print(f"{i+1}) {row['name']}")
        print(f"   Similaridade: {row['similaridade']:.3f}")
        print(f"   Ângulo: {row['angulo_rad']:.4f} rad  ({row['angulo_graus']:.2f}°)")
        print(f"   Summary: {row['summary'][:150]}...\n")

    return resultados


# ================================
# 6. Exemplo de uso
# ================================
if __name__ == "__main__":
    query = "A post-apocalyptic open-world RPG where you explore and fight mutants."
    resultados = buscar_jogos_similares(query, top_k=10)
