import pandas as pd
import os

# Carregar o dataset
file_path = os.path.join(os.getcwd(), "cyberpunk_reviews_preprocessed.csv")
df = pd.read_csv(file_path)

# Contar valores nulos por coluna
null_counts = df.isnull().sum()

print("Contagem de valores nulos por coluna:")
print(null_counts)

# Verificar se há alguma coluna com valores nulos
if null_counts.sum() > 0:
    print("\nExistem valores nulos no dataset. Removendo linhas com valores nulos...")
    # Remover linhas com valores nulos
    df = df.dropna()
    print("Linhas com valores nulos removidas.")
else:
    print("\nNão há valores nulos no dataset.")

# Contar novamente os valores nulos para confirmar a remoção
null_counts_after = df.isnull().sum()
print("\nContagem de valores nulos por coluna após a remoção:")
print(null_counts_after)

# Salvar o dataset atualizado
output_file = "cyberpunk_reviews_cleaned.csv"
df.to_csv(output_file, index=False)
print(f"\nDataset atualizado salvo em {output_file}.")
