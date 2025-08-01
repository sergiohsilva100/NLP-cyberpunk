import pandas as pd
import os

# Carregar o dataset
file_path = os.path.join(os.getcwd(), "cyberpunk_reviews_toxicity.csv")
df = pd.read_csv(file_path)

# Colunas a serem verificadas
columns_to_check = [
    "Review Toxicity Score", 
    "Preprocessed_Manual Toxicity Score", 
    "Preprocessed_Advanced Toxicity Score"
]

# Verificar valores nulos/vazios e substituí-los por "0"
for col in columns_to_check:
    missing_values = df[col].isnull()
    if missing_values.any():
        missing_lines = missing_values[missing_values].index.tolist()
        print(f"A coluna '{col}' tem valores nulos/vazios nas linhas: {missing_lines}")
        # Substituir valores nulos por "0"
        df[col].fillna(0, inplace=True)
    else:
        print(f"A coluna '{col}' não tem valores nulos/vazios.")

# Salvar o DataFrame atualizado de volta no arquivo original
df.to_csv(file_path, index=False)
print(f"\nOs dados atualizados foram salvos no arquivo: {file_path}")
