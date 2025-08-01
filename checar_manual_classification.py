import pandas as pd
import os

# Carregar o dataset
file_path = os.path.join(os.getcwd(), "manual_classification.csv")
df = pd.read_csv(file_path)

# Lista das colunas a verificar
columns_to_check = [
    "Audio", 
    "DLC and expansions", 
    "Gameplay", 
    "Graphics", 
    "Immersion", 
    "Price", 
    "Replayability", 
    "Story and narrative", 
    "Technical performance"
]

# Verificar os valores faltantes nas primeiras 100 linhas
missing_values = df[columns_to_check].head(100).isnull()

# Encontrar linhas com valores faltantes
for col in columns_to_check:
    missing_lines = missing_values[missing_values[col]].index.tolist()
    if missing_lines:
        print(f"A coluna '{col}' tem valores faltantes nas linhas: {missing_lines}")
