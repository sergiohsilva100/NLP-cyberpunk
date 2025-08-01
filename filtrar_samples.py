import pandas as pd
from datetime import datetime
import os

# Carregar o dataset
file_path = os.path.join(os.getcwd(), "cyberpunk_reviews_cleaned.csv")
df = pd.read_csv(file_path)

# Converter a coluna 'Date Posted' para datetime novamente, se necessário
df['Date Posted'] = pd.to_datetime(df['Date Posted'])

# Adicionar uma coluna com o mês e ano
df['YearMonth'] = df['Date Posted'].dt.to_period('M')

# Criar um novo DataFrame para armazenar as amostras
sampled_df = pd.DataFrame()

# Filtrar até 1.000 amostras aleatórias por mês
for period, group in df.groupby('YearMonth'):
    # Verificar se há menos de 1.000 amostras no mês; se sim, pega todas, senão pega 1.000
    sampled_group = group.sample(n=min(1000, len(group)), random_state=42)
    sampled_df = pd.concat([sampled_df, sampled_group])

# Resetar o índice do DataFrame resultante
sampled_df = sampled_df.reset_index(drop=True)

# Exemplo de salvar o resultado em um arquivo CSV (opcional)
output_file = "cyberpunk_reviews_sampled.csv"
sampled_df.to_csv(output_file, index=False)

print(f"Dataset com amostras por mês salvo em {output_file}.")