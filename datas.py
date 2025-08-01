import pandas as pd
from datetime import datetime
import os

# Carregar o dataset
file_path = os.path.join(os.getcwd(), "cyberpunk_reviews_en.csv")
df = pd.read_csv(file_path)

# Contar os valores únicos na coluna 'is_english'
is_english_counts = df['is_english'].value_counts()
print("Contagem de valores na coluna 'is_english':")
print(is_english_counts)

# Função para identificar e converter formatos diferentes em 'Date Posted'
def parse_date(date_str):
    formats = ["%m/%d/%Y", "%d-%b-%y"]  # Formatos possíveis (MM/DD/YYYY e DD-Mês-YY)
    for fmt in formats:
        try:
            return datetime.strptime(date_str, fmt)
        except ValueError:
            continue
    return None  # Retorna None se nenhum formato for compatível

# Aplicar a conversão e verificar os resultados
df['Date Posted'] = df['Date Posted'].apply(parse_date)

# Identificar valores que não foram convertidos
invalid_dates = df[df['Date Posted'].isna()]
if not invalid_dates.empty:
    print("Linhas com datas inválidas:")
    print(invalid_dates)
else:
    print("Todas as datas foram convertidas com sucesso.")

# Exemplo de salvar o dataframe ajustado (opcional)
output_file = "cyberpunk_reviews_en_cleaned.csv"
df.to_csv(output_file, index=False)
print(f"Arquivo ajustado salvo em {output_file}.")
