import pandas as pd
import glob

# Caminhos dos arquivos
path = "./"

# Carregar o dataset original
df_original = pd.read_csv(f"{path}cyberpunk_reviews_toxicity.csv")

# Carregar os batches iniciais de dfWeights
df_weights_1 = pd.read_csv(f"{path}dfWeights_1.csv")
df_weights_2 = pd.read_csv(f"{path}dfWeights_2.csv")

# Concatenar os arquivos dfWeights
df_weights = pd.concat([df_weights_1, df_weights_2], axis=0).reset_index(drop=True)

# Selecionar as linhas correspondentes no dataset original para as 6 mil primeiras linhas
df_original_weights = df_original.iloc[:len(df_weights)].reset_index(drop=True)

# Combinar o dataset original com os pesos para as primeiras 6 mil linhas
df_combined_weights = pd.concat([df_original_weights, df_weights], axis=1)

# Carregar todos os arquivos de resultados range e batch
range_files = glob.glob(f"{path}dfFinalResults_range1_*.csv")
batch_files = glob.glob(f"{path}dfFinalResults_batch_*.csv")
range2_files = glob.glob(f"{path}dfFinalresults_range2_*.csv")

# Validar se os arquivos foram encontrados
if not range_files or not batch_files or not range2_files:
    raise FileNotFoundError("Certifique-se de que os arquivos 'range' e 'batch' estão no caminho especificado.")

# Ordenar os arquivos para garantir a sequência correta
range_files.sort()
batch_files.sort()
range2_files.sort()

# Função para carregar e concatenar arquivos
def load_and_concat(files):
    dfs = [pd.read_csv(file) for file in files]
    return pd.concat(dfs, axis=0).reset_index(drop=True)

# Concatenar todos os arquivos de range e batch
df_ranges = load_and_concat(range_files)
df_batches = load_and_concat(batch_files)
df_ranges2 = load_and_concat(range2_files)

# Concatenar tudo em um único DataFrame
df_final = pd.concat([df_combined_weights, df_ranges, df_batches, df_ranges2], axis=0).reset_index(drop=True)

# Verificar valores nulos
nulos = df_final.isnull().sum()

# Exibir informações finais
print("Colunas com valores nulos:")
print(nulos[nulos > 0])

# Salvar o dataset final
df_final.to_csv(f"{path}dataset_final.csv", index=False)
print("Dataset final salvo como 'dataset_final.csv'.")
