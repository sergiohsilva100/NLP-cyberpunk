import os
import pandas as pd
import requests
import time
from requests.exceptions import RequestException

# Configuração da Perspective API
PERSPECTIVE_API_KEY = "AIzaSyBnhwslWX3rsS_mEExYryQKqLlMgJREVqY"
PERSPECTIVE_URL = "https://commentanalyzer.googleapis.com/v1alpha1/comments:analyze"

def get_toxicity_score(text):
    """
    Envia o texto para a Perspective API e retorna o score de toxicidade.
    """
    headers = {"Content-Type": "application/json"}
    data = {
        "comment": {"text": text},
        "languages": ["en"],
        "requestedAttributes": {"TOXICITY": {}}
    }
    params = {"key": PERSPECTIVE_API_KEY}
    retries = 3
    for attempt in range(retries):
        try:
            response = requests.post(PERSPECTIVE_URL, headers=headers, json=data, params=params, timeout=10)
            response.raise_for_status()
            result = response.json()
            return result["attributeScores"]["TOXICITY"]["summaryScore"]["value"]
        except RequestException as e:
            print(f"Tentativa {attempt + 1}/{retries} falhou. Erro: {e}")
            time.sleep(2)  # Espera antes de tentar novamente
    return None  # Se todas as tentativas falharem, retorne None

# Carregar o dataset
file_path = os.path.join(os.getcwd(), "cyberpunk_reviews_sampled.csv")
df = pd.read_csv(file_path)

# Criar colunas para armazenar os scores de toxicidade
columns_to_analyze = ["Review", "Preprocessed_Manual", "Preprocessed_Advanced"]
for col in columns_to_analyze:
    df[f"{col} Toxicity Score"] = None

# Calcular os scores de toxicidade para cada coluna
print("Calculando toxicidade para cada coluna...")
for col in columns_to_analyze:
    toxicity_scores = []
    print(f"Processando coluna: {col}")
    for index, text in enumerate(df[col]):
        score = get_toxicity_score(str(text))
        toxicity_scores.append(score)
        
        # Exibir progresso a cada 100 textos processados
        if (index + 1) % 100 == 0:
            print(f"{index + 1}/{len(df)} textos processados na coluna {col}...")
    
    # Adicionar os scores ao DataFrame
    df[f"{col} Toxicity Score"] = toxicity_scores

# Verificar valores ausentes e tratá-los (opcional)
for col in columns_to_analyze:
    missing_scores = df[f"{col} Toxicity Score"].isna().sum()
    print(f"Quantidade de scores ausentes na coluna {col} após o processamento: {missing_scores}")

# Salvar o dataset atualizado
output_file = "cyberpunk_reviews_toxicity.csv"
df.to_csv(output_file, index=False)
print(f"Dataset atualizado salvo em {output_file}.")
