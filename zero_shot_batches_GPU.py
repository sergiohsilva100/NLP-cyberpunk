import os
import pandas as pd
from transformers import pipeline
from nltk.sentiment import SentimentIntensityAnalyzer
import nltk
import torch

# Baixar o lexicon do VADER
nltk.download('vader_lexicon')

# Verificar se a GPU está disponível
device = 0 if torch.cuda.is_available() else -1

# Imprimir qual dispositivo está sendo usado
if device == 0:
    print("A GPU está disponível e será usada.")
else:
    print("A GPU não está disponível. O código usará o CPU.")

# Carregar o dataset
dfReviews = pd.read_csv('./cyberpunk_reviews_toxicity.csv')

# Configurar os classificadores
zeroShotClassifier = pipeline("zero-shot-classification", model='facebook/bart-large-mnli', device=device)
sentimentClassifier = SentimentIntensityAnalyzer()

# Lista de tópicos
topics = [
    'Audio',
    'Gameplay',
    'General feedback',
    'Graphics',
    'Immersion',
    # 'Microtransactions',
    # 'Multiplayer',
    'Price',
    'Replayability',
    'Story and narrative',
    'Technical performance',
    'Updates and expansions',
]

# Parâmetros
batch_size = 500

# Função para processar um intervalo de linhas
def process_range(start_idx, end_idx, batch_prefix="batch"):
    samplesPredictions = []
    for i in range(start_idx, end_idx, batch_size):
        batch = dfReviews['Preprocessed_Advanced'].iloc[i:i + batch_size]

        for post in batch:
            resultsZeroShot = zeroShotClassifier(post, candidate_labels=topics)
            results = dict(zip(resultsZeroShot['labels'], resultsZeroShot['scores']))
            resultsSentiment = sentimentClassifier.polarity_scores(post)
            results.update(resultsSentiment)
            samplesPredictions.append(results)

        # Salvar o batch em um arquivo
        dfWeights = pd.DataFrame(samplesPredictions)
        dfResultsBatch = pd.concat([dfReviews.iloc[i:i + batch_size].reset_index(drop=True), dfWeights], axis=1)
        output_file = f'./dfFinalResults_{batch_prefix}_{i // batch_size + 1}.csv'
        dfResultsBatch.to_csv(output_file, index=None)

        # Limpar a lista para evitar duplicação em batches subsequentes
        samplesPredictions = []
    print(f"Processamento do intervalo {start_idx}-{end_idx} concluído.")

# Processar o primeiro intervalo (6.000 a 22.501)
process_range(6000, 22501, batch_prefix="range1")

# Processar o segundo intervalo (28.502 até o fim)
process_range(28502, len(dfReviews), batch_prefix="range2")

print("TODOS OS INTERVALOS FORAM PROCESSADOS.")
