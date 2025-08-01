import os
import pandas as pd
from transformers import pipeline
from nltk.sentiment import SentimentIntensityAnalyzer
import nltk
nltk.download('vader_lexicon')

# Carregar o dataset
dfReviews = pd.read_csv('./cyberpunk_reviews_toxicity.csv')

# Configurar os classificadores
zeroShotClassifier = pipeline("zero-shot-classification", model='facebook/bart-large-mnli')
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

# Determinar o próximo batch baseado nos arquivos existentes
existing_batches = [f for f in os.listdir('.') if f.startswith('dfFinalResults_batch_') and f.endswith('.csv')]
if existing_batches:
    processed_batches = [int(f.split('_')[-1].split('.')[0]) for f in existing_batches]
    next_batch = max(processed_batches) + 1
else:
    next_batch = 1

# Determinar a linha de início
start_idx = (next_batch - 1) * batch_size

# Processar batches restantes
samplesPredictions = []

for i in range(start_idx, len(dfReviews), batch_size):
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
    output_file = f'./dfFinalResults_batch_{i // batch_size + 1}.csv'
    dfResultsBatch.to_csv(output_file, index=None)
    
    # Limpar a lista para evitar duplicação em batches subsequentes
    samplesPredictions = []

print('DONE')
