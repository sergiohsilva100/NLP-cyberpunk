import pandas as pd
from transformers import pipeline
from nltk.sentiment import SentimentIntensityAnalyzer
import numpy as np

dfReviews = pd.read_csv('./cyberpunk_reviews_toxicity.csv')

zeroShotClassifier = pipeline("zero-shot-classification", model='facebook/bart-large-mnli')
sentimentClassifier = SentimentIntensityAnalyzer()

topics = [
    'Audio',
    'Gameplay',
    'General feedback',
    'Graphics',
    'Immersion',
    #'Microtransactions',
    #'Multiplayer',
    'Price',
    'Replayability',
    'Story and narrative',
    'Technical performance',
    'Updates and expansions',
]

start = 6000
end = 45000
step = 3000

batches = np.array([(i, i + step) for i in range(start, end, step)])

i = 3
for batch in batches:
    samplesPredictions=[]
    for post in dfReviews['Preprocessed_Advanced'].iloc[batch[0]:batch[1]]:
        resultsZeroShot = zeroShotClassifier(post, candidate_labels=topics)
        results = dict(zip(resultsZeroShot['labels'], resultsZeroShot['scores']))
        resultsSentiment = sentimentClassifier.polarity_scores(post)
        results.update(resultsSentiment)
        samplesPredictions.append(results)

    dfWeights = pd.DataFrame(samplesPredictions)
    dfWeights.to_csv(f'./dfWeights_{i}.csv', index=None)
    i=i+1

# dfResults = pd.DataFrame()
# dfResults = pd.concat([dfReviews,dfWeights], axis=1)

# dfResults.to_csv('./dfFinalResults.csv', index=None)