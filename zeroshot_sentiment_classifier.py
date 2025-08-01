import pandas as pd
from transformers import pipeline
from nltk.sentiment import SentimentIntensityAnalyzer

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

samplesPredictions=[]

for post in dfReviews['Preprocessed_Advanced'].iloc[0:1]:
    resultsZeroShot = zeroShotClassifier(post, candidate_labels=topics)
    results = dict(zip(resultsZeroShot['labels'], resultsZeroShot['scores']))
    resultsSentiment = sentimentClassifier.polarity_scores(post)
    results.update(resultsSentiment)
    samplesPredictions.append(results)

dfWeights = pd.DataFrame(samplesPredictions)

dfResults = pd.DataFrame()
dfResults = pd.concat([dfReviews,dfWeights], axis=1)

dfResults.to_csv('./dfFinalResults.csv', index=None)

print('DONE')