import pandas as pd
import matplotlib.pyplot as plt

# Carregar o dataset
df = pd.read_csv('./dataset_final.csv')

# Lista de tópicos
topics = ['Price', 'Gameplay', 'General feedback', 'Story and narrative', 
          'Immersion', 'Replayability', 'Audio', 'Technical performance', 
          'Graphics', 'Updates and expansions']

# Normalizar Compound
df['compound_normalized'] = (df['compound'] + 1) / 2

# Função para adicionar valores no topo das barras
def add_value_labels(ax, spacing=0.005):
    """Adiciona valores no topo de cada barra."""
    for bar in ax.patches:
        # Calcula a posição de cada valor, logo acima da barra
        value = f"{bar.get_height():.2f}"  # Formata com 2 casas decimais
        ax.text(
            bar.get_x() + bar.get_width() / 2,  # Centraliza o texto na barra
            bar.get_height() + spacing * bar.get_height(),  # Posiciona logo acima
            value, ha='center', va='bottom', fontsize=8, clip_on=True  # Evita corte
        )

# **OPÇÃO 1: MAIOR PESO**

# Identificar o tópico com maior peso
df['Top_Topic'] = df[topics].idxmax(axis=1)

# Calcular as médias de sentimento e toxicidade para cada tópico principal
top_topic_averages = df.groupby('Top_Topic')[['compound_normalized', 'Preprocessed_Advanced Toxicity Score']].mean()

# Reordenar pela lista de tópicos
top_topic_averages = top_topic_averages.reindex(topics)

# Gráfico de barras para médias por tópico principal
ax = top_topic_averages.plot(kind='bar', figsize=(12, 6), title='Média de Sentimento e Toxicidade por Tópico Principal')
plt.ylabel('Média')
plt.xticks(rotation=45)
add_value_labels(ax)  # Ajuste mais preciso
plt.tight_layout()
plt.show()

# **OPÇÃO 2: MÉDIA PONDERADA**

# Multiplicar sentimento e toxicidade pelos pesos para cada tópico
weighted_sentiment = {topic: df[topic] * df['compound_normalized'] for topic in topics}
weighted_toxicity = {topic: df[topic] * df['Preprocessed_Advanced Toxicity Score'] for topic in topics}

# Calcular a média ponderada para cada tópico
average_sentiment = {topic: weighted_sentiment[topic].sum() / df[topic].sum() for topic in topics}
average_toxicity = {topic: weighted_toxicity[topic].sum() / df[topic].sum() for topic in topics}

# Criar DataFrames para visualização
average_sentiment_df = pd.DataFrame.from_dict(average_sentiment, orient='index', columns=['Sentiment'])
average_toxicity_df = pd.DataFrame.from_dict(average_toxicity, orient='index', columns=['Toxicity'])

# Combinar os resultados em um DataFrame e reordenar
weighted_averages = pd.concat([average_sentiment_df, average_toxicity_df], axis=1)
weighted_averages = weighted_averages.reindex(topics)

# Gráfico de barras
ax = weighted_averages.plot(kind='bar', figsize=(12, 6), title='Médias Ponderadas de Sentimento e Toxicidade por Tópico')
plt.ylabel('Média Ponderada')
plt.xticks(rotation=45)
add_value_labels(ax)
plt.tight_layout()
plt.show()

# **TOP TOPICS PARA MAIS EMOÇÕES**

# Calcular as médias de neg, neu e pos para cada tópico principal
top_topic_neg_neu_pos = df.groupby('Top_Topic')[['neg', 'neu', 'pos']].mean()

# Reordenar pela lista de tópicos
top_topic_neg_neu_pos = top_topic_neg_neu_pos.reindex(topics)

# Visualizar
ax = top_topic_neg_neu_pos.plot(kind='bar', figsize=(12, 6), title='Médias de Negatividade, Neutralidade e Positividade por Tópico Principal')
plt.ylabel('Média')
plt.xticks(rotation=45)
add_value_labels(ax)
plt.tight_layout()
plt.show()

# **PONDERADA PARA MAIS EMOÇÕES**

# Multiplicar neg, neu e pos pelos pesos de cada tópico
weighted_neg = {topic: df[topic] * df['neg'] for topic in topics}
weighted_neu = {topic: df[topic] * df['neu'] for topic in topics}
weighted_pos = {topic: df[topic] * df['pos'] for topic in topics}

# Calcular as médias ponderadas
average_neg = {topic: weighted_neg[topic].sum() / df[topic].sum() for topic in topics}
average_neu = {topic: weighted_neu[topic].sum() / df[topic].sum() for topic in topics}
average_pos = {topic: weighted_pos[topic].sum() / df[topic].sum() for topic in topics}

# Criar DataFrame para visualização
average_neg_neu_pos = pd.DataFrame({
    'Negativity': average_neg,
    'Neutrality': average_neu,
    'Positivity': average_pos
})

# Reordenar pela lista de tópicos
average_neg_neu_pos = average_neg_neu_pos.reindex(topics)

# Visualizar
ax = average_neg_neu_pos.plot(kind='bar', figsize=(12, 6), title='Médias Ponderadas de Negatividade, Neutralidade e Positividade por Tópico')
plt.ylabel('Média Ponderada')
plt.xticks(rotation=45)
add_value_labels(ax)
plt.tight_layout()
plt.show()
