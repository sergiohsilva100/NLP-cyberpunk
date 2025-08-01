import pandas as pd
import matplotlib.pyplot as plt
import sys
sys.stdout.reconfigure(encoding='utf-8')


# Carregar o dataset
df = pd.read_csv('./dataset_final.csv', encoding='utf-8')

# MÉDIA GERAL DE PESOS PARA CADA TÓPICO
topics = ['Price', 'Gameplay', 'General feedback', 'Story and narrative', 
          'Immersion', 'Replayability', 'Audio', 'Technical performance', 
          'Graphics', 'Updates and expansions']

mean_weights = df[topics].mean().sort_values(ascending=False)
print(mean_weights)

# Gráfico das médias por tópico
ax = mean_weights.plot(kind='bar', figsize=(10, 5), title='Média Geral de Pesos por Tópico', rot=45)
plt.ylabel('Peso Médio')
plt.tight_layout()
for p in ax.patches:
    ax.annotate(f'{p.get_height():.2f}', (p.get_x() + p.get_width() / 2, p.get_height()),
                ha='center', va='bottom', fontsize=9)
plt.show()

# VISÃO GERAL DOS SENTIMENTOS
mean_compound = df['compound'].mean()
print(f"Média geral de sentimento (compound): {mean_compound}")

# Histograma para visualizar a distribuição do compound
df['compound'].plot(kind='hist', bins=20, title='Distribuição do Compound', color='skyblue', edgecolor='black')
plt.xlabel('Compound Score')
plt.ylabel('Frequência')
plt.axvline(mean_compound, color='red', linestyle='--', label=f'Média: {mean_compound:.2f}')
plt.legend()
plt.tight_layout()
plt.show()

# Médias de toxicidade para cada pré-processamento
toxicity_means = {
    'Review Toxicity': df['Review Toxicity Score'].mean(),
    'Preprocessed Manual': df['Preprocessed_Manual Toxicity Score'].mean(),
    'Preprocessed Advanced': df['Preprocessed_Advanced Toxicity Score'].mean()
}

print("Médias de Toxicidade:")
for key, value in toxicity_means.items():
    print(f"{key}: {value}")

toxicity_df = pd.DataFrame.from_dict(toxicity_means, orient='index', columns=['Média'])
ax = toxicity_df.plot(kind='bar', figsize=(8, 5), title='Comparação das Médias de Toxicidade', rot=45, color=['#ff9999'])
plt.ylabel('Toxicidade Média')
for p in ax.patches:
    ax.annotate(f'{p.get_height():.2f}', (p.get_x() + p.get_width() / 2, p.get_height()),
                ha='center', va='bottom', fontsize=9)
plt.tight_layout()
plt.show()

# Distribuição das Pontuações de Toxicidade
df[['Review Toxicity Score', 'Preprocessed_Manual Toxicity Score', 'Preprocessed_Advanced Toxicity Score']].plot(
    kind='box', figsize=(10, 6), title='Distribuição das Pontuações de Toxicidade', patch_artist=True, boxprops=dict(facecolor='lightblue')
)
plt.ylabel('Toxicidade')
plt.tight_layout()
plt.show()

# Identificar os reviews com maior toxicidade
max_toxicity_reviews = {
    'Review': df.loc[df['Review Toxicity Score'].idxmax()],
    'Preprocessed_Manual': df.loc[df['Preprocessed_Manual Toxicity Score'].idxmax()],
    'Preprocessed_Advanced': df.loc[df['Preprocessed_Advanced Toxicity Score'].idxmax()]
}

# Exibir os textos e os scores dos reviews mais tóxicos
for key, review in max_toxicity_reviews.items():
    print(f"\nTexto com maior score de toxicidade na categoria {key}:")
    print(f"ReviewID: {review['ReviewID']}")
    print(f"Score de Toxicidade: {review[f'{key} Toxicity Score']}")
    print(f"Texto: {review[key]}")
    print(f"Sentimentos: Neg: {review['neg']}, Neu: {review['neu']}, Pos: {review['pos']}, Compound: {review['compound']}")
