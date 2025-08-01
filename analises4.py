import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# Carregar o dataset
df = pd.read_csv('./dataset_final.csv')

# Normalizar compound
df['compound_normalized'] = (df['compound'] + 1) / 2

# Selecionar as colunas relevantes para as análises
relevant_metrics = [
    'neg', 'neu', 'pos', 'compound_normalized', 'Preprocessed_Advanced Toxicity Score',
    'Price', 'Gameplay', 'General feedback', 'Story and narrative', 'Immersion', 
    'Replayability', 'Audio', 'Technical performance', 'Graphics', 'Updates and expansions'
]

# Categorizar os sentimentos e as colunas de toxicidade para melhorar a visualização
emotion_metrics = ['neg', 'neu', 'pos', 'compound_normalized']
topic_metrics = ['Price', 'Gameplay', 'General feedback', 'Story and narrative', 'Immersion', 
                 'Replayability', 'Audio', 'Technical performance', 'Graphics', 'Updates and expansions']
toxicity_metrics = ['Preprocessed_Advanced Toxicity Score']

# Agrupar as médias por Rating (Recommended / Not Recommended)
rating_groups = df.groupby('Rating')[relevant_metrics].mean().reset_index()

# Obter os maiores valores de cada coluna relevante
max_values = df[relevant_metrics].max()
print("Maiores valores para cada métrica relevante:")
print(max_values)

# Configurar estilo para os gráficos
sns.set(style="whitegrid")

# **Gráfico 1: Sentimentos**
fig1, ax1 = plt.subplots(figsize=(10, 6))
emotion_means = rating_groups[['Rating'] + emotion_metrics].melt(id_vars=['Rating'], var_name='Metric', value_name='Value')
sns.barplot(data=emotion_means, x='Metric', y='Value', hue='Rating', ax=ax1, palette='Set2')
ax1.set_title('Média de Sentimentos por Rating', fontsize=16)
ax1.set_ylabel('Média', fontsize=12)
ax1.set_xlabel('Sentimentos', fontsize=12)
ax1.legend(title='Rating', loc='upper right')
plt.tight_layout()
fig1.savefig('sentimentos_por_rating.png')
plt.show()

# **Gráfico 2: Tópicos**
fig2, ax2 = plt.subplots(figsize=(12, 6))
topic_means = rating_groups[['Rating'] + topic_metrics].melt(id_vars=['Rating'], var_name='Metric', value_name='Value')
sns.barplot(data=topic_means, x='Metric', y='Value', hue='Rating', ax=ax2, palette='coolwarm')
ax2.set_title('Média de Tópicos por Rating', fontsize=16)
ax2.set_ylabel('Média', fontsize=12)
ax2.set_xlabel('Tópicos', fontsize=12)
ax2.legend(title='Rating', loc='upper right')
ax2.tick_params(axis='x', rotation=45)
plt.tight_layout()
fig2.savefig('topicos_por_rating.png')
plt.show()

# **Gráfico 3: Toxicidade**
fig3, ax3 = plt.subplots(figsize=(10, 6))
toxicity_means = rating_groups[['Rating'] + toxicity_metrics].melt(id_vars=['Rating'], var_name='Metric', value_name='Value')
sns.barplot(data=toxicity_means, x='Metric', y='Value', hue='Rating', ax=ax3, palette='Reds')
ax3.set_title('Média de Toxicidade por Rating', fontsize=16)
ax3.set_ylabel('Média', fontsize=12)
ax3.set_xlabel('Toxicidade', fontsize=12)
ax3.legend(title='Rating', loc='upper right')
plt.tight_layout()
fig3.savefig('toxicidade_por_rating.png')
plt.show()

# **Verificar se a coluna "Voted Helpful" contém apenas valores numéricos**
df['Voted Helpful'] = pd.to_numeric(df['Voted Helpful'], errors='coerce')

# Remover valores nulos (caso existam) da coluna "Voted Helpful"
df = df.dropna(subset=['Voted Helpful'])

# Categorizar "Voted Helpful"
df['Helpful Category'] = pd.cut(
    df['Voted Helpful'], bins=[-1, 0, 5, np.inf], labels=['0', '1-5', '>5']
)

# Comparar sentimentos e toxicidade por Helpful Category
metrics = ['compound_normalized', 'Preprocessed_Advanced Toxicity Score']
for metric in metrics:
    grouped = df.groupby('Helpful Category')[metric].mean().reset_index()
    sns.barplot(data=grouped, x='Helpful Category', y=metric, palette='viridis')
    plt.title(f'Média de {metric} por Nível de Helpful')
    plt.xlabel('Nível de Helpful')
    plt.ylabel(metric)
    plt.tight_layout()
    plt.show()

# Certificar-se de que "Received for Free" está no formato booleano
df['Received for Free'] = df['Received for Free'].astype(bool)

# Comparar sentimentos e toxicidade por Received for Free
for metric in metrics:
    sns.barplot(data=df, x='Received for Free', y=metric, palette='coolwarm')
    plt.title(f'Média de {metric} por Jogos Recebidos Gratuitamente')
    plt.xlabel('Recebido Gratuitamente')
    plt.ylabel(metric)
    plt.tight_layout()
    plt.show()
