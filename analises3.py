import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Carregar o dataset
df = pd.read_csv('./dataset_final.csv')

# Garantir que não existem valores NaN ou infinitos no dataset
df = df.replace([np.inf, -np.inf], np.nan).dropna()

# Garantir que a coluna SteamID não seja utilizada
if 'SteamID' in df.columns:
    df = df.drop(columns=['SteamID'])

# Converter coluna 'Date Posted' para datetime
df['Date Posted'] = pd.to_datetime(df['Date Posted'], errors='coerce')
df = df.dropna(subset=['Date Posted'])

# Garantir que a coluna 'YearMonth' está no formato correto
df['YearMonth'] = df['Date Posted'].dt.to_period('M')

# Colunas de interesse
topics = ['Price', 'Gameplay', 'General feedback', 'Story and narrative', 
          'Immersion', 'Replayability', 'Audio', 'Technical performance', 
          'Graphics', 'Updates and expansions']
sentiments = ['compound', 'neg', 'neu', 'pos']
toxicity = ['Preprocessed_Advanced Toxicity Score']

# Normalizar 'compound' (se existir)
if 'compound' in df.columns:
    df['compound_normalized'] = (df['compound'] + 1) / 2

# Agrupar dados por 'YearMonth' e calcular médias
time_series = df.groupby('YearMonth')[topics + sentiments + toxicity].mean()

# Datas dos patches e DLCs
patch_dates = [
    ('2021-01', 'Patch 1.1'), 
    ('2021-03', 'Patch 1.2'), 
    ('2021-08', 'Patch 1.3'),
    ('2022-02', 'Patch 1.5'),
    ('2022-09', 'Patch 1.6'),
    ('2023-09', 'Patch 2.0 / DLC Phantom Liberty')  # Combinação de eventos
]

# Converter datas para o formato datetime
patch_dates = [(pd.to_datetime(date), desc) for date, desc in patch_dates]

# Função para adicionar linhas verticais e legendas dos patches
def add_patch_lines(ax, patch_dates):
    """Adiciona linhas verticais e legendas para os patches."""
    for date, desc in patch_dates:
        ax.axvline(x=date, color='black', linestyle='--', alpha=0.7)
        # Adicionar deslocamento horizontal para evitar sobreposição
        ax.text(date + pd.DateOffset(days=20),  # Deslocamento à direita
                ax.get_ylim()[1] * 0.9, desc, 
                rotation=90, verticalalignment='top', fontsize=10, alpha=0.8, 
                ha='left', va='top')  # Alinhamento ajustado para clareza


# **Visualização 1: Tópicos**
fig, ax = plt.subplots(figsize=(15, 6))
time_series[topics].plot(ax=ax, title='Evolução Temporal dos Tópicos')

# Adiciona as linhas dos patches
add_patch_lines(ax, patch_dates)

# Ajusta o layout
ax.set_ylabel('Média dos Pesos')
ax.set_xlabel('Tempo')
ax.legend(loc='upper left', bbox_to_anchor=(1.05, 1), fontsize=10)
plt.subplots_adjust(right=0.85)  # Ajuste para evitar corte na legenda
plt.tight_layout(pad=3.0)
plt.show()
plt.close()  # Fechar o gráfico após exibir

# **Visualização 2: Sentimentos**
fig, ax = plt.subplots(figsize=(15, 6))
time_series[sentiments].plot(ax=ax, title='Evolução Temporal dos Sentimentos')

# Adiciona as linhas dos patches
add_patch_lines(ax, patch_dates)

# Ajusta o layout
ax.set_ylabel('Média Normalizada')
ax.set_xlabel('Tempo')
ax.legend(loc='upper left', bbox_to_anchor=(1.05, 1), fontsize=10)
plt.subplots_adjust(right=0.85)  # Ajuste para evitar corte na legenda
plt.tight_layout(pad=3.0)
plt.show()
plt.close()  # Fechar o gráfico após exibir

# **Visualização 3: Toxicidade**
fig, ax = plt.subplots(figsize=(15, 6))
time_series[toxicity].plot(ax=ax, title='Evolução Temporal da Toxicidade', color='red')

# Adiciona as linhas dos patches
add_patch_lines(ax, patch_dates)

# Ajusta o layout
ax.set_ylabel('Média')
ax.set_xlabel('Tempo')
ax.legend(loc='upper left', bbox_to_anchor=(1.05, 1), fontsize=10)
plt.subplots_adjust(right=0.85)  # Ajuste para evitar corte na legenda
plt.tight_layout(pad=3.0)
plt.show()
plt.close()  # Fechar o gráfico após exibir

# **Visualização 4: Proporção de Recomendações e Não Recomendações**
if 'Rating' in df.columns:
    # Criar uma tabela de proporções para cada valor de 'Rating'
    rating_proportions = df.groupby(['YearMonth', 'Rating']).size().unstack(fill_value=0)
    rating_proportions = rating_proportions.div(rating_proportions.sum(axis=1), axis=0)  # Normalizar por linha

    # Criar o gráfico
    fig, ax = plt.subplots(figsize=(15, 6))
    rating_proportions.plot(
        ax=ax, 
        title='Evolução Temporal de Recomendações e Não Recomendações',
        linewidth=2
    )

    # Adicionar as linhas dos patches
    add_patch_lines(ax, patch_dates)

    # Ajustar o layout
    ax.set_ylabel('Proporção')
    ax.set_xlabel('Tempo')
    ax.legend(title='Rating', labels=['Not Recommended', 'Recommended'], loc='upper left')
    plt.tight_layout(pad=3.0)
    plt.show()
    plt.close()  # Fechar o gráfico após exibir


