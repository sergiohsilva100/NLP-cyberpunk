import os
import pandas as pd
import re
import string
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import nltk

# Baixar recursos do NLTK, se necessário
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('wordnet')

# Função de limpeza manual para identificar amostras ilegíveis ou com caracteres especiais
def clean_unreadable_text(text):
    """
    Remove reviews que contenham apenas caracteres especiais ou imagens textuais.
    Remove URLs, emojis e caracteres especiais excessivos.
    Retorna texto limpo ou None, se o texto for considerado ilegível.
    """
    if not isinstance(text, str) or len(text.strip()) == 0:
        return None  # Remover entradas sem texto
    
    # Remover links
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    
    # Remover emojis e caracteres não alfabéticos ou de pontuação comum
    text = re.sub(r"[^\w\s,.!?']", "", text, flags=re.UNICODE)
    
    # Verificar se o texto contém caracteres alfabéticos
    if not any(char.isalpha() for char in text):
        return None  # Remover entradas sem letras
    
    return text if len(text.strip()) > 0 else None

# Função de pré-processamento avançado
def advanced_preprocessing(text):
    """
    Realiza um pré-processamento avançado do texto, incluindo:
    - Remoção de links, emojis, stopwords e pontuação
    - Tokenização e lematização
    """
    if not isinstance(text, str):
        return ""
    
    # Converter para minúsculas
    text = text.lower()
    
    # Remover links
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    
    # Remover emojis
    text = re.sub(r"[^\w\s,]", "", text, flags=re.UNICODE)
    
    # Tokenização
    tokens = word_tokenize(text)
    
    # Remover stopwords e pontuação
    stop_words = set(stopwords.words("english"))
    tokens = [word for word in tokens if word not in stop_words and word.isalpha()]
    
    # Lematização
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    
    return " ".join(tokens)

# Carregar o dataset
file_path = os.path.join(os.getcwd(), "cyberpunk_reviews_en_cleaned.csv")
df = pd.read_csv(file_path)

# Criar coluna para pré-processamento manual (remover amostras ilegíveis)
print("Aplicando pré-processamento manual...")
df["Preprocessed_Manual"] = df["Review"].apply(clean_unreadable_text)

# Contar valores nulos após o pré-processamento manual
manual_nulos = df["Preprocessed_Manual"].isnull().sum()
print(f"Valores nulos na coluna 'Preprocessed_Manual': {manual_nulos}")

# Remover linhas com valores nulos na coluna 'Preprocessed_Manual'
df = df[df["Preprocessed_Manual"].notnull()]

# Aplicar o pré-processamento avançado na coluna 'Review'
print("Aplicando pré-processamento avançado...")
df["Preprocessed_Advanced"] = df["Review"].apply(advanced_preprocessing)

# Contar valores nulos após o pré-processamento avançado
advanced_nulos = df["Preprocessed_Advanced"].isnull().sum()
print(f"Valores nulos na coluna 'Preprocessed_Advanced' antes da filtragem: {advanced_nulos}")

# Remover linhas com valores nulos na coluna 'Preprocessed_Advanced'
df = df[df["Preprocessed_Advanced"].notnull()]

# Recontar valores nulos para confirmação
final_nulos = df["Preprocessed_Advanced"].isnull().sum()
print(f"Valores nulos na coluna 'Preprocessed_Advanced' após a filtragem: {final_nulos}")

# Salvar o dataset atualizado
output_file = "cyberpunk_reviews_preprocessed.csv"
df.to_csv(output_file, index=False)
print(f"Dataset pré-processado salvo em {output_file}.")
