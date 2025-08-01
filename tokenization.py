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

# Função de pré-processamento avançado (com tokenização)
def advanced_preprocessing_with_tokenization(text):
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

# Função de pré-processamento avançado (sem tokenização)
def advanced_preprocessing_without_tokenization(text):
    """
    Realiza um pré-processamento avançado do texto, incluindo:
    - Remoção de links, emojis, stopwords e pontuação
    - Sem tokenização ou lematização
    """
    if not isinstance(text, str):
        return ""
    
    # Converter para minúsculas
    text = text.lower()
    
    # Remover links
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    
    # Remover emojis
    text = re.sub(r"[^\w\s,]", "", text, flags=re.UNICODE)
    
    # Remover stopwords
    stop_words = set(stopwords.words("english"))
    words = text.split()
    words = [word for word in words if word not in stop_words]
    
    return " ".join(words)

# Carregar o dataset
file_path = os.path.join(os.getcwd(), "cyberpunk_reviews_en_cleaned.csv")
df = pd.read_csv(file_path)

# Selecionar as 100 primeiras linhas para teste
df_subset = df.head(100)

# Aplicar pré-processamento com tokenização
print("Aplicando pré-processamento avançado (com tokenização)...")
df_subset["Preprocessed_With_Tokenization"] = df_subset["Review"].apply(advanced_preprocessing_with_tokenization)

# Aplicar pré-processamento sem tokenização
print("Aplicando pré-processamento avançado (sem tokenização)...")
df_subset["Preprocessed_Without_Tokenization"] = df_subset["Review"].apply(advanced_preprocessing_without_tokenization)

# Salvar o dataset para comparação
output_file = "cyberpunk_reviews_preprocessed_comparison.csv"
df_subset.to_csv(output_file, index=False)
print(f"Dataset comparativo salvo em {output_file}.")
