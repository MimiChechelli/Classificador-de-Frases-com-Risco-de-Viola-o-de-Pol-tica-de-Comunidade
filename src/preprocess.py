import re
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

def limpar_texto(texto):
    texto = re.sub(r'http\S+', '', texto)
    texto = re.sub(r'@\w+', '', texto)
    texto = re.sub(r'#\w+', '', texto)
    texto = re.sub(r'[^\w\s]', '', texto)
    texto = texto.lower().strip()
    return texto

def carregar_dados(caminho):
    df = pd.read_csv(caminho)
    df['texto'] = df['texto'].apply(limpar_texto)
    return df

def preparar_dados(df):
    X = df['texto']
    y = df['label']
    vectorizer = TfidfVectorizer()
    X_tfidf = vectorizer.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_tfidf, y, test_size=0.2, random_state=42)
    return X_train, X_test, y_train, y_test, vectorizer
