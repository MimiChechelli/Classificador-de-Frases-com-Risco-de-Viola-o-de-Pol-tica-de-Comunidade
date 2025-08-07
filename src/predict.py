import joblib
from preprocess import limpar_texto

modelo = joblib.load('modelo_classificador.pkl')
vectorizer = joblib.load('vectorizer.pkl')

def classificar_frase(frase):
    frase_limpa = limpar_texto(frase)
    vetor = vectorizer.transform([frase_limpa])
    pred = modelo.predict(vetor)[0]
    return pred

if __name__ == '__main__':
    frase = input("Digite uma frase para classificar: ")
    resultado = classificar_frase(frase)
    print("Classificação:", "Violadora" if resultado == 1 else "Apropriada")

