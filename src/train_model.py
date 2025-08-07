from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from preprocess import carregar_dados, preparar_dados

df = carregar_dados('data/synthetic_samples.csv')
X_train, X_test, y_train, y_test, vectorizer = preparar_dados(df)

modelo = LogisticRegression()
modelo.fit(X_train, y_train)

preds = modelo.predict(X_test)
print(classification_report(y_test, preds))

# Matriz de confusao
cm = confusion_matrix(y_test, preds)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predito')
plt.ylabel('Real')
plt.title('Matriz de Confusao')
plt.show()

# Interpretabilidade com SHAP
explainer = shap.Explainer(modelo, X_train)
shap_values = explainer(X_test[:10])
shap.plots.text(shap_values)

joblib.dump(modelo, 'modelo_classificador.pkl')
joblib.dump(vectorizer, 'vectorizer.pkl')
