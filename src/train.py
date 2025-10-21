# ---------------------------------------------------------------------------
# PASSO 0: Importação das bibliotecas
# ---------------------------------------------------------------------------
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Funções para dividir os dados

from sklearn.model_selection import train_test_split

# Importação dos modelos de classificação

from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression

# Funções para avaliação dos modelos

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ---------------------------------------------------------------------------
# 4.1 Carregamento do Dataset
# ---------------------------------------------------------------------------
# URL do dataset de Phishing do repositório UCI.
# O arquivo original não tem cabeçalho, então teremos que nomear as colunas manualmente.

url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00327/Training%20Dataset.arff"

# Nomes das colunas (features + a coluna alvo 'Result')
# Estes nomes são baseados na própria documentação do dataset.

column_names = [
    'having_IP_Address', 'URL_Length', 'Shortining_Service', 'having_At_Symbol',
    'double_slash_redirecting', 'Prefix_Suffix', 'having_Sub_Domain', 'SSLfinal_State',
    'Domain_registeration_length', 'Favicon', 'port', 'HTTPS_token', 'Request_URL',
    'URL_of_Anchor', 'Links_in_tags', 'SFH', 'Submitting_to_email', 'Abnormal_URL',
    'Redirect', 'on_mouseover', 'RightClick', 'popUpWidnow', 'Iframe', 'age_of_domain',
    'DNSRecord', 'web_traffic', 'Page_Rank', 'Google_Index', 'Links_pointing_to_page',
    'Statistical_report', 'Result'
]

# Carregando o dataset a partir da UR
# e definindo os nomes das colunas

df = pd.read_csv(url, comment='@', header=None, names=column_names)


# ---------------------------------------------------------------------------
# 4.2 – Preparação dos Dados
# ---------------------------------------------------------------------------

# 1. Dataset já carregado.

# 2. Breve exploração inicial

print("--- Exploração Dataset de Phishing ---")
print("\n5 Primeiras linhas (head):")
print(df.head())

print("\n\nInformações gerais (info):")
df.info()

print("\n\nDescrição estatística (describe):")
print(df.describe())

# 3. Tratamento de valores
# A coluna alvo 'Result' usa -1 para Phishing e 1 para Legítimo.
# Vamos converter para 1 (Phishing) e 0 (Legítimo) para facilitar a interpretação.

df['Result'] = df['Result'].map({-1: 1, 1: 0})
print("\nValores da variável alvo 'Result' após mapeamento:")
print(df['Result'].value_counts())


# 4. Separando em X (atributos) e y (variável alvo)

X = df.drop('Result', axis=1) # Todas as colunas, exceto 'Result'
y = df['Result']              # Apenas a coluna 'Result' (0: Legítimo, 1: Phishing)

# 5. Dividindo em treino e teste

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

print(f"\nDataset dividido em {X_train.shape[0]} amostras de treino e {X_test.shape[0]} de teste.")
print("---------------------------------------\n")


# ---------------------------------------------------------------------------
# 4.3 – Modelagem e Avaliação
# ---------------------------------------------------------------------------

# --- Modelo 1: Decision Tree (Árvore de Decisão) ---

print("\n--- Avaliando o Modelo: Decision Tree ---")
tree_model = DecisionTreeClassifier(random_state=42)
tree_model.fit(X_train, y_train)
y_pred_tree = tree_model.predict(X_test)

acc_tree = accuracy_score(y_test, y_pred_tree)
print(f"Acurácia: {acc_tree:.4f}")
print("\nMatriz de Confusão (0=Legítimo, 1=Phishing):")
print(confusion_matrix(y_test, y_pred_tree))
print("\nRelatório de Classificação:")
print(classification_report(y_test, y_pred_tree, target_names=['Legítimo (0)', 'Phishing (1)']))
print("---------------------------------------\n")


# --- Modelo 2: KNN (K-Nearest Neighbors) ---

print("\n--- Avaliando o Modelo: KNN ---")
knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(X_train, y_train)
y_pred_knn = knn_model.predict(X_test)

acc_knn = accuracy_score(y_test, y_pred_knn)
print(f"Acurácia: {acc_knn:.4f}")
print("\nMatriz de Confusão (0=Legítimo, 1=Phishing):")
print(confusion_matrix(y_test, y_pred_knn))
print("\nRelatório de Classificação:")
print(classification_report(y_test, y_pred_knn, target_names=['Legítimo (0)', 'Phishing (1)']))
print("---------------------------------------\n")


# --- Modelo 3: Logistic Regression (Regressão Logística) ---

print("\n--- Avaliando o Modelo: Logistic Regression ---")
log_model = LogisticRegression(max_iter=1000, random_state=42)
log_model.fit(X_train, y_train)
y_pred_log = log_model.predict(X_test)

acc_log = accuracy_score(y_test, y_pred_log)
print(f"Acurácia: {acc_log:.4f}")
print("\nMatriz de Confusão (0=Legítimo, 1=Phishing):")
print(confusion_matrix(y_test, y_pred_log))
print("\nRelatório de Classificação:")
print(classification_report(y_test, y_pred_log, target_names=['Legítimo (0)', 'Phishing (1)']))
print("---------------------------------------\n")


# ---------------------------------------------------------------------------
# Gráfico Comparativo de Acurácia
# ---------------------------------------------------------------------------

modelos = ['Decision Tree', 'KNN', 'Logistic Regression']
scores = [acc_tree, acc_knn, acc_log]

plt.figure(figsize=(8, 5))
plt.bar(modelos, scores, color=['#1f77b4', '#ff7f0e', '#2ca02c'])

plt.ylabel("Acurácia")
plt.title("Comparação de Acurácia na Detecção de Phishing")
plt.ylim(0.85, 1.0) 

plt.show()