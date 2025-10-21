# Projeto de Detecção de Phishing com Machine Learning

Este projeto foi desenvolvido como parte de uma atividade da disciplina de Aprendizado de máquina. O objetivo é escolhe um ou mais algoritmos apresentados em sala, neste caso utilizamos três e além disto utilizar aprendizagem supervisionada.

---

## Critérios da Atividade

O projeto seguiu os seguintes critérios estabelecidos:

Alinhamento entre a Base de dados escolhida e a temática.
Meios de obtenção da base de dados. 
Explanação dos meios para escolha das features (método, artigo e a
referência bibliográfica)
Domínio sobre os dados contidos no dataset
Apresentação do objetivo a ser atingido por meio do algoritmo
Análise exploratória: verificar linearidade dos dados, dados faltantes, desvio
padrão, avaliação da correlação
Tratamentos realizados e suas justificativas: preenchimento de dados
faltantes, discretização, normalização, tratamento de outliers, tratamento de
linhas e/ou colunas duplicadas.
Apresentação dos dados após tratamento.
Escolha um algoritmo e justifique sua escolha
Mecanismos para definição dos parâmetros ou hiperparametro
Avaliações empregadas para medir desempenho (acurácia, recall, F1 score,
Coeficiente de determinação, RMSE, MAE)
Explanação sobre os resultados e Conclusão do trabalho
Apresentação do código fonte
Apresentação das limitações e melhorias futuras
Domínio sobre o tema e condução da apresentação.



### Escolha de Dataset
* **Fonte:** UCI Machine Learning Repository.
* **Dataset:** [Phishing Websites Dataset](https://archive.ics.uci.edu/ml/datasets/phishing+websites).
* **Critérios:** O dataset é de classificação (legítimo vs. phishing), possui ~11.000 linhas e 30 features numéricas.

### Preparação dos Dados
1.  **Carregamento:** O dataset (formato ARFF) foi carregado via URL usando `pandas`.
2.  **Exploração Inicial:** Foi realizada uma análise exploratória completa (`head`, `info`, `describe`, `visualizações`) em um notebook Jupyter (`analise.ipynb`).
3.  **Tratamento:** Verificou-se a ausência de dados nulos. A variável alvo foi mapeada de `{-1, 1}` para `{1, 0}`.
4.  **Divisão:** Os dados foram separados em features (X) e alvo (y) e, em seguida, divididos em conjuntos de treino (70%) e teste (30%).

### Modelagem
Foram treinados e comparados três algoritmos de classificação:
* `DecisionTreeClassifier`
* `KNeighborsClassifier`
* `LogisticRegression`

Cada modelo foi avaliado utilizando acurácia, matriz de confusão, precisão, recall e F1-score. Um gráfico comparativo de acurácias também foi gerado.

### Conclusão

Este projeto demonstrou a aplicação prática de técnicas de machine learning para a detecção de sites de phishing com base em características extraídas das URLs. A comparação entre os modelos evidenciou diferenças no desempenho, reforçando a importância da escolha adequada do algoritmo para cada contexto. A metodologia adotada serve como base para futuros aprimoramentos e expansões, contribuindo para o fortalecimento da segurança digital.
---

## Como Executar o Projeto

1.  **Clone o repositório:**
    ```bash
    git clone https://github.com/platinimichell/aprendizado_supervisionado.git

    cd machine_learning
    ```

2.  **Crie e ative o ambiente virtual:**
    ```bash
    python3 -m venv .venv
    source .venv/bin/activate
    ```

3.  **Instale as dependências:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Execute o script de treino:**
    ```bash
    python3 src/train.py
    ```

5.  **Para ver a análise exploratória, inicie o JupyterLab:**
    ```bash
    jupyter lab
    ```
    E abra o arquivo `notebooks/analise.ipynb`.

  

## Licença

Este projeto está licenciado sob a Licença MIT. Veja o arquivo [LICENSE](LICENSE) para mais detalhes.

