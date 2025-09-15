# Atividade de Inteligência Artificial - Classificação

Este repositório contém a implementação da atividade prática da disciplina de Inteligência Artificial, do curso de Bacharelado em Sistemas de Informação da UniRios.

## Critérios Estabelecidos na Atividade

O projeto segue todos os critérios solicitados:

-   **Escolha do Dataset:** Foi utilizado o dataset **Iris**, disponível na biblioteca `scikit-learn`. Ele possui 4 features numéricas e uma variável alvo de classificação (a espécie da flor), atendendo aos requisitos.
-   **Preparação dos Dados:**
    1.  O dataset foi carregado.
    2.  Foi realizada uma exploração inicial com `head()`, `info()` e `describe()`.
    3.  Os dados foram separados em atributos (X) e variável alvo (y).
    4.  O conjunto foi dividido em 70% para treino e 30% para teste.
    5.  Os dados foram padronizados com `StandardScaler` para otimizar os modelos KNN e Regressão Logística.
-   **Modelagem:**
    1.  Foram implementados, treinados e comparados os 3 algoritmos solicitados: `DecisionTreeClassifier`, `KNeighborsClassifier` e `LogisticRegression`.
-   **Avaliação:**
    1.  Cada modelo foi avaliado com as métricas de **acurácia**, **matriz de confusão** e o **relatório de classificação** (que inclui precisão, recall e F1-score).
    2.  Foi gerado um **gráfico de barras** comparando a acurácia final dos três modelos.
-   **Conclusão Crítica:** Uma análise dos resultados foi adicionada ao final do notebook (ou pode ser lida no código-fonte), respondendo às questões sobre o melhor modelo, o sentido dos resultados e possíveis melhorias.

## Como Executar

1.  Clone o repositório.
2.  Instale as dependências: `pip install pandas numpy matplotlib seaborn scikit-learn`
3.  Execute o script Python: `python attIAPython.py`
