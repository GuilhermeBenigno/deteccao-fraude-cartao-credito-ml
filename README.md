# Detecção de Fraude em Cartões de Crédito com Machine Learning

Projeto do bootcamp **DIO Afya — Automação de Dados com IA**.

## Objetivo

Explorar um conjunto real de transações anonimizadas, treinar classificadores para detectar fraudes e avaliar a classe minoritária com métricas que refletem o problema. O notebook integra preparação dos dados, comparação de modelos, ajuste do limiar e interpretabilidade.

## A base e o desbalanceamento

A base [creditcard.csv](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv) é lida diretamente com `pd.read_csv(URL)`, sem armazená-la no repositório. Contém 284.807 registros, 31 colunas e nenhuma observação com valor ausente.

| Classe | Quantidade | Percentual |
|---|---:|---:|
| Normal (0) | 284.315 | 99,8273% |
| Fraude (1) | 492 | 0,1727% |

Um classificador que prevê sempre a classe normal alcança 99,8273% de acurácia na base original, mas não identifica nenhuma fraude (recall = 0). Por isso, o projeto utiliza precisão, recall, F1 da classe 1, curva ROC, curva precisão-recall e Average Precision (AP).

## Preparação dos dados

- Remoção de 1.081 duplicatas exatas, antes da divisão, para minimizar a possibilidade de registros idênticos no treino e no teste.
- Transformação `np.log1p(Amount)` em `LogAmount`; Time e V1–V28 são preservados.
- Divisão estratificada 60/20/20 com semente 42. Após a remoção das duplicatas, o treino contém 284 fraudes, a validação contém 94 e o teste contém 95.
- Padronização com `StandardScaler` dentro do pipeline logístico, ajustado exclusivamente com dados de treinamento. Árvores não exigem padronização.
- Regressão logística como baseline; Random Forest com `class_weight='balanced'`; XGBoost com `scale_pos_weight` calculado no treino.

## Comparação de modelos

Resultados obtidos no conjunto de teste (56.746 transações, 95 fraudes). Os três modelos iniciais utilizam limiar 0,5. Os valores foram extraídos da execução real do notebook.

| Modelo | Precisão (fraude) | Recall (fraude) | F1 (fraude) | ROC-AUC | AP |
|---|---:|---:|---:|---:|---:|
| Sempre normal | 0,0000 | 0,0000 | 0,0000 | 0,5000 | 0,0017 |
| Regressão logística | 0,8788 | 0,6105 | 0,7205 | 0,9642 | 0,7454 |
| Random Forest balanceado | **0,9730** | 0,7579 | **0,8521** | 0,9655 | **0,8424** |
| XGBoost ponderado | 0,5870 | **0,8526** | 0,6953 | **0,9744** | 0,8277 |

O Random Forest apresentou o melhor equilíbrio (F1 e AP), detectando 72 de 95 fraudes, com 2 falsos positivos. O XGBoost detectou 81 de 95, mas apresentou 57 falsos positivos. A regressão logística inicial detectou 58. A preferência entre os modelos deve considerar qual tipo de erro é mais custoso.


## Ajuste de limiar e explicabilidade

Foi ajustado um pipeline com StandardScaler e regressão logística ponderada. GridSearchCV avaliou três valores de C, usando três folds estratificados e recall como critério. O melhor parâmetro retornado foi `C=0.1`, com recall médio de 0,9014 na validação cruzada.

O limiar 0,3 foi selecionado por recall na validação (0,8723 contra 0,8404 do limiar 0,5), antes de examinar o teste. No teste:

| Limiar | Precisão | Recall | F1 | Fraudes detectadas | Falsos positivos | Fraudes não detectadas |
|---|---:|---:|---:|---:|---:|---:|
| 0,5 | 0,0597 | 0,9053 | 0,1120 | 86 | 1.355 | 9 |
| 0,3 | 0,0282 | 0,9158 | 0,0548 | 87 | 2.994 | 8 |

A queda do limiar melhorou o recall em aproximadamente 1,05 ponto percentual no teste, mas gerou 1.639 falsos positivos adicionais para detectar apenas uma fraude a mais. Portanto, 0,3 foi escolhido para o experimento didático orientado a recall, e não como recomendação operacional. O Random Forest obteve F1 muito superior e menos falsos positivos.

### SHAP e importância das características

O SHAP LinearExplainer foi aplicado aos atributos padronizados do pipeline ajustado, com amostra de referência do treino. Na análise global, V10, V4 e V1 foram os três atributos com maior contribuição absoluta média. A análise local e o gráfico waterfall demonstram a contribuição de cada característica para a decisão em uma transação de teste corretamente detectada; a pontuação estimada foi 0,9822. Os valores explicam a saída em log-odds, não causalidade. Além do SHAP, a importância das variáveis do Random Forest foi visualizada.

O notebook contém as 11 células de código executadas, 9 gráficos salvos (incluindo ROC, precisão-recall, matrizes de confusão e SHAP), relatórios e tabelas. A execução ocorreu no Google Colab em CPU, com zero erros nas células.


## O que foi ampliado em relação à proposta da aula

1. Separação de treino, validação e teste, além da validação cruzada estratificada.
2. Remoção de duplicatas antes da divisão e inclusão da referência que prevê sempre normal.
3. Comparação com AP, matrizes de confusão, curvas ROC e precisão-recall.
4. Ajuste de `C` por GridSearchCV com recall, seguido de escolha do limiar apenas na validação.
5. SHAP global e local para o pipeline ajustado, complementado pela importância de variáveis do Random Forest.

## Como reproduzir

Abra [deteccao_fraude_cartao.ipynb](deteccao_fraude_cartao.ipynb) no Google Colab. Selecione **Ambiente de execução > Executar tudo**. O notebook carrega a base original pela URL. A execução em CPU pode levar alguns minutos. Para rodar localmente, instale as dependências listadas em [requirements.txt](requirements.txt).

## Limitações e boas práticas

As 28 variáveis PCA foram anonimizadas; portanto, não é possível saber o significado original de cada uma apenas pelo SHAP. A divisão aleatória não substitui validação temporal em produção. Modelos ponderados podem precisar de calibração. A decisão final precisa considerar o custo dos falsos positivos e dos falsos negativos, monitoramento e revisão humana. Este projeto é educacional e não é destinado a decisões financeiras operacionais.

Projeto desenvolvido com auxílio de IA; resultados devem ser revisados antes de qualquer aplicação prática.

