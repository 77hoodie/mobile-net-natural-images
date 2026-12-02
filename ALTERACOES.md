# Registro de alterações e verificações

## Consolidação dos experimentos

A versão executada foi ampliada sem repetir os treinamentos nem modificar o manifesto. A redação permanece acadêmica e predominantemente impessoal.

| Seção | Alteração |
|---|---|
| 1–12 | Atualização da declaração de IA, dos tempos verbais e da conexão com os resultados posteriores. |
| 13 | Interpretação dos controles de acaso, pistas simples, perturbações e auditoria pHash. |
| 14 | Interpretação quantitativa da oclusão. |
| 15–16 | Consolidação dos resultados de A/B, comparação por classe, custo, loss e erros pareados. |
| 17 | Interpretação dos quatro casos e anotação dos 18 mapas comparativos. |
| 18 | Revisão visual amostral de oito pares, análise de sensibilidade de todos os candidatos e decisão A registrada antes do teste. |
| 19 | Avaliação autocontida com os três checkpoints, conferência de integridade, métricas, matrizes e triagem pHash secundária após a decisão. |
| 20–22 | Exportação, inferência externa e síntese das evidências e limitações. |

## Verificações nesta revisão

- Conferência dos resultados salvos e recomputação da acurácia e F1 macro a partir das previsões de validação, alinhadas ao manifesto.
- Conferência dos hashes dos checkpoints em relação às configurações A/B e ao manifesto.
- Inspeção dos 18 mapas dos quatro casos e dos oito pares do painel pHash. Não houve inspeção individual dos demais 556 pares.
- Cálculo executado da sensibilidade pHash para os três modelos, preservando as previsões originais.
- Registro da recomendação em `model_recommendation.json`, sem utilização do teste.
- Validação do formato do notebook e da sintaxe Python. As saídas históricas de treinamento e avaliação foram preservadas.

## Decisão metodológica e limites

A manutenção do holdout original foi adotada para comparação condicionada aos experimentos executados, não como certificação de independência. A auditoria revela similaridade aproximada real em parte das imagens. A análise de sensibilidade reduz a plausibilidade de que os candidatos expliquem toda a acurácia, mas não corrige a possível dependência. Uma validação mais rigorosa exigiria agrupamento por origem e novos treinamentos, além da investigação de possível sobreposição com ImageNet.

O ambiente de revisão não dispõe de TensorFlow ou das imagens originais e não consegue acessar o Kaggle. As células das seções 19 e 20 foram preparadas e verificadas sintaticamente, mas ainda não foram executadas nesse ambiente. Os resultados dessas etapas não foram presumidos. A seção 19 pode ser executada diretamente em um kernel com as dependências instaladas, usando o manifesto e os checkpoints existentes; a seção 20 utiliza seu estado. Não há necessidade de executar novamente as seções anteriores para concluir a avaliação. Os nomes dos integrantes e a validação efetiva pela equipe devem ser confirmados.
