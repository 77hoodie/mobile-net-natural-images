# Classificação de imagens naturais com MobileNetV2

Estudo de classificação supervisionada multiclasse com MobileNetV2, pesos ImageNet, transfer learning, fine-tuning e explicabilidade. O objetivo é investigar o desempenho e a natureza das características associadas às previsões, distinguindo associação estatística de reconhecimento semântico e de possíveis atalhos do dataset.

## Dados e protocolo

O [Natural Images](https://www.kaggle.com/datasets/prasunroy/natural-images) reúne 6.899 imagens de oito categorias: avião, carro, gato, cachorro, flor, fruta, motocicleta e pessoa.

| Conjunto | Imagens | Proporção |
|---|---:|---:|
| Treino | 4.829 | 70% |
| Validação | 1.035 | 15% |
| Teste | 1.035 | 15% |

A divisão estratificada (seed 42) é registrada em `splits/holdout.csv`. Não há hashes RGB exatos compartilhados entre os subconjuntos. O teste é reservado até a recomendação do modelo. A auditoria de similaridade, os controles de acaso e a investigação visual utilizam treino e validação.

## Metodologia

A MobileNetV2 utiliza convoluções separáveis, resíduos invertidos e gargalos lineares. A entrada RGB é redimensionada para 224×224 com padding, preservando proporções, e normalizada internamente para [-1,1]. A cabeça consiste em Global Average Pooling, Dropout (0,2) e Dense com oito saídas softmax. A aumentação aplica espelhamento horizontal e rotação de até ±18° exclusivamente no treino.

| Condição | Blocos ajustáveis da base | Parâmetros treináveis | LR |
|---|---|---:|---:|
| Baseline | Nenhum | 10.248 | 0,001 |
| A | 13–16 + Conv_1 | 1.673.608 | 0,00001 |
| B | 6–16 + Conv_1 | 2.148.040 | 0,00001 |

A e B partem do mesmo checkpoint da baseline, com Adam novo, Batch Normalization congelada, batch 32, até 20 épocas adicionais e early stopping de paciência 4. O F1 macro de validação é o critério primário de seleção. As condições compartilham a arquitetura de inferência (2.268.232 parâmetros totais).

## Resultados registrados

A condição de referência foi executada com TensorFlow 2.20.0 em CPU.

| Indicador | Validação |
|---|---:|
| Acurácia | 99,81% |
| F1 macro | 99,78% |
| Balanced accuracy | 99,77% |
| Loss | 0,008307 |
| Acertos | 1.033 / 1.035 |
| Melhor época / épocas executadas | 5 / 9 |
| Tempo de treino | 17 min 33 s |

Os dois erros correspondem a aviões classificados como cachorro e flor. A reanálise das previsões originais encontrou 14,49% de acurácia para o controle majoritário e 12,71% em média sob permutação dos rótulos (2.000 repetições; máximo de 16,33%; p empírico corrigido de 0,000500). O intervalo de Wilson de 95% para a acurácia observada é de 99,30% a 99,95%, sob hipótese de independência. Esses dados mostram associação entre previsões e rótulos, mas não demonstram reconhecimento semântico ou generalização externa.

As demais análises e os treinamentos A/B estão implementados, porém ainda não possuem resultados de execução. Nenhuma métrica de teste foi obtida.

## Investigação complementar

- Controle de acaso, calibração, margem top-2 e entropia.
- Auditoria de similaridade aproximada por pHash entre treino e validação.
- Classificadores logísticos de dimensões e histogramas RGB, incluindo controle com rótulos permutados.
- Perturbações de cor e organização espacial na validação.
- Grad-CAM sobre `out_relu`, com logits, classes-alvo fixas e controle de oclusão.
- Comparação pareada de erros, métricas por classe, curvas e matrizes de confusão.
- Recomendação fundamentada antes da avaliação no teste, exportação e demonstração de inferência externa.

## Execução

O notebook principal é [`mobilenetv2_natural_images.ipynb`](mobilenetv2_natural_images.ipynb). A primeira célula informa as dependências. Recomenda-se um ambiente com GPU para o fine-tuning; os tempos em hardware distinto devem ser interpretados com cautela. O KaggleHub obtém o dataset automaticamente; uma cópia local pode ser indicada em `NATURAL_IMAGES_DIR`.

A execução sequencial reutiliza o checkpoint original quando disponível. A compatibilidade do manifesto é verificada, inclusive em sistemas que alteram as quebras de linha LF/CRLF. O histórico e os arquivos originais não são sobrescritos. Os novos checkpoints A/B são reutilizados quando os hashes e configurações correspondem. Execuções interrompidas sem metadados completos exigem remoção ou arquivamento dos artefatos incompletos da respectiva condição.

As seções 13–17 produzem as auditorias, os mapas, os treinamentos e a comparação na validação. A seção 18 calcula a recomendação quantitativa. O arquivo `artifacts/study/gradcam_visual_review.csv` registra a classificação qualitativa dos mapas (`objeto`, `fundo`, `ambos`, `inconclusiva`) e a respectiva interpretação. A aprovação `AUDITORIA_REVISADA=True` e a variável `JUSTIFICATIVA_QUALITATIVA` da seção 18 formalizam a revisão da similaridade, dos mapas, dos erros e do custo; devem refletir observações efetivas. Sem essa aprovação, o teste e a inferência externa permanecem bloqueados. Após a recomendação registrada, as seções 19–20 avaliam os modelos no teste e demonstram a reutilização do modelo recomendado.

A fotografia externa é [Cat - 03.jpg](https://commons.wikimedia.org/wiki/File:Cat_-_03.jpg), de Wiki Asmah (CC BY-SA 4.0). Caso a obtenção automática seja bloqueada, o arquivo original pode ser colocado em `artifacts/study/external_cat.jpg`.

## Arquivos

- `mobilenetv2_natural_images.ipynb`: estudo, metodologia, código e saídas da condição de referência.
- `splits/holdout.csv`: manifesto original.
- `artifacts/baseline_best.keras`: checkpoint original.
- `artifacts/baseline_*.csv` / `baseline_config.json`: histórico, previsões e configuração originais.
- `artifacts/baseline_saved_predictions_audit.json`: controle estatístico calculado sobre as previsões originais.
- `artifacts/study/`: novas métricas, modelos, previsões e registros de análise após execução.
- `artifacts/study/figures/`: figuras em PNG, incluindo mapas comparativos dos casos selecionados.
- `ALTERACOES.md`: registro das modificações e verificações.

## Referências

- Sandler et al. (2018). [MobileNetV2: Inverted Residuals and Linear Bottlenecks](https://openaccess.thecvf.com/content_cvpr_2018/html/Sandler_MobileNetV2_Inverted_Residuals_CVPR_2018_paper.html).
- Roy et al. [Natural Images](https://www.kaggle.com/datasets/prasunroy/natural-images).
- Selvaraju et al. (2017). [Grad-CAM](https://openaccess.thecvf.com/content_iccv_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html).
- Keras. [Transfer learning & fine-tuning](https://keras.io/guides/transfer_learning/); [Grad-CAM](https://keras.io/examples/vision/grad_cam/).
