# Classificação de imagens naturais com MobileNetV2

Estudo de classificação supervisionada multiclasse por transfer learning, fine-tuning e explicabilidade. Investiga-se a associação entre previsões e rótulos, a dependência da organização espacial e a presença de pistas indiretas no dataset.

## Dados e protocolo

O [Natural Images](https://www.kaggle.com/datasets/prasunroy/natural-images) reúne 6.899 imagens de oito categorias: avião, carro, gato, cachorro, flor, fruta, motocicleta e pessoa. A divisão estratificada, registrada em `splits/holdout.csv`, contém 4.829 imagens de treino, 1.035 de validação e 1.035 de teste (70/15/15). Os hashes RGB exatos não atravessam os subconjuntos. A similaridade aproximada constitui uma limitação discutida no estudo.

## Metodologia

A MobileNetV2 combina convoluções separáveis, resíduos invertidos e gargalos lineares. A entrada RGB é redimensionada para 224×224 com padding e normalizada internamente para [-1, 1]. A cabeça classificadora utiliza Global Average Pooling, dropout de 0,2 e oito saídas softmax. A aumentação horizontal e a rotação de até ±18° são aplicadas somente durante o treino.

| Condição | Blocos da base ajustáveis | Parâmetros treináveis | LR |
|---|---|---:|---:|
| Baseline | Nenhum | 10.248 | 0,001 |
| A | 13–16 + Conv_1 | 1.673.608 | 0,00001 |
| B | 6–16 + Conv_1 | 2.148.040 | 0,00001 |

A e B partiram de cópias independentes do mesmo checkpoint, com Adam novo, Batch Normalization congelada, batch 32, máximo de 20 épocas adicionais e early stopping de paciência 4. As três condições utilizam a mesma arquitetura de inferência, com 2.268.232 parâmetros totais. O F1 macro de validação é o critério primário de seleção; em empate, prioriza-se menor número de parâmetros ajustados.

## Resultados na validação

| Métrica | Baseline | A | B |
|---|---:|---:|---:|
| Acurácia | 99,81% | 99,90% | 99,90% |
| F1 macro | 99,78% | 99,88% | 99,88% |
| Balanced accuracy | 99,77% | 99,89% | 99,89% |
| Loss | 0,008307 | 0,003374 | 0,003242 |
| Erros | 2 | 1 | 1 |
| Melhor época / épocas executadas | 5 / 9 | 7 / 11 | 5 / 9 |
| Tempo de treino da condição (CPU) | 17 min 33 s | 24 min 44 s | 25 min 44 s |

Os dois ajustes corrigiram a mesma imagem de avião e mantiveram o mesmo erro residual, sem introduzir novos erros. O ganho de 0,097 p.p. de acurácia equivale a uma única imagem. O intervalo bootstrap pareado descritivo inclui zero. A condição A foi recomendada pelo critério predefinido, em empate com B no F1 macro e com menor quantidade de parâmetros ajustados. O registro da decisão, anterior à avaliação no teste, encontra-se em `artifacts/study/model_recommendation.json`.

## Aprendizagem e possíveis atalhos

| Controle | Acurácia |
|---|---:|
| Palpite uniforme (esperança) | 12,50% |
| Rótulos de treino permutados | 11,30% |
| Classe majoritária | 14,49% |
| Dimensões | 60,29% |
| Histogramas de cor | 53,43% |
| Dimensões + cor | 76,33% |
| CNN em escala de cinza | 99,61% |
| CNN com blocos embaralhados | 17,10% |
| CNN com pixels embaralhados | 12,85% |

O desempenho excede os controles de acaso, mas a informação discriminativa de dimensões e cores mostra a disponibilidade de pistas indiretas. A queda com embaralhamento espacial sustenta dependência da organização visual, sem comprovar reconhecimento semântico.

A auditoria pHash sinalizou 564 pares entre treino e validação (146 imagens de validação, 14,11%). A revisão amostral dos oito pares exibidos identificou exemplos quase idênticos e um candidato visualmente distinto. Excluindo todos os candidatos com distância até 8, a acurácia da baseline permaneceu em 99,78% e a dos ajustes em 99,89% (889 imagens). Essa análise não certifica independência, nem exclui possível sobreposição com ImageNet. A divisão original foi mantida para comparação condicionada ao protocolo; um estudo de generalização mais rigoroso exigiria divisão por grupos e novo treinamento.

## Explicabilidade

O Grad-CAM utiliza logits e a camada `out_relu` (7×7×1280), com classes-alvo fixas na comparação. Os 18 mapas comparativos dos quatro casos de referência foram anotados em `gradcam_visual_review.csv`. Os mapas de avião destacam, em alguns casos, regiões de padding, inclusive após a correção de uma classificação. Na oclusão de 83 imagens, ocultar regiões destacadas pelo Grad-CAM provocou maior queda do logit que a oclusão aleatória em 64 casos (77,11%). As evidências são complementares, não demonstrações causais de reconhecimento semântico.

## Execução e reprodutibilidade

O notebook principal é [`mobilenetv2_natural_images.ipynb`](mobilenetv2_natural_images.ipynb). As dependências são informadas na primeira célula; as execuções registradas utilizaram TensorFlow 2.20.0. O dataset é obtido pelo KaggleHub ou por uma cópia local indicada em `NATURAL_IMAGES_DIR`.

Os checkpoints, históricos e saídas de treino/validação são preservados. A execução sequencial reutiliza os checkpoints disponíveis quando os hashes e configurações correspondem. A seção 18 formaliza a recomendação e reproduz a sensibilidade pHash com os CSVs existentes. A seção 19 é autocontida quanto ao estado do kernel e realiza a inferência no teste com os três checkpoints já salvos, sem retreinamento, seguida de uma triagem pHash secundária contra treino e validação. A seção 20 exporta A, carrega o modelo salvo e demonstra inferência externa.

**Estado dos registros:** as seções até a recomendação possuem resultados e análises consolidados. As saídas de teste e de inferência externa são produzidas pelas duas últimas células de código; não há valores de teste antecipados neste documento. Após a execução, os CSVs `test_comparison.csv`, `test_per_class.csv`, `phash_test_sensitivity.csv` e `external_prediction.csv` registram os resultados. A recomendação não é alterada pelo teste.

A fotografia externa selecionada é [Cat - 03.jpg](https://commons.wikimedia.org/wiki/File:Cat_-_03.jpg), de Wiki Asmah (CC BY-SA 4.0). Se o acesso automático à fonte estiver indisponível, o arquivo original pode ser colocado em `artifacts/study/external_cat.jpg`.

## Arquivos

- `mobilenetv2_natural_images.ipynb`: metodologia, experimentos, saídas e interpretação.
- `splits/holdout.csv`: divisão original.
- `artifacts/baseline_best.keras`: checkpoint de referência.
- `artifacts/study/finetune_A_best.keras`: checkpoint recomendado.
- `artifacts/study/finetune_B_best.keras`: checkpoint da condição B.
- `artifacts/study/`: previsões, métricas, históricos, registros de auditoria e recomendação.
- `artifacts/study/figures/`: curvas, matrizes e painéis visuais em PNG.
- `ALTERACOES.md`: registro de alterações, verificações e limitações.

## Referências

- Sandler et al. (2018). [MobileNetV2: Inverted Residuals and Linear Bottlenecks](https://openaccess.thecvf.com/content_cvpr_2018/html/Sandler_MobileNetV2_Inverted_Residuals_CVPR_2018_paper.html).
- Roy et al. [Natural Images](https://www.kaggle.com/datasets/prasunroy/natural-images).
- Selvaraju et al. (2017). [Grad-CAM](https://openaccess.thecvf.com/content_iccv_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html).
- Keras. [Transfer learning & fine-tuning](https://keras.io/guides/transfer_learning/); [Grad-CAM](https://keras.io/examples/vision/grad_cam/).
