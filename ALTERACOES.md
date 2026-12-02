# Registro de alterações

## Escopo

Ampliação do notebook existente, sem substituição da condição de referência. A redação foi padronizada em linguagem acadêmica impessoal, com distinção entre procedimentos executados e análises ainda não executadas.

| Seções | Modificações |
|---|---|
| 1–12 | Revisão textual, reaproveitamento do checkpoint, compatibilidade do manifesto LF/CRLF, leitura de configuração CP1252/UTF-8, saída dos novos registros em diretório separado. |
| 13 | Controle majoritário e de permutação, intervalo Wilson, distribuição de confiança, calibração, pHash, classificadores simples e perturbações. |
| 14 | Grad-CAM em `out_relu` com reconstrução do logit, validação de equivalência da softmax e gradiente analítico; oclusão comparada com máscaras aleatórias. |
| 15 | Treinamentos A/B independentes, controle de pesos congelados, registro de hashes, histórico, épocas, parâmetros e tempo. |
| 16–17 | Comparação de métricas, classes e erros pareados, curvas, matrizes de confusão, casos de interesse e Grad-CAM por classe-alvo comum. |
| 18–20 | Recomendação pelo F1 macro, aprovação qualitativa explícita, avaliação do teste reservado, salvamento e inferência externa. |
| 21–22 | Limitações metodológicas e referências. |

## Verificações realizadas

- Validação do formato Jupyter e compilação sintática das células Python (exceto a mágica `%pip`).
- Comparação do manifesto com as 1.035 previsões originais; cálculo real do controle de acaso a partir dos CSVs.
- Testes com entradas sintéticas para pHash, máscaras, transformações, métricas de confiança e preservação dos histogramas nas permutações espaciais.
- Carregamento do checkpoint original em Keras com backend PyTorch, confirmação da arquitetura (2.268.232 parâmetros), da camada espacial (7×7×1280), das contagens A/B (1.673.608 e 2.148.040) e da equivalência da reconstrução do logit/softmax e do gradiente analítico em entrada sintética. Essa verificação não equivale a executar a função `tf.GradientTape` do notebook.
- Preservação byte a byte dos arquivos originais em `artifacts/` e do manifesto; preservação das saídas históricas de avaliação, gráficos e painéis. As células cuja lógica de carregamento/treinamento mudou tiveram suas saídas antigas removidas para não sugerir nova execução.

## Limitações e registros pendentes

O ambiente de revisão não contém TensorFlow nem as imagens do Natural Images. Assim, os treinamentos A/B, a auditoria pHash real, as perturbações, os mapas Grad-CAM, as oclusões, as métricas no teste e a previsão externa não foram executados. A conclusão qualitativa sobre regiões destacadas exige inspeção humana. O controle de acaso já calculado não demonstra reconhecimento semântico, e a auditoria de similaridade não elimina a possibilidade de sobreposição com ImageNet.

A execução das seções novas é necessária para preencher seus resultados reais. O teste permanece bloqueado por padrão. Os nomes dos integrantes e a declaração de uso de IA devem corresponder à participação e à validação efetivamente realizadas.
