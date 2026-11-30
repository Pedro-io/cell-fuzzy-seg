# 12. Decisões de projeto

Este capítulo reúne as decisões que definem o projeto, cada uma com o motivo. Os outros capítulos descrevem o que o sistema faz
e remetem para cá quando o porquê importa. Cada seção traz só o estado vigente; quando ajuda a entender uma escolha, a alternativa
considerada e descartada aparece na mesma tabela, com a evidência medida.

## 12.1 Escopo

Ver os capítulos 1, 2 e 7.

| Decisão | Motivo |
|---|---|
| A camada de segmentação não é o FMBS da tese de Fonseca (2026). A pergunta do trabalho é se o mesmo tipo de pipeline, uma rede que aprende marcadores difusos treinada de ponta a ponta através de uma camada de segmentação diferenciável, funciona com outra camada de segmentação. | É a pergunta que o trabalho investiga (capítulo 2). |
| A camada de segmentação é o ScribblePrompt-UNet, congelado. | É uma rede de segmentação interativa feita para imagens biomédicas, treinada também com núcleos, e diferenciável por ser uma rede neural, o que deixa o gradiente chegar à rede de marcadores. |
| Alternativa considerada e descartada: um watershed por marcadores e uma U-Net congelada como camada de segmentação. | Os dois deram resultados muito ruins; não há números registrados. |
| O ScribblePrompt-SAM não é usado. | Ele converte cada pixel rabiscado num clique dado por coordenadas, o que não é diferenciável em relação ao marcador. |
| Avaliação semântica, por pixel (Dice e IoU); métricas por instância (AJI, PQ) não são usadas. | A saída do método é uma máscara binária, sem separação de instâncias, e o GT binário funde núcleos que se tocam. |
| Os oráculos (marcadores tirados do GT ou do Cellpose) fazem parte dos resultados. | Eles medem o que a camada de segmentação consegue fazer com marcadores ideais e delimitam o que a rede de marcadores pode alcançar (capítulo 10). |

## 12.2 Dados

Ver o capítulo 3.

| Decisão | Motivo |
|---|---|
| Usar o pacote do MoNuSeg baixado da página oficial: 37 imagens de treino e 14 de teste, na divisão oficial. | Uma cópia anterior tinha só 30 das 37 imagens de treino. |
| O teste não entra na escolha de nenhuma configuração. | Evitar escolher configurações pelo teste; a escolha usa validação cruzada nas 37 imagens de treino (seção 12.7). |
| Rasterizar os contornos dos XMLs pelo centro do pixel e descartar regiões degeneradas. | O preenchimento pelo `cv2.fillPoly` aumentava a área do GT em cerca de 10%. |
| Gerar também a máscara por instância, com o pixel de sobreposição atribuído ao menor núcleo. | A máscara por instância permite o mapa de distância por núcleo. A regra do menor não apaga nenhum núcleo no treino. |
| Alternativa considerada e descartada: atribuir o pixel de sobreposição ao maior núcleo, como fizeram os autores do MoNuSeg. | Apaga 2 núcleos inteiros no treino. A escolha só afeta o mapa de distância, que a configuração final não usa. |
| Não usar as pastas de máscaras prontas (`Binary_masks`, `Binary_masks_instance`). | Não fazem parte do download oficial. |
| Os dados ficam versionados no repositório, com a origem, a licença (CC BY-NC-SA 4.0) e as citações exigidas em `data_source/README.md`. | O repositório é público e redistribui os dados; a licença exige atribuição. |
| O código está sob a licença MIT (`LICENSE` na raiz). Bibliotecas e modelos de terceiros seguem as licenças deles, com créditos e citações no `README.md` da raiz. | Licença permissiva, que só exige manter o aviso de copyright, separada da licença dos dados. |

## 12.3 Segmentação inicial (Cellpose)

Ver o capítulo 5.

| Decisão | Motivo |
|---|---|
| Usar o modelo `cpsam` do Cellpose 4.1.1, congelado e calculado uma vez, na preparação dos dados. | É o único modelo pré-treinado do Cellpose 4. Calculá-lo uma vez barateia os experimentos. |
| Limiares padrão da biblioteca (`flow_threshold` 0,4, `min_size` 15) e sem reescala (`diameter=None`). | Medido nas 37 imagens de treino: Dice 0,845, melhor que a alternativa abaixo em 37 de 37 imagens. Reescalar pelo diâmetro quase não muda o Dice e dobra o tempo. |
| Alternativa considerada e descartada: `flow_threshold` 0,2 e `min_size` 4. | Dice 0,814 no treino. |
| Um nome de modelo desconhecido levanta erro (`ValueError`). | Sem isso, a biblioteca troca o modelo silenciosamente, só com um aviso, e muda a entrada do pipeline. |
| O `CellposeStep` grava a probabilidade do Cellpose (`cellpose_prob`, sigmoide do *logit* de `flows[2]`), além das instâncias. | Permite usar a probabilidade como quarto canal da MarkerUNet. |

## 12.4 Rede de marcadores

Ver o capítulo 6.

| Decisão | Motivo |
|---|---|
| MarkerUNet: U-Net (`segmentation-models-pytorch`) com codificador ResNet34 pré-treinado no ImageNet e entrada única de 4 canais (RGB e a máscara do Cellpose), com fusão precoce. | Coincide com a prova de conceito da tese, que funde as entradas num codificador só. Sem a hierarquia do FMBS, não há a terceira entrada da arquitetura multicodificador da tese. |
| A MarkerUNet trabalha em recortes de 256 px, sem redução da imagem (seção 12.7). | Com a imagem inteira de 1000 px reduzida a 256², o núcleo mediano fica com cerca de 5 px, e a redução limita a MarkerUNet e o ScribblePrompt. |
| A saída da rede passa por uma sigmoide: o marcador é difuso, com valores em $[0,1]$. | É a ideia central da tese: marcadores difusos aprendidos de ponta a ponta. |

## 12.5 Camada de segmentação

Ver os capítulos 4 e 7.

| Decisão | Motivo |
|---|---|
| O canal positivo do ScribblePrompt recebe o marcador com um corte: $\max(m - \tau, 0)/(1 - \tau)$, $\tau = 0{,}5$ (modo `positive`). | A sigmoide da MarkerUNet nunca dá zero, e um fundo de $10^{-3}$ no canal positivo já faz o ScribblePrompt segmentar a mais. O corte zera o fundo. |
| Alternativa considerada e descartada: canal negativo igual ao complemento do marcador (modos `sharpened` e `dense_soft`). | O complemento informa o interior não marcado dos núcleos como fundo; no oráculo, derruba os marcadores pequenos (miolo de 0,754 para 0,561). |
| O canal negativo é o fundo do Cellpose: pixels a mais de 2 px de qualquer máscara do Cellpose (`cellpose_negative`), fixo, sem gradiente, calculado na leitura dos dados para acompanhar a aumentação. | No oráculo, a informação de borda vem do negativo. Sem retreinar, o canal sobe o pipeline de 0,773 para 0,802. Com 2 px em vez de 3 px, sem retreinar, o Dice sobe 0,004 (melhor em 28 de 37 imagens). |
| Alternativa considerada e descartada: faixa de 1 px, 3 px ou 5 px. | Sem retreinar, 1 px dá +0,002 e 5 px dá −0,008 em relação aos 3 px; 2 px dá +0,004. |
| Fechamento morfológico em tons de cinza do marcador, por um disco de raio 3 px, antes do ScribblePrompt (`MarkerClosingStep`), no treino e na avaliação. É diferenciável. | Torna o marcador mais fácil de editar: sem retreinar, as regiões do GT com um único componente de marcador passam de 18% para 90%, com o Dice praticamente igual (0,8423 sem fechamento, 0,8416 com 3 px). |
| Alternativa considerada e descartada: fechamento de 5 px. | O Dice cai (0,8381) e as uniões de núcleos dobram em relação aos 3 px. |
| ScribblePrompt em 128² sobre os recortes de 256 px. | Formato equilibrado no oráculo de resolução: reduzir menos (1024²) faz a rede inundar sem o negativo, e reduzir a imagem inteira a 128² ou 256² perde os núcleos pequenos. |
| Manter a redução sem *antialias* do pacote do ScribblePrompt. | No oráculo, o *antialias* piora o resultado. |
| Conferir o SHA-256 do checkpoint do ScribblePrompt no download, gravando antes num arquivo temporário. | O pacote abre o arquivo com `torch.load`; um arquivo adulterado poderia executar código. |
| Alternativa considerada e descartada: segmentar um núcleo por vez (um recorte e um prompt por núcleo). | Custo computacional: exige uma passada do ScribblePrompt por núcleo. |

## 12.6 Perdas

Ver o capítulo 8.

| Decisão | Motivo |
|---|---|
| A configuração final usa só o soft Dice (V-Net) sobre a segmentação; nenhuma perda age sobre o marcador. | Foi a melhor na validação cruzada. A forma editável vem do fechamento (operação fixa), e o canal negativo é entrada fixa do ScribblePrompt. |
| Não implementar o $L_{comp}$ da tese. | É calculado sobre a árvore de componentes do próprio marcador, foi pensado junto com o FMBS e favorece um componente conexo, quando aqui o marcador deve ter um por núcleo. |
| O $L_{size}$ é $\sum m / \sum y$, como na tese (equação 5.5), sem módulo. | Mesma forma da tese. |
| O mapa de distância do $L_{Dmap}$ é normalizado por núcleo, a partir da máscara por instância. | Com o máximo da imagem, o centro de 43,5% dos núcleos do treino era punido como borda. |
| Usar o Dice ou o RMSE como perda de segmentação, nunca os dois. A BCE pode ser somada ao Dice. | Os dois medem o erro da mesma saída, a segmentação final, e somá-los com peso igual só duplica o papel de um termo. A BCE pode ser somada porque age de outra forma, pixel a pixel, sobretudo na borda da segmentação. |
| O TV não é usado. | Atrapalhou em todas as configurações (+0,011 sem ele na imagem inteira; +0,012 com o canal de fundo) e, com o canal de fundo, achatava o marcador num campo quase uniforme. |
| Alternativa considerada e descartada: Dmap (0,1) ou BCE (1) somados ao Dice. | Validação cruzada: 0,830 com Dmap e 0,834 com BCE, contra 0,835 só com Dice; os marcadores ficaram menos editáveis (66% e 65% das regiões com um componente, contra 90%). |
| Alternativa considerada e descartada: as perdas de marcador da tese sem o TV (Size 0,1 e Dmap 0,1) sobre a configuração final (`recortes_negativo_r2_fechamento_tese`). | Pior nos dois critérios: Dice 0,8358 / 0,8380 (registro / inferência final) contra 0,8383 / 0,8402, e marcador menor e picotado (55% das regiões com um componente). O fechamento não faz o papel do $L_{comp}$. |
| O termo de borda da imagem (`BorderTerm`), o "não muito fino" (`NotTooThinTerm`) e o RMSE existem no código, mas não entram na configuração final. | O termo de borda da imagem pune 16 a 17% dos pixels de núcleo. O RMSE fica excluído pela regra acima, e o `NotTooThinTerm` não é usado em nenhum experimento. |
| As perdas de marcador são julgadas pela editabilidade do marcador, com o Dice como restrição (não piorar), e não só pelo Dice. | Na tese, essas perdas definem um marcador bom para editar; não servem para subir a segmentação. |

## 12.7 Treino e protocolo

Ver os capítulos 4 e 9.

| Decisão | Motivo |
|---|---|
| Validação cruzada em 5 *folds* nas 37 imagens de treino, por imagem, sem estratificação. | Escolher configurações sem usar o teste e sem tirar imagens do treino para uma validação fixa. |
| Guardar o modelo da melhor época de validação e parar depois de 20 validações seguidas sem melhora. | Avaliar a última época não escolhe o melhor modelo. |
| Aumentação sorteada a cada época e ordem dos lotes embaralhada, num módulo em `src/` usado por todos os experimentos. | Com a aumentação sorteada uma vez só, as épocas repetiam os mesmos lotes. |
| Treino com recortes aleatórios de 256 px (4 por imagem por época, lote 16) e avaliação da imagem inteira em blocos de 256 px sobrepostos, combinados por uma janela de Hann. | O oráculo de resolução apontou esse formato como equilibrado, e ele evita reduzir a imagem na MarkerUNet. Validação cruzada: 0,831 com recortes contra 0,785 na imagem inteira, sem canal de fundo. |
| Alternativa considerada e descartada: blocos só na entrada do ScribblePrompt, com a MarkerUNet na imagem reduzida. | Mantém a perda de detalhe na MarkerUNet. |
| Uma mudança por experimento (canal de fundo, depois recortes, depois os dois juntos). | Medir o efeito de cada mudança separadamente. |
| Os notebooks de experimento fazem só a validação cruzada; um notebook final (`experimento_final.ipynb`) treina a configuração escolhida com as 37 imagens e avalia o teste uma única vez. | Não olhar o teste enquanto se escolhem configurações. |
| Os modelos de cada *fold* e o final são gravados no Google Drive de quem roda, em float32, e lidos com `weights_only=True`. | Refazer a predição de cada imagem pelo modelo que não a viu e permitir o *ensemble*; a leitura restrita a pesos não executa código. |
| Todo resultado é salvo com métricas por imagem (CSV), configuração, commit, versões das bibliotecas e comparação pareada com o Cellpose (Wilcoxon e IC por *bootstrap*). O registro não grava por cima de resultados existentes. | Reprodutibilidade e comparação justa com a linha de base, imagem a imagem. |
| Os notebooks da estrutura antiga (sem validação cruzada) ficam em `notebooks/experiments/legado/`, com uma célula que diz o que não têm, o resultado e o que se aprendeu. | Manter os resultados sem misturar estruturas. |
| O código que gerou os dados e os modelos não é alterado por problemas que não afetam os resultados (chaves não usadas do `datasets.yml`, tolerância para contornos quase degenerados, documentação do carregamento de dados). | Os experimentos estão encerrados; o código deve continuar sendo o que produziu os resultados. |

## 12.8 Configuração final e encerramento dos experimentos

Ver os capítulos 9 e 11.

| Decisão | Motivo |
|---|---|
| Configuração final: `recortes_negativo_r2_fechamento`. MarkerUNet sobre recortes de 256 px; fechamento do marcador por um disco de 3 px; ScribblePrompt congelado em 128², modo `positive` ($\tau = 0{,}5$); canal negativo = fundo do Cellpose com faixa de 2 px; só soft Dice; Adam 1e-4 sem *weight decay*, agenda em cosseno em 200 épocas, recorte do gradiente em 1,0. | Escolhida só pela validação cruzada, pelos dois critérios: maior Dice (0,8383 no registro, 0,8402 na inferência final, contra 0,8450 do Cellpose) e marcador mais editável (89% dos núcleos com um componente). |
| A faixa de 2 px e o fechamento de 3 px entraram juntos, numa única rodada de treino. | Orçamento de GPU limitado. As duas mudanças são externas à MarkerUNet e funcionaram sem retreinar. Ressalva: juntas, não separam o efeito de cada uma. |
| Inferência final com blocos sobrepostos em 1/2 e TTA de 8 orientações (rotações e espelhamentos). | Só de inferência, sem retreinar, e melhoraram quase todas as imagens (32 e 36 de 37). Escolhidas nas 37 imagens de treino. |
| Avaliar no teste a configuração escolhida, embora ela fique abaixo do Cellpose na validação cruzada. | A configuração foi escolhida antes do teste pelos critérios da validação cruzada, e um resultado no nível do Cellpose com marcadores editáveis já responde à pergunta do trabalho. |
| Alternativa considerada e descartada: avaliar o teste só se a validação cruzada passasse do Cellpose. | Deixaria o trabalho sem medida no teste da configuração escolhida. |
| Treino final por 200 épocas, e não pelas 67 da mediana das melhores épocas dos *folds*; fixado antes de ver o teste. | Completar o ciclo da agenda em cosseno, que cobre 200 épocas. Contra: as 200 épocas não foram validadas (os *folds* pararam entre 23 e 99). |
| Os dois números a reportar foram declarados antes do teste, com o da inferência final (sobreposição de 1/2 e TTA) como número principal. | Evitar escolher o número depois de ver o teste. |
| O teste foi usado uma vez e não é reavaliado; a configuração não muda. O modelo de 67 épocas, gravado por uma execução interrompida cujo resultado não foi visto, não é avaliado; se for, só como análise registrada, nunca para trocar o número principal. | O teste já foi usado uma vez; reavaliá-lo o transformaria em conjunto de escolha. |
| Os experimentos foram encerrados sem duas ablações planejadas, que ficam como limitação: (1) a padronização do ImageNet na entrada junto com o congelamento do codificador da MarkerUNet; (2) a probabilidade do Cellpose como quarto canal, no lugar da máscara binária. | (1) A MarkerUNet treina 24,4 milhões de parâmetros com 37 imagens, e a entrada não recebe a padronização que os pesos do ImageNet esperam. (2) A opção existe no código (`RGBAStep(alpha="prob")`) e carrega mais informação que a máscara binária. Nenhuma das duas foi medida. |

## 12.9 Questões em aberto

| Assunto | Situação |
|---|---|
| Efeito de o Cellpose-SAM ter visto imagens do MoNuSeg no treino | Medir com um modelo que não viu o MoNuSeg, ou registrar só como limitação (capítulo 5). |
| Comparação com um modelo totalmente supervisionado | Não feita; a tese (seção 7.1.2) sugere essa comparação para a aplicação a tarefas específicas. |
| A MarkerUNet corrigir a segmentação do Cellpose em vez de só propor marcadores | Direção alternativa não testada (capítulo 13). |
| Nome da chave `segmentation` | Ela é a máscara do Cellpose na preparação e a saída do ScribblePrompt no treino (apêndice A, seção A.3). Renomear a saída para `final_segmentation` exigiria mudar o `FrozenSegmentationStep`, o `Trainer`, os testes e os notebooks. |
| Código sem uso | `ModelPipeline`, métodos de gravação do `OutputWriter`, `to_uint8_rgb` e `RMSEAccuracy` continuam no código (apêndice A, seção A.11). |

## Referências

As referências estão nos capítulos indicados em cada seção e na [bibliografia](referencias.md).
