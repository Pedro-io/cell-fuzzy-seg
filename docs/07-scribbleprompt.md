# 7. Camada de segmentação: ScribblePrompt

A camada de segmentação transforma o marcador em segmentação, e é por ela que o gradiente chega à rede de marcadores
(capítulo 4). Neste trabalho, ela é o ScribblePrompt-UNet, uma rede de segmentação interativa pré-treinada e congelada, no
lugar do FMBS da tese (capítulo 2, seção 2.5). Este capítulo descreve a rede, o que ela espera receber, como o marcador é
convertido para a entrada dela, o canal de fundo, a resolução e como a rede funciona como camada diferenciável sem ser
treinada.

## 7.1 O que é o ScribblePrompt

O ScribblePrompt é uma ferramenta de segmentação interativa para imagens biomédicas: o usuário desenha rabiscos, clica ou
desenha caixas, e a rede devolve a segmentação. Ela foi feita para segmentar estruturas e tipos de imagem que não viu no
treino (Wong et al., 2024). Os pontos relevantes para este trabalho:

- **Dados de treino:** 65 de uma coleção de 77 conjuntos biomédicos abertos (mais de 54 mil exames, 16 tipos de imagem),
  entre eles dois de núcleos: o BBBC038 (*Data Science Bowl* de 2018) e o PanNuke, de histologia. O MoNuSeg não está na lista
  (seções 3.3 e 4, tabela de conjuntos no apêndice). Hipótese: o PanNuke também vem do TCGA e pode ter tecido em comum com o
  MoNuSeg.
- **Treino interativo simulado:** cada exemplo passa por cinco passos de interação simulada, com rabiscos, cliques e caixas
  gerados a partir do rótulo e correções nas regiões erradas da predição anterior (seções 3.1, 3.2 e 4).
- **Arquitetura:** uma rede convolucional de 8 camadas em forma de U, com 192 filtros por camada, ativação PReLU e sem
  normalização em lote (seção 3.4). Na implementação do pacote (commit `182c449`), a rede tem 5 canais de entrada, 4 níveis de
  192 filtros, 20 convoluções, 9 ativações PReLU, nenhuma camada de normalização em lote ou de *dropout* e 3.991.882 parâmetros
  (contados no pacote instalado); as "8 camadas" do artigo não correspondem diretamente às 20 convoluções do código.
- **Perda de treino:** combinação de Dice suave e *focal loss* (seção 3.4).
- **Resolução:** as imagens foram reduzidas para 128 × 128 no treino, para encurtar o desenvolvimento; os autores afirmam que o
  método não depende de uma resolução específica (apêndice, *Image Resolution*).

O pacote também traz o ScribblePrompt-SAM, baseado no SAM (Kirillov et al., 2023). Ele não é usado aqui porque transforma cada pixel rabiscado num
clique, dado como uma lista de coordenadas, e essa conversão não é diferenciável em relação ao marcador (Wong et al., 2024,
seção 3.4).

## 7.2 A entrada da rede

A rede recebe 5 canais, montados pela função `prepare_inputs` do pacote (em `scribbleprompt/models/unet.py`):

| Canal | O que a rede espera | O que este trabalho entrega |
|---|---|---|
| 0, imagem | tons de cinza em $[0,1]$ | $0{,}299R + 0{,}587G + 0{,}114B$, dividido por 255 |
| 1, caixa | 1 dentro da caixa, 0 fora | zeros |
| 2, positivo | rabiscos e cliques sobre o objeto | o marcador convertido (seção 7.3) |
| 3, negativo | rabiscos e cliques sobre o fundo | zeros, ou o canal de fundo do Cellpose (seção 7.4) |
| 4, predição anterior | logits da interação anterior | zeros, como numa primeira interação |

**A imagem em tons de cinza.** A conversão de RGB usa a luma da Recomendação ITU-R BT.601, os pesos $0{,}299$, $0{,}587$ e
$0{,}114$, a mesma do `Image.convert('L')` do PIL usado no notebook `notebooks/prompt_generator.ipynb` e na demo
(`demos/app.py`) do repositório do ScribblePrompt (commit `182c449`). O artigo do ScribblePrompt só diz que as
intensidades são levadas a $[0,1]$. Existem outras convenções, como a luma da BT.709 ($0{,}2125$, $0{,}7154$, $0{,}0721$), usada
pelo `rgb2gray` do scikit-image; a escolha da BT.601 é deste trabalho, para seguir o código oficial. A normalização divide por 255,
como a demo; o README do ScribblePrompt recomenda, "para melhores resultados", normalizar cada imagem por min-max (o pixel mais
escuro vira 0 e o mais claro, 1), e o notebook divide pelo máximo. Nas 37 imagens de treino, os blocos de 256 px vão, em mediana,
de 0,074 a 0,988 em tons de cinza: o min-max esticaria o contraste em cerca de 10% no bloco típico e em até 74% no pior. O efeito
dessa diferença não foi medido (capítulo 13).

Cliques entram como máscaras binárias e rabiscos como máscaras com valores em $[0,1]$ (Wong et al., 2024, apêndice B.2). A
saída é um mapa de logits, que o wrapper do projeto amplia de volta ao tamanho da entrada e passa por uma sigmoide
([scribble_prompting_network.py](../src/models/networks/final_segmentation/scribble_prompting_network.py), `forward`).

## 7.3 Do marcador ao canal positivo

O marcador da MarkerUNet tem um canal, com valores em $(0,1)$ em todos os pixels: a sigmoide nunca dá exatamente 0. O
ScribblePrompt, por sua vez, foi treinado com interações esparsas, em que quase toda a imagem vale 0 nos canais de
interação. Entregar o marcador como está seria uma entrada fora da distribuição de treino da rede.

O efeito foi medido com marcadores tirados do ground truth: um fundo constante de apenas $10^{-3}$ no canal positivo já faz o
ScribblePrompt segmentar a mais (área prevista de 1,3 a 2,5 vezes a do GT), e a partir de $3 \times 10^{-3}$ ele marca a imagem
quase inteira (medido nas imagens de treino, em 256²).

Por isso o marcador $m$ passa por um corte antes de virar o canal positivo (modo `positive`):

$$
\text{positivo} = \frac{\max(m - \tau,\ 0)}{1 - \tau}, \qquad \tau = 0{,}5
$$

Abaixo de $\tau$ o canal positivo é exatamente zero; acima, cresce linearmente até 1. Os experimentos atuais usam esse modo,
sem nenhum canal negativo derivado do marcador. Na configuração final, o marcador passa antes pelo fechamento morfológico
(capítulo 4, seção 4.2); como o fechamento comuta com o corte, a ordem das duas operações não muda o resultado.

**Consequência para o gradiente.** Onde o marcador fica abaixo de $\tau$, o canal positivo é zero e a derivada dele em relação
ao marcador também é zero. Um pixel que a rede de marcadores deixou abaixo do corte não recebe nenhum sinal da perda de
segmentação para subir. Esse ponto entra na análise dos resultados (capítulo 11).

**Outros modos implementados.** O wrapper também oferece dois modos que derivam um canal negativo do próprio marcador, o
complemento dele ([scribble_prompting_network.py](../src/models/networks/final_segmentation/scribble_prompting_network.py),
`_expand_scribble_channels`):

- `sharpened`: positivo $\sigma(T(m - 0{,}5))$ e negativo $\sigma(T(0{,}5 - m))$, com $T = 10$. É o padrão da classe;
- `dense_soft`: positivo $m$ e negativo $1 - m$.

Nesses modos, todo pixel com marcador baixo é informado à rede como fundo, inclusive o interior de um núcleo que o marcador
não cobriu: com $m = 0$, o canal negativo vale 0,993. Isso contradiz a ideia de um marcador pequeno que a camada expande até
o núcleo inteiro, e é por isso que os experimentos atuais não usam esses modos (capítulo 12).

## 7.4 O canal de fundo

No modo `positive`, a rede não recebe nenhuma indicação de fundo, e cabe a ela decidir onde cada núcleo termina. Os oráculos
mostram que essa é a principal fraqueza da camada: com marcadores pequenos e sem fundo, ela erra a extensão dos núcleos
(capítulo 10).

Como opção, um canal de fundo fixo é tirado da segmentação do Cellpose e entregue no canal negativo
([cellpose_negative](../src/data/load/preprocessed_dataset.py)): ele vale 1 nos pixels a mais de $r$ pixels de qualquer
núcleo do Cellpose e 0 no resto, ou seja, dentro dos núcleos e numa faixa de $r$ pixels em volta deles, onde a rede decide
sozinha onde fica a borda. A faixa existe porque a borda do Cellpose não é exata: um canal de fundo encostado na máscara cortaria
a borda real dos núcleos que o Cellpose desenhou pequenos.

**A largura da faixa.** Os modelos do `recortes_negativo` foram treinados com $r = 3$, valor escolhido sem medição (cerca de 1/7
do diâmetro de um núcleo em 40×). Outras larguras foram testadas com esses modelos, sem retreinar:

| Faixa $r$ | Dice | Precisão | Revocação | Massa |
|---|---|---|---|---|
| 1 px | 0,8370 | 0,867 | 0,812 | 0,94 |
| 2 px | **0,8394** | 0,837 | 0,845 | 1,01 |
| 3 px (como foi treinado) | 0,8350 | 0,812 | 0,864 | 1,07 |
| 5 px | 0,8273 | 0,797 | 0,864 | 1,09 |
| Cellpose | 0,8450 | 0,867 | 0,826 | 0,96 |

Quanto mais estreita a faixa, mais a saída se parece com a máscara do Cellpose: com 1 px, precisão e revocação ficam quase
iguais às dele, e no limite de 0 px a saída tende a seguir e encolher as máscaras do Cellpose (leitura dos números, sem medição
com 0 px; o canal de fundo é uma entrada da rede, não uma restrição rígida aplicada à saída). Parte do ganho de
uma faixa estreita vem, portanto, de seguir mais o Cellpose, o que pesa no argumento do trabalho. A configuração final usa
$r = 2$, também no treino (capítulo 4, seção 4.5). Retreinado com 2 px, o ganho visto sem retreinar diminuiu (capítulo 11).

**Fundo entre núcleos vizinhos.** Uma variação marcou também como fundo a fronteira entre dois núcleos vizinhos do Cellpose, os
pixels que têm, num disco de 1 ou 2 px, dois rótulos de núcleo diferentes, para ajudar a separar núcleos que se tocam. Piorou em
todas as imagens (0,8323 com 1 px e 0,8287 com 2 px, contra 0,8350): no GT binário, núcleos que se tocam formam uma região só, então
separá-los custa revocação.

**O custo do canal de fundo.** O canal herda os erros do Cellpose. Medido nas 37 imagens de treino com $r = 2$: 69% da imagem
é marcada como fundo, e 9,3% dos pixels de núcleo do GT caem sob esse fundo, ou seja, a rede recebe a indicação de fundo onde há
núcleo. Cerca de 40% desses pixels estão em núcleos que o Cellpose não encontrou: 1.372 das 19.326 regiões do GT (7,1%) não têm
nenhum pixel da máscara do Cellpose. No oráculo, o mesmo efeito aparece com o GT inteiro como marcador positivo: o canal de fundo
do Cellpose baixa o Dice de 0,915 para 0,878 (capítulo 10).

**O peso do canal no resultado.** Na imagem inteira, o canal de fundo subiu o Dice em 0,033 (34 de 37 imagens), e o marcador
aprendido virou um campo quase uniforme, perto de 0,5: ali, o canal fazia a maior parte do trabalho. Com recortes, ele acrescenta
só 0,004 (24 de 37 imagens; os recortes sem canal já chegam a 0,831), e o marcador da configuração final separa os núcleos do
fundo (média de 0,511 dentro dos núcleos e 0,380 fora; 89% dos núcleos com um único componente depois do fechamento) (capítulo 11).

**Comparação com a tese.** Esse canal é um verdadeiro marcador de fundo, mas diferente dos da tese: ele não é aprendido, não
passa pela MarkerUNet, não recebe gradiente e é denso. Ele só depende da segmentação inicial. Na tese, o marcador de fundo usado no
treino e na maior parte da avaliação são quatro cliques perto dos cantos da imagem (Fonseca, 2026, capítulo 6). Como alternativa, a
tese propõe um marcador de fundo aprendido: o complemento da segmentação intermediária é passado pela mesma rede de marcadores,
que devolve marcadores de fundo com as mesmas propriedades dos de objeto (Fonseca, 2026, seção 5.4.3). Aqui, o complemento da
segmentação do Cellpose, com a faixa livre, entra direto no ScribblePrompt, sem passar pela rede de marcadores. A escolha de usar o
fundo do Cellpose é deste trabalho, motivada pelo oráculo (capítulo 10).

## 7.5 Resolução

A rede trabalha em 128 × 128 por padrão, e o tamanho de entrada é configurável, desde que seja múltiplo de 16 (exigência da
arquitetura). A redução da imagem e dos canais para esse tamanho é feita pelo próprio pacote, por interpolação bilinear sem
*antialias*, e a saída é ampliada por interpolação bilinear.

- **Modo imagem inteira:** 1000² reduzida para 256². O núcleo mediano fica com cerca de 5 px de diâmetro.
- **Modo por recortes:** recortes de 256² reduzidos para 128². O núcleo mediano fica com cerca de 10 px.

**O teto imposto pela resolução.** Para saber quanto a redução sozinha limita o resultado, o próprio ground truth foi
reduzido e ampliado de volta, e o Dice foi calculado contra o original: 0,950 em 256² e 0,875 em 128², com redução bilinear
sem *antialias* como a do pacote (0,976 e 0,921 com *antialias*). Os dois tetos ficam acima do Cellpose. A resolução, sozinha,
não impede o método de superar a linha de base. Esses números foram medidos nas 14 imagens de teste com o GT de uma
rasterização anterior à descrita na seção 3.3, que deixava as regiões cerca de 10% maiores.

O *antialias* melhora o teto da redução do GT, mas piora o resultado do ScribblePrompt nos oráculos, provavelmente porque a
rede foi treinada com a redução sem *antialias* (hipótese). Por isso a redução do pacote foi mantida.

## 7.6 Uma camada congelada que deixa passar o gradiente

O wrapper [ScribblePromptingNetwork](../src/models/networks/final_segmentation/scribble_prompting_network.py) faz três coisas
para que a rede funcione como camada:

1. **Congela os pesos** (`requires_grad_(False)`) e mantém a rede sempre em modo de avaliação. Como ela não tem normalização
   em lote nem *dropout*, o modo não muda a saída.
2. **Chama a rede diretamente.** O método de predição do pacote roda sob `torch.no_grad()`, que cortaria o gradiente. O
   wrapper monta a entrada com as funções do pacote e chama a U-Net interna, de modo que o PyTorch calcula a derivada da
   saída em relação aos canais de entrada.
3. **Desliga o gradiente da imagem.** A imagem é dado de entrada; só o marcador é variável.

O caminho do gradiente fica:

$$
\frac{\partial L}{\partial \theta} = \frac{\partial L}{\partial \hat{y}} \cdot
\frac{\partial \hat{y}}{\partial \text{positivo}} \cdot \frac{\partial \text{positivo}}{\partial m} \cdot
\frac{\partial m}{\partial \theta}
$$

em que $\hat{y}$ é a segmentação, $m$ o marcador e $\theta$ os pesos da MarkerUNet. O segundo fator vem da rede congelada,
calculado por diferenciação automática; o terceiro é o corte da seção 7.3 (com o fechamento, ele inclui também o máximo e o
mínimo do fechamento, que passam o gradiente ao pixel que vence em cada vizinhança). Na tese, o fator equivalente vem da derivada
explícita do FMBS, construída a partir do "elemento mais próximo" de cada pixel na hierarquia (Fonseca, 2026, seção 5.2).

**Uma consequência.** A rede de marcadores aprende o que faz o ScribblePrompt acertar, não necessariamente um marcador que um
humano desenharia. Nada impede que ela aprenda padrões que funcionam para a rede congelada sem parecerem marcadores. As
regularizações da tese são o mecanismo que puxaria o marcador para formas mais simples (capítulo 8).

## 7.7 Outras variações testadas sem retreinar

Com os modelos dos *folds* gravados, algumas mudanças na entrada do ScribblePrompt foram testadas sem retreinar, cada imagem
prevista pelo modelo do *fold* em que ficou de fora (modelos do `recortes_negativo`, Dice de base 0,8350):

| Variação | Dice | O que mostra |
|---|---|---|
| corte $\tau = 0{,}3$ / $0{,}4$ / $0{,}6$ | 0,7766 / 0,8228 / 0,8340 | com $\tau$ menor, valores fracos do marcador viram rabisco e a saída incha (massa 1,37 com 0,3); 0,5 fica |
| entrada do ScribblePrompt em 160² / 192² | 0,8310 / 0,8336 | entrada maior também incha a saída, o mesmo efeito de resolução dos oráculos (capítulo 10) |
| 2 / 3 passadas, com a predição anterior no canal 4 | 0,8330 / 0,8314 | repetir a rede só com a própria saída alarga a segmentação; ver abaixo |

**Passadas sucessivas.** O ScribblePrompt aceita a predição anterior como quinta entrada, e o wrapper tem a opção de rodá-lo duas
ou mais vezes, realimentando os logits ([scribble_prompting_network.py](../src/models/networks/final_segmentation/scribble_prompting_network.py),
`n_interactions`; o gradiente atravessa todas as passadas). Piorou. No treino da rede, cada passada seguinte recebe a predição
anterior **e** correções novas tiradas da região de erro (Wong et al., 2024, seção 3.2); repetir a rede só com a própria saída
está fora dessa distribuição. O modelo da MarkerUNet foi treinado com uma passada; treinar com várias poderia mudar o resultado
(hipótese não testada).

## 7.8 Checkpoint

O modelo usado é o ScribblePrompt-UNet v1, baixado do endereço publicado pelos autores. O download confere o SHA-256 do
arquivo (`43f57ee8...c1acbe`) e grava primeiro num arquivo temporário, que só é renomeado se o hash bater
([scribble_prompting_network.py](../src/models/networks/final_segmentation/scribble_prompting_network.py),
`download_checkpoint`); um arquivo que já existe também é conferido antes de ser usado. Os notebooks sempre obtêm o caminho por
esse método; um caminho passado direto ao construtor não é conferido. A conferência importa porque o arquivo é aberto com
`torch.load`, que usa *pickle* e, sem restrição, executaria código embutido num arquivo adulterado. O pacote não passa o
argumento `weights_only`, mas desde a versão 2.6 do PyTorch o padrão é `weights_only=True`, que só lê tensores; os experimentos
rodaram com o PyTorch 2.11 (registro do experimento final), então tinham as duas proteções. O `requirements.txt` exige apenas
`torch>=2.1.0`, e numa versão anterior à 2.6 sobra só o SHA-256.

## Referências

- Fonseca, G. B. da (2026). *Hierarchy-Based Fuzzy Segmentation and Marker Learning*. Tese de doutorado, PUC Minas e
  Université Gustave Eiffel.
- ITU-R (Recomendação BT.601). *Studio encoding parameters of digital television for standard 4:3 and wide-screen 16:9 aspect
  ratios*. União Internacional de Telecomunicações. Os pesos da luma seguem a documentação do `Image.convert` do PIL, que cita
  a "ITU-R 601-2 luma transform".
- Kirillov, A. et al. (2023). Segment anything. *ICCV*. arXiv:2304.02643.
- Wong, H. E.; Rakic, M.; Guttag, J.; Dalca, A. V. (2024). ScribblePrompt: fast and flexible interactive segmentation for
  any biomedical image. arXiv:2312.07381v3. Repositório oficial: <https://github.com/halleewong/ScribblePrompt>, commit
  `182c449` (README, linha 126; `notebooks/prompt_generator.ipynb`; `demos/app.py`, linhas 266 e 476).
