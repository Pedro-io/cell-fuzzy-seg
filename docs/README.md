# Documentação do cell-fuzzy-seg

O `cell-fuzzy-seg` aprende a propor **marcadores difusos** (mapas com valores em $[0,1]$ que indicam onde estão os objetos)
para segmentar núcleos celulares em imagens histológicas coradas com H&E, no conjunto de dados MoNuSeg. Uma rede de
marcadores, a MarkerUNet, recebe a imagem e a segmentação inicial de um segmentador generalista, o Cellpose-SAM, e propõe um
marcador. O marcador passa por um fechamento morfológico e é entregue a uma rede de segmentação interativa pré-treinada e
congelada, o ScribblePrompt-UNet, que devolve a segmentação final. Como todo o caminho é diferenciável, a rede de marcadores é
treinada de ponta a ponta só pelo efeito do marcador na segmentação, sem nunca ver um "marcador correto". O método produz duas
saídas: a segmentação, comparada com a do próprio Cellpose, e o marcador, avaliado pela facilidade de edição por uma pessoa.

Esta documentação explica o projeto do começo ao fim: o domínio, o problema, os dados, o método, as redes, as perdas, o
treinamento, a avaliação, os resultados e as decisões de projeto.

## Por onde começar

- **Quem chega do zero:** leia os capítulos 1 e 2 (o domínio e a pergunta do trabalho), depois o capítulo 4, que mostra o
  método inteiro em blocos, e o capítulo 11, com os resultados. Os capítulos 5 a 10 detalham cada parte e podem ser lidos
  conforme a necessidade.
- **Quem quer entender um resultado:** o capítulo 9 descreve o protocolo de avaliação, o capítulo 11 traz os números e o
  capítulo 12 reúne as decisões de projeto e os motivos de cada uma.
- **Quem só quer rodar o código:** vá direto ao [apêndice A](a-implementacao.md), que descreve a organização do código, os
  notebooks e o ambiente.

## Sumário

| Capítulo | Arquivo |
|---|---|
| 1. Domínio: núcleos em imagens histológicas | [01-dominio.md](01-dominio.md) |
| 2. O problema e a pergunta do trabalho | [02-problema.md](02-problema.md) |
| 3. Dados | [03-dados.md](03-dados.md) |
| 4. Visão geral do método | [04-metodo.md](04-metodo.md) |
| 5. Segmentação inicial: Cellpose-SAM | [05-cellpose.md](05-cellpose.md) |
| 6. Rede de marcadores: MarkerUNet | [06-markerunet.md](06-markerunet.md) |
| 7. Camada de segmentação: ScribblePrompt | [07-scribbleprompt.md](07-scribbleprompt.md) |
| 8. Funções de perda | [08-perdas.md](08-perdas.md) |
| 9. Treinamento e protocolo de avaliação | [09-treinamento-e-avaliacao.md](09-treinamento-e-avaliacao.md) |
| 10. Oráculos | [10-oraculos.md](10-oraculos.md) |
| 11. Experimentos e resultados | [11-resultados.md](11-resultados.md) |
| 12. Decisões de projeto | [12-decisoes.md](12-decisoes.md) |
| 13. Limitações e trabalhos futuros | [13-limitacoes-e-futuro.md](13-limitacoes-e-futuro.md) |
| Apêndice A. Implementação | [a-implementacao.md](a-implementacao.md) |
| Referências (lista central) | [referencias.md](referencias.md) |

## Convenções

Cada afirmação traz a sua fonte no próprio texto:

- **código:** link para o arquivo e, quando útil, a linha;
- **medida:** o que foi medido e sobre quais arquivos;
- **literatura:** autor e ano entre parênteses, com a referência completa no fim do capítulo e na
  [lista central](referencias.md).

O que não foi verificado começa com **Hipótese:**. Nada escrito sem essa palavra deve ser lido como suposição. A marca
**[referência a reunir]** indica uma afirmação que ainda precisa de uma referência bibliográfica.

Cada capítulo termina com a lista das suas **Referências**.

## Outros recursos

- [resultados/](resultados/): os resultados versionados de cada experimento: a configuração usada, as métricas por imagem em
  CSV, os resumos e as figuras.
- [figuras/](figuras/): as figuras usadas nos capítulos.
- [../notebooks/README.md](../notebooks/README.md): os notebooks de pré-processamento, de experimentos e de exploração.
- [../data_source/README.md](../data_source/README.md): a origem do MoNuSeg, a licença dos dados e as citações exigidas.
