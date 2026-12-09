# Roteiro de fala: apresentação de 5 minutos (4 slides)

Cerca de 75 segundos por slide, num ritmo de ~140 palavras por minuto. Os números falados são os mesmos dos slides (`slides/main.tex`, que os copiou de `article/main.tex` e `article/tables/`). Onde o roteiro diz *[apontar]*, mostre o elemento no slide em vez de ler o número.

---

## Slide 1: problema e pergunta (≈ 75 s)

> Bom dia. Meu trabalho é o TerraFM-Temporal, sobre a fiscalização da restauração florestal em Extrema, Minas Gerais.
>
> Extrema tem o Conservador das Águas, um programa de pagamento por serviços ambientais: o produtor rural recebe para restaurar a APP do imóvel, como a mata ciliar e as nascentes. Só que, para pagar, alguém precisa verificar, imóvel a imóvel, se aquela área virou floresta de fato. Hoje isso é feito olhando imagens à mão. Um estudo de 2019 fez isso para 83 imóveis do programa e 83 de controle: funciona, mas é caro e difícil de repetir todo ano.
>
> Os modelos de fundação para satélite poderiam automatizar isso. Eu usei o TerraFM, publicado na ICLR 2026. O problema é que ele olha **uma data por vez**: é uma foto *[apontar o quadrado único]*. E a regeneração não é uma foto: é um filme, um pasto que vira floresta ao longo de anos *[apontar a sequência]*.
>
> Daí a minha pergunta: se eu colocar uma cabeça temporal sobre o TerraFM congelado, ela mapeia a floresta ano a ano melhor do que o próprio TerraFM aplicado data a data?

## Slide 2: método (≈ 80 s)

> O método tem cinco passos *[percorrer os números]*.
>
> Um: as imagens são do Sentinel-2, do Brazil Data Cube do INPE, com uma composição a cada 16 dias, de 2017 a 2025.
>
> Dois: cada data passa pelo TerraFM, que fica **congelado**, em azul. Ele transforma cada recorte numa grade de 14 por 14 *tokens*.
>
> Três: é aqui que entra a minha contribuição, em laranja. Uma cabeça Mamba lê a série de cada *token* ao longo do tempo. Ela recebe o dia real em que a imagem foi tirada e pula as datas cobertas por nuvem.
>
> Quatro: um decodificador volta da resolução de 160 metros do *token* para 10 metros, porque uma faixa de APP tem só algumas dezenas de metros.
>
> Cinco: sai um mapa de floresta por ano, e dele tiro o ano de início da regeneração e a porcentagem de floresta da APP.
>
> O rótulo é o MapBiomas. Treinei em Extrema e testei na sub-bacia das Posses, que o modelo nunca viu.
>
> E a comparação principal é com o B3 *[apontar o esquema à direita]*: os mesmos *tokens* e o mesmo decodificador, só que, no meio, uma média do ano em vez do Mamba. Assim, qualquer diferença vem da modelagem temporal.

## Slide 3: resultado (≈ 75 s)

> E o resultado é este *[apontar o gráfico]*: o modelo proposto, em laranja, e o B3, em azul. As barras pretas são o desvio entre três sementes de treino.
>
> Repare que o eixo começa em 0,78, então a diferença parece maior do que é. Nas duas métricas, acurácia balanceada e F1 da floresta, a distância entre P e B3 é menor que a soma dos desvios. Ou seja, **eles empatam**, e a minha hipótese, de que o temporal melhora o mapa, **não se confirmou**.
>
> À direita, o mapa de 2025 previsto pelo modelo ao lado do MapBiomas *[apontar]*.
>
> Duas ressalvas importantes. Primeiro *[apontar o quadro vermelho]*: o teste também usa o MapBiomas como rótulo. Então eu meço o quanto o modelo concorda com o MapBiomas numa área nova, não a acurácia em campo. Para ter uma medida independente, uma amostra de pontos de referência foi interpretada nas imagens do Google Earth, com apoio de IA e com a minha revisão: em 25 pontos com rótulo, P e B3 também empatam, e o próprio MapBiomas fica no mesmo nível do modelo. É uma amostra pequena, então não tiro conclusão. Segundo *[apontar a nota cinza]*: as outras baselines rodaram com uma semente só, então não tiro conclusão delas, nem para cima nem para baixo.

## Slide 4: aplicação e limitações (≈ 70 s)

> Por fim, a aplicação: um indicador por imóvel do CAR *[apontar o mapa]*. Para cada imóvel, calculo a fração da APP que o modelo prevê como floresta em 2025. Se essa fração fica abaixo de 70%, sai um alerta, com o contorno vermelho.
>
> Por que quase tudo está vermelho? Porque o próprio MapBiomas dá alerta em 63 dos 68 imóveis avaliados: em 2025, a maioria das APPs das Posses ainda tinha menos de 70% de floresta. E também aqui P e B3 não se separam.
>
> As limitações *[apontar o quadro]*: a avaliação é circular; só 25 pontos de referência têm rótulo, interpretados por imagem e não em campo, e nenhum dos pontos completos tem início de regeneração, então ainda não medi se o ano de início está certo; e só usei Sentinel-2, porque o BDC não tem radar. Os próximos passos são ampliar esses pontos, de preferência com verificação em campo, rodar mais sementes e trazer o Sentinel-1 de outra fonte.
>
> Em resumo *[apontar a mensagem final]*: o pipeline funciona do satélite até o imóvel do CAR, mas o ganho da modelagem temporal ainda não foi demonstrado. Obrigado.

---

## Perguntas prováveis (respostas curtas)

- **"Por que o B2 tem número maior?"** Ele rodou com uma semente só. Sem a variação entre sementes, não sei se a diferença é real; por isso não afirmo nada sobre ele.
- **"Por que não houve ganho do temporal?"** Não testei a causa. Uma explicação possível é que P e B3 recebem os mesmos 14 atributos anuais a 10 m no decodificador, o que pode reduzir o peso da cabeça temporal.
- **"Por que não Sentinel-1, se o TerraFM é multissensor?"** O Brazil Data Cube não oferece Sentinel-1, e o código público do TerraFM não traz a fusão S1/S2.
- **"Então o modelo serve para fiscalizar?"** Ainda não dá para dizer: as métricas por pixel medem a concordância com o MapBiomas, e a amostra de pontos de referência (25 pontos com rótulo, interpretados por imagem) é pequena demais. Para fiscalizar, é preciso ampliar essa amostra, de preferência com campo.
- **"Os pontos de referência mudam a ordem dos modelos?"** Nos pontos, B1 e B2 têm valores mais altos, mas rodaram com uma semente só; com 25 pontos e o desvio entre sementes de P chegando a 0,0826 no F1, a diferença não permite concluir nada.
