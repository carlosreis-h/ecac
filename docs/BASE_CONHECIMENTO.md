# Base de conhecimento — ECAC / Music Emotion Recognition

**Fonte:** `project_brief_v2.pdf` (14 páginas, lido integralmente) + 14 decks de aulas
(`material_textos/Lecture_0..13.txt`, lidos integralmente) + inspeção do dataset.
**Regra deste documento:** só entra o que o projeto **usa**. Nada de teoria decorativa.
**Hierarquia:** o brief manda; as aulas dizem *como* cumprir. Quando divergem, ganha o brief.

---

## 1. O projeto em 20 linhas

| item | facto |
|---|---|
| Tarefa | Classificação estática de emoção musical (MER): **1 label por música** |
| Classes | 4 quadrantes de Russell: Q1 (arousal↑, valence↑), Q2 (arousal↑, valence↓), Q3 (arousal↓, valence↓), Q4 (arousal↓, valence↑) |
| Classificador | **kNN fixo**. A partir da secção 7 é instrumento, não objeto de estudo |
| Entrada | áudio + letra + capa + metadados |
| Alvo | `Quadrant`; `Arousal`/`Valence` (0–1) são o alvo contínuo, **nunca features** |
| Dados | MERGE Bimodal Complete, versão danificada de propósito, + capas |
| Teste | `test_songs.csv` → **409 músicas**, 31 % |
| Treino disponível | **914 músicas** (1323 − 409) |
| Métrica principal | **macro F1**, média ± dispersão sobre folds; accuracy ao lado |
| Entrega | 5 dez 2026, 23:59, Inforestudante; grupos de 3 |
| Relatório | ≤ 12 páginas **ou** notebooks com respostas em Markdown sob o número da pergunta |
| Nota | Projeto vale 5/20; defesa individual multiplica |
| Critérios de nota | 20 % preparação de dados · 20 % features/seleção · 20 % protocolo · 20 % interpretação · 10 % deployment · 10 % relatório/código |
| Frase decisiva | "As notas ganham-se pelo raciocínio, não pela accuracy." |

### Datas
- 1.º mini-teste: 23 out (feito) · 2.º mini-teste: **13 nov** (versão 2 corrigiu a data)
- **Entrega: sábado, 5 dez 2026, 23:59**
- Checkpoints: 2 calendários (semanas de 19 out / 2 nov / 16 nov **ou** 26 out / 9 nov / 23 nov)
- Defesas: últimas duas PL do semestre · Mini-teste 3: época de exames

---

## 2. Dados — factos verificados

```
dados/MERGE_ECAC/
├── merge_ecac/     ← tudo o trabalho é feito AQUI
│   ├── metadata.csv      1348 linhas × 27 colunas
│   ├── av_values.csv     1323 linhas (Audio_Song, Lyric_Song, Arousal, Valence)
│   ├── test_songs.csv     409 linhas (Audio_Song, Quadrant)
│   └── DATA_DICTIONARY.md
├── merge_original/  metadata.csv, av_values.csv  (apenas para a condição "ceiling" de 13)
├── truth/           truth_cells.csv, truth_rows.csv, generation_report.json, truth_readme.md
├── IMBALANCE.md
└── (media em dataset/dataset/: audio/, lyrics/, album_covers/ — não alterados)

projeto/dataset/dataset/{audio,lyrics,album_covers}/Q1..Q4   ← ficheiros reais
```

### Distribuição de classes (de `IMBALANCE.md`)
| quadrante | publicado | aqui | fração |
|---|---|---|---|
| Q1 | 525 | 525 | 1.00 |
| Q2 | 673 | 168 | **0.25** |
| Q3 | 500 | 500 | 1.00 |
| Q4 | 518 | 130 | **0.25** |

- Total: **1323** · razão maior/menor: **4.04:1** · maioria Q1 = **39.7 %**

### Números verificados no ficheiro (contam-se no código, não se copiam)
| conjunto | linhas | Q1 | Q2 | Q3 | Q4 |
|---|---|---|---|---|---|
| `metadata.csv` | **1348** | 536 | 169 | 512 | 131 |
| `av_values.csv` | **1323** | — | — | — | — |
| `test_songs.csv` | **409** | 159 | 56 | 153 | **41** |
| treino (metadata − teste) | 932 | 377 | 113 | 359 | 90 |
| **treino após join com av_values** | **914** | — | — | — | — |

- **1348 − 1323 = 25 linhas** de metadados sem valores de valência/arousal → o join define a
  tabela de trabalho. **Coincidência importante: são as mesmas 25 linhas exatamente
  duplicadas** (`metadata.duplicated().sum() = 25`; `Audio_Song.nunique() = 1323`). O join
  resolve o duplicado, mas o duplicado tem de ser identificado e justificado na mesma (4.1.1).
  É o primeiro custo a registar em 4.6.2.
- **914 = 1323 − 409**, que é o número que o brief usa em 7.1 e 14.2.
- A classe menor no teste tem **41** músicas (Q4) — é o número de 14.7.
- **104 artistas** aparecem nos dois lados da fronteira de teste → é o material bruto de 3.5 e 8.3.
- **835** artistas no total; 655 só no treino.
- Q2 e Q4 são **igualmente raras** mas **não se comportam igual**: uma está bem separada, a outra sobrepõe-se a um vizinho. É o ponto de 13.2.
- A subamostragem foi aleatória e **não estratificada por artista** → a estrutura de grupos sobrevive intacta.
- `merge_original/metadata.csv` tem a tabela completa (2216) → base do **ceiling** da secção 13.
- Com teste a 15 %, a classe mais pequena dá ~20 exemplos → qualquer número por classe precisa de intervalo.

### As 27 colunas de `metadata.csv`
```
Audio_Song, Lyric_Song, Quadrant, AllMusic Id, AllMusic Extraction Date,
Artist, Title, Relevance, Year, LowestYear, Duration,
Moods, MoodsAll, MoodsAllWeights, Genres, GenreWeights,
Themes, ThemeWeights, Styles, StyleWeights,
AppearancesTrackIDs, AppearancesAlbumIDs, Sample, SampleURL,
ActualYear, num_Genres, num_MoodsAll
```

### O que cada coluna é (para 2.1 — medida / identificador / administrativo)
| classe | colunas |
|---|---|
| **Alvo** | `Quadrant` (+ `Arousal`, `Valence` em av_values) |
| **Identificadores** | `Audio_Song`, `Lyric_Song`, `AllMusic Id` |
| **Administrativo / recolha** | `AllMusic Extraction Date`, `Sample`, `SampleURL`, `Relevance` |
| **Medidas de catálogo (leakage)** | `Moods`, `MoodsAll`, `MoodsAllWeights`, `num_MoodsAll` |
| **Medidas de catálogo (target-adjacent)** | `Genres`, `GenreWeights`, `Themes`, `ThemeWeights`, `Styles`, `StyleWeights`, `num_Genres` |
| **Medidas da música** | `Duration`, `Year`, `LowestYear`, `ActualYear` |
| **Grupo** | `Artist` (chave de grupo, **não** feature) |
| **Texto** | `Title` |
| **Evidência de duplicados** | `AppearancesTrackIDs`, `AppearancesAlbumIDs` |

### Como a label foi construída (decisivo para 2.3 e 3.3)
Tags de emoção da **AllMusic** → mapeadas em valência/arousal com as normas de
**Warriner et al. (13 915 lemmas)** → posições ambíguas descartadas → validação manual
por 8 pessoas, áudio e letras em separado.

**Consequência direta:** qualquer coluna que contenha as tags AllMusic de emoção **é a
label noutra forma**. `Moods`, `MoodsAll`, `MoodsAllWeights` são leakage por construção,
não por correlação.

### Referência externa (não é target)
Melhor resultado publicado no bimodal complete: **F1 = 81.74 %** com rede neuronal,
partição 70-15-15. É **referência, não objetivo**: dados, partição e classificador aqui são outros.

---

## 3. As regras que anulam secções (violação = secção a zero)

1. **Teste trancado.** Nada é ajustado nas 409: nem scaler, nem imputer, nem vocabulário,
   nem seleção, nem PCA/LDA, nem hiperparâmetro, nem threshold, nem SMOTE.
   "They are cleaned like the rest and then left untouched until 14."
2. **`truth/` só serve a secção 6.** Não guia a limpeza. "truth/ is not an answer sheet; it is an instrument."
3. **`Arousal`/`Valence` nunca são features.**
4. **A pasta `Q1..Q4` é a label.** Nunca entra como feature.
5. **Qualquer número do relatório é produzido pelo código entregue**, e o código corre
   de ponta a ponta num ambiente limpo, com seeds fixas.
6. **Um dataset limpo sem as medições da secção 6 não é aceite.**
7. **Exploração só no treino.** Inspecionar o teste é ajustar-lhe, mesmo sem código.
   (Verificações de qualidade podem usar todas as linhas; decisões de modelação não.)

---

## 4. Secção a secção: o que pede, o que o curso dá, como fazer

### 1. O dataset
Só se **descreve** a estrutura (já na secção 2 acima). O que interessa reter:
- `truth/` regista **cada modificação, por célula e por linha** → é o ground truth da secção 6.
- O original **tem defeitos próprios** que não estão registados em ficheiro nenhum
  → os falsos positivos da secção 6 podem ser defeitos reais do MERGE.
- A aplicação-base e os extractores pré-treinados são fornecidos durante o projeto
  (`material_v2/extractors/`, `material_v2/base_app/`).

### 2. Data understanding
| pergunta | resposta |
|---|---|
| 2.1 | Tabela da secção 2 acima (medida / identificador / administrativo). Stevens: `Duration`, `Year` = ratio/intervalar; `Relevance` = ratio; tags = nominal multi-label; `Quadrant` = nominal |
| 2.2 | **Não é 1:1.** `metadata` **1348** ≠ `av_values` **1323** (−25 sem valência/arousal) ≠ 409 teste; `Audio_Song` vs `Lyric_Song` podem divergir; capas incompletas. O que se segue: *inner join* documentado + registo do que se perde (25 linhas); nunca inventar linhas. A tabela de trabalho passa a **1323**, e o treino a **914** |
| 2.3 | Lista **datada, antes de calcular nada** → já existe em `docs/LEAKAGE_SUSPECTS.md` |

**Output obrigatório:** a lista de 2.3 datada.

### 3. EDA
| pergunta | método do curso |
|---|---|
| 3.1 | Por coluna: tipo, `missing_%`, `n_unique`, min/max, histograma. **Robusto + clássico juntos** (média vs mediana, SD vs IQR/MAD): se discordam, há skew ou contaminação |
| 3.2 | Quase vazias: `num_Genres` e `num_MoodsAll` (**99,3 %** em falta; só 12 linhas preenchidas). Quase constantes: `Sample` (1213×`1`, 9×`0`, 126 NaN → ~99 % um só valor), `AllMusic Extraction Date` (1222 `Old` / 126 `New`), `num_Genres`, `num_MoodsAll`. Mede outra coisa: `Relevance` (score da query AllMusic), `AllMusic Extraction Date` (campanha de recolha), `LowestYear`/`ActualYear` (ano de catálogo, não de lançamento) |
| 3.3 | Medida de associação **escolhida pelo tipo do par**: numérico×numérico → Spearman ρ / distance correlation; numérico×categórico → η² / Kruskal–Wallis ε²; categórico×categórico → χ², Cramér V, Goodman–Kruskal λ, Theil U. Para o alvo 4 classes: **η² / ε²** por coluna numérica, **V** por categórica |
| 3.4 | Comparar 3.3 com 2.3 → **que proporção era detetável só pela documentação** (isso é o resultado, não muda a lista) |
| 3.5 | `Artist.value_counts()`; quantas músicas de teste partilham artista com o treino → **necessário para 8**. Já medido: **104 artistas** comuns, **835** artistas no total |

**Armadilhas:**
- **Leakage é invisível ao hold-out**: a informação vazada está dos dois lados. Só se deteta **antes** de ajustar qualquer modelo.
- **Garden of forking paths**: escolher features pela associação na tabela inteira e depois validar na mesma tabela → folds contaminados.
- **Simpson's paradox**: verificar associações **dentro de subgrupos** (artista, época) antes de agir.
- **Missingness como leak**: se "a tag falta" depende do quadrante, o indicador de falta prevê o alvo.
- Correlação ≠ causa; η² e V em escalas diferentes não se comparam numericamente.

**Outputs:** tabela por coluna · lista de colunas a descartar com razão · histogramas ·
matriz de dispersão · bar chart ordenado de associação com o alvo.

### 4. Cleaning

#### 4.1 Duplicados
- **4.1.1** `df.duplicated()` exatos. **Já medido: 25 pares = 50 linhas exatamente duplicadas**
  em `metadata.csv` (`duplicated(keep=False)` = 50; `duplicated()` = 25), e são exatamente as
  **25 linhas que sobram** entre 1348 e 1323. Ou seja: o join com `av_values.csv` **também
  remove os duplicados** — é preciso dizer isto e não tratar as duas coisas como uma só.
- **4.1.2** Comparar **quatro evidências**: (a) IDs (`Audio_Song`, `Lyric_Song`, `AllMusic Id`),
  (b) `Artist` + `Title` normalizados, (c) **hash da letra**, (d) **hash/estatísticas do áudio**.
  Ver se concordam. Quem estabelece "mesma gravação"? Só a combinação.
- **4.1.3** Remix/edit/live = **mesma música, gravação diferente** → **não é duplicado**
  (é outra observação da mesma unidade de análise? decidir e justificar).
- **4.1.4** Há gravações/músicas nos dois lados da fronteira de teste? (usar
  `AppearancesTrackIDs` e as 4 evidências). Efeito: o teste é memorizado → score otimista.
  Remédio **sem mexer na partição de teste**: remover do treino. *(na verdade: remover do
  treino a cópia que colide; a partição fica intacta.)*
- **4.1.5** Artistas escritos de mais de uma forma: normalizar (case, acentos, espaços,
  "The ", "&"/"and"). Efeito no CV agrupado: o mesmo artista cai em folds diferentes →
  vazamento de grupo → score otimista.
- **4.1.6** Decidir por tipo, com justificação.

**Regras do curso:**
1. Detetar **antes** de qualquer split. 2. Produzir um **identificador de entidade** por linha.
3. **Cada entidade de um só lado** de cada split. 4. Normalizar antes de comparar.
5. Escolher a cópia **em código** (mais recente / mais completa / merge).
6. **Medições repetidas não são ruído** — são a medição do ruído (ex.: capas e áudios repetidos).

**Ferramentas:** normalização com formatos de data explícitos; `Levenshtein`;
`Jaro–Winkler`; `Jaccard`/`Dice` sobre palavras ou bigrams; **bloqueio** (blocking) +
**pesos Fellegi–Sunter**; **componentes conexas** do grafo de matches; para imagens
`perceptual hash`, para sinais correlação após alinhamento.

**Outputs:** tabela de grupos de duplicados por tipo com a evidência · lista de
gravações/músicas nos dois lados da fronteira.

#### 4.2 Missing values
- **4.2.1** Classificar o mecanismo **pelos dados, não pelo nome**:
  - **MCAR** — testável: comparar linhas com e sem falta nas outras colunas (Little 1988).
  - **MAR** — depende só do observado; **não testável** → declarar como hipótese.
  - **MNAR** — depende do valor em falta; **não testável** → declarar + análise de sensibilidade.
- **4.2.2** O método **tem de diferir por coluna**:
  deleção de coluna (quase toda vazia), deleção de linha (alvo em falta — **nunca imputar
  a label**), constante, estatística (média/mediana/moda), k-NN, regressão, iterativa
  (MICE/missForest), indicador de missing, categoria "missing".
- **4.2.3** A coluna que torna uma imputação **tentadora e errada**: uma coluna cuja
  ausência é **estrutural e informativa** (ex.: `Moods`/tags de catálogo em falta porque a
  música não está no catálogo; ou `num_MoodsAll` a 99,3 %). Imputar a mediana **apaga a
  propriedade mais informativa** da coluna. Candidata forte: `Genres`/`num_Genres`
  (a própria falta pode depender do quadrante).

**Ladder de imputação (do curso):** constante → estatística → k-NN (precisa de escala) →
regressão → iterativa (MICE; missForest).

**Regras:** sentinelas primeiro (valores frequentes no limite do domínio) · perguntar *porquê* ·
**medir o imputer** com máscara-e-recuperação (RMSE + bias) · **ajustar dentro do fold** ·
guardar a ausência (indicador ou nível "missing").

**Outputs:** mecanismo por coluna com evidência · mapa de missing ordenado.

#### 4.3 Erros
Definição: valor que **não pode ser verdade**. Encontrado por **regra**, sem estatística.
- **4.3.1** Sentinelas (`-1`, `0`, `9999`, `195?`, `??`, `not_found`), fora do domínio
  (`Duration <= 0`, `Relevance` negativo, `Arousal`/`Valence` fora de [0,1]), datas no futuro
  (`Year`/`ActualYear` > 2026), `LowestYear > ActualYear`.

  **Medido no ficheiro (usar estes números, não exemplos inventados):**
  | achado | contagem |
  |---|---|
  | `Duration` ≤ 0 (inclui **−1**, sentinela evidente) | **110** |
  | `Duration` > 3600 s (suspeita de **ms em vez de s**: máximo **505 000**) | **72** |
  | `Duration` em falta | 278 (20,6 %) |
  | `Year` com `??` (`1989-??-??`, sempre length 10) | **396** |
  | `LowestYear` com `??` **e** formato `DD/MM/YYYY` misturado | **327** |
  | `ActualYear` com `0` e `9999`, e anos futuros (até 2039) | 22,9 % em falta |
  | `AllMusic Id` = `not_found` | **4** |

  `Duration`: mediana 200 s, IQR 156–252 s. Um valor de 505 000 s = 5,8 dias → é ms.
  A regra `Duration > 3600` apanha a troca de unidades.
- **4.3.2** Impossíveis **só junto de outra coluna**: `LowestYear ≤ ActualYear`;
  `Duration` coerente com o mp3 (e com o formato: s vs ms); `num_MoodsAll` = número de itens
  de `MoodsAll`; pesos (`MoodsAllWeights`, `GenreWeights`, `ThemeWeights`, `StyleWeights`)
  com o **mesmo número** de itens que a lista correspondente — é a regra conjunta mais
  rentável deste ficheiro. Regra conjunta.

**Output:** tabela de regras + quantos valores cada uma apanhou.

#### 4.4 Outliers
Definição: valor **in vulgar, pode ser verdadeiro**.
- **4.4.1** Univariado: comparar **z-score**, **modified z-score (MAD × 1.4826, corte 3.5)**
  e **Tukey fences (1.5 e 3 IQR)**.
  - z-score tem **teto** (n=5 → |z| ≤ 1.79) e sofre **masking**; MAD tem breakdown 50 %;
    quartis 25 %; em dados gaussianos as fences ficam a ~2.7σ (apanham ligeiramente mais).
  - Variáveis com skew: **transformar primeiro** ou usar fences ajustadas.
- **4.4.2** Multivariado: **k-means** vs **DBSCAN** num espaço numérico.
  - k-means: distância ao centroide mais próximo; J = soma dos quadrados; parâmetros **k**
    (joelho de J ou **silhouette** médio máximo) e escala **robusta** (mediana/IQR).
  - DBSCAN: `eps` = **joelho da curva de distância ao k-ésimo vizinho** (k = minPts−1);
    `minPts` justificado. Ruído = outliers.
  - LOF como complemento (deteta outlier **local**: densidade dos vizinhos / própria).
  - Mahalanobis absorve a escala pela covariância.
- **4.4.3** Quem separa **um ponto isolado** de **um pequeno grupo coeso longe de tudo**:
  DBSCAN distingue (ruído vs cluster); k-means **junta** o grupo num cluster próprio e
  baixa o score desse grupo. Muda a decisão: o grupo pode ser **subpopulação real**, não erro.
- **4.4.4** O registo **in vulgar em todas as colunas**, que não viola regra nenhuma e está
  isolado: só um método **conjunto** o apanha (k-means/DBSCAN/LOF), não os univariados.
- **4.4.5** Extremos **corretos** têm de sobreviver: critério = **regra de domínio**, não
  distância; ou capping **só se** a magnitude prejudicar o modelo (winsorise), com flag.
- **4.4.6** Os quatro exemplos:
  1. erro **que é também outlier** (valor absurdo univariado),
  2. erro que **nenhum método univariado apanha** mas **uma regra sobre duas colunas** apanha,
  3. erro que **nenhuma regra apanha** e só a **distribuição conjunta** revela,
  4. **outlier que não é erro** (extremo legítimo).

**Tratamentos possíveis:** verificar→corrigir · remover (erro irrecuperável) · capar
(winsorise) · transformar (cauda de variável skewed) · flag · modelar em separado · não fazer nada.

**Regras de pipeline:** parâmetros do detetor ajustados no treino; **remover linhas antes do
split** por regra registada (uma transformação não pode mudar o número de linhas);
**nunca remover linhas de teste** — em produção chegam outliers e são pontuados.
O **score do detetor pode ser feature** (calculado dentro da pipeline).

**Avaliar detetor:** com labels → ROC AUC, AP, precision@k; sem labels → concordância entre
métodos, estabilidade sob reamostragem, inspeção do topo.

**Outputs:** nº de flags por critério e coluna · boxplot com fences e os 3 critérios marcados ·
curvas de escolha de `eps` e de `k` · k-means e DBSCAN lado a lado nas mesmas 2D ·
o registo de 4.4.4 · os 4 exemplos de 4.4.6.

### 4.5 Media
**Cobertura medida (`src/make_manifest.py`):**
| media | treino | teste |
|---|---|---|
| áudio `.mp3` | 914 / 914 | 409 / 409 |
| letra `.txt` | 914 / 914 | 409 / 409 |
| capa `.jpg` | **825 / 914** | **389 / 409** |

- **109 músicas sem capa** (89 treino + 20 teste) → **qualquer representação de capa tem de
  lidar com ausência**, e 16.5 tem de dizer o que faz.
- Áudio e letra estão completos: não há desculpa para imputar media.

- Capas: **largura × altura** (scatter), repetidas (perceptual hash), em falta, dimensões.
- Áudio: distribuição de estatísticas (duração, sample rate, canais, clipping, silêncio).
- Letras: ficheiros vazios, encoding, tamanho.
- Ameaça à avaliação? Sim se: capa repetida entre treino e teste, áudio repetido,
  excerto que não é a música.

#### 4.6 Dataset limpo
- Aplicar 4.1–4.5. **O teste é limpo pelas mesmas regras, ajustadas no resto.**
- **4.6.2** Custo de cada decisão: linhas removidas, valores substituídos, informação perdida.

---

### 5. Class distribution
- 5.1 distribuição + razão (**4.04:1**, Q1 39.7 %)
- 5.2 Métricas que deixam de ser informativas: **accuracy** (mede a prevalência) e
  **micro-F1** (= accuracy). Ficam: **macro F1**, **balanced accuracy**, **MCC**,
  **recall por classe**, **ROC AUC** (ranking).
- 5.3 Maioria → **accuracy 39.7 %**, macro F1 ≈ 0.14 (quatro classes ~0.25 de chance;
  com uma classe só prevista, macro F1 = F1(Q1)/4).

---

### 6. Avaliação da limpeza (com `truth/`)
Tratar os detetores como **classificadores**: `found` = TP, `missed` = FN,
`flagged` mas nunca danificado = **FP**.
- **6.1** TP/FN/FP **por família de defeito** (linha, célula, sentinela, outlier, duplicado...).
- **6.2** 10 registos flagged e **ausentes de truth/** → classificar cada um: erro /
  extremo legítimo / subpopulação real.
- **6.3** Comparar imputers numa coluna contra os valores reais (mask & recover, RMSE + bias).
- **6.4** O que se pode concluir para colunas **sem ground truth**: nada quantitativo —
  só a extrapolação a partir das famílias medidas; declarar o limite.

**Outputs:** found/missed por família · veredicto dos 10 · bar chart de recall por família ·
**curva precision-recall com o operating point marcado** (o threshold é escolhido no treino).

---

### 7. O classificador (baseline)
- **7.1** Pipeline mínimo: **colunas numéricas de `metadata.csv` como vêm** → imputação
  por mediana → **sem scaling** → kNN → **5-fold estratificado por classe** → nas **914**.
- **7.2** k=5 vs **k escolhido corretamente**. Reportar **accuracy e macro F1**. Onde
  discordam, porquê (accuracy segue a maioria; macro F1 pune Q2/Q4).

#### A definição de **condição** (vale para todo o resto)
Uma condição **não é** um pipeline com um hiperparâmetro congelado; **é o melhor que esse
pipeline atinge**:
- hiperparâmetros escolhidos **dentro de cada fold**, no treino desse fold, e o modelo
  escolhido pontuado na parte retida;
- **a mesma grelha em todas as condições**: mínimo `k ∈ {1,3,...,31}` × **2 distâncias** ×
  **{uniform, distance}**;
- **tudo o que é ajustado fica dentro do fold**: imputer, scaler, encoder, vocabulário,
  redução, seleção, resampling;
- score = **macro F1**, **média sobre folds com a dispersão**; accuracy ao lado.

- **7.3** Escolher k nos **mesmos folds** que se reportam → **selection bias**: o melhor de
  64 scores ruidosos é otimista **para cima** → não sobrevive ao teste. Solução: **nested CV**
  (inner escolhe, outer avalia).
- **7.4** Se uma mudança move o melhor k, o **espaço de features mudou** (escala, densidade,
  dimensão efetiva) → k ótimo desloca-se.

**Outputs:** score do baseline · hiperparâmetros escolhidos por cada condição.

**Protocolo scikit-learn (do curso):**
```python
pipe  = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), KNeighborsClassifier())
grid  = {"kneighborsclassifier__n_neighbors": range(1, 32, 2),
         "kneighborsclassifier__metric": ["euclidean", "manhattan"],
         "kneighborsclassifier__weights": ["uniform", "distance"]}
inner = GridSearchCV(pipe, grid, scoring="f1_macro", cv=StratifiedGroupKFold(5))
res   = cross_validate(inner, X, y, groups=artist, cv=StratifiedGroupKFold(5),
                       params={"groups": artist}, scoring=["f1_macro", "accuracy"])
# reportar res["test_f1_macro"].mean() e .std()
```

---

### 8. Validation protocol — **Experimento 1**
Duas estimativas do mesmo pipeline:
- **A**: 5-fold estratificado por classe
- **B**: 5-fold **artist-disjoint** (`StratifiedGroupKFold(5)` com `groups=Artist`)

- **8.1** Ambas + o **gap**.
- **8.2** Que pergunta responde cada uma: A = "música nova de artista já visto";
  B = "artista novo". A sobrestima quando o artista se repete.
- **8.3** Dado 3.5, o teste (não construído por artista) deve reproduzir **A**, porque
  partilha artistas com o treino.
- **8.4** A aplicação de 16 recebe **uma música**, provavelmente de artista já existente
  **ou não** → decidir e justificar o protocolo usado no resto do projeto.
  *(Nota: o brief manda escolher; a resposta defensável é usar artist-disjoint para medir
  generalização e reportar o gap, mantendo o mesmo protocolo até ao fim.)*

---

### 9. Efeito do pré-processamento — **Experimento 2**
Pipeline de 7, **um passo de cada vez**: `raw → cleaned → cleaned+imputed → cleaned+imputed+scaled`.
Tudo afinado como em 7.
- **9.1** Score por passo.
- **9.2** Que passo move mais? **O scaling é decisivo para kNN** porque a distância soma
  quadrados de diferenças em unidades diferentes; sem escala, a coluna com maior variância
  decide os vizinhos (demo do OASIS: eTIV escondia nWBV). *Um scaler não muda a informação,
  muda as unidades.*
- **9.3** A **ordem** importa: imputar depois de escalar vs antes (a mediana é calculada em
  unidades diferentes); SMOTE **depois** de escalar; seleção depois de escalar.
  Dar um caso concreto deste dataset.
- **9.4** Repetir a limpeza **por família de defeito** (4.1–4.5) → que parte se pagou.
- **9.5** Se um passo baixou o score: significa que removeu informação ou ruído útil;
  **mantém-se se protege contra leakage/erro**, e explica-se.

**Output:** tabela com uma linha por passo e uma por família: score, diferença, k escolhido.

---

### 10. Representações
#### 10.1 Features desenhadas — mínimos do brief
| domínio | mínimo | grupos (escolher) |
|---|---|---|
| **áudio** | ≥ 10 colunas, **4 de 8** grupos | melody, harmony, rhythm, dynamics, tone colour, expressivity, texture, form |
| **letra** | ≥ 10 colunas, **3 de 4** | content, style, song structure, semantics |
| **capa** | ≥ 10 colunas, **3 de 4** | colour, texture, composition, content |

Documentar **cada feature**: o que mede, como é calculada, com que parâmetros, e **que eixo**
da Figura 1 deve informar (valence / arousal / neither). Features calculadas do mesmo modo
documentam-se juntas. **Testar se os dados suportam o eixo esperado**: comparar com a
associação de cada feature a `Valence` e a `Arousal`, **nas músicas de treino**.

**Descritores concretos por domínio (das aulas):**
- **Áudio** (`librosa`): RMS por frame (mean/std) · spectral centroid, spectral entropy,
  MFCC 13 (mean/std) · onsets/s, tempo BPM · chroma 12 (energia por classe de altura) ·
  pitch (pyin) e o seu range · band powers relativos · zero-crossing rate.
  Janelas: `n_fft=2048`, `hop_length=512` a 22 050 Hz (93 ms).
- **Letra**: TF-IDF de palavras e de **char n-grams** (a aula mostra que char 3-grams
  ganham e que remover stop words pode **piorar** — as function words carregam estilo) ·
  rate de function words · palavras por linha · share de palavras repetidas · nº de linhas
  e estrofes · refrão · título repetido · **média de valência/arousal das palavras via
  Warriner** (semântica).
- **Capa** (`scikit-image`): histogramas HSV por canal (mean/spread) · GLCM
  (`graycomatrix`/`graycoprops`: contrast, homogeneity, ASM, entropy) · **LBP uniform**
  (10 bins) · densidade de bordas / Canny · estatísticas do terço central · simetria.
  **Normalizar por proporções** ou redimensionar: nenhum descritor deve medir o nº de pixels.

**Regra de ouro:** um descritor é uma **hipótese** sobre onde está o sinal. HOG num texture
é o descritor errado, não um descritor fraco.

#### 10.2 Representações aprendidas
≥ 1 modelo pré-treinado **por domínio** (áudio, letra, capa), **sem treino adicional**
neste dataset (rota *frozen*). Pode usar os fornecidos ou outros, identificados por
**nome, versão e fonte**, e que **corram na aplicação de 16**.
- Capa: `resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)`, `net.fc = nn.Identity()` → 2048.
- Letra: `SentenceTransformer("all-MiniLM-L6-v2")` → 384.
- Áudio: modelo fornecido (ou equivalente) sobre clipes → vetor por clipe → mean/std por música.

#### 10.3–10.4
Por modelo: **para que foi treinado** e **quão longe isso está da emoção** · **que input
espera** (sample rate, mono, tamanho, normalização) e **o que se fez para o cumprir** ·
**o que se perdeu** (frequências acima de Nyquist, canais averaged, bordas cortadas, etc.).

#### 10.6
**Garantia de que nada foi ajustado no teste:** os modelos são *stateless* (mesma entrada →
mesmo vetor) → podem correr **uma vez, antes de qualquer split**; **standardização e
junção de blocos são ajustadas no treino**. Declarar **o que foi ajustado e em que músicas**.

#### 10.5 Tags do metadata (listas)
`Moods*`, `Genres*`, `Themes*`, `Styles*` + `Appearances*`. Codificação possível:
**multi-hot** (`MultiLabelBinarizer`) com vocabulário ajustado no treino, ou **contagem**,
ou hash. **Mas:** as tags de emoção são a label → **não podem ser usadas**. Das restantes,
só são utilizáveis as que existam para uma música nova (16.4).

**Outputs:** tabela de features (uma linha por feature/grupo, domínio, grupo, cálculo, eixo
esperado) · uma matriz por domínio e família, com dimensão e custo · input esperado por
modelo · distribuições por classe das melhores features · matriz de correlação por domínio.

---

### 11. Seleção e transformação
- **11.1** Três métodos sobre as features desenhadas **do treino**:
  - **filtro**: ANOVA F / mutual information (e **ReliefF** se houver interações) →
    `SelectKBest`
  - **wrapper**: `SequentialFeatureSelector(KNeighborsClassifier(), ...)` (forward/backward);
    **RFE não serve**: kNN não tem coeficientes nem importances
  - **embedded**: precisa de outro modelo → **lasso logistic regression** ou **random forest**
    (permutation importance, não MDI — a MDI favorece features com muitos pontos de corte)
  - Concordam? **Que features sobrevivem aos três?**
  - Armadilhas: filtros são **cegos a redundância e interações**; com milhares de testes
    corrigir (**Bonferroni** ou **Benjamini–Hochberg**) ou não usar p-values; o lasso
    **guarda uma** de cada grupo correlacionado.
- **11.2** O embedded usa outro modelo → **importa?** Sim: a utilidade é do par
  feature+modelo; uma feature inútil para um linear pode ser a que decide num kNN.
- **11.3** Para a grelha de 12 é preciso um método que se **refit em cada fold de cada
  célula**: **o filtro** (barato e determinístico). O **wrapper** custaria
  `d + (d−1) + ... + (d−k+1)` subconjuntos × folds × células × valores de d (no test bed:
  300 subconjuntos, 900 fits, **uma vez**) → incomportável.
- **11.4** **PCA** (não supervisionado) e **LDA** (supervisionado, usa labels).
  **LDA produz no máximo C−1 = 3 dimensões com 4 classes** → a coluna LDA da grelha só
  enche a **d = 3**. LDA exige **regularização** quando há muitas features poucas linhas.
  PCA **fora dos folds** vaza a distribuição; LDA fora dos folds **vaza as labels**.
  Nº de componentes escolhe-se **pelo score**, não pela variância explicada.
- **11.5** Uma coordenada de um embedding **não tem nome nem unidade nem estabilidade**
  entre seeds → selecionar coordenadas uma a uma **pouco significa**; comparar as colunas
  desenhadas (com nome e eixo) com as aprendidas (só relações contam).
- **11.6** kNN pesa **todas as dimensões igualmente**; com ~700 músicas, ao crescer d:
  - a amostra **rarefaz-se** (0.1 de distância: 10 pontos numa linha, 100 num quadrado,
    1000 num cubo, 10^d em d dimensões);
  - **as distâncias perdem contraste**: ao 50 dims o vizinho mais próximo está a 0.62 da
    distância do mais longe; a 1000 dims, 0.90 — "mais próximo" deixa de significar algo.
  → **nenhuma representação é comparada na dimensão nativa**; todas são levadas ao **mesmo d**.

**Outputs:** features mantidas por método + overlap · cada representação em forma
*selected* e *transformed* a ≥ 4 dimensões-alvo · variância explicada vs nº de componentes ·
projeções 2D por PCA e LDA coloridas por classe.

---

### 12. Representação vs tratamento — **Experimentos 3 e 4**
**Uma grelha. Cada célula é uma condição, todas com a mesma dimensão**, para **≥ 4 valores
de d, três deles incluindo 3**.

```
              selected    PCA     LDA
engineered       •         •       d=3
learned          •         •       d=3
both             •         •       d=3
```
- **Experimento 3** lê **por linhas**: engineered vs learned, mesmo tratamento.
- **Experimento 4** lê **por colunas**: selected vs transformed; PCA vs LDA, mesma representação.

- **12.1** Que representação ganha, com que tratamento, a que dimensão? O vencedor muda
  com o tratamento?
- **12.2** O melhor tratamento depende da representação? Porquê (geometria dos dados)?
- **12.3** Quantas dimensões se podem guardar antes do score mexer?
- **12.4** Juntar duas representações deixa a maior dominar a distância **e** a variância
  que o PCA vê. Um bloco de d colunas entre D recebe a fração d/D de ambos.
  **Como se evitou:** (a) dividir cada bloco padronizado por **√d**; (b) **reduzir** cada
  bloco à mesma dimensão antes de juntar; (c) um modelo por bloco e combinar outputs.
- **12.5** Que distância serve cada representação? (Euclidiana vs Manhattan; a escolha entra
  na grelha de hiperparâmetros — a grelha tem 2 distâncias.)
- **12.6** Repetir a melhor célula **uma vez por domínio** (só áudio, só letra, só capa,
  só metadata) → **que domínio carrega o sinal?**
- **12.7** **Custo** de cada célula (tempo, memória, tamanho) e a que preço a opção mais
  barata continua preferível.

**Outputs:** a grelha em todas as dimensões · score vs dimensão, uma linha por célula ·
a célula que passa para o pipeline final.

---

### 13. Balanceamento — **Experimento 5**
**Quatro condições:** (1) sem tratamento, (2) **SMOTE**, (3) **outro remédio**, (4) treino com
as classes subamostradas **restauradas de `merge_original/` e limpas como o resto** = **ceiling**.
**Nada é restaurado na partição de teste.**

- **13.1** Que proporção do gap até ao ceiling recupera cada remédio?
- **13.2** As duas classes raras são **igualmente raras mas não se comportam igual** →
  explicar **por classe**, não na média (Q2 vs Q4; uma separada, outra a sobrepor-se).
- **13.3** SMOTE cria amostras com **vizinhos mais próximos** → um kNN que depois procura
  vizinhos encontra **amostras sintéticas** (o teste passa a ter vizinhos que não existem na
  realidade; o modelo pode estar a medir a sua própria interpolação).
- **13.4** Resampling **só dentro do fold de treino**, **depois** de imputar e escalar;
  no fold de teste **não**. Leak medido no curso: 1-NN com ROS antes do split → +0.316 de
  otimismo; com SMOTE → +0.153; logistic → +0.046. **Quanto maior a capacidade de
  memorizar, maior o leak.**
- **13.5** `class_weight` move o **intercepto** (equivale a repetir linhas) → as
  probabilidades deixam de ser da população real; o **threshold** tem de acompanhar.
- **13.6** Ordem correta: **1 métrica → 2 threshold → 3 features → 4 só então os dados**.
  Com classificador forte e threshold escolhido, oversampling traz pouco/nada;
  **NearMiss-1 faz mal** (ROC AUC 0.919 → 0.871).
- **13.7** O ceiling não é o publicado (81.74 %): é o treino restaurado e limpo, avaliado
  com o **mesmo protocolo**.

**Outputs:** tabela das 4 condições com **recall por classe** · amostras sintéticas entre as
reais em 2D.

---

### 14. Modelo final e teste
- **14.1** **Tabela única** com os cinco experimentos:
  `experiment | condition A | condition B | score A | score B | difference | hyperparameters kept`.
  Para 3 e 4: **uma linha por leitura da grelha** (melhor linha vs a seguinte;
  melhor coluna vs a seguinte).
- **14.2** Pipeline final só com decisões que **se pagaram**; hiperparâmetros pelo protocolo
  de 8 nas **914**; **refit em todas as 914**; **pontuar uma vez nas 409**.
- **14.3** Score de teste **com intervalo**: **bootstrap** (2000 reamostragens, percentis
  2.5/97.5) para macro F1; **Wilson** para proporções.
- **14.4** Teste vs melhor validação — três forças e o seu sentido:
  1. **escolha do melhor entre muitas condições** → empurra a validação **para cima** (otimismo);
  2. **artistas partilhados** treino/teste → empurra o teste **para cima**;
  3. **tamanho pequeno do teste** (409, classe menor 41) → **alarga o intervalo**, pode ir
     para qualquer lado.
  Dizer **qual domina aqui**.
- **14.5** **Precision, recall, F1 por classe** + **matriz de confusão**. Que par se confunde?
  Uma pessoa confundiria o mesmo par? (Q2/Q4 são os candidatos: ambos raros, um sobrepõe-se.)
- **14.6** Comparar com: baseline de maioria (39.7 % accuracy), com 7, e com o publicado
  (81.74 %). **É legítima a última comparação?** Não diretamente: dados diferentes
  (danificados vs originais), partição diferente (409/914 vs 70-15-15), classificador
  diferente (kNN vs rede), métrica possivelmente outra (F1 binário vs macro F1).
- **14.7** A classe menor tem **41 músicas** no teste. Um recall de 20/41 = 0.49 tem
  **Wilson [0.34, 0.64]** → não se pode concluir mais do que "entre um terço e dois terços".

**Outputs:** tabela 14.1 · score de teste + intervalo + análise 14.4 · matriz de confusão ·
**score vs k** para baseline e pipeline final nos mesmos eixos · **um gráfico único das 5 experiências**.

---

### 15. Interpretação
- **15.1** Que features usa o modelo → **método model-agnostic**: **permutation importance**
  em músicas retidas (kNN não tem coeficientes). **Grupos correlacionados** (dimensões de um
  embedding) **shuffle em conjunto**. Mostrar a **direção** de cada efeito quando existe
  (empurra para arousal alto/baixo, valência positiva/negativa).
  Alternativas: **drop-and-refit** (quanto pior seria se a coluna nunca tivesse sido medida);
  **partial dependence / ICE** para a forma; **ALE** quando as features são correlacionadas.
  **Atribuição não é causalidade**; e a verificação é sempre: **corromper a feature e o
  modelo tem de piorar**.
- **15.2** Duas classificadas **corretamente** e duas **incorretamente**, explicadas pelos
  **vizinhos mais próximos** (os k do treino que decidiram, os seus quadrantes, as distâncias).
- **15.3** O modelo concorda com 3? Se uma feature apontada como leakage ainda estiver
  presente, a importance deve encontrá-la.

**Outputs:** ranking de 15.1 com direção · as quatro explicações de 15.2.

---

### 16. Deployment
- **16.1** Integrar o pipeline final na **aplicação-base** (`base_app/`). Input: metadados,
  ficheiro de áudio, ficheiro de letra, imagem de capa. Output: **quadrante + confiança**.
- **16.2** O que a app **espera** de um pipeline e o que teve de mudar para cumprir
  (ver `base_app/contract.py` e `student_pipeline.py`).
- **16.3** **Todas** as transformações correm outra vez, **na mesma ordem, com os mesmos
  parâmetros ajustados**. Demonstrar: **10 músicas do teste** pela aplicação com previsões
  **idênticas** às do notebook.
  - *Nunca ajustar nada no serving.* Um `StandardScaler` ajustado numa única linha produz
    tudo a zero → previsão constante.
  - **Skew** mede-se **comparando valores da feature** calculados dos dois modos, não a métrica.
- **16.4** Que campos de metadados usados pelo modelo **existiriam** para uma música que
  ainda não está em catálogo nenhum? (`Artist`, `Title`, `Duration`, `Year`, o áudio, a letra,
  a capa existem; `Relevance`, `AllMusic Id`, tags, `Extraction Date` **não**.)
  **Consequência:** o modelo não pode depender de campos de catálogo.
- **16.5** O que a app faz quando um campo falta — **justificar** (indicador de missing,
  mediana do treino, recusa com mensagem, etc.).

**Artefacto a entregar:** o **pipeline ajustado** (não o modelo), com versões fixadas,
schema de input, threshold e registo da avaliação. `joblib.dump(pipeline, ...)`.

**Outputs:** app a correr o pipeline · tabela de 16.3 (10 músicas × 2 previsões).

---

### 17. Entregáveis
1. **Relatório** com respostas numeradas, contendo **a grelha de 12** e **a tabela de 14.1**;
   ≤ 12 páginas, ou os notebooks como relatório.
2. **Código** em ficheiros `.py` ou notebooks, dependências listadas, **executável de ponta a
   ponta em ambiente limpo**, seeds fixas.
3. **Aplicação-base** com o pipeline final integrado + instruções.

### 18. Avaliação — o que o júri pesa
| critério | peso |
|---|---|
| Preparação de dados e justificação | 20 % |
| Features, representações, seleção | 20 % |
| Protocolo experimental e avaliação honesta | 20 % |
| Interpretação e leitura crítica | 20 % |
| Deployment | 10 % |
| Relatório e código | 10 % |

- Projeto = 5/20 da nota final; defesa individual **multiplica** (0 % → 0).
- Mini-testes: 3, os **dois melhores** contam; respostas erradas penalizam, em branco não.
- **"Qualquer resultado obtido ajustando na partição de teste, em qualquer fase, anula a secção a que pertence."**

---

## 5. Vocabulário mínimo que vamos realmente usar

| conceito | definição operacional |
|---|---|
| **Condição** | O melhor que um pipeline atinge, com hiperparâmetros escolhidos dentro de cada fold |
| **Nested CV** | Inner escolhe (GridSearchCV), outer avalia (cross_validate) |
| **Artist-disjoint** | `StratifiedGroupKFold` com `groups=Artist`; nenhum artista dos dois lados |
| **Macro F1** | Média simples do F1 por classe; cada classe conta o mesmo |
| **Micro F1** | = accuracy quando há uma label por observação |
| **MCC** | Correlação entre verdade e previsão; 0 = chance |
| **Wilson** | Intervalo de confiança para uma proporção (pequenas amostras) |
| **Bootstrap** | Reamostragem com reposição; percentis 2.5/97.5 |
| **Nadeau–Bengio** | Correção do t-test emparelhado para folds sobrepostos |
| **McNemar** | Teste para dois classificadores no mesmo teste fixo |
| **PSI** | Population Stability Index (monitorização de shift) |
| **Sentinel** | Valor que codifica "em falta" (-1, 9999, "??", "not_found") |
| **Masking** | O outlier inflaciona o SD e baixa o seu próprio z-score |
| **Ceiling** | Treino com as classes restauradas + limpas; o máximo atingível com estes dados |
| **Test lock** | Nenhum passo ajustado nas 409 |

## 6. As 6 armadilhas que mais custam nota
1. Ajustar **qualquer** coisa nas 409 (scaler, mediana, vocabulário, PCA, threshold, SMOTE).
2. Escolher k / features / componentes nos **mesmos folds** que se reportam.
3. Deixar uma coluna de **tags AllMusic** no modelo (é a label).
4. Deixar o **`Artist`** como feature (memoriza o grupo) ou esquecer o CV agrupado.
5. Reportar **accuracy** com classes 4:1.
6. Reportar números **sem intervalo**, sem baseline e sem dispersão.

## 7. Checklist de entrega
- [ ] 1–6 fechadas, com `truth/` **só** na 6
- [ ] 7–9 com a grelha de hiperparâmetros completa e a mesma em todas as condições
- [ ] 10.1 ≥10/≥10/≥10 colunas, 4/3/3 grupos, cada feature documentada com eixo esperado
- [ ] 10.2 ≥1 modelo frozen por domínio, com nome/versão/fonte/input/perdas
- [ ] 11 filtro + wrapper + embedded, com overlap; PCA + LDA (d=3)
- [ ] 12 grelha 3×3×d completa, ≥4 valores de d incluindo 3
- [ ] 13 quatro condições + ceiling, recall por classe, sintéticos em 2D
- [ ] 14.1 tabela única dos 5 experimentos
- [ ] 14.2 teste pontuado **uma vez**
- [ ] 14.3 intervalo (bootstrap + Wilson)
- [ ] 15 permutation importance + 4 explicações por vizinhos
- [ ] 16 app a correr + 10 músicas idênticas ao notebook
- [ ] código corre de ponta a ponta em ambiente limpo, seeds fixas, dependências listadas
