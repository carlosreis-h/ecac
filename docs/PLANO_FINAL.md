# Plano de Execução Final — Projeto ECAC · Music Emotion Recognition

| | |
|---|---|
| **Versão** | 2.0 — quinta-feira, 3 dez 2026, 18:00 |
| **Substitui** | `docs/PLANO_ENTREGA.md` (v1, com um cronograma que começava às 04:30 de 3/12 e já foi ultrapassado) |
| **Prazo oficial** | sábado, 5 dez 2026, **23:59**, no Inforestudante |
| **Prazo interno** | sábado, 5 dez, **21:00**, com a submissão feita. Das 21:00 às 23:59 é margem, não tempo de trabalho |
| **Tempo disponível** | ~51 h de calendário · ≈ 85 h-pessoa brutas · ≈ 70 h-pessoa úteis |
| **Fontes** | Brief v2 (14 páginas, lido integralmente) · slides L0–L13, incluindo todos os diapositivos *For the project* e *Rules* · `docs/BASE_CONHECIMENTO.md` · auditoria do repositório (3 dez, 17:50) |
| **Hierarquia** | O brief manda; os slides dizem *como*; este plano diz *quem* e *quando*. |

---

## 0. Sumário executivo

1. **Situação.** A base é sólida. O protocolo (nested CV, test lock, grelha kNN) está implementado e testado, as secções 7–8 já têm números, as regras de limpeza e a EDA estão calculadas e os módulos de features dos três domínios estão escritos. **Mas** quase nada está ainda em forma entregável. O notebook das secções 1–6 nunca foi executado (0 de 33 células de código), não existe nenhuma matriz de features, a extração pré-treinada parou em 467 de 2217 áudios e as secções 9–16 não têm resultados.
2. **Caminho crítico.** Extração de features (a de áudio é a mais lenta) → grelha da secção 12 → balanceamento (13) → congelamento do pipeline → teste, uma única vez → interpretação (15) e app (16) → relatório → execução limpa. **A extração tem de arrancar hoje antes das 19:00 e correr durante a noite.**
3. **Divisão.** Sete partes (P1–P7) por três pessoas. Cada parte tem dono, revisor, entregáveis e um critério verificável de "feito" (§4).
4. **Quatro gates** com critérios objetivos: G1 (qui 23:30), G2 (sex 13:00), G3 (sex 23:30, pipeline congelado) e G4 (sáb 13:00, todos os números finais). Submissão sábado às 21:00.
5. **Onde se ganha a nota.** 80 % da nota avalia raciocínio (preparação, features, protocolo, interpretação). Cada resposta segue o padrão *afirmação → número produzido pelo código → frase que o lê → decisão* (§8). O brief diz que uma decisão que baixou o score e foi mantida por boa razão vale mais do que uma que o subiu sem explicação, e o plano prevê esses casos explicitamente (ex.: `Relevance` no Experimento 2, §4 P2).

---

## 1. Ponto de situação (auditoria de 3 dez, 17:50)

| Secção | Estado | Evidência existente | O que falta |
|---|---|---|---|
| 1–2 | Parcial | `LEAKAGE_SUSPECTS.md` datado; `columns_inventory.csv` | Executar o notebook; resposta 2.2 com os números do join |
| 3 | Parcial | `association_by_column.csv`, `column_predictive_power.csv`, `leakage_probe.csv`, `section3_artists.json`, 5 figuras | Histogramas por coluna, matriz de dispersão e 3.4 (a proporção) dentro do notebook |
| 4.1–4.6 | Parcial | `cleaning.py` (19 regras), `cleaning_rules.csv`, 25 duplicados exatos, `clean_metadata.csv` | O notebook 01 foi gerado (78 células) mas **nunca executado**. A validar: 4.1.2 (quatro evidências), mecanismos de 4.2, as seis perguntas de 4.4 e os media de 4.5 |
| 5 | Feito (números) | `IMBALANCE.md`, manifesto | Gráfico de barras antes/depois da limpeza |
| 6 | Por fazer | Células no notebook 01 | Tudo: TP/FN/FP por família, curva PR, 10 registos, *mask-and-recover* |
| 7–8 | Feito (números) | `section7_8_baseline.json`: k = 5 → macro F1 0,291 ± 0,056; nested estratificado → **0,318 ± 0,045**; artist-disjoint → **0,310 ± 0,041**; gap 0,008; classe maioritária → 0,143 | Escrever as respostas; tabela dos hiperparâmetros escolhidos por fold |
| 9 | Por fazer | — | Experimento 2 completo |
| 10.1 | Parcial (código) | `features_audio.py` (5 grupos), `features_lyrics.py` (4), `features_cover.py` (4), `features_metadata.py`, `build_matrix.py` | **Nenhuma matriz calculada**; validação do eixo esperado |
| 10.2 | Parado | `audio_panns.csv`: 467 de 2217 linhas (299 do manifesto) | Retomar o áudio; letras (MiniLM) e capas (ResNet-50) ainda por extrair |
| 11–15 | Por fazer | `grid.py` (célula = imputer → scaler → tratamento → [sampler] → kNN) | Tudo |
| 16 | Protótipo | `base_app/` com as funções `STUDENT:` por preencher | Tudo |
| 17 | Parcial | README, `requirements.txt`, venv Python 3.12 | Execução limpa, README final, pacote |
| Git | Parcial | 3 commits | `01_dados.ipynb`, `make_notebooks.py` e `PROMPT_CLAUDE_CODE.md` por commitar |

### Lacunas técnicas encontradas na auditoria

Cada uma tem uma tarefa atribuída em §4.

| # | Lacuna | Consequência se não for tratada | Parte |
|---|---|---|---|
| T1 | `build_matrix.py` só calcula as 1323 músicas do manifesto | A condição *ceiling* (13) fica sem features para as **893 músicas a restaurar** (Q2: 505, Q4: 388; nenhuma pertence ao teste) | P3 |
| T2 | `grid.py` não equilibra os blocos na representação *both* | Os 4480 dims aprendidos (2048 PANNs + 384 MiniLM + 2048 ResNet-50) dominam a distância e a variância vista pelo PCA, e 12.4 fica sem resposta | P4 |
| T3 | LDA sem regularização | Com ~730 linhas e milhares de dims, a covariância intra-classe é singular. L10, regra 4: "regularised when features are many" | P4 |
| T4 | 109 músicas sem capa | `add_indicator` sobre 2048 dims cria 2048 indicadores idênticos. Usar **um** indicador `has_cover` | P3/P7 |
| T5 | Transformadores custom escritos como `lambda` | O `joblib` não os serializa e a app falha em 16 | P7 |
| T6 | Nada impede pontuar o teste duas vezes | Secção 14 anulada | P5 |
| T7 | `make_notebooks.py` regenera o notebook 01 | Sobrescreve as respostas escritas à mão | P1 |
| T8 | Ceiling mal desenhado: restaurar também nos folds de validação, ou deixar entrar no treino artistas da validação | Comparação de 13 inválida, ou leakage de artista | P5 |

---

## 2. Decisões a fechar hoje, até às 19:00

Registar cada uma em `docs/DECISION_LOG.md` com ID, data, evidência, responsável e revisor. Cada linha traz uma recomendação, que só se muda com uma razão escrita.

| ID | Decisão | Recomendação | Porquê |
|---|---|---|---|
| D013 | Formato do relatório | **Notebooks como relatório**: 4 notebooks + `README.md` com um índice pergunta → notebook | Sem o limite de 12 páginas; todos os números saem do código por construção; não há duas versões para manter sincronizadas (brief, "Work and delivery") |
| D014 | Língua | **Inglês** em todos os notebooks | O notebook 01 já está em inglês, tal como o brief e as perguntas |
| D015 | Protocolo para o resto do projeto (8.4) | **Artist-disjoint** (`StratifiedGroupKFold(5)`, grupos = artista canónico) no loop externo e no interno | A app recebe músicas novas, muitas vezes de artistas novos. O protocolo estratificado premeia representações que memorizam o artista (timbre, produção). O gap é sempre reportado |
| D016 | Regra de escolha da célula final, **pré-registada** | Maior macro F1 médio em artist-disjoint. Se a segunda célula ficar a menos de um desvio-padrão entre folds e for mais barata ou de menor dimensão, escolhe-se essa (regra "1-SE") | Escrever a regra **antes** de ver a grelha neutraliza o *garden of forking paths* (L2) e já prepara a resposta a 14.4 |
| D017 | Critério da coluna *kept* em 14.1 | Mantém-se se a diferença for positiva pelo teste t corrigido de Nadeau–Bengio, sobre os mesmos folds, **ou** se for exigida por leakage ou deployment (com justificação escrita) | L13, regra 2: "paired and corrected" |
| D018 | Valores de d na grelha 12 | **d ∈ {3, 8, 16, 32}**; acrescentar 64 se houver tempo | O brief pede ≥ 4 valores, incluindo 3. O LDA só existe a d = 3 |
| D019 | "Outro remédio" em 13 | **RandomUnderSampler**, já implementado. Bónus: correção de prior sobre `predict_proba` | O RUS contrasta com o SMOTE (remove em vez de sintetizar). Ordem da L12: métrica → threshold → features → dados |
| D020 | Fonte única das features | Os módulos `src/features_*.py` são importados (ou copiados) por `base_app/student_pipeline.py`, e o pipeline do notebook final é o que `student_pipeline.train()` produz | 16.3 exige previsões idênticas. Uma única implementação elimina o *training/serving skew* (L13, s31) |
| D021 | Notebook ou gerador como fonte | Depois da primeira execução, **editar o notebook 01 diretamente** e congelar `make_notebooks.py` (ou o contrário, mas só um dos dois) | Evita a lacuna T7 |

---

## 3. Arquitetura da entrega

```
projeto/
├── README.md                    índice pergunta → notebook; como correr; tempos; declaração de uso de IA
├── requirements.txt             versões pinadas (Python 3.12)
├── run_all.py                   NOVO: corre src/ pela ordem certa e executa os 4 notebooks (nbconvert)
├── src/                         cálculos pesados → escrevem CSV/PNG em outputs/
│   ├── experiments.py           NOVO: run_condition() → outputs/tables/experiments_log.csv
│   ├── run_preprocessing.py     NOVO: Experimento 2 (secção 9)
│   ├── run_grid.py              NOVO: Experimentos 3–4 (secção 12)
│   ├── run_balancing.py         NOVO: Experimento 5 (secção 13)
│   ├── score_test.py            NOVO: secção 14.2, com lock; recusa correr uma segunda vez
│   └── blocks.py                NOVO: transformadores serializáveis (pesos de bloco)
├── notebooks/
│   ├── 01_data.ipynb            secções 1–6
│   ├── 02_protocol.ipynb        secções 7–9    (Experimentos 1–2)
│   ├── 03_representations.ipynb secções 10–12  (Experimentos 3–4; contém a GRELHA 12)
│   └── 04_final.ipynb           secções 13–16  (Experimento 5; contém a TABELA 14.1)
├── outputs/{tables,figures,models}/
├── features/                    matrizes por domínio (stateless) + models_used.json
├── base_app/                    app + student_pipeline.py + blocks.py + model.joblib + instruções
└── docs/                        planos, decision log, lista de leakage, base de conhecimento
```

**Princípio:** o `src/` calcula e os notebooks leem e interpretam. Cada célula que mostra um número indica o script que o produziu. O `run_all.py` reproduz tudo num ambiente limpo, como o brief exige.

---

## 4. As sete partes do projeto

Equipa: **A — Dados & Qualidade** · **B — Representações** · **C — Protocolo, Modelo & App**.
O **dono** responde pela entrega; o **revisor** lê tudo *e corre o código* antes do gate.

### Visão geral

| Parte | Secções | Dono | Revisor | Esforço | Gate | Critério de avaliação servido |
|---|---|---|---|---|---|---|
| P1 Dados, limpeza e avaliação da limpeza | 1–6 | A | C | ~14 h | G1/G2 | Preparação de dados (20 %) |
| P2 Classificador, protocolo, pré-processamento | 7–9 | C | A | ~7 h | G2 | Protocolo (20 %) |
| P3 Representações | 10 | B | A | ~10 h | G1/G2 | Features (20 %) |
| P4 Seleção, transformação e grelha | 11–12 | B | C | ~10 h | G2/G3 | Features (20 %) + Protocolo |
| P5 Balanceamento, modelo final e teste | 13–14 | C | B | ~9 h | G3/G4 | Protocolo + Interpretação (20 %) |
| P6 Interpretação | 15 | A | B | ~5 h | G4 | Interpretação (20 %) |
| P7 Deployment | 16 | B (features na app) + C (integração, 10 músicas) | A | ~8 h | G4 | Deployment (10 %) |
| Transversal | 17 | Todos (A = editor-chefe; C = execução limpa) | — | ~9 h | — | Relatório e código (10 %) |

Total ≈ 72 h-pessoa para ≈ 70 úteis. **O plano é exequível, mas não tem folga para âmbito extra.** O plano de contingência (§11) diz o que cortar e por que ordem.

---

### P1 — Dados, limpeza e avaliação da limpeza (secções 1–6)
**Dono:** A · **Revisor:** C · **Objetivo:** o `01_data.ipynb` executa do início ao fim e responde a 2.1–6.4, produzindo o dataset limpo e o custo de cada decisão.

| Pergunta | Resposta exigida | Evidência (output) | Notas e armadilhas |
|---|---|---|---|
| 2.1 | Papel de cada coluna: medida, identificador ou administrativa | Tabela de inventário | Conteúdo em BASE_CONHECIMENTO §2 |
| 2.2 | As quatro fontes não fazem join 1:1 | Contagens: 1348 → 1323 (os 25 duplicados exatos são as mesmas 25 linhas sem `av_values`) → 914/409; capas 1214 de 1323 | "Duplicado" e "sem alvo" coincidem, mas são duas constatações distintas |
| 2.3 | Lista datada **antes** de qualquer associação | `LEAKAGE_SUSPECTS.md` (3 dez); citar a data | Não reescrever a lista depois de 3.3 |
| 3.1–3.2 | Descrever todas as colunas; quase vazias, constantes, mal nomeadas | Tabela por coluna, histogramas, matriz de dispersão | `num_*` com 99,3 % em falta; `Sample` quase constante; `Relevance` mede a query, não a música |
| 3.3 | Que colunas predizem demasiado bem, **e por que mecanismo** | Barras ordenadas: `MoodsAll` F1 0,909 · `Moods` 0,893 · `Themes` 0,663 · `Styles` 0,617 · `Genres` 0,519 · `Relevance` 0,427 | Mecanismo: as labels foram construídas a partir das tags de emoção da AllMusic. `Relevance` é "o score devolvido pela AllMusic para a query que recuperou a faixa" (DATA_DICTIONARY). **Hipótese a verificar:** se as queries eram por mood, a relevância carrega o quadrante |
| 3.4 | Que proporção de 3.3 já era detetável pela leitura | Interseção da lista 2.3 com o topo de 3.3 | É um resultado, não uma correção da lista |
| 3.5 | Músicas por artista; músicas de teste que partilham artista | 776 artistas canónicos (59 escritos de mais de uma forma); **223 das 409 músicas de teste (54,5 %)** partilham artista com o resto; o quadrante maioritário do artista acerta em 70,4 % desses casos | Necessário em 8.3 e 14.4 |
| 4.1.1–4.1.6 | Duplicados por tipo, com as quatro evidências (IDs, artista + título, hash da letra, hash do áudio) | Tabela de grupos por tipo; lista dos que cruzam a fronteira de teste | Remix/edit/live: mesma canção, gravação diferente. Não é duplicado, mas fica no mesmo **grupo** na validação. Na fronteira retira-se a cópia do **treino**, nunca do teste (D009) |
| 4.2.1–4.2.3 | Mecanismo de cada coluna, **a partir dos dados** | Mapa de missing ordenado; taxa de missing por quadrante; comparação das linhas com e sem falta | 4.2.3: `Duration` (D008). A mediana é tentadora e errada se a falta depende do valor ou do quadrante; manter um indicador |
| 4.3.1–4.3.2 | Regras, sem estatística | `cleaning_rules.csv` (19 regras com contagens) | Regras de duas colunas: `ActualYear < LowestYear` (37 casos) e listas tag/peso com comprimentos diferentes |
| 4.4.1–4.4.6 | z vs MAD vs Tukey; k-means vs DBSCAN; registo isolado vs grupo; registo isolado que não viola regra nenhuma; extremos corretos; os quatro exemplos | Boxplots com os três critérios marcados; curva k-distance; cotovelo/silhouette; k-means e DBSCAN lado a lado nas mesmas 2D | Justificar parâmetros (eps pelo joelho da k-distance, k pela silhouette); escalar com mediana/IQR (L4, regra 2) |
| 4.5.1 | Capas repetidas ou em falta; excertos que não são o que dizem ser | Scatter largura × altura; distribuição das estatísticas de áudio; *perceptual hash* das capas | 109 músicas sem capa. Há capas repetidas entre treino e teste? Isso ameaça a avaliação? |
| 4.6.1–4.6.2 | Dataset limpo e custo de cada decisão | Tabela: decisão, linhas removidas, valores substituídos, informação perdida | O teste é limpo pelas mesmas regras, **ajustadas no resto** |
| 5.1–5.3 | Distribuição, rácio, classificador maioritário | 4,04:1; maioria = 39,7 % de accuracy e macro F1 ≈ 0,14; barras antes/depois | A accuracy e o micro-F1 deixam de informar |
| 6.1–6.4 | Os detetores avaliados como classificadores contra `truth/` | TP/FN/FP por família; barras de recall por família; **curva PR com o ponto de operação marcado**; veredicto dos 10 registos; *mask-and-recover* numa coluna (RMSE + viés) | `truth/` só aqui. 6.2 exige juízo humano registo a registo: reservar 1 h |

**Sequência de tarefas (A)**
1. **Qui 19:15.** Executar o `01_dados.ipynb` com nbconvert, registar todas as células que falham e corrigi-las uma a uma. Fechar a decisão D021.
2. **Qui 21:00.** Percorrer a tabela acima pergunta a pergunta. Para cada lacuna, acrescentar a célula de código que produz a evidência.
3. **Qui 23:00.** Expor `clean(metadata, families=...)` em `cleaning.py`, uma limpeza parametrizável por família de defeito, necessária em 9.4 (é a interface com C).
4. **Sex 09:00–13:00.** Escrever as respostas finais de 1–6, fechar 6.2 (os 10 veredictos) e dar a cada figura título, eixos e a frase que a lê.
5. **Sex à tarde.** Rever P2 e P3 como revisor e apoiar 9.4.

**Definition of done:** o notebook 01 executa sem erros num kernel novo; cada pergunta de 2.1 a 6.4 tem resposta sob o seu número; `clean_metadata.csv` e a tabela de custos são gerados pelo notebook; `truth/` não é usado antes da secção 6 (verificável por grep).

---

### P2 — Classificador, protocolo, pré-processamento (secções 7–9)
**Dono:** C · **Revisor:** A

| Pergunta | Resposta exigida | Evidência | Notas |
|---|---|---|---|
| 7.1–7.2 | Baseline com k = 5 e com k escolhido corretamente (nested); accuracy e macro F1 | Já calculado; falta a tabela dos hiperparâmetros escolhidos por fold | Onde divergem: um k grande favorece Q1, a accuracy sobe e o macro F1 desce (Q2/Q4 negligenciadas, L6 s12) |
| 7.3 | Porque é que escolher k nos folds que depois se reportam dá um número que não sobrevive ao teste | Demonstração nas mesmas 914 músicas: melhor de 64 combinações sem aninhar vs nested | L5 s15–16: o melhor de 64 scores ruidosos está enviesado para cima |
| 7.4 | O que significa a mudança do k ótimo | Tabela do k escolhido por condição (vai crescendo até 14) | Mudou a geometria do espaço: escala, densidade, dimensão efetiva |
| 8.1–8.4 | Estratificado vs artist-disjoint, gap, as duas perguntas, protocolo | 0,318 vs 0,310 (gap 0,008) no baseline | **Insight:** o gap é pequeno porque os metadados quase não identificam o artista. Repetir o Experimento 1 sobre a representação final (áudio/aprendida), onde o "efeito álbum" deve aumentar o gap. Reforça 8.4 e 14.4 |
| 9.1–9.5 | raw → cleaned → + imputação por coluna → + escala; uma linha por família de defeito | Tabela: passo, macro F1 ± dp, diferença, k escolhido | Desenho abaixo |

**Desenho recomendado do Experimento 2**
- **raw** = o baseline de 7 (colunas numéricas como lidas, mediana, sem escala).
- **cleaned** = regras de 4 aplicadas, colunas descartadas em 3 (leakage e catálogo: `Relevance`, `num_MoodsAll`, `Sample`, …) e anos convertidos para números.
- **imputed** = imputação por coluna, segundo as decisões de 4.2, com indicador onde a falta é informativa.
- **scaled** = mais um `StandardScaler` (ou `RobustScaler`, com justificação).
- **9.5, o caso que vale nota:** é provável que o passo *cleaned* **baixe** o score, porque retira `Relevance` (macro F1 0,427 sozinha) e `num_MoodsAll`. Reportar e manter: são campos que não existem para uma música nova (16.4) ou que carregam a label. Acrescentar uma linha de sensibilidade, "cleaned mantendo `Relevance`", para mostrar o preço exato da decisão.
- **9.3, caso concreto de ordem:** escalar antes de corrigir as 60 durações registadas em milissegundos (até 505 000) infla o desvio-padrão de `Duration` e comprime o intervalo normal para perto de zero, e o kNN deixa de "ver" a duração. Medir e mostrar.
- **9.4:** uma corrida por família de defeito (duplicados, sentinelas, unidades, datas, pares impossíveis, …) com o `clean(families=[f])` de A.

**Tarefas (C):** `src/experiments.py` com `run_condition()` (qui à noite) → `run_preprocessing.py` (qui à noite) → correr o E2 e o E1 complementar (sex de manhã) → escrever 7–9 no `02_protocol.ipynb` (sex de manhã).

**Definition of done:** cada condição fica registada em `experiments_log.csv` com média ± dp, accuracy, hiperparâmetros por fold, tempo e hash do commit; a mesma grelha (k ímpar de 1 a 31 × {euclidiana, manhattan} × {uniform, distance}) é usada em todas as condições.

---

### P3 — Representações (secção 10)
**Dono:** B · **Revisor:** A

**Arranque imediato, antes das 19:00** (comandos no Anexo A)
1. Acrescentar ao manifesto as 893 músicas restauráveis de `merge_original/` com `split = "restored"` (resolve T1).
2. Lançar em background os extratores pré-treinados: PANNs (retoma a partir de 467; observado ≈ 1,3 s/música, ≈ 40 min no total), MiniLM nas letras (≈ 5–10 min) e ResNet-50 nas capas (≈ 10 min).
3. Lançar o `build_matrix.py` para letras, capas e metadados (rápido) e depois para o áudio (**lento**: o `pyin` custa vários segundos por música). Medir os s/música nas primeiras 100. Se passar de 4 s, trocar `pyin` por `librosa.yin` com `fmin`/`fmax` documentados e registar a decisão.

| Pergunta | Resposta exigida | Evidência | Notas |
|---|---|---|---|
| 10.1 | ≥ 10 colunas por domínio; áudio 4 de 8 grupos, letra 3 de 4, capa 3 de 4; cada feature documentada (o que mede, como se calcula, parâmetros, eixo esperado) | Tabela de features gerada a partir das listas `DOCUMENTATION` dos módulos, mais **o Spearman de cada feature com `Valence` e com `Arousal` nas músicas de treino**, numa coluna "eixo confirmado?" | Os módulos cobrem 5 grupos no áudio, 4 na letra e 4 na capa. `av_values` só no treino e só aqui, como verificação, nunca como feature |
| 10.2 | ≥ 1 modelo congelado por domínio | Fichas: PANNs CNN14 (AudioSet), all-MiniLM-L6-v2 (sentence-transformers), ResNet-50 IMAGENET1K_V2 (torchvision): nome, versão, fonte | Ler o `models_used.json` escrito pelo extrator |
| 10.3 | Para que foi treinado cada modelo, e a que distância está da emoção | Uma linha por modelo, no formato do slide *For the project* da L9 | AudioSet = eventos sonoros; MiniLM = semelhança semântica; ImageNet = objetos, não estados de espírito |
| 10.4 | Input esperado, o que se fez para o cumprir e o que se perdeu | Sample rate, mono, janelas; chunks ou truncagem do texto; resize, crop, normalização | O que se perdeu: frequências acima de Nyquist, o estéreo, as bordas da capa, o texto além do limite de tokens |
| 10.5 | Codificação das colunas de tags (listas) e quais são utilizáveis | Multi-hot com o vocabulário ajustado no fold. No modelo final, nenhuma | `Moods*` = label; `Genres`/`Styles`/`Themes` = catálogo, ausentes numa música nova (16.4) |
| 10.6 | Garantia de que nada foi ajustado no teste | Declaração: os extratores são stateless e correm uma vez para todas as músicas; scaler, pesos, seleção e redução são ajustados nos folds de treino. Prova: `assert_test_lock` e a lista dos objetos ajustados | L9: "State what was fitted, and on which songs" |
| — | Outputs sugeridos | Uma matriz por domínio e família, com dimensão e custo (tempo de extração); distribuições por classe das features que melhor separam; matriz de correlação por domínio | |

**Definition of done:** `features/engineered_{audio,lyrics,covers,metadata}.csv` e as matrizes aprendidas cobrem 1323 + 893 = 2216 músicas; a tabela 10.1 está completa, com a coluna "eixo confirmado?"; existe a tabela de custos.

---

### P4 — Seleção, transformação e grelha (secções 11–12)
**Dono:** B · **Revisor:** C

| Pergunta | Resposta exigida | Evidência | Notas |
|---|---|---|---|
| 11.1 | Filtro, wrapper e embedded nas features engineered do treino; o overlap | Filtro: F-ANOVA ou mutual information. Wrapper: `SequentialFeatureSelector(KNeighborsClassifier())`. Embedded: regressão logística L1 ou random forest com permutation importance. Diagrama do overlap | O RFE não serve para kNN. Correr dentro de CV artist-disjoint |
| 11.2 | O embedded usa outro modelo. Isso importa? | Ranking do embedded vs ranking do wrapper | A utilidade é do par feature + modelo; o lasso guarda uma feature por grupo correlacionado (L11, regra 4) |
| 11.3 | Que método vai para a grelha, e quanto custaria o wrapper | O filtro, reajustado em cada fold de cada célula. Custo do wrapper: d + (d−1) + … + (d−k+1) subconjuntos × folds × células × valores de d | Calcular o número concreto para este caso |
| 11.4 | PCA e LDA; LDA dá no máximo C−1 = 3 dims; qual dos dois usa labels | Variância explicada vs número de componentes; projeções 2D por PCA e por LDA, coloridas por quadrante | LDA com `solver="eigen", shrinkage="auto"` (T3). Ambos dentro do fold |
| 11.5 | O que significa uma dimensão de um embedding | Coordenadas sem nome nem estabilidade: selecioná-las uma a uma pouco significa | L9, regra 5 |
| 11.6 | Concentração das distâncias | **Figura recomendada:** rácio entre a distância ao vizinho mais próximo e ao mais distante, em função de d, nas músicas de treino | Justifica comparar todas as representações à mesma d |
| 12 (grelha) | 3 representações × {selected, PCA, LDA} × d ∈ {3, 8, 16, 32} | 27 condições, cada uma em nested CV artist-disjoint, sempre nos mesmos folds | Especificação abaixo |
| 12.1–12.3 | Quem ganha, com que tratamento, a que d; quantas dimensões se podem cortar antes de o score mexer | Grelha completa; score vs d, uma linha por célula | |
| 12.4 | Como se juntaram os blocos sem o maior dominar | Padronizar cada bloco e multiplicar por 1/√p_bloco, para cada bloco ter a mesma variância total | Implementar em `src/blocks.py` como classe (T2, T5) |
| 12.5 | Que distância serve cada representação | A distância escolhida em cada fold, tabelada por representação | Já faz parte da grelha de hiperparâmetros |
| 12.6 | A melhor célula, repetida por domínio | Só áudio, só letra, só capa, só metadados | "Que domínio carrega o sinal?". A expectativa do brief é áudio → arousal e letra → valência (Louro et al.) |
| 12.7 | Custo de cada célula | Tempo de extração, de fit e de predict; dimensão; memória | A que preço a opção mais barata continua preferível |

**Especificação da célula:** um `ColumnTransformer` por bloco (imputer de mediana → `StandardScaler` → peso 1/√p), seguido do tratamento (`SelectKBest(f_classif, k=d)`, ou `PCA(d)`, ou `LDA(3)` com shrinkage) e do kNN. Mesma semente e mesmos grupos em todas as células, para que os folds sejam idênticos e as comparações emparelhadas.

**Custo estimado:** 27 células × 5 folds externos × (64 combinações × 3 folds internos) ≈ 26 000 fits de kNN em ~730 linhas. São dezenas de minutos com `n_jobs=-1`, por isso arrancar na sexta às 13:30 deixa margem.

**Definition of done:** `outputs/tables/grid12.csv` (todas as células × d, média ± dp, hiperparâmetros); a figura score vs d; a célula final escolhida pela regra D016 e registada no decision log.

---

### P5 — Balanceamento, modelo final e teste (secções 13–14)
**Dono:** C · **Revisor:** B

**Experimento 5, sobre a célula vencedora da grelha**

| Condição | Implementação | Cuidado |
|---|---|---|
| Sem tratamento | A célula tal como está | — |
| SMOTE | `imblearn.Pipeline`, com o SMOTE depois de imputar, escalar e reduzir, só no treino do fold | L12, regra 5 |
| Outro remédio (RUS) | `RandomUnderSampler` no mesmo ponto do pipeline | — |
| Ceiling | As 893 restauradas entram **só na parte de treino de cada fold**; os folds de validação são exatamente as mesmas 914 músicas das outras condições. Em artist-disjoint só entram restauradas cujo artista **não** está no fold de validação | Resolve T8: a comparação fica emparelhada e sem leakage de artista. As restauradas são limpas pelas mesmas regras |

| Pergunta | Resposta exigida | Evidência |
|---|---|---|
| 13.1 | Que proporção do gap ao ceiling recupera cada remédio | (remédio − sem tratamento) / (ceiling − sem tratamento), por condição |
| 13.2 | Q2 vs Q4: igualmente raras, comportamento diferente, explicado por classe | Recall por classe nas 4 condições e matriz de confusão. **Hipótese a verificar:** Q2 (energia negativa) separa-se pelo arousal; Q4 (calma positiva) sobrepõe-se a Q3 |
| 13.3 | O que implica um SMOTE baseado em vizinhos para um classificador de vizinhos | As amostras sintéticas ficam nos segmentos entre minoritárias e o kNN passa a encontrar as suas próprias interpolações. Figura: sintéticas entre as reais, em 2D |
| 13.4 | Demonstrar que reamostrar no sítio errado infla o resultado | SMOTE antes do split vs dentro do fold, nos mesmos folds, e a diferença medida (na L12, com 1-NN, o otimismo chega a +0,3) |

**Secção 14: sequência obrigatória**
1. **Sex 23:30 (G3).** Gravar `outputs/final_config.json` (representação, tratamento, d, sampler, grelha) e fazer commit com a tag `pre-test`. A partir daqui o pipeline não muda.
2. **Sáb 09:00.** Correr `python src/score_test.py`. O script escolhe os hiperparâmetros com o protocolo de 8 nas 914, faz o refit nas 914, prevê as 409 **uma vez**, grava `test_predictions.csv` e cria `outputs/TEST_SCORED.lock`; se o lock já existir, recusa correr. A (testemunha) confirma. Commit com a tag `test-scored`.
3. **14.3.** Macro F1 com **bootstrap** (2000 reamostragens, percentis 2,5 e 97,5) e accuracy com **Wilson**.
4. **14.4.** As três forças: escolher a melhor entre muitas condições (puxa a validação para cima, otimista); artistas partilhados (54,5 % do teste, puxa o teste para cima); teste pequeno (intervalo largo, pode ir em qualquer sentido). Dizer qual domina, com números: comparar o melhor score de validação com o do teste e com o E1 estratificado.
5. **14.5.** Precision, recall e F1 por classe, mais a matriz de confusão normalizada por linha. Que par se confunde, e se uma pessoa confundiria o mesmo. **Hipótese:** Q3/Q4 (partilham arousal baixo, e a valência é subtil no áudio).
6. **14.6.** Comparar com a classe maioritária (F1 0,143), com 7 (0,310 em artist-disjoint) e com os 81,74 % publicados. Esta última comparação **não é legítima**: dados danificados e subamostrados, partição, classificador e métrica diferentes.
7. **14.7.** Wilson por classe. O Q4 tem 41 músicas de teste, por isso o intervalo só permite conclusões grosseiras (ex.: 20/41 → [0,34; 0,64]).
8. **14.1.** Tabela gerada a partir de `experiments_log.csv`, nunca escrita à mão, com as colunas experiment, condition A, condition B, score A, score B, difference, hyperparameters e kept. Para os Experimentos 3 e 4, uma linha por leitura da grelha.
9. **Figuras.** Score vs k para o baseline e o pipeline final nos mesmos eixos (em CV, com o k escolhido marcado) e **um único gráfico das cinco experiências** (dot plot com intervalos).

**Definition of done:** o lock é criado uma única vez; a tabela 14.1 e todos os intervalos são gerados por código; nenhuma decisão posterior ao teste altera o pipeline.

---

### P6 — Interpretação (secção 15)
**Dono:** A · **Revisor:** B

| Pergunta | Método | Evidência |
|---|---|---|
| 15.1 | Permutation importance nas músicas retidas (o teste, depois de 14.2: é leitura, não ajuste), com os **blocos correlacionados baralhados em conjunto** (cada embedding é um grupo; as features engineered agrupam-se por grupo). Direção do efeito pela dependência parcial de P(arousal alto) = P(Q1) + P(Q2) e de P(valência positiva) = P(Q1) + P(Q4) | Ranking com barras de erro e com a direção do efeito |
| 15.2 | Duas músicas certas e duas erradas, explicadas pelos k vizinhos: quadrante, distância, artista e título de cada um | Quatro tabelas curtas, cada uma com uma frase de leitura. Verificar se o vizinho decisivo é **do mesmo artista** (liga a 8) |
| 15.3 | O modelo concorda com 3? Há leakage residual? | Confirmar que nenhuma coluna da lista 2.3 está no modelo. Se `Duration` ou `Year` estiverem, medir a sua importância |

Preparar o código na sexta sobre as previsões out-of-fold e correr no sábado sobre o teste, depois de G3 e de 14.2. L13, regra 3: uma importância mede a dependência do modelo, não uma causa.

---

### P7 — Deployment (secção 16)
**Dono:** B (features na app) + C (integração) · **Revisor:** A

| Pergunta | Resposta exigida | Evidência |
|---|---|---|
| 16.1 | Pipeline final dentro da app: metadados + áudio + letra + capa → quadrante + confiança | App a correr (`streamlit run app.py`) e captura de ecrã no notebook |
| 16.2 | O que a app espera de um pipeline, e o que teve de mudar | O contrato: `feature_row` com as mesmas chaves para todas as músicas; `make_pipeline()` com `predict`/`predict_proba`; `train()` sem argumentos; nada ajustado em `predict`. O que mudou: a limpeza dentro de `train()` (dedup, unidades, duplicados de fronteira), os transformadores em `blocks.py` e a cache dos embeddings |
| 16.3 | Dez músicas de teste pela app, com previsões idênticas às do notebook | Tabela das 10 músicas com previsão do notebook, previsão da app e probabilidades, mais a comparação dos **valores das features** (L13 s31: o skew deteta-se nos valores, não na métrica). Usar `checks.check_predictions_identical` |
| 16.4 | Que campos existiriam para uma música ainda fora de qualquer catálogo | `Artist`, `Title`, `Duration`, eventualmente `Year`, e os media. Não existiriam `Relevance`, as tags, `AllMusic Id`, `Sample` nem as datas de extração. Logo, o modelo não depende do catálogo (D010) |
| 16.5 | O que a app faz quando falta um campo | Número em falta → NaN → mediana do treino guardada no pipeline; capa em falta → `has_cover = 0` + imputação; letra em falta → `""`; áudio em falta → aviso explícito na resposta, por ser o domínio principal. Justificar cada caso |

**Regras (L13 s41):** entregar o pipeline ajustado, não só o modelo; versões pinadas; nada ajustado dentro da app. O `train()` da app treina exatamente nas mesmas 914 músicas limpas que o `score_test.py`, de preferência chamando o mesmo código.

---

## 5. Cronograma e gates

### Quinta-feira, 3 dez

| Hora | A — Dados | B — Representações | C — Protocolo & App |
|---|---|---|---|
| 18:00–18:45 | **Kickoff (todos):** ler este plano; pôr nomes em A/B/C; decidir D013–D021; commitar o estado atual | | |
| 18:45–19:15 | Executar o `01_dados.ipynb` (nbconvert) | Manifesto com as 893 restauradas; lançar a extração e o `build_matrix` (Anexo A) | `src/experiments.py`: `run_condition`, log, teste t corrigido |
| 19:15–23:30 | Corrigir as falhas do notebook 01; fechar as lacunas de 4.1–4.5; `clean(families=…)` | Validar as features em 20 músicas; tabela 10.1 com verificação dos eixos; `src/blocks.py`; LDA com shrinkage em `grid.py` | `run_preprocessing.py` (E2); `score_test.py` com lock (escrito, **não executado**); construtor do ceiling por fold |
| **23:30 · G1** | Notebook 01 corre sem erros | Extração ≥ 80 %; matrizes de letra, capa e metadados prontas | Runner do E2 pronto; commit |

### Sexta-feira, 4 dez

| Hora | A | B | C |
|---|---|---|---|
| 08:30–08:45 | **Stand-up:** estado do G1 e bloqueios | | |
| 08:45–13:00 | Respostas finais 1–6; 6.2 (10 veredictos); figuras | 10.2–10.6 (fichas dos modelos, tags, 10.6); 11.1–11.6 | Correr o E2 e o 9.4 por família (com A); E1 sobre a representação final; escrever 7–9 |
| **13:00 · G2** | Rascunho completo de 1–6 | Matrizes completas (2216 músicas); 11 fechado | 7–9 fechados; grelha pronta a arrancar |
| 13:30–19:00 | Rever P2 e P3; código de 15 sobre as previsões OOF | Grelha 12 (lança e monitoriza com C); 12.4–12.7; 12.6 por domínio | Grelha; escolha da célula final pela regra D016 |
| 19:00–23:30 | Revisão editorial de 01–02; 3.4 | Funções `STUDENT:` da app com os módulos de `src/`; `python student_pipeline.py` | E5 (13.1–13.4); rascunho da 14.1 a partir do log; `final_config.json`; ensaio de execução limpa só de 01–02 |
| **23:30 · G3** | | | **Pipeline congelado: commit + tag `pre-test`** |

### Sábado, 5 dez

| Hora | A | B | C |
|---|---|---|---|
| 09:00–09:30 | Testemunha do teste | | **`score_test.py`, uma única vez** → tag `test-scored` |
| 09:30–13:00 | 15.1–15.3 | 16.1–16.3: app com o pipeline final; as 10 músicas | 14.3–14.7; score vs k; gráfico das 5 experiências; 14.1 final |
| **13:00 · G4** | **Todos os números são finais. A partir daqui só texto, formatação e correções.** | | |
| 13:00–16:30 | Escrever 15; editor-chefe: coerência de 01–04 | 16 e README da app; README geral (índice, uso de IA) | Escrever 13, 14, 16.4–16.5 |
| 16:30–18:30 | Revisão cruzada (ler o que não escreveu) | Revisão cruzada | **Execução limpa:** venv novo a partir de `requirements.txt` → `run_all.py` → comparar os números-chave com os commitados |
| 18:30–20:00 | **Todos:** checklist da §12, item a item; só correções | | |
| 20:00–20:45 | **Todos:** empacotar; abrir o zip noutra pasta e verificar; confirmar o tamanho contra o limite do Inforestudante | | |
| **21:00** | **SUBMETER** e guardar o comprovativo | | |
| 21:00–23:59 | Margem: só itens vermelhos; ressubmeter se a plataforma o permitir | | |

---

## 6. Normas técnicas (valem para todo o código)

1. **Test lock em todos os runners.** Cada script começa com `assert_test_lock(manifest, test_ids)`. As 409 músicas só são lidas por `score_test.py`, pela secção 15 e por 16.3.
2. **Uma única fonte de verdade para os resultados.** Cada condição é escrita em `experiments_log.csv` (experimento, condição, representação, tratamento, d, sampler, protocolo, macro F1 média e dp, accuracy média e dp, hiperparâmetros por fold, tempo, commit, timestamp). As tabelas de 9, 12, 13 e 14.1 são **geradas** a partir deste log.
3. **Comparações emparelhadas.** Mesma semente (`SEED = 0`) e mesmos grupos, logo folds idênticos entre condições. Calcular a diferença fold a fold e aplicar o teste t corrigido de Nadeau–Bengio (L13 s9–10). Reportar a diferença com intervalo, não apenas o p.
4. **Tudo o que aprende com os dados está no pipeline:** imputer, scaler, pesos de bloco, vocabulário, seleção, PCA, LDA, SMOTE/RUS. Nada é ajustado fora do fold.
5. **Reprodutibilidade.** Seeds fixas (numpy, sklearn, torch), `requirements.txt` pinado, caminhos relativos via `config.py`, nenhum caminho absoluto do Windows.
6. **Serialização.** Nenhum `lambda` dentro de pipelines. Os transformadores custom ficam em `src/blocks.py`, copiado para `base_app/`.
7. **Commits em cada gate**, com mensagens `G1:`, `G2:`, … e as tags `pre-test` e `test-scored`. O histórico prova a ordem dos acontecimentos.

---

## 7. Onde se ganha a nota (critérios do brief, §18)

| Critério | Peso | O que distingue uma nota máxima | Partes |
|---|---|---|---|
| Preparação dos dados e justificação | 20 % | Cada decisão de limpeza tem evidência, custo (4.6.2) e medição contra `truth/` (6); a distinção erro/outlier está ilustrada com os quatro exemplos | P1 |
| Features, representações, seleção | 20 % | O eixo esperado de cada feature é **verificado**; fichas dos modelos completas; três seletores comparados; blocos equilibrados; comparação sempre à mesma d | P3, P4 |
| Protocolo e avaliação honesta | 20 % | Nested, artist-disjoint, emparelhado e corrigido; teste pontuado uma vez, com prova (lock + tags); leaks demonstrados em 7.3 e 13.4 | P2, P5 |
| Interpretação e leitura crítica | 20 % | Cada número tem a frase que o lê; 14.4 com as três forças quantificadas; 13.2 por classe; 15 com vizinhos e direção do efeito | P5, P6 |
| Deployment | 10 % | As 10 músicas dão previsões **e** valores de features idênticos; os campos em falta estão justificados | P7 |
| Relatório e código | 10 % | Os notebooks executam limpos; README com índice; nenhuma exploração órfã | Todos |

*"Marks are earned by the reasoning, not by the accuracy."* Um score modesto bem explicado vale mais do que um score alto que não se consegue explicar.

---

## 8. Normas de redação das respostas

Cada resposta fica sob o número exato da pergunta (ex.: `### 9.2`) e tem quatro tempos:

1. **Afirmação:** a resposta numa frase.
2. **Evidência:** o número, com dispersão ou intervalo, produzido por uma célula visível (ex.: "macro F1 0.310 ± 0.041, 5 artist-disjoint folds").
3. **Leitura:** a frase que lê a figura ou a tabela. O brief: *"A figure or a table is not an answer without the sentence that reads it."*
4. **Consequência:** a decisão tomada e onde volta a aparecer (ex.: "the rest of the project therefore uses…, see 14.4").

**Regras:** 3 a 8 frases por pergunta; terminologia fixa (condition, fold, artist-disjoint, macro F1); números com 3 casas decimais; nunca "melhor" sem intervalo; nenhum resultado de teste antes da secção 14; apagar a exploração que não sustenta uma resposta; citar o slide quando o argumento vem da aula (ex.: "L5 s17").

---

## 9. Controlo de qualidade

**Verificações automáticas, em cada gate:**

```powershell
.venv\Scripts\python src\checks.py     # test lock, manifesto, colunas proibidas no modelo
.venv\Scripts\python -m jupyter nbconvert --to notebook --execute notebooks\01_data.ipynb --output-dir outputs\executed
# (repetir para 02, 03 e 04 à medida que existirem; 16.3 a partir de G4 com check_predictions_identical)
```

**Acrescentar a `checks.py`:**
1. nenhuma coluna da lista 2.3 aparece em `final_config.json`;
2. `truth/` só é referenciado na secção 6;
3. `TEST_SCORED.lock` foi criado uma única vez, depois da tag `pre-test`;
4. contagem automática dos headings `### X.Y`: todas as perguntas de 2.1 a 16.5 estão presentes.

**Revisão cruzada:** cada parte é revista por alguém que não a escreveu, com uma pergunta em mente: *"isto aguentava uma defesa oral?"* O revisor corre o código; não se limita a lê-lo.

---

## 10. Registo de riscos

| # | Risco | Prob. | Impacto | Mitigação | Dono |
|---|---|---|---|---|---|
| R1 | As features de áudio engineered são lentas (`pyin`) | Alta | Alto | Lançar hoje à noite; medir s/música; trocar por `yin` se passar de 4 s | B |
| R2 | A extração PANNs volta a parar | Média | Alto | É retomável; correr em background com log; verificar às 21:00 e às 23:00 | B |
| R3 | A grelha é demasiado lenta | Baixa | Médio | `n_jobs=-1`; matrizes em cache; se preciso, cortar d = 32 em PCA/selected | C |
| R4 | LDA singular nos 4480 dims | Média | Médio | `shrinkage="auto"` | B |
| R5 | App e notebook dão resultados diferentes | Média | Alto | Fonte única de features (D020); comparar os valores das features | B/C |
| R6 | Ajuste acidental no teste | Baixa | **Anula a secção** | Lock, asserts, tags git, testemunha | C |
| R7 | O gerador sobrescreve o notebook 01 | Média | Médio | D021 | A |
| R8 | A execução limpa falha no sábado | Média | Alto | Ensaio parcial na sexta à noite (01–02); pesos dos modelos documentados (~520 MB de cache) | C |
| R9 | O pacote excede o limite de upload | Média | Alto | Não incluir `dataset/`, `.venv/` nem a cache dos modelos; confirmar o limite **hoje** | A |
| R10 | Um elemento fica indisponível | Baixa | Alto | O revisor de cada parte consegue continuá-la; tudo commitado em cada gate | Todos |
| R11 | Conhecimento concentrado numa pessoa, defesas fracas | Média | **Multiplica a nota** | §13 | Todos |

---

## 11. Plano de contingência (cortar por esta ordem)

1. d = 64 (fica {3, 8, 16, 32}).
2. O bónus de correção de prior em 13 (fica o RUS).
3. O E1 complementar sobre a representação final (fica só o do baseline).
4. O wrapper corre uma única vez em 11.1, com poucos valores de d.
5. Trocar `pyin` por `yin`, ou cobrir a melodia só com chroma.
6. Reduzir figuras sugeridas mas não exigidas (ex.: a matriz de dispersão passa a cobrir só as 8 colunas principais).

**Nunca cortar:** o test lock e o teste pontuado uma vez; a exclusão do leakage; nested CV com a mesma grelha; macro F1 com dispersão; a grelha 12 e a tabela 14.1; as 4 condições de 13, incluindo o ceiling; os intervalos de 14; as 10 músicas idênticas de 16; a execução limpa.

---

## 12. Checklist de submissão

**Conteúdo**
- [ ] Todas as perguntas de 2.1 a 16.5 estão respondidas sob o seu número (contagem automática)
- [ ] A lista de 2.3 está datada antes de 3.3
- [ ] A grelha 12 está completa (todas as d; LDA a 3) **e** existe a tabela 14.1, ambas geradas por código
- [ ] O teste foi pontuado uma única vez (lock + tags, com `pre-test` antes de `test-scored`)
- [ ] Intervalos: bootstrap para o macro F1, Wilson para as proporções e para cada classe
- [ ] 13 tem as 4 condições, recall por classe e a demonstração do leak
- [ ] 15 tem permutation importance por grupos, direção do efeito e as 4 explicações por vizinhos
- [ ] 16.3 tem as 10 músicas com previsões idênticas

**Código**
- [ ] O `run_all.py` corre num venv novo, e os notebooks são entregues **com outputs**
- [ ] `requirements.txt` pinado; seeds fixas; sem caminhos absolutos
- [ ] `base_app/` inclui `model.joblib`, `blocks.py` e instruções de execução
- [ ] O `README.md` tem o índice pergunta → notebook, a ordem e o tempo de execução, onde colocar o dataset e uma declaração breve do uso de IA (boa prática de transparência; confirmar com o docente se existe regra)

**Pacote**
- [ ] Sem `dataset/`, `.venv/` nem caches; tamanho abaixo do limite
- [ ] O zip foi aberto e verificado noutra pasta
- [ ] O comprovativo de submissão está guardado

---

## 13. Preparação da defesa individual

A defesa **multiplica** a nota do projeto (uma defesa a 0 % deixa o projeto a 0) e é individual. Cada elemento tem de saber defender **todas** as partes, não só a sua.

- **Sáb, 13:00–16:30 (durante a escrita):** cada dono explica a sua parte aos outros dois em 10 minutos.
- **Domingo, 6 dez:** sessão de 2 h de perguntas cruzadas. Banco mínimo de perguntas:
  1. Porque é que `Moods` é leakage por construção, e porque é que `Relevance` também é suspeita?
  2. Porque é que o protocolo é artist-disjoint, se o teste não foi construído por artista?
  3. O que é uma "condição", e porque é que não se congela o k?
  4. Porque é que o PCA e o LDA têm de estar dentro do fold? Qual dos dois vaza labels?
  5. Porque é que todas as representações se comparam à mesma dimensão?
  6. Como impediram que o bloco aprendido dominasse a distância?
  7. O que mede o ceiling, e porque é que as músicas restauradas só entram no treino?
  8. Porque é que um SMOTE antes do split infla o score, sobretudo num kNN?
  9. Qual das três forças de 14.4 domina aqui, e como o sabem?
  10. Como provam que a app aplica as mesmas transformações que o notebook?
  11. Que decisão baixou o score e foi mantida? Porquê?
  12. O que permite `truth/` concluir sobre as colunas sem ground truth?

---

## Anexo A — Comandos de arranque (correr antes das 19:00)

```powershell
cd C:\Users\Utilizador\Desktop\4ano\ecac\projeto

# 0. Guardar o estado atual (rever o que entra antes de commitar)
git status
git add notebooks/01_dados.ipynb src/make_notebooks.py docs/
git commit -m "G0: estado de 3 dez antes do plano final"

# 1. Embeddings pré-treinados: retomável. Correr numa janela própria e deixar a correr.
cd base_app
..\.venv\Scripts\python -m ecac_extractors extract --media ..\dataset\dataset --out ..\features --audio-tags
cd ..

# 2. Features engineered, DEPOIS de acrescentar as 893 restauradas ao manifesto (lacuna T1)
.venv\Scripts\python src\build_matrix.py --domains metadata lyrics covers
.venv\Scripts\python src\build_matrix.py --domains audio     # lento: medir s/música nas primeiras 100
```

> O extrator processa todos os ficheiros de `dataset/dataset/` (2217 áudios), por isso já cobre as músicas restauradas do ceiling. O `build_matrix.py` só cobre o que estiver no manifesto, daí o passo T1 antes do ponto 2.
