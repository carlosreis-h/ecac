# Registo de decisões — ECAC / MERGE

Uma linha por decisão importante. **Data, secção, decisão, evidência, responsável, revisor, estado.**
Estado: `proposta` → `aceite` → `revista` (ou `rejeitada`).

| ID | Data | Secção | Decisão | Evidência | Responsável | Revisor | Estado |
|---|---|---|---|---|---|---|---|
| D001 | 2026-12-03 | 1, 8, 14 | Trancar as 409 músicas de `test_songs.csv`; nenhum ajuste no teste; teste pontuado uma vez em 14.2 | Brief 1, 8, 14; L5 s7; L13 s13 | C | A | aceite |
| D002 | 2026-12-03 | 4.1 | Deduplicar as 25 linhas A1 antes do split; manter uma linha por `Audio_Song` | `duplicates_exact.csv`; truth A1 | A | C | aceite |
| D003 | 2026-12-03 | 4.1, 8 | Canonicalizar `Artist` (lower, strip, colapsar espaços, remover pontuação) para o GroupKFold; não usar `Artist` como feature | A2; L3 s9; L5 s13 | A | C | aceite |
| D004 | 2026-12-03 | 2.3, 3, 10 | Excluir `Moods`, `MoodsAll`, `MoodsAllWeights`, `num_MoodsAll` do modelo | Brief p2; L7 s19; L2 s64 | A/B | C | aceite |
| D005 | 2026-12-03 | 10.2 | Usar os extractores fornecidos **frozen**: PANNs CNN14, MiniLM-L6-v2, ResNet-50; sem fine-tuning | Brief 10.2; extractores README; L9 s9 | B | C | aceite |
| D006 | 2026-12-03 | 17 | Ambiente Python 3.12; `requirements.txt` pinado; seeds fixas | Base app README; extractores README | C | A | aceite |
| D007 | 2026-12-03 | 17 | Notebook como relatório (Markdown sob o número de cada pergunta, outputs incluídos) | Brief “Work and delivery” | Todos | Todos | aceite |
| D008 | 2026-12-03 | 4.2 | `Duration` não é imputada pela mediana; é MNAR e os valores em falta são mais longos; usar indicador + imputação condicional/sensibilidade | L3 s25–37; truth B1 | A | C | aceite |
| D009 | 2026-12-03 | 4.1 | Duplicados na fronteira: retirar do **treino** o par do teste (Godsmack/Hank Ballard/Hank Williams/Gloria Estefan), nunca alterar o teste | Áudio/letra hashes; brief 4.1.4 | A | C | aceite |
| D010 | 2026-12-03 | 16.4 | O modelo final não depende de campos de catálogo (Relevance, Moods, Genres, Styles, Themes, Appearances, AllMusic Id, Sample) | Brief 16.4; L13 s32; base app README | C/B | A | aceite |
| D011 | 2026-12-03 | 12 | A coluna “selected” da grelha usa um filtro (F/MI) refitado em cada fold; o wrapper corre uma vez em 11.1; o embedded usa lasso/RF | L11 s19–21; custo do wrapper | B | C | aceite |
| D012 | 2026-12-03 | 13 | Resampling só no treino de cada fold, depois de imputar/escalar; nada no teste; ceiling restaurado só no treino | Brief 13; L12 s32–34 | C | A | aceite |
| D013 | 2026-12-03 | 17 | Notebooks como relatório: `01_data`, `02_protocol`, `03_representations`, `04_final`, gerados por `src/make_*.py`, respostas em `src/answers_part*.py` | Brief "Work and delivery" | Todos | Todos | aceite |
| D014 | 2026-12-03 | 17 | Língua do relatório: inglês | Brief e perguntas em inglês | Todos | Todos | aceite |
| D015 | 2026-12-03 | 8.4 | Protocolo de todo o resto: artist-disjoint (`StratifiedGroupKFold`, grupos = `cleaning.canonical_artist`), no loop externo e no interno | App recebe artistas novos; E1 | C | A | aceite |
| D016 | 2026-12-03 | 12 | Regra de escolha da célula final, escrita antes de correr a grelha: maior macro F1 médio; se uma célula mais barata (menos dimensões ou features mais baratas) estiver a menos de 1 DP, escolhe-se essa | L2 (forking paths) | B | C | aceite |
| D017 | 2026-12-03 | 14.1 | Coluna *kept*: diferença positiva com intervalo do t corrigido (Nadeau–Bengio) acima de zero, ou exigida por protocolo, leakage ou deployment | L13 regra 2 | C | B | aceite |
| D018 | 2026-12-03 | 12 | d ∈ {3, 8, 16, 32}; LDA só a d = 3 (C − 1) | Brief 12 | B | C | aceite |
| D019 | 2026-12-03 | 13 | Outro remédio: RandomUnderSampler; SMOTE e RUS como passo de pipeline imbalanced-learn, depois da redução, antes do kNN | L12 | C | A | aceite |
| D020 | 2026-12-03 | 16 | Uma só implementação das features: `src/song_features.py` (app) usa as mesmas funções que construíram as matrizes; `base_app/student_pipeline.py` importa `../src` | L13 s31 (skew) | B | C | aceite |
| D021 | 2026-12-03 | 1–6 | O notebook 01 é gerado por `src/make_notebooks.py`; editar o gerador, nunca o notebook à mão | Evita sobrescrever | A | C | aceite |
| D022 | 2026-12-03 | 4.3 | As regras saem só do `DATA_DICTIONARY.md` (excerto de 30 s → duração < 30 é minutos; lacuna 656–52 000 s → milissegundos; anos com 4 dígitos e não futuros). Os máximos do `merge_original/` deixaram de ser usados como regra (eram a resposta por outra via): H3/H4/H5 passam a outliers | Auditoria de 3/12; brief 1 | A | C | aceite |
| D023 | 2026-12-03 | 4.1 | Saem do conjunto de ajuste 4 músicas de treino: 3 cópias (áudio ou letra idênticos) de músicas de teste e 1 gravação duplicada dentro do treino; ficam 910 | `outputs/tables/training_exclusions.csv` | A | C | aceite |
| D024 | 2026-12-03 | 4.1.5, 8 | Chave canónica do artista: minúsculas, pontuação e espaços normalizados, "X, The" → "The X", "&" → "and"; a mesma função na limpeza e no GroupKFold | 3.5, 4.3 | A | C | aceite |
| D025 | 2026-12-03 | 4.4 | Deteção multivariada com distância só nas coordenadas partilhadas (`nan_euclidean`); músicas com menos de 2 dos 5 valores ficam fora; imputar a mediana criava registos falsamente isolados | 4.4.4 (Buck Owens, artefacto) | A | C | aceite |
| D026 | 2026-12-03 | 10 | Metadados do modelo: só campos de uma música fora de catálogo (`duration_sec`, `year`, indicadores, estatísticas do título); retirados `is_old_extraction` e `artist_song_count` (este contava sobre as 914 fora do fold) | 16.4; L7 regra 1 | B | C | aceite |
| D027 | 2026-12-03 | 10.1 | Léxico de Warriner et al. (2013) em `data/warriner.csv` (13 905 palavras) para a valência/arousal lexical das letras | Referência [4] do brief; L8 | B | A | aceite |
| D028 | 2026-12-03 | 12 | A representação *learned* contém só os três embeddings; os metadados são features engineered | Brief 10.1 | B | C | aceite |
| D029 | 2026-12-03 | 11.4, 12 | LDA regularizada própria (`src/lda.py`): covariância intra-classe agregada com encolhimento de Ledoit–Wolf, resolvida no espaço das músicas de treino (Woodbury). Verificada contra a solução direta: peso de encolhimento igual ao do scikit-learn e projeções idênticas (correlação 1). O `LinearDiscriminantAnalysis(eigen, auto)` levava ~100 s por ajuste em 4480 colunas (33 min por célula); esta leva ~2 s. Decidido antes de escolher a célula final; toda a grelha foi recalculada com ela | Tempo medido da célula *learned \| LDA*; teste de equivalência | B | C | aceite |
| D030 | 2026-12-03 | 10.1 | `glcm_entropy` passa a ser a entropia do GLCM (antes calculava a *dissimilarity*, por engano); matriz das capas recalculada | Revisão do código | B | A | aceite |
| D031 | 2026-12-03 | 13, 14.2 | Sem remédio de balanceamento no pipeline final: o melhor remédio (RUS) dá +0.002 [−0.019, +0.023] contra nenhum, e D017 não o mantém. A configuração final (`learned \| LDA \| d=3`, sampler `none`) foi escrita pela célula 14.2 do notebook 04 às 23:52:11, depois de a Experiência 5 correr (23:41–23:44); o teste foi pontuado uma vez às 23:52:50 (`outputs/TEST_SCORED.lock`, com o SHA-256 da configuração) | `experiments_log.csv`; lock | B | A | aceite |
| D032 | 2026-12-04 | 16.1 | Confiança da aplicação: fração das 15 músicas de treino mais próximas (no espaço do kNN) que têm o quadrante previsto (`final_model.confidence`). Com k = 1 as probabilidades do kNN são 0 ou 1 e não servem de confiança; a app devolve-as na mesma, como o contrato pede. Verificada fora do fold nas 910 antes de a usar; não ajusta nada | Notebook 04, 16.1 | B | C | aceite |

## Decisões pendentes

- Nenhuma de método. A célula final e o remédio de balanceamento saíram das regras D016 e D017, aplicadas pelo notebook 04 (D031).
- As decisões que estavam em `proposta` foram fechadas em `aceite` a 4 de dezembro, cada uma
  confirmada no código entregue: D003 (`cleaning.canonical_artist` usado por
  `evaluation.build_artist_groups`), D005 (`base_app/ecac_extractors/`, sem fine-tuning),
  D007 (quatro notebooks executados), D008 (`duration_missing` mais NaN no
  `features_metadata`, sem mediana global), D009 e D023 (4 músicas de treino retiradas, em
  `training_exclusions.csv`), D010 (`src/checks.py`, 4480 colunas, nenhuma de catálogo) e
  D011 (`SelectKBest` dentro do pipeline de cada fold).
