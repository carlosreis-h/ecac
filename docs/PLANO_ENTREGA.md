# Plano de entrega — ECAC / Music Emotion Recognition

> **Substituído por [PLANO_FINAL.md](PLANO_FINAL.md)** (v2.0, 3 dez 2026, 18:00). Este documento fica apenas como histórico: o cronograma abaixo começava às 04:30 de 3/12 e já não corresponde ao estado do projeto.

**Entrega:** sábado, 5 de dezembro de 2026, 23:59 (Inforestudante).
**Grupo:** 3 pessoas.
**Equipa:** A — Dados & Qualidade · B — Features & Representações · C — Avaliação, Modelo & App.
**Regra:** o brief manda; os slides ensinam o método. Quando divergem, ganha o brief.

---

## 0. Princípios que não se negociam

1. **Teste trancado:** 409 músicas de `test_songs.csv`. Nenhum imputer, scaler, encoder, vocabulário, PCA, LDA, seleção, SMOTE, threshold ou hiperparâmetro é ajustado nelas. O teste é pontuado **uma vez**, em 14.2.
2. **`truth/` só na secção 6.** Nunca guia a limpeza.
3. **`Arousal`/`Valence` são alvo**, nunca features.
4. **`Moods`/`MoodsAll`/pesos são leakage direto.** As labels MERGE foram construídas a partir de tags de emoção da AllMusic.
5. **`Artist` não é feature.** É a chave de grupo para a validação artist-disjoint.
6. **Tudo o que aprende é passo da pipeline**, ajustado no treino de cada fold.
7. **Mesma grelha e mesmo protocolo** em todas as condições.
8. **Macro F1** é a métrica principal, com média e dispersão; accuracy ao lado.
9. **Cada número/figura do relatório é produzido pelo código entregue.**
10. **Se um passo baixar a métrica mas for necessário** para proteger contra erro/leakage, mantém-se e explica-se.

---

## 1. Divisão de responsabilidades

| Elemento | Secções | Entrega principal | Revisão cruzada |
|---|---|---|---|
| **A — Dados & Qualidade** | 1–6 | Manifesto, inventário, EDA, duplicados, faltas, erros, outliers, media, dataset limpo, avaliação com `truth/`, distribuição de classes | Revê a limpeza de C e as features de B |
| **B — Features & Representações** | 10–12 | Features desenhadas (áudio/letra/capa/metadados), extractores frozen, documentação, seleção, PCA/LDA, grelha 12, custos | Revê o protocolo de C e a limpeza de A |
| **C — Avaliação, Modelo & App** | 7–9, 13–16 | Baseline, protocolo, pré-processamento, balanceamento, modelo final, teste, interpretação, app, 10 músicas | Revê a grelha de B e a avaliação de A |
| **Todos** | 17–18 | Relatório/notebook, execução limpa, pacote final, defesa | Revisão cruzada obrigatória |

Cada decisão importante tem **responsável, revisor, evidência e data** no `docs/DECISION_LOG.md`.

---

## 2. Calendário dia-a-dia

> Horas em Portugal (UTC). O dia 3 já está a avançar; a Fase 0 deve começar imediatamente.

### Dia 1 — quinta, 3 de dezembro

| Hora | A — Dados & Qualidade | B — Features & Representações | C — Avaliação, Modelo & App |
|---|---|---|---|
| **04:30–06:00** | Confirmar `docs/LEAKAGE_SUSPECTS.md`; ler `DATA_DICTIONARY.md`/`IMBALANCE.md`; abrir `01_dados.ipynb` | Confirmar extractores e cache; correr `ecac_extractors check`; lançar `extract` em background | Criar venv 3.12; instalar requirements; correr `src/make_manifest.py`; verificar 914/409 |
| **06:00–12:00** | 1–2: inventário das 27 colunas, tipos Stevens, identificadores/administrativos, junções; 2.3 lista datada; 3.1–3.2 tabela por coluna; 3.5 artistas | Scripts de features à mão: áudio (librosa), letra (TF-IDF/sentimento), capa (HSV/GLCM/LBP); testar em 5 músicas; tabela de documentação | `src/evaluation.py`: nested CV, Stratified/GroupKFold, grelha k=1..31, Euclidiana/Manhattan, uniform/distance, macro F1, accuracy, bootstrap/Wilson; baseline 7 |
| **12:00–13:00** | **Sync 1:** manifesto, leakage list, primeiros números; bloquear decisões | **Sync 1:** estado da extração; features que já correm | **Sync 1:** baseline e protocolo; riscos |
| **13:00–19:00** | 3.3–3.4 associações/leakage; 4.1 duplicados (IDs, artista/título, hash letra/áudio); 4.2 mecanismos de missing | Features à mão para todas as 2216 músicas; validar eixo esperado contra Arousal/Valence no treino; documentar grupos | 8: stratified vs artist-disjoint; 9: runner raw→clean→impute→scale; 13: código de SMOTE/RUS/ceiling |
| **19:00–24:00** | 4.3 erros (regras/tabela); 4.4 outliers (z/MAD/Tukey, k-means/DBSCAN); 4.5 media; 4.6 dataset limpo v1 + custos; 5 classes | 10.2–10.6: model cards, carregar embeddings, juntar/normalizar blocos, garantir test lock; 11: filtro/wrapper/embedded | 6: truth como classificador (TP/FN/FP), PR curve, 10 registos, imputação mask/recover; cross-review da limpeza |
| **23:59** | **Gate 1:** manifesto congelado; leakage list datada; `clean_metadata_v1.csv`; tabela de custos | **Gate 1:** matrizes de features v1; documentação; extractores prontos | **Gate 1:** baseline, protocolo, truth evaluation v1; asserts de test lock |

### Dia 2 — sexta, 4 de dezembro

| Hora | A | B | C |
|---|---|---|---|
| **08:00–13:00** | Fechar 4.6/5/6; figuras e tabelas; escrever 1–6 no notebook/relatório | 11: seleção (filtro/wrapper/embedded), PCA/LDA, variância explicada, projeções 2D; 12: montar grelha 3×3×d | 9 por família de defeitos; 13: quatro condições + ceiling; recall por classe; demo de resampling no lugar errado |
| **13:00–14:00** | **Sync 2:** resultados da grelha; escolher células promissoras; decidir candidato a pipeline final | **Sync 2:** custo/tempo da grelha; reduzir se necessário | **Sync 2:** balanceamento; tabela 14.1 esqueleto |
| **14:00–20:00** | Escrever 1–6; verificar que cada número/figura vem do código; ajudar B com custos | Correr a grelha; 12.5 distâncias; 12.6 por domínio; custo; escolher a melhor célula | Fechar 13; modelo final candidato; nested CV nas 914; script de teste (não correr); 15: permutation importance/vizinhos |
| **20:00–24:00** | Cross-review da avaliação com truth de C; checklist de execução limpa | Cross-review da grelha/modelo de C; documentar a representação final | Tabela 14.1 draft; validação final; preparar integração da app |
| **23:59** | **Gate 2:** 1–6 draft; figuras/tabelas | **Gate 2:** grelha completa; melhor célula; custos | **Gate 2:** 13 fechado; 14.1 draft; candidato final |

### Dia 3 — sábado, 5 de dezembro

| Hora | A | B | C |
|---|---|---|---|
| **08:00–11:00** | Fechar 1–6; referências; formatar | Fechar 10–12; documentação de features; custos; cross-review | Fechar 13–14; **pontuar o teste uma vez**; bootstrap/Wilson; per-class/confusão; comparações; score vs k; gráfico das 5 experiências |
| **11:00–13:00** | Apoiar 15 (significado das features/eixos); cross-review | Implementar `audio_features`, `lyric_features`, `cover_features`, `make_pipeline`; correr `student_pipeline.py`; 10 músicas | 15: permutation importance, 2 acertos + 2 erros, leakage check; 16: app |
| **13:00–14:00** | **Sync 3:** pipeline final congelada; app a correr | **Sync 3:** 10 músicas iguais ao notebook | **Sync 3:** tabela 16.3; campos em falta |
| **14:00–18:00** | Montar relatório 1–6; verificar 12 páginas/notebook; referências | Tabela das 10 músicas; README da app; cross-review | Escrever 13–16; 10 músicas; execução limpa |
| **18:00–21:00** | **Todos:** montar notebook/relatório final; executar de ponta a ponta em ambiente limpo; corrigir erros; confirmar grelha 12 + tabela 14.1; confirmar figuras/tabelas; requirements/seeds | | |
| **21:00–22:30** | **Todos:** revisão final contra o checklist do professor; zip; submeter no Inforestudante | | |
| **22:30–23:59** | **Buffer:** só corrigir o que estiver vermelho; não acrescentar âmbito | | |

---

## 3. Onde usar Fable e Opus

> Interpretação: **Opus** = modelo de raciocínio forte, para desenho, auditoria e argumentação; **Fable** = modelo rápido de código/automautomação, para boilerplate. Se “Fable” for outra ferramenta, mantém a mesma lógica: raciocínio vs execução.

| Tarefa | Modelo | Como pedir | O que a pessoa faz |
|---|---|---|---|
| Desenhar o protocolo de validação, nested CV, grelha e critérios de escolha | **Opus** | “Lê brief 7–9 e L5/L10; propõe o protocolo em pseudocódigo; aponta riscos de leakage; não inventes números.” | Valida contra o brief; implementa e testa |
| Auditar a lista de leakage e a limpeza | **Opus** | “Lê `LEAKAGE_SUSPECTS.md`, `DATA_DICTIONARY.md` e brief 2.3/3.3; faz uma auditoria adversarial; diz o que falta e o que é exagero.” | Decide com evidência; regista no decision log |
| Escrever funções de features (áudio/letra/capa) | **Fable** | “Implementa esta função com chaves fixas, NaN quando falta ficheiro, parâmetros X; inclui teste em 3 ficheiros; não alteres a pipeline.” | Revê, corre, compara com a documentação |
| Gráficos, tabelas, formatação de notebooks | **Fable** | “Gera código matplotlib/seaborn para este DataFrame; eixos, legenda, título; sem dados inventados.” | Confirma os números contra o output |
| Refactor/limpeza de código, docstrings, type hints | **Fable** | “Refatora este módulo sem mudar comportamento; mostra o diff.” | Corre testes antes/depois |
| Interpretação estatística, intervalos, testes corrigidos, leitura de resultados | **Opus** | “Lê esta tabela e diz que conclusões são legítimas e quais não são; aponta Selection bias, artist sharing, teste pequeno.” | Verifica as contas; escreve a frase final |
| Revisão final do relatório contra o brief e os slides | **Opus** | “Faz uma revisão adversarial: procura secções em falta, números sem código, leakage, test fit, comparações inválidas.” | Corrige; assume a defesa |
| Correr o teste, escolher a célula final, submeter | **Ninguém** | — | Só a pessoa; com evidência e depois de o teste estar congelado |

**Regras de uso de IA**
- Um pedido = uma tarefa; dá o excerto do brief, o slide e o esquema dos dados.
- Pede **código + teste**, não “resultados”.
- Nunca colar labels do teste nem pedir para “otimizar no teste”.
- Nunca aceitar números inventados: tudo tem de sair de código executado.
- Guarda prompts/decisões no `DECISION_LOG` quando influenciarem o projeto.
- A IA pode criticar e sugerir; a decisão e a defesa são humanas.

---

## 4. Definition of Done por entrega

| Entrega | Critério |
|---|---|
| Manifesto | 1323 únicas; 914/409; 409 IDs de teste verificados; 25 grupos A1 documentados; coverage de media |
| Leakage list | Datada antes das associações; colunas e mecanismo; decisão (excluir/usar só para grupo) |
| EDA | Tabela por coluna; associação por tipo; artistas/overlap; figuras; lista de colunas a descartar |
| Limpeza | Regras de erro com contagens; mecanismos de missing; duplicados por evidência; outliers; dataset limpo + custos |
| Truth | TP/FN/FP por família; PR curve com operating point; 10 registos; imputação mask/recover; limitações |
| Baseline/protocolo | k=5 e k escolhido; stratified vs artist-disjoint; nested CV; mesma grelha; mean±spread |
| Features | ≥10 por domínio; ≥4/3/3 grupos; documentação; eixo esperado validado; embeddings frozen; custos |
| Seleção/grelha | Filtro/wrapper/embedded; PCA/LDA; grelha 3×3×d; mesma d; melhor célula justificada; custos |
| Balanceamento | 4 condições + ceiling; recall por classe; gap recuperado; resampling inside fold; demo do leak |
| Teste | Pontuado uma vez; intervalo; per-class; matriz; comparações; 14.1; score vs k; 5 experiências |
| App | Pipeline completa; mesmas transformações; 10 músicas iguais; campos em falta; versões pinadas |
| Relatório | Grelha 12 + tabela 14.1; cada número/figura do código; ≤12 páginas ou notebook; Markdown sob o número |
| Reprodutibilidade | `requirements.txt`; seeds; README; execução limpa de ponta a ponta; sem paths absolutos |

---

## 5. Controlo de erros (gates)

Antes de cada gate, corre:

```powershell
# 1. O teste não entra no treino
python -c "import pandas as pd; m=pd.read_csv('outputs/tables/manifest.csv'); t=pd.read_csv('outputs/tables/test_manifest.csv'); assert set(t.song_id).isdisjoint(set(m.loc[m.split=='train','song_id'])); print('test lock OK')"

# 2. A app e o notebook dão as mesmas 10 previsões
python src/check_app_ten_songs.py

# 3. O notebook corre de ponta a ponta
jupyter nbconvert --to notebook --execute notebooks/relatorio.ipynb --output relatorio_executado.ipynb

# 4. A app treina e carrega
cd base_app
..\\.venv\\Scripts\\python student_pipeline.py
```

**Checklist manual antes de submeter**
- [ ] 409 teste intocados; teste pontuado uma vez.
- [ ] `Moods`/`MoodsAll`/pesos fora do modelo.
- [ ] `Artist` fora das features; GroupKFold canónico.
- [ ] `Arousal`/`Valence` fora das features.
- [ ] Nenhum campo de catálogo no modelo final.
- [ ] Imputer/scaler/encoder/vocabulário/PCA/LDA/seleção/SMOTE inside fold.
- [ ] Mesma grelha em todas as condições; hiperparâmetros reportados.
- [ ] Macro F1 mean±spread + accuracy; per-class.
- [ ] Grelha 12 e tabela 14.1 presentes.
- [ ] Quatro condições de balanceamento + ceiling.
- [ ] Teste com intervalo; comparações com maioria/sec7/publicado.
- [ ] Permutation importance + 2 acertos + 2 erros.
- [ ] App com 10 músicas iguais; campos em falta.
- [ ] Requirements, seeds, README, execução limpa.

---

## 6. Se estiver atrasado (plano B)

Corta por esta ordem, sem quebrar os mínimos do brief:
1. Grelha: d = 3, 4, 8, 16 (quatro; LDA a 3).
2. Uma distância só na grelha principal? **Não** — o brief exige duas. Mantém Euclidiana+Manhattan; corta dimensões.
3. Wrapper: uma vez em 11.1; não em todas as células.
4. Balanceamento: SMOTE + ceiling; o “outro” pode ser RUS.
5. 10 features por domínio, 4/3/3 grupos.
6. Sem modelos pré-treinados alternativos; usa só os fornecidos.
7. Relatório: notebook como relatório; PDF só se sobrar tempo.
8. Monitoring: opcional; não é pedido em 16.

**Nunca cortes:** test lock, exclusão de leakage, nested CV, mesma grelha, macro F1, grelha 12, tabela 14.1, 10 músicas da app, execução limpa.

---

## 7. Estado da montagem (3/12, 04:30 UTC)

Já está feito:
- `projeto/dataset/` extraído na árvore correta (`build/` + `dataset/`).
- `projeto/base_app/` com `ecac_extractors` copiado.
- `src/make_manifest.py` corrido: **1323 únicas, 914 treino / 409 teste**, 25 grupos A1, cobertura de media.
- `docs/LEAKAGE_SUSPECTS.md` datado antes de qualquer associação.
- `docs/DECISION_LOG.md`, `docs/FABLE_OPUS.md`, este plano.
- `src/evaluation.py` e `src/grid.py` com nested CV, grelha kNN, bootstrap, Wilson; smoke test em dados sintéticos.
- `src/checks.py` com test lock; `checks.py` passa.
- Git inicializado e commit `631f9f8`.

Em curso:
- `projeto/.venv` em Python 3.12: instalação de torch CPU + requirements.

Próximo:
- `python -m ecac_extractors check` e `extract --media dataset/dataset --out features`.
- Abrir `notebooks/01_dados.ipynb` e começar as secções 1–3.
