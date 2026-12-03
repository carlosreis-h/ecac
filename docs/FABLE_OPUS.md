# Onde usar Fable e Opus (e onde não usar)

> **Opus** = raciocínio forte: desenho experimental, auditoria, interpretação, revisão adversarial, argumentação do relatório.
> **Fable** = execução rápida: boilerplate, features, gráficos, refactors, notebooks, testes.
> Se “Fable” for outra ferramenta, mantém a lógica: **raciocínio vs execução**.

## Regra de ouro

**A IA não decide o que conta como evidência.** A pessoa:
- escolhe as regras de limpeza com base nos dados e no brief;
- corre o teste **uma vez**;
- verifica cada número;
- assume a defesa individual.

## Matriz por tarefa

| Tarefa | Modelo | Prompt-base | Verificação humana |
|---|---|---|---|
| Protocolo de validação (sec. 8) | Opus | “Lê brief 8 e L5 s7–20. Propõe o protocolo stratified vs artist-disjoint, nested CV, mesma grelha. Aponta riscos de leakage e de selection bias. Não inventes resultados.” | Implementar; testar com dados sintéticos; comparar com L5 |
| Grelha 12 (sec. 12) | Opus | “Lê brief 12 e L10 s17–19. Desenha a grelha 3×3×d com LDA a 3, mesma dimensão, nested CV. Diz o custo do wrapper e por que o filtro é a escolha prática.” | Implementar; confirmar que cada célula é uma pipeline |
| Auditoria de leakage | Opus | “Lê `docs/LEAKAGE_SUSPECTS.md`, `DATA_DICTIONARY.md` e brief 2.3/3.3. Faz uma auditoria adversarial: o que falta, o que é exagero, que colunas podem ser proxies. Não calcule associações.” | Confirmar com EDA; registar no decision log |
| Escolha da célula final | Opus (crítica) + humano | “Compara estas tabelas de nested CV; diz que escolha é defensável e que escolha é overfitting de seleção. Não uses o teste.” | A pessoa escolhe; o teste só depois |
| Interpretação (sec. 15) | Opus | “Lê a tabela de permutation importance e os vizinhos. Distingue reliance de causalidade; sugere 2 acertos e 2 erros para explicar. Não inventes features.” | Verificar vizinhos e distâncias no código |
| Revisão final do relatório | Opus | “Faz uma revisão adversarial contra o brief e os slides: procura test fit, leakage, métricas em falta, comparações inválidas, números sem código.” | Corrigir; assumir a defesa |
| Funções de features de áudio | Fable | “Implementa `audio_features(path)` com estas 12 features librosa, chaves fixas, NaN se o ficheiro faltar, parâmetros documentados. Inclui um teste em 3 ficheiros.” | Correr; comparar com a documentação; validar eixo |
| Funções de features de letra | Fable | “Implementa `lyric_features(path)` com TF-IDF/sentimento/estrutura, chaves fixas, `\"\"` para texto em falta. Não uses `Moods`/`Genres`.” | Correr; verificar vocabulário inside fold |
| Funções de features de capa | Fable | “Implementa `cover_features(path)` com HSV, GLCM, LBP, edge density, simetria; NaN se faltar; normaliza histogramas.” | Correr; confirmar que não mede pixels |
| Gráficos e tabelas | Fable | “Gera o código matplotlib/seaborn para este DataFrame; títulos, eixos, legenda; sem dados inventados.” | Confirmar números contra output |
| Refactor/testes | Fable | “Refatora este módulo sem mudar comportamento; adiciona testes; mostra o diff.” | Correr pytest antes/depois |
| App/student_pipeline | Fable (código) + Opus (revisão) | “Implementa as funções STUDENT com as mesmas features do notebook; mesma ordem; test lock; 10 músicas.” | C corre `student_pipeline.py` e compara previsões |
| Relatório/notebook | Fable (formatação) + Opus (argumento) | “Formata as respostas sob o número de cada pergunta; não alteres números.” | A pessoa lê e corrige |

## Onde **não** usar IA

- Para decidir regras de limpeza a partir de `truth/` (o `truth/` é avaliação, não guia).
- Para escolher a célula final com base no teste.
- Para inventar números, tabelas ou figuras.
- Para escrever a defesa sem compreender.
- Para “correr o teste várias vezes até dar bom”.
- Para colar labels do teste ou pedir otimização no teste.

## Prompts que funcionam

**Bom (Opus, desenho):**
> “Contexto: projeto ECAC, kNN fixo, 914 treino / 409 teste, 4 classes, macro F1. Lê o brief 8 e a Lecture 5. Propõe um protocolo nested CV com StratifiedKFold e StratifiedGroupKFold por artista, incluindo o que é fitado em cada fold e o que é reportado. Aponta três formas de o protocolo mentir. Não escrevas código ainda.”

**Bom (Fable, execução):**
> “Implementa `src/features_audio.py` com uma função `audio_features(path) -> dict` que devolve exatamente estas chaves: [...]. Usa librosa com sr=22050, n_fft=2048, hop_length=512; agrega por média e desvio padrão; devolve NaN se `path is None` ou se a leitura falhar. Adiciona um teste que corre em 3 mp3 do dataset e verifica que as chaves são iguais. Não alteres mais nada.”

**Mau:**
> “Faz o projeto todo e diz-me a accuracy no teste.”

## Registo

Guarda no `docs/DECISION_LOG.md` as decisões em que a IA ajudou a pensar, com a evidência usada. Não é obrigatório guardar prompts, mas é boa prática guardar a decisão e a razão.
