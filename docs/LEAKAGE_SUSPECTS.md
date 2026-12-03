# Lista de suspeitas de leakage — secção 2.3

**Data:** 3 de dezembro de 2026.
**Regra:** esta lista foi escrita **antes de qualquer associação com o target**. Baseia-se apenas
no `DATA_DICTIONARY.md`, no brief (secção 1 e 2.3) e no conhecimento documentado do MERGE.
A comparação com as associações medidas é feita depois, na secção 3.3/3.4.

## 1. Alvo — nunca features

| Coluna/fonte | Porquê |
|---|---|
| `Quadrant` | É a label. |
| `Arousal`, `Valence` (em `av_values.csv`) | São o alvo contínuo; o quadrante é o lado de 0,5 em cada eixo. O brief diz explicitamente que não são input. |
| Nome da pasta `Q1`–`Q4` em `audio/`, `lyrics/`, `album_covers/` | A pasta é a label; nunca é feature. |
| `test_songs.csv` | É a partição de teste; não é uma coluna de features. |

## 2. Fonte direta da label — suspeita máxima

| Coluna | Porquê (documentação) | Decisão |
|---|---|---|
| `Moods` | Tags de emoção da AllMusic, vocabulário reduzido. O brief diz que as labels MERGE foram obtidas mapeando tags de emoção da AllMusic para valência/arousal com as normas de Warriner. É a label noutra forma. | **Excluir do modelo.** Usar só para demonstrar o leakage na secção 3. |
| `MoodsAll` | Tags de emoção da AllMusic, vocabulário completo; mesma origem. | **Excluir do modelo.** |
| `MoodsAllWeights` | Pesos das tags de `MoodsAll`; se as tags são a label, os pesos também carregam a label. | **Excluir do modelo.** |
| `num_MoodsAll` | Contagem derivada de `MoodsAll`; quase toda em falta (99,3%), mas herda a suspeita. | **Excluir.** Recalcular ou descartar. |

## 3. Tags de catálogo target-adjacent — suspeita alta/média

| Coluna | Porquê | Decisão |
|---|---|---|
| `Genres`, `GenreWeights` | Taxonomia da AllMusic; pode codificar estilo/época e estar associada à emoção. A própria falta de `Genres` é suspeita de depender do quadrante (a confirmar em 3.3/4.2). | **Excluir do modelo final.** Usar só em EDA, com cuidado. |
| `Themes`, `ThemeWeights` | Temas da AllMusic (ex.: “Feeling Blue”, “Heartache”); podem ser proxies de valência. | **Excluir do modelo final.** |
| `Styles`, `StyleWeights` | Estilos da AllMusic; podem separar quadrantes por género. | **Excluir do modelo final.** |

## 4. Identificadores e grupos — não são medidas

| Coluna | Porquê | Decisão |
|---|---|---|
| `Audio_Song` | Identificador do áudio; uma linha por ID. | Só para junções/manifesto. |
| `Lyric_Song` | Identificador da letra; pode diferir de `Audio_Song`. | Só para junções/manifesto. |
| `AllMusic Id` | Identificador de catálogo; tem `not_found` em algumas linhas. | Só para junções/evidência. |
| `Artist` | Não é uma medida; permite memorizar o grupo. Um artista pode ter várias músicas no mesmo quadrante. | **Não é feature.** É a chave de grupo para `GroupKFold`/`StratifiedGroupKFold`; canonicalizar grafias. |
| `Title` | Identificador textual; pode conter palavras de emoção e ser memorizado. | **Não é feature de identidade.** Se usado, só features simples de texto (comprimento, contagem), nunca como texto livre do modelo final. |
| `AppearancesTrackIDs` | Lista de aparições da mesma gravação; inclui o próprio ID. Pode revelar duplicados que atravessam a fronteira de teste. | Só para evidência de duplicados; não é feature. |
| `AppearancesAlbumIDs` | IDs de álbuns correspondentes; mesma lógica. | Só para evidência; não é feature. |

## 5. Colunas administrativas/de recolha — não são música

| Coluna | Porquê | Decisão |
|---|---|---|
| `AllMusic Extraction Date` | Indica a campanha de recolha (`Old`/`New`), não uma propriedade musical. | **Excluir.** |
| `Sample` | “Se havia amostra na recolha”; é administrativo e quase constante. | **Excluir.** |
| `SampleURL` | URL da amostra; administrativo. | **Excluir.** |
| `Relevance` | Score da query AllMusic, não uma medida musical; não existe para uma música nova fora de catálogo. | **Excluir do modelo final.** Pode ser usada em EDA como diagnóstico, nunca como feature de deployment. |

## 6. Datas e duração — proxies fracos, não leakage direto

| Coluna | Porquê | Decisão |
|---|---|---|
| `Year` | Data de lançamento; pode correlacionar com época/género, mas não é a label. Formatos mistos (`YYYY-MM-DD`, `DD/MM/YYYY`, `??`). | Limpar; usar só se disponível para uma música nova. Nunca usar `LowestYear`/`ActualYear` como se fossem o ano de lançamento. |
| `LowestYear` | Data mais antiga encontrada; catálogo; muitosMissing. | Limpar para EDA; não é feature de deployment. |
| `ActualYear` | Ano usado pelos autores; tem sentinelas (`0`, `9999`), `195?` e anos futuros. | Limpar; usar com cautela; não é feature de deployment. |
| `Duration` | Duração da faixa; está disponível numa música nova, mas tem ms/min/sentinelas. Pode correlacionar com género/arousal. | Limpar; incluir no modelo se justificado; não é leakage direto. |

## 7. Derivadas / quase vazias

| Coluna | Porquê | Decisão |
|---|---|---|
| `num_Genres` | Contagem derivada de `Genres`; 99,3% em falta. | Recalcular a partir de `Genres` se necessário; caso contrário, descartar. |
| `num_MoodsAll` | Contagem derivada de `MoodsAll`; 99,3% em falta e herda o leakage. | Descartar. |

## 8. O que fica para o modelo final (hipótese inicial)

Para uma música que ainda não está em nenhum catálogo, existem:
`Artist`, `Title`, `Duration`, `Year`, o áudio, a letra e a capa.

Hipótese inicial de features de metadados: `Duration` limpa e `Year` limpo; `Artist`/`Title` apenas
como texto simples ou não usados; **nenhuma** tag de catálogo. As features de áudio, letra e capa
são a base do modelo. Esta hipótese será confirmada/refinada na secção 3 e na secção 16.4.

## 9. Comparação posterior (secção 3.4)

Esta lista será comparada com a associação medida de cada coluna com o quadrante. O objetivo é
responder: **que proporção das suspeitas era detetável só pela documentação?** e **que colunas
só a análise revelou?** Essa comparação não altera retroativamente esta lista; é um resultado.
