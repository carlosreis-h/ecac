# Registo de decisões — ECAC / MERGE

Uma linha por decisão importante. **Data, secção, decisão, evidência, responsável, revisor, estado.**
Estado: `proposta` → `aceite` → `revista` (ou `rejeitada`).

| ID | Data | Secção | Decisão | Evidência | Responsável | Revisor | Estado |
|---|---|---|---|---|---|---|---|
| D001 | 2026-12-03 | 1, 8, 14 | Trancar as 409 músicas de `test_songs.csv`; nenhum ajuste no teste; teste pontuado uma vez em 14.2 | Brief 1, 8, 14; L5 s7; L13 s13 | C | A | aceite |
| D002 | 2026-12-03 | 4.1 | Deduplicar as 25 linhas A1 antes do split; manter uma linha por `Audio_Song` | `duplicates_exact.csv`; truth A1 | A | C | aceite |
| D003 | 2026-12-03 | 4.1, 8 | Canonicalizar `Artist` (lower, strip, colapsar espaços, remover pontuação) para o GroupKFold; não usar `Artist` como feature | A2; L3 s9; L5 s13 | A | C | proposta |
| D004 | 2026-12-03 | 2.3, 3, 10 | Excluir `Moods`, `MoodsAll`, `MoodsAllWeights`, `num_MoodsAll` do modelo | Brief p2; L7 s19; L2 s64 | A/B | C | aceite |
| D005 | 2026-12-03 | 10.2 | Usar os extractores fornecidos **frozen**: PANNs CNN14, MiniLM-L6-v2, ResNet-50; sem fine-tuning | Brief 10.2; extractores README; L9 s9 | B | C | proposta |
| D006 | 2026-12-03 | 17 | Ambiente Python 3.12; `requirements.txt` pinado; seeds fixas | Base app README; extractores README | C | A | aceite |
| D007 | 2026-12-03 | 17 | Notebook como relatório (Markdown sob o número de cada pergunta, outputs incluídos) | Brief “Work and delivery” | Todos | Todos | proposta |
| D008 | 2026-12-03 | 4.2 | `Duration` não é imputada pela mediana; é MNAR e os valores em falta são mais longos; usar indicador + imputação condicional/sensibilidade | L3 s25–37; truth B1 | A | C | proposta |
| D009 | 2026-12-03 | 4.1 | Duplicados na fronteira: retirar do **treino** o par do teste (Godsmack/Hank Ballard/Hank Williams/Gloria Estefan), nunca alterar o teste | Áudio/letra hashes; brief 4.1.4 | A | C | proposta |
| D010 | 2026-12-03 | 16.4 | O modelo final não depende de campos de catálogo (Relevance, Moods, Genres, Styles, Themes, Appearances, AllMusic Id, Sample) | Brief 16.4; L13 s32; base app README | C/B | A | proposta |
| D011 | 2026-12-03 | 12 | A coluna “selected” da grelha usa um filtro (F/MI) refitado em cada fold; o wrapper corre uma vez em 11.1; o embedded usa lasso/RF | L11 s19–21; custo do wrapper | B | C | proposta |
| D012 | 2026-12-03 | 13 | Resampling só no treino de cada fold, depois de imputar/escalar; nada no teste; ceiling restaurado só no treino | Brief 13; L12 s32–34 | C | A | proposta |

## Decisões pendentes

- Protocolo principal: stratified vs artist-disjoint (secção 8.4). Decidir com a pergunta da app e com o gap; reportar ambos.
- Melhor célula da grelha 12 (a decidir com nested CV, nunca com o teste).
- Estratégia de imputação final por coluna (a decidir com 4.2 e 6.3).
- Se o modelo final usa `Year`/`ActualYear` ou só `Duration` (depende de 16.4 e da evidência).
- Formato final: notebook como relatório vs PDF de 12 páginas (proposta: notebook + export PDF se houver tempo).
