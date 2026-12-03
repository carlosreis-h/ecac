# ECAC — Music Emotion Recognition (MERGE)

Projeto de **Feature Engineering for Machine Learning**.
Entrega: **sábado, 5 de dezembro de 2026, 23:59**, no Inforestudante.

O classificador do estudo é **kNN**. O trabalho é preparar os dados, construir e comparar
representações, selecionar/transformar features, avaliar com um protocolo honesto e integrar
a pipeline final na aplicação.

## Estrutura

```text
projeto/
  dataset/                 # extrair o dataset.zip aqui
    build/MERGE_ECAC/
      merge_ecac/          # metadata.csv, test_songs.csv, av_values.csv
      merge_original/      # tabela publicada (para o ceiling da secção 13)
      truth/               # instrumento da secção 6, nunca guia da limpeza
      DATA_DICTIONARY.md
      IMBALANCE.md
    dataset/
      audio/Q1..Q4/*.mp3
      lyrics/Q1..Q4/*.txt
      album_covers/Q1..Q4/*.jpg
  base_app/                # app Streamlit fornecida + ecac_extractors
  ecac_extractors/         # (copiado para base_app/ecac_extractors)
  features/                # embeddings extraídos (audio_panns.csv, lyrics_sbert.csv, covers_resnet50.csv)
  src/                     # código reutilizável
  notebooks/               # 01_dados, 02_avaliacao, 03_features, 04_final, relatorio
  outputs/figures|tables|models
  docs/                    # plano, leakage, decision log
  requirements.txt
```

O `base_app` e o `dataset` têm de partilhar o mesmo pai: `projeto/base_app` e
`projeto/dataset`. O `base_app` procura `dataset/build/MERGE_ECAC/merge_ecac/metadata.csv`
e `dataset/dataset/audio|lyrics|album_covers`.

## Ambiente (Python 3.12)

O `.venv` da raiz está em Python 3.14 e não é o ambiente do projeto. Usa Python 3.12:

```powershell
py -3.12 -m venv projeto\.venv
projeto\.venv\Scripts\python -m pip install --upgrade pip
projeto\.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
projeto\.venv\Scripts\python -m pip install -r projeto\requirements.txt
```

Verifica os extractores (descarrega ~520 MB de pesos para `~/.cache/ecac_extractors`):

```powershell
cd projeto\base_app
..\.venv\Scripts\python -m ecac_extractors check
```

Extrai os embeddings de todas as músicas (pode demorar dezenas de minutos; é retomável):

```powershell
cd projeto
.venv\Scripts\python -m ecac_extractors extract --media dataset\dataset --out features
```

## Dados: regras que não se quebram

- **Teste:** `test_songs.csv` tem 409 músicas; ficam fora de **todo** o ajuste.
  Nenhum imputer, scaler, encoder, vocabulário, PCA, LDA, seleção, SMOTE ou
  hiperparâmetro é ajustado nelas. O teste é pontuado **uma vez**, na secção 14.2.
- **`truth/`:** só se usa na secção 6, para avaliar os detetores. Não guia a limpeza.
- **`av_values.csv`:** `Arousal` e `Valence` são o alvo contínuo; nunca são features.
- **`Moods` / `MoodsAll` / pesos:** as labels MERGE foram derivadas de tags de emoção
  da AllMusic; são leakage direto. Não entram no modelo.
- **`Artist`:** não é feature; é a chave de grupo para a validação artist-disjoint.
- **Pasta Q1–Q4:** é a label; nunca é feature.
- **Música nova (app):** só existem Artist, Title, Duration, Year + áudio/letra/capa.
  O modelo final não pode depender de campos de catálogo (Relevance, Moods, Genres,
  Styles, Themes, Appearances, AllMusic Id, Sample).

## Ordem de execução

1. `src/make_manifest.py` — manifesto treino/teste e duplicados exatos.
2. `notebooks/01_dados.ipynb` — secções 1–6.
3. `notebooks/02_avaliacao.ipynb` — secções 7–9.
4. `notebooks/03_features.ipynb` — secções 10–12.
5. `notebooks/04_final.ipynb` — secções 13–15.
6. `base_app/student_pipeline.py` + `streamlit run app.py` — secção 16.
7. `notebooks/relatorio.ipynb` — relatório final (notebook como relatório).

O relatório final tem de conter a **grelha da secção 12** e a **tabela 14.1**.
Todos os números e figuras têm de ser produzidos pelo código entregue.
