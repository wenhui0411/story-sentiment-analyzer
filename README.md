# Story Sentiment Analyzer

Streamlit version of the original Google Colab notebook. Given an English
story, the app splits it into sentences, scores each sentence using an
ensemble of two Hugging Face sentiment models, smooths the result with a
moving average, and visualizes the emotional arc.

## Features

- **Sentence-level sentiment** using an ensemble of two pretrained models
  (weighted 0.7 / 0.3).
- **Smoothed sentiment arc** with a 3-sentence rolling average.
- **Story overview** metric cards: total sentences, average sentiment, most
  positive sentence, most negative sentence.
- **Sentiment distribution** (positive / neutral / negative breakdown) with
  count, percentage, and a small bar chart.
- **Color-coded results table** and a **CSV download** of the full output.
- **Rule-based narrative summary** that describes trend, final tone, overall
  mood, volatility, and arc shape (U-shape, inverted-U, rising, falling,
  stable).
- **Sample stories** built in so the app can be demoed in a single click.

## Models

| Purpose | Model |
|---|---|
| Fine-grained star rating (1–5) | `nlptown/bert-base-multilingual-uncased-sentiment` |
| Binary positive / negative | `distilbert-base-uncased-finetuned-sst-2-english` |

Both models are downloaded automatically from Hugging Face on first run and
cached locally (`~/.cache/huggingface`).

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first run may take a few minutes because the Hugging Face models need
to be downloaded.

## Troubleshooting

- **`ModuleNotFoundError: No module named 'transformers'`** — your active
  Python interpreter does not have the dependencies installed. Make sure
  `pip install -r requirements.txt` is using the same interpreter that
  `streamlit` resolves to. On Windows you can call them explicitly, for
  example:
  ```powershell
  & "C:\Path\To\Python\Scripts\pip.exe" install -r requirements.txt
  & "C:\Path\To\Python\Scripts\streamlit.exe" run app.py
  ```
- **`localhost refused to connect`** — Streamlit failed to start. Check the
  terminal that launched it for a traceback (usually a missing dependency
  or a syntax error).
- **Sentences that "feel" negative are scored positive** — the underlying
  models are trained on product/movie reviews, so they pick up explicit
  emotional vocabulary rather than literary imagery. Using clearer
  emotional words usually fixes it.

## Project structure

```
.
├── app.py             # Streamlit application
├── requirements.txt   # Python dependencies (with version bounds)
└── README.md
```
