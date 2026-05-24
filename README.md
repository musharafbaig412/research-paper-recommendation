# Research Paper Recommendation

Streamlit app for recommending similar research papers using sentence-transformer embeddings.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

The app loads saved paper embeddings from `models/` and uses `sentence-transformers/all-MiniLM-L6-v2` for new query embeddings.
