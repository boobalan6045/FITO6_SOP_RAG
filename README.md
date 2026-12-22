# FITO6 SOP RAG app

A beginner-friendly local RAG project with separate `Backend/` and `Frontend/` folders.

- **Frontend:** Streamlit UI in `Frontend/app.py`
- **Backend:** PDF loading/chunking, LangChain embeddings, FAISS index, and local answer generation
- **Embeddings:** Hugging Face Sentence Transformers (local after its first download)
- **Answer model:** OpenAI `gpt-5.4-mini` through LangChain

## 1. Place the PDF

Create a `data` folder beside `Backend` and `Frontend`, then copy the SOP PDF there as:

```text
data/FITO6_SOP_Drafts.pdf
```

You can also upload the PDF from the Streamlit sidebar.

## 2. Create and activate a project environment (macOS)

Run these commands from the `FITO6-rag-test` project folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Use Python 3.11 or 3.12 for this starter project.

## 3. Add your OpenAI API key

Copy `.env.example` to `.env` in the project root, open `.env`, and replace the example value with your OpenAI API key:

```bash
cp .env.example .env
```

The key belongs in the project-root `.env` file, not in Python code. `.env` is ignored by Git. OpenAI API access needs an API key and API billing/credits; a ChatGPT subscription by itself does not provide API usage. API calls are billed by model usage. The embedding model is local and has no OpenAI embedding charge.

## 4. Run the app

From the project root, with `.venv` activated:

```bash
streamlit run Frontend/app.py
```

In the browser, upload the SOP (or use the copy in `data/`), click **Build / refresh search index**, and ask a question. Rebuild the index after changing the PDF.

The first embedding-model run downloads model files. Each answer is sent to the OpenAI API along with the retrieved SOP excerpts, so use the app only with SOP data approved for that processing.

## Folder layout

```text
FITO6-rag-test/
├── Backend/
│   ├── __init__.py
│   ├── ingest.py
│   └── rag_service.py
├── Frontend/
│   ├── __init__.py
│   └── app.py
├── data/
│   └── FITO6_SOP_Drafts.pdf
├── requirements.txt
└── .gitignore
```

The local FAISS index is generated under `Backend/faiss_index/`; it is excluded from Git because the app can rebuild it from the PDF.

## Android APK path

Streamlit is a web app framework; it does not directly export an Android APK. The practical path is:

1. Deploy the Streamlit app and backend to a host that can run Python and FAISS, and configure the OpenAI API key in that host's secrets settings.
2. Use Android Studio to create a small Android app with a WebView that opens the deployed HTTPS app URL.
3. Build a debug APK for testing, then create a signed release APK if you want to share it. Keep the signing key private.

A WebView wrapper needs a reachable hosted app; `localhost` on your Mac is not the phone's server. For Play Store publishing, Android App Bundles are commonly used instead of distributing a debug APK. SOP hosting must follow your organization's data rules.
