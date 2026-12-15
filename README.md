# RAG Document Q&A Assistant

Ask questions about your own documents and get answers based on their content. The assistant uses Retrieval-Augmented Generation (RAG): it finds the most relevant passages in your documents and gives them to an LLM, so answers come from your files instead of the model's general knowledge.

## How it works

1. **Load** the documents from the `data/` folder and split them into chunks
2. **Embed and store** the chunks for similarity search
3. **Retrieve** the chunks most relevant to your question
4. **Generate** an answer from those chunks using an LLM served by Groq

## Tech stack

- Python
- LangChain
- Groq (answer generation)
- [embedding model, e.g. HuggingFace / other]
- [vector store, e.g. FAISS / Chroma]
- uv (environment and dependency management)

## Project structure

```
├── data/              # Documents to ask questions about
├── notebook/          # Notebooks used for building and testing
├── src/               # Source code
├── pyproject.toml     # Project dependencies (uv)
├── requirements.txt   # Dependencies for pip
└── README.md
```

## Getting started

### 1. Clone the repo

```
git clone https://github.com/gautamgariya11/RAG-Q-A-Assistant.git
cd RAG-Q-A-Assistant
```

### 2. Install dependencies

With uv:

```
uv sync
```

Or with pip:

```
pip install -r requirements.txt
```

### 3. Add your API key

Create a `.env` file in the project root:

```
GROQ_API_KEY=your_groq_api_key_here
```

Get a free key from the [Groq console](https://console.groq.com).

### 4. Run it

```
[command you use to run it, e.g. python src/main.py]
```

## Example

**Question:** [a question you asked]

**Answer:** [the answer it gave]

## Future improvements

- [e.g. support for PDF uploads]
- [e.g. a Streamlit interface]
- [e.g. show the source passages with each answer]

## Author

**Gautam Gariya**
[GitHub](https://github.com/gautamgariya11) · [LinkedIn](https://www.linkedin.com/in/gautam-gariya-55a156256/)
