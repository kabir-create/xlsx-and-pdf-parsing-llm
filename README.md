# PDF and XLSX Parsing LLM Agent

A Streamlit-based LLM assistant for working with PDF documents and spreadsheet files. The project combines PDF retrieval-augmented generation, CSV/XLSX parsing, natural-language spreadsheet operations, and a work-hours reporting workflow built with LangChain, FAISS, pandas, OpenAI embeddings, and OpenRouter-hosted Llama responses.

## Features

- Upload a PDF and ask questions about its contents using RAG.
- Build or reuse a local FAISS vector index for uploaded PDFs.
- Upload CSV, XLSX, or XLS spreadsheets and preview cleaned data.
- Run manual spreadsheet operations such as filtering, sorting, grouping, aggregation, and computed columns.
- Ask natural-language questions over spreadsheet data, for example:
  - `count where percentage > 90`
  - `average marks`
  - `show rows where total > 500`
  - `highest score`
- Automatically clean messy spreadsheets by promoting likely header rows, removing index artifacts, coercing numeric columns, and dropping sparse rows.
- Generate employee work-hours completion reports with injected summary rows.
- Download processed spreadsheet results as CSV or Excel.
- Includes smaller LangChain, RAG, agent, and LangGraph examples for learning and experimentation.

## Tech Stack

- Python
- Streamlit
- pandas
- LangChain
- LangGraph
- LangSmith
- FAISS
- OpenAI embeddings
- OpenRouter chat completions
- PyPDF
- OpenPyXL

## Project Structure

```text
.
├── 1_simple_llm_call.py          # Basic LLM call through OpenRouter
├── 2_sequential_chain.py         # Sequential LangChain example
├── 3_rag_v1.py                  # Early PDF RAG implementation
├── 3_rag_v2.py                  # PDF RAG iteration
├── 3_rag_v3.py                  # PDF RAG iteration
├── 3_rag_v4.py                  # Cached/traced PDF RAG CLI example
├── 4_agent.py                   # ReAct agent example with search/weather tool
├── 5_langgraph.py               # LangGraph essay evaluation workflow
├── 6_rag_ui_spreadsheet.py      # Main Streamlit PDF + spreadsheet app
├── islr.pdf                     # Sample PDF for RAG experiments
├── requirements.txt             # Python dependencies
├── .gitignore                   # Ignores env files and virtual environments
└── .indices_ui/                 # Generated local FAISS indexes for the UI
```

## Main App

The main application is:

```text
6_rag_ui_spreadsheet.py
```

It has two tabs:

1. **PDF RAG**
   - Upload a PDF.
   - Choose chunk size and chunk overlap.
   - Build or load a cached FAISS index.
   - Ask questions grounded in retrieved PDF context.

2. **Spreadsheet Ops**
   - Upload CSV, XLSX, or XLS files.
   - Preview cleaned data.
   - Filter, sort, group, aggregate, and add computed columns.
   - Ask natural-language questions about numeric data.
   - Generate work-hours summary rows and employee-level reports.
   - Download modified files as CSV or Excel.

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/kabir-create/xlsx-and-pdf-parsing-llm.git
cd xlsx-and-pdf-parsing-llm
```

### 2. Create a virtual environment

On Windows PowerShell:

```powershell
python -m venv myenv
.\myenv\Scripts\Activate.ps1
```

On macOS/Linux:

```bash
python -m venv myenv
source myenv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Create a `.env` file

Create a `.env` file in the project root:

```env
OPENROUTER_API_KEY=your_openrouter_api_key_here
OPENAI_API_KEY=your_openai_api_key_here

# Optional, for LangSmith tracing
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langsmith_api_key_here
LANGCHAIN_PROJECT=pdf-xlsx-parsing-agent
```

`OPENROUTER_API_KEY` is used for the chat model in the main Streamlit app.

`OPENAI_API_KEY` is required for OpenAI embeddings used by FAISS indexing.

Do not commit your `.env` file. This repository's `.gitignore` already excludes `.env` and `.env.*`.

## Running the App

Start the Streamlit app:

```bash
streamlit run 6_rag_ui_spreadsheet.py
```

Streamlit will open a local browser URL, usually:

```text
http://localhost:8501
```

## PDF RAG Usage

1. Open the app.
2. Go to the **PDF RAG** tab.
3. Upload a PDF file.
4. Optionally adjust:
   - `Chunk size`
   - `Chunk overlap`
   - `Force rebuild index`
5. Ask a question about the PDF.
6. Click **Run PDF RAG**.

Example questions:

```text
What is the main topic of this document?
Summarize the key points from chapter 2.
What does the document say about regression?
List the important definitions mentioned in the PDF.
```

## Spreadsheet Usage

1. Open the **Spreadsheet Ops** tab.
2. Upload a CSV, XLSX, or XLS file.
3. Preview the loaded data.
4. Use manual operations or ask natural-language questions.

Example natural-language spreadsheet questions:

```text
count where percentage > 90
average marks
sum total
show rows where score < 40
highest salary
minimum attendance
```

For best accuracy, choose the numeric column from the dropdown before asking a calculation question.

## Work-Hours Report Workflow

The app includes a work-hours report generator for employee attendance style spreadsheets.

It tries to detect columns such as:

- Employee name
- Employee number
- Department
- Day
- Session 1 / Session 2 status
- Total work hours

Then it:

- Calculates present and absent days.
- Sums actual work hours.
- Calculates required work hours based on the selected shift duration.
- Computes surplus or deficit.
- Inserts a summary row after each employee block.
- Creates an employee overview table.
- Provides CSV and Excel downloads.

## Running Individual Examples

Basic OpenRouter LLM call:

```bash
python 1_simple_llm_call.py
```

PDF RAG CLI example:

```bash
python 3_rag_v4.py
```

LangChain agent example:

```bash
python 4_agent.py
```

LangGraph essay evaluation example:

```bash
python 5_langgraph.py
```

## Generated Files

The app may generate local FAISS index folders:

```text
.indices_ui/
.indices/
```

These are local cache artifacts and can be safely deleted if you want to rebuild indexes from scratch.

## Environment Variables

| Variable | Required | Purpose |
| --- | --- | --- |
| `OPENROUTER_API_KEY` | Yes | Chat responses in the main app using OpenRouter |
| `OPENAI_API_KEY` | Yes | OpenAI embeddings for PDF vector indexing |
| `LANGCHAIN_TRACING_V2` | No | Enables LangSmith tracing |
| `LANGCHAIN_API_KEY` | No | LangSmith API key |
| `LANGCHAIN_PROJECT` | No | LangSmith project name |

## GitHub Push Notes

Before pushing to GitHub, confirm secrets are ignored:

```bash
git status
```

If `.env` is tracked accidentally, untrack it:

```bash
git rm --cached .env
```

Then commit and push:

```bash
git add .
git commit -m "Add PDF and XLSX parsing LLM agent"
git branch -M main
git remote set-url origin https://github.com/kabir-create/xlsx-and-pdf-parsing-llm.git
git push -u origin main
```

## Notes

- The main app uses `meta-llama/llama-3-8b-instruct` through OpenRouter for chat completions.
- PDF embeddings use `text-embedding-3-small`.
- Answers in the PDF RAG tab are instructed to use only retrieved PDF context.
- Spreadsheet natural-language operations use deterministic parsing for common numeric questions, with LLM-based context available for spreadsheet analysis.
- Large generated indexes should not be committed unless you intentionally want to version them.


