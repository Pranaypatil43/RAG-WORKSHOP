# RAG Workshop

Small learning project with independent examples:

- A document-retrieval notebook that loads `attention.pdf`, splits it into chunks, embeds the chunks with Hugging Face's `all-MiniLM-L6-v2` model, stores them in a FAISS vector index, and searches for relevant chunks.
- A Streamlit chatbot that uses the locally running Ollama `gemma2:9b` model.
- A data-preprocessing notebook that prepares the Bank Customer Churn dataset for machine learning.

The notebook demonstrates retrieval; it is not connected to the chatbot app.

## What you'll learn

- Load documents with LangChain.
- Split long documents into overlapping chunks.
- Create text embeddings and build a FAISS vector store.
- Use similarity search to find document chunks relevant to a question.
- Build a simple Streamlit chat interface with a prompt, Ollama model, and output parser.

## Project files

| File | Purpose |
| --- | --- |
| `cppQ&A.ipynb` | Document loading, chunking, embeddings, FAISS indexing, and similarity search |
| `attention.pdf` | PDF used by the notebook |
| `dataPreprocessing.ipynb` | Churn dataset preprocessing, categorical encoding, train/test split, and feature scaling |
| `cppData.txt` | C++ question-and-answer text data |
| `app.py` | Streamlit chatbot using Ollama and Gemma 2 |
| `streamlitControlls.py` | Streamlit widgets and CSV-upload example |
| `requirements.txt` | Python packages for the main examples |

## Machine-learning and regression examples

The repository also contains linear and polynomial regression exercises:

| File | Purpose / data |
| --- | --- |
| `Linearreggration.py` | Streamlit simple linear regression; upload a CSV with `YearsExperience` and `Salary` columns |
| `polynominalregrattion.py` | Streamlit polynomial regression; upload a CSV with `X` and `Y` columns |
| `simpleLinearreggration.ipynb` | Simple linear regression using `Salary_Data.csv` |
| `simpleLinearreggration1.ipynb` | Student-score regression using `student_scores.csv` |
| `multipleLinearreggration.ipynb` | Multiple linear regression using `50_Startups.csv` |
| `Polynomialregression.ipynb` | Polynomial regression using `Position_Salaries.csv` |
| `Polynomialregression2.ipynb` | Polynomial regression using `ice_cream_sales_polynomial_dataset.csv` |
| `k_nearest_neighbor.ipynb` | K-NN classifier using `Age` and `EstimatedSalary` to predict `Purchased` from `Social_Network_Ads.csv` |

Run either interactive regression app from the project directory:

```powershell
streamlit run Linearreggration.py
streamlit run polynominalregrattion.py
```

Each app prompts for a CSV upload and checks that its required columns are present. To run the notebook exercises, open the relevant notebook in VS Code with Jupyter support and execute its cells in order. The CSV examples are included except `Churn_Modelling.csv`, which contains customer names and IDs; provide an authorized local copy when running the preprocessing notebook.

## C++ question-answer app

`cppApp.py` builds a local FAISS search index from `cppData.txt` and answers questions with Ollama's `gemma2:9b` model. Make sure Ollama is running and the model has been pulled, then start the app:

```powershell
ollama pull gemma2:9b
streamlit run cppApp.py
```

## Setup

From the project directory, create and activate a virtual environment, then install the dependencies:

```powershell
python -m venv myenv
.\myenv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The `myenv/` folder is excluded from Git by `.gitignore`; install the dependencies locally instead of committing the environment.

## Run the data-preprocessing notebook

Place an authorized copy of `Churn_Modelling.csv` in the project directory. The dataset is not included in this repository because it contains customer names and IDs. Open `dataPreprocessing.ipynb` in VS Code with Jupyter support and run the cells from top to bottom. The notebook removes identifier columns, one-hot encodes `Geography` and `Gender`, creates training and test sets, and standardizes the numeric features.

## Run the document retrieval notebook

Open `cppQ&A.ipynb` in VS Code with Jupyter support. Run the cells from top to bottom, from loading `attention.pdf` through the similarity-search cell. Run the notebook from the project directory so its relative PDF path resolves correctly.

The notebook downloads the `all-MiniLM-L6-v2` embedding model the first time it runs. The FAISS index is created in the notebook session.

## Run the chatbot

Install [Ollama](https://ollama.com/) and make sure it is running. Download the model once:

```powershell
ollama pull gemma2:9b
```

Then start the Streamlit app from the project directory:

```powershell
streamlit run app.py
```

## Optional Streamlit controls demo

`streamlitControlls.py` includes a CSV upload and uses pandas. Install pandas if needed, then run:

```powershell
python -m pip install pandas
streamlit run streamlitControlls.py
```
