# Python, Machine Learning, and RAG Workshop

A collection of beginner-friendly Python notebooks and small Streamlit apps. The exercises cover data analysis, data preprocessing, supervised machine learning, natural-language processing, and retrieval-augmented generation (RAG).

## What you'll learn

- Use **NumPy**, **pandas**, and **Matplotlib** to load, inspect, calculate, and visualize data.
- Prepare data for machine learning: select features, encode categories, split training and test sets, and scale numeric values.
- Train and evaluate regression and classification models with scikit-learn.
- Process text with **NLTK** (cleaning, tokenizing, stopword removal, and lemmatization), create binary bag-of-words features, and classify review sentiment.
- Build interactive **Streamlit** apps, including CSV upload, model training, and predictions.
- Load a PDF, split it into chunks, create embeddings, and retrieve relevant chunks with **FAISS**.
- Connect a local **Ollama** model to a Streamlit chat interface.

## Getting started

Use Python 3.10 or later. From the project directory, create a virtual environment and install the dependencies:

```powershell
python -m venv myenv
.\myenv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Open notebooks in VS Code with the Jupyter extension (or another Jupyter environment) and run their cells in order. Run Streamlit apps from the project directory so relative file paths work.

## Learning exercises

### Python data analysis

| File | What it covers |
| --- | --- |
| `numpyPractice.ipynb` | NumPy arrays and calculations |
| `pandasM.ipynb` | Reading and working with tabular data using pandas |
| `matplotlib.ipynb` | Plotting and visualizing data |
| `DataPractice.ipynb` | NumPy and pandas exercises using the mall customer dataset |
| `Mall_Customers.csv` | Small dataset used by `DataPractice.ipynb` |

### Data preprocessing and machine learning

| File | What it covers |
| --- | --- |
| `dataPreprocessing.ipynb` | Preparing customer churn data, including category encoding, train/test splitting, and feature scaling |
| `simpleLinearreggration.ipynb` | Simple linear regression with `Salary_Data.csv` |
| `simpleLinearreggration1.ipynb` | Student-score regression with `student_scores.csv` |
| `multipleLinearreggration.ipynb` | Multiple linear regression with `50_Startups.csv` |
| `Polynomialregression.ipynb` | Polynomial regression with `Position_Salaries.csv` |
| `Polynomialregression2.ipynb` | Polynomial regression with an ice-cream sales dataset |
| `k_nearest_neighbor.ipynb` | K-nearest-neighbors classification with `Social_Network_Ads.csv` |
| `Linearreggration.py` | Streamlit simple linear regression demo; expects `YearsExperience` and `Salary` columns |
| `polynominalregrattion.py` | Streamlit polynomial regression demo; expects `X` and `Y` columns |

Run the interactive regression demos:

```powershell
streamlit run Linearreggration.py
streamlit run polynominalregrattion.py
```

### Natural-language processing and sentiment analysis

`nltk.ipynb` introduces text processing with NLTK. `sentimentAnalysis.ipynb` demonstrates review preprocessing, binary bag-of-words features with `CountVectorizer`, and sentiment labels.

`SementaticAnalysis.py` is a Streamlit sentiment-analysis app. Start it with:

```powershell
streamlit run SementaticAnalysis.py
```

Upload a CSV containing `review` and `sentiment` columns, train the classifier, review its evaluation metrics, and try a custom review. The notebook and app expect an IMDb review CSV named `IMDB Dataset.csv`; that large dataset is intentionally kept local and is not included in this repository.

### Document retrieval and local chat

`cppQ&A.ipynb` loads `attention.pdf`, splits the document into overlapping chunks, embeds them with Hugging Face's `all-MiniLM-L6-v2`, stores them in a FAISS index, and searches for relevant chunks. The notebook demonstrates retrieval; it is separate from the chat apps.

`app.py` provides a Streamlit chat interface using Ollama and the `gemma2:9b` model. `cppApp.py` creates a local FAISS search index from `cppData.txt` and uses the same Ollama model to answer questions.

Install and start [Ollama](https://ollama.com/), then download the model:

```powershell
ollama pull gemma2:9b
```

Start either chat app:

```powershell
streamlit run app.py
streamlit run cppApp.py
```

The first run of the document-retrieval notebook may download the embedding model. Run it from the project directory so it can find `attention.pdf`.

### Streamlit controls

`streamlitControlls.py` demonstrates Streamlit widgets and CSV upload:

```powershell
streamlit run streamlitControlls.py
```

## Data files and privacy

Some exercises use the CSV files included in the repository. `Churn_Modelling.csv` is not included because it contains customer names and IDs; use an authorized local copy for `dataPreprocessing.ipynb`. `IMDB Dataset.csv` is also kept local because of its size and review content. Do not commit datasets containing personal information or data you do not have permission to redistribute.

The `myenv/` virtual environment is excluded from Git. Install packages locally using `requirements.txt`.
