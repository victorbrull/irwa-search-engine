# Information Retrieval and Web Analytics (IRWA) - Final Project

**Group:** U233738, U233436, U232597

| Part | Where | Tag |
|---|---|---|
| 1 – Text processing and EDA | [`project_progress/part_1`](project_progress/part_1) | `IRWA-2026-part-1` |
| 2 – Indexing and evaluation | [`project_progress/part_2`](project_progress/part_2) | `IRWA-2026-part-2` |
| 3 – Ranking and filtering | [`project_progress/part_3`](project_progress/part_3) | `IRWA-2026-part-3` |
| 4 – RAG, user interface and web analytics | web app in the root (`web_app.py`, `myapp/`, `templates/`) + [`project_progress/part_4`](project_progress/part_4) | `IRWA-2026-part-4` |

Each part folder has its own `README.md` with the steps to reproduce it.

### Quick start (web application, Part 4)
```bash
python3.13 -m venv irwa_venv && source irwa_venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then put your Groq API key in .env (never commit .env)
python web_app.py           # http://localhost:8088
```
The dataset `fashion_products_dataset.json` must be in `data/`. Python ≥ 3.12 is required (we used 3.13).

----
## Original template description

<table>
  <tr>
    <td style="vertical-align: top;">
      <img src="static/image.png" alt="Project Logo"/>
    </td>
    <td style="vertical-align: top;">
      This repository contains the template code for the IRWA Final Project - Search Engine with Web Analytics.
      The project is implemented using Python and the Flask web framework. It includes a simple web application that allows users to search through a collection of documents and view analytics about their searches.
    </td>
  </tr>
</table>

----
## Project Structure

```
/irwa-search-engine
├── myapp                # Contains the main application logic
├── templates            # Contains HTML templates for the Flask application
├── static               # Contains static assets (images, CSS, JavaScript)
├── data                 # Contains the dataset file (fashion_products_dataset.json)
├── project_progress     # Contains your solutions for Parts 1, 2, and 3 of the project
├── .env                 # Environment variables for configuration (e.g., API keys)
├── .gitignore           # Specifies files and directories to be ignored by Git
├── LICENSE              # License information for the project
├── requirements.txt     # Lists Python package dependencies
├── web_app.py           # Main Flask application
└── README.md            # Project documentation and usage instructions
```


----
## To download this repo locally

Open a terminal console and execute:
```
cd <your preferred projects root directory>
git clone https://github.com/trokhymovych/irwa-search-engine.git
```

## Setting up the Python environment (only for the first time you run the project)
### Install virtualenv
Setting up a virtualenv is recommended to isolate the project dependencies from other Python projects on your machine.
It allows you to manage packages on a per-project basis, avoiding potential conflicts between different projects.

In the project root directory execute:
```bash
pip3 install virtualenv
virtualenv --version
```

### Prepare virtualenv for the project
In the root of the project folder run to create a virtualenv named `irwa_venv`:
```bash
virtualenv irwa_venv
```

If you list the contents of the project root directory, you will see that it has created a new folder named `irwa_venv` that contains the virtualenv:
```bash
ls -l
```

The next step is to activate your new virtualenv for the project:
```bash
source irwa_venv/bin/activate
```

or for Windows...
```cmd
irwa_venv\Scripts\activate.bat
```

This will load the python virtualenv for the project.

### Installing Flask and other packages in your virtualenv
Make sure you are in the root of the project folder and that your virtualenv is activated (you should see `(irwa_venv)` in your terminal prompt).
And then install all the packages listed in `requirements.txt` with:
```bash
pip install -r requirements.txt
```

If you need to add more packages in the future, you can install them with pip and then update `requirements.txt` with:
```bash
pip freeze > requirements.txt
```

Enjoy!


## Starting the Web App
```bash
python -V
# Make sure we use Python 3

cd search-engine-web-app
python web_app.py
```
The above will start a web server with the application:
```
 * Serving Flask app 'web-app' (lazy loading)
 * Environment: production
   WARNING: This is a development server. Do not use it in a production deployment.
   Use a production WSGI server instead.
 * Debug mode: off
 * Running on http://127.0.0.1:8088/ (Press CTRL+C to quit)
```

Open Web app in your Browser:  
[http://127.0.0.1:8088/](http://127.0.0.1:8088/) or [http://localhost:8088/](http://localhost:8088/)


## Creating your own GitHub repo
After creating the project and code in local computer...

1. Login to GitHub and create a new repo.
2. Go to the root page of your new repo and note the url from the browser.
3. Execute the following locally:
```bash
cd <project root folder>
git init -b main
git add . && git commit -m "initial commit"
git remote add origin <your GitHub repo URL from the browser>
git push -u origin main
```

## Usage: 
0. Put the data file `fashion_products_dataset.json` in the `data` folder. It will be provided to you by the instructor.
1. As for Parts 1, 2, and 3 of the project, please use the `project_progress` folder to store your solutions. Each part should contain `.pdf` file with your report and `.ipynb` (Jupyter Notebook) file with your code for solution and `README.md` with explanation of the content and instructions for results reproduction.
2. For the Part 4, of the project, you should build a web application using Flask that allows users to search through a collection of documents and view analytics about their searches. You should work mailnly in the `web_app.py` file `myapp` and `templates` folders. Feel free to change any code or add new files as needed. The provided code is just a starting point to help you get started quickly.
3. Make sure to update the `.env` file with your Groq API key (can be found [here](https://groq.com/), the free version is more than enough for our purposes) and any other necessary configurations. IMPORTANT: Do not share your `.env` file publicly as it contains sensitive information. It is included in `.gitignore` to prevent accidental commits. (It should never be included in the repos and appear here only for demonstration purposes).
4. Have fun and be creative!

## Project progress (Parts 1-3): how to run the code

Each part has its own folder with the code, the executed notebook, the report (PDF) and a `README.md` with the
step-by-step instructions to reproduce its results.

| Part | Folder | Notebook | Instructions |
|---|---|---|---|
| 1. Text processing and exploratory data analysis | `project_progress/part_1` | `processing_eda.ipynb` | [README](project_progress/part_1/README.md) |
| 2. Indexing and evaluation | `project_progress/part_2` | `indexing_evaluation.ipynb` | [README](project_progress/part_2/README.md) |
| 3. Ranking and filtering | `project_progress/part_3` | `ranking_filtering.ipynb` | [README](project_progress/part_3/README.md) |

Steps (after creating the virtualenv and installing `requirements.txt` as explained above):

1. Put `fashion_products_dataset.json` and `validation_labels.csv` in the `data` folder.
2. Run the notebooks in order (Part 1 writes `data/processed_corpus.pkl`, which Parts 2 and 3 read; if it is missing they
   create it again):
   ```bash
   cd project_progress/part_1 && jupyter nbconvert --to notebook --execute --inplace processing_eda.ipynb && cd ../..
   cd project_progress/part_2 && jupyter nbconvert --to notebook --execute --inplace indexing_evaluation.ipynb && cd ../..
   cd project_progress/part_3 && jupyter nbconvert --to notebook --execute --inplace ranking_filtering.ipynb && cd ../..
   ```

### Running a search and selecting the ranking algorithm

Every query is conjunctive (AND): only the documents that contain all the query terms are returned. The ranking of those
documents is selected with `--method`:

```bash
cd project_progress/part_3
python search.py "men denim jacket" --method tfidf       # TF-IDF + cosine similarity (default)
python search.py "men denim jacket" --method bm25        # BM25            (options: --k1 1.2 --b 0.75)
python search.py "men denim jacket" --method custom      # our own score   (options: --title-boost, --rating-weight,
                                                         #                  --discount-weight, --out-of-stock-factor)
python search.py "men denim jacket" --method word2vec    # word2vec + cosine similarity
python search.py "men denim jacket" --method all --top 5 # the four rankings, 5 results each (--top, default 20)
```

The same engines can be used from Python (`ranking.build_engines`); see the
[Part 3 README](project_progress/part_3/README.md) for the options and the description of each algorithm.

## Attribution:
The project is adapted from the following sources:
- [IRWA Template 2021](https://github.com/irwa-labs/search-engine-web-app)
