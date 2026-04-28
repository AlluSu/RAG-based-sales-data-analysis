# RAG-based sales data analysis  

### Installation instructions how to run the application:  

All of the operations below are executed from the command line. The instructions assume that one has some version of `python 3` and `git` on their local machine.  

1. Clone the repository using `git clone`  
2. (Recommended) create a virtual environment `python3 -m venv .venv`*  
    - You can change the name of the virtual environment to something else than `.venv` depending on your liking  
3. Activate the virtual environment by running `source .venv/bin/activate` (assuming you named it `.venv`)  
4. Use the `pip` package manager inside the virtual environment to install the needed packages for running the application by running `python3 -m pip install -r requirements.txt`*  
    - If there appears some issues with using `pip` with installing the needed packages and dependencies, you can try to fix the situation with `python3 -m ensurepip --upgrade`  
    - The current `requirements.txt` might contain some packages and dependencies that are not actively used anymore in this application. Time and effort should be reserved for cleaning it at some point, but does not affect the running of the RAG application in any way
5. The application is started by running `python3 app.py`*

*Depending on your environment and its configuration, just `python` may also be sufficient instead of `python3`  

### System architecture & specifications:
This application implements a simple Retrieval-Augmented Generation (RAG) pipeline for retail sales analysis. It loads sales data from a local CSV file, transforms each row into a text document with business metadata, chunks the documents when needed, creates embeddings with `all-MiniLM-L6-v2`, and stores them in a persistent Chroma vector database. At query time, the system retrieves the most relevant document chunks and sends them as context to the `llama3.2` model through Ollama to generate the final answer.

The index is reused between runs when the source data and indexing configuration stay the same. If the CSV file or indexing settings change, the Chroma index is rebuilt automatically.

```mermaid
flowchart LR
    A["CSV sales data"] --> B["Document creation"]
    B --> C["Chunking"]
    C --> D["Embeddings"]
    D --> E["Chroma vector store"]
    F["User query"] --> G["Similarity retrieval"]
    E --> G
    G --> H["Prompt creation"]
    H --> I["Ollama LLM answer"]
```

Main components:

- `app.py`: orchestrates the full indexing and query flow.
- `indexing.py`: handles data loading, document creation, chunking, embeddings, and vector store reuse/rebuild.
- `retrieval.py`: retrieves relevant documents, selects a prompt strategy, and generates the answer with Ollama.
- `config.py`: stores the main configuration values for chunking, embeddings, retrieval, and model selection.

#### Work log & diary  

- Aleksi, 7.4.2026  
    - Implemented the loading of the given .CSV data set using Pandas
    - Initial implementation of creating the text documents from the raw data so that the LLM's understand them better  
        - Check comments in code for further **TODO** list
    - Started the initial implementation of the data chunking functionality
        - Check comments in code for further **TODO** list
    - Started investigating the embeddings, what and how to use them
        - Should probably use `all-MiniLM-L6-v2` as suggested in the slides
    - Started investigating the vector storage, what and how to use them
        - Should probably use `ChromaDB` as suggested in the slides
- Aleksi, 8.4.2026
    - Indexing part of the Indexing-Retrieval-Generation pipeline completed
        - Created embeddings
        - Created the vector storage
        - Applications runs fine
        - Cleaned the code
- Aleksi 19.4.2026
    - Started implementing the retrieval section
    - Refactored and cleaned the indexing section
    - Wrote installation instructions on how to run the application
- Aleksi 21.4.2026
    - Started writing the final project report
- Aleksi 25.4.2026
    - Started doing the analysis section
    - Created own analyzer class to answer the questions
    - Refactored code to run indexing only once
    - Started doing the slides for the presentation
- Aleksi 26.4.2026
    - Code cleaning and refactoring
    - Work on slides
    - Work on report
- Aleksi 28.4.2026
    - Work on slides
    - Work on final report & submission
    - Prepare for demo session
