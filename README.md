# RAG-based sales data analysis  

### Installation instructions and how to run the application:  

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

### Analyzing the results  

For now when the RAG-application (`app.py`) is run, it returns the answers to the already ready-made queries in the code to the console. For each query defined in the code, it returns the following information to the console as a plain text:
- Vector store status: created or loaded  
- Retrieved document count  
- Short previews of retrieved documents  
- Selected prompt strategy  
- The query (as text)  
- The generated answer from Ollama

As future work, the RAG-application could be made more interactive, and return the results in a more structured and readable format for better user experience.  

### System architecture & specifications:
This application implements a simple Retrieval-Augmented Generation (RAG) pipeline for retail sales analysis. It loads sales data from a local .csv file, transforms each row into a text document with business metadata, chunks the documents when needed, creates embeddings using the `all-MiniLM-L6-v2` embedding model, and stores them in the persistent ChromaDB vector database. At query time, the system retrieves the most relevant document chunks and sends them as context to the `llama3.2` model through Ollama to generate the final answer.

The index is reused between runs when the source data and indexing configuration stay the same. If the data, i.e., the .csv file or indexing settings change, the ChromaDB's index is rebuilt automatically.

```mermaid
flowchart LR
    A["CSV (sales) data"] --> B["Document creation"]
    B --> C["Chunking"]
    C --> D["Embeddings"]
    D --> E["ChromaDB vector storage"]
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
