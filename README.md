# RAG-based sales data analysis  

### Installation instructions how to run the application:  

1. Clone the repository using `git clone`. 
2. (Recommended) create a virtual environment `python3 -m venv .venv`. 
    - Depending on your environment, just `python` may also be sufficient. You can also change the name of the virtual environment to something else than `.venv`
3. Activate the virtual environment `source .venv/bin/activate`. 
4. Use `pip` inside the virtual environment to install the needed packages for running the application. Run `python3 -m pip install -r requirements.txt`. 
    - Again, just `python` may work depending how your environment has been configured. If there appears some issues with using `pip` to install the needed packages and dependencies, you can try to fix the situation with `python3 -m ensurepip --upgrade`

### Pipeline to implement (RAG slides slide 20):  

- Indexing (this is done only once)
    - ~~Load data~~ 
    - *Create text documents*
        - TODO: Statistical summaries and aggregated data
    - *Chunk the data*
        - TODO: experiment different chunk sizes, validate that chunking functionality works
    - ~~Create embeddings~~
        - Used `all-MiniLM-L6-v2` as suggested
    - ~~Store the data in a vector database~~
        - Used `ChromaDB` as suggested
- Retrieval
    - Embed query
    - Similarity search
    - Metadata filtering
- Generation
    - Create the prompt
    - Call the LLM
    - Prompt strategies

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