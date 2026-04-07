# RAG-based sales data analysis  

### Pipeline to implement (RAG slides slide 20):  

- Indexing (this is done only once)
    - ~~Load data~~ 
    - *Create text documents*
        - Partly done, partly missing
    - *Chunk the data*
        - Partly done, partly missing
    - Create embeddings
    - Store the data (vector database)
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