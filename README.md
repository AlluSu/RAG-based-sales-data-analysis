# RAG-based sales data analysis  

### Pipeline to implement (RAG slides slide 20):  

- Indexing (this is done only once)
    - Load data
    - Create text documents
    - Chunk the data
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
        - Check comments in code for further TODO list
    - Started the initial implementation of the data chunking functionality