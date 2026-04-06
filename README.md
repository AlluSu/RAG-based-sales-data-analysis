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

