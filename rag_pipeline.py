"""
rag_pipeline.py

Consolidated and commented example of a Retrieval-Augmented Generation (RAG) pipeline.
Derived from: "How to Build RAG Pipelines for LLM Projects?" (GeeksforGeeks). :contentReference[oaicite:1]{index=1}

Notes:
 - This is example/educational code. Adjust model names, tokens, and parameters for production.
 - Requires: langchain, chromadb, huggingface_hub (and their dependencies).
"""

import os
from typing import List
from getpass import getpass

# LangChain imports for document loading, splitting, embeddings, vector DB, and LLM integration
from langchain.document_loaders import WebBaseLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceInferenceAPIEmbeddings
from langchain.vectorstores import Chroma
from langchain.llms import HuggingFaceHub
from langchain.chains import RetrievalQA
from langchain.schema import Document


# -----------------------------
# Loader: load content from URLs
# -----------------------------
class WebContentLoader:
    """Load web content from a list of URLs using LangChain's WebBaseLoader."""

    def __init__(self, urls: List[str]):
        self.urls = urls

    def load_content(self) -> List[Document]:
        """
        Attempt to load the content from the provided URLs.
        Returns a list of LangChain Document objects, or empty list on error.
        """
        loader = WebBaseLoader(self.urls)
        try:
            documents = loader.load()
            print(f"[Loader] Successfully loaded content from {len(self.urls)} URL(s).")
            return documents
        except Exception as e:
            # Real usage: better logging and possibly retry/backoff
            print(f"[Loader] Error loading content: {e}")
            return []


# -----------------------------
# Chunker: split large documents
# -----------------------------
class DocumentChunker:
    """
    Split documents into chunks suitable for embedding.
    Use overlap to preserve context across chunk boundaries.
    """

    def __init__(self, chunk_size: int = 256, chunk_overlap: int = 50):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

    def create_chunks(self, documents: List[Document]) -> List[Document]:
        """
        Split documents into smaller chunks.
        Returns a list of Document objects (each a chunk).
        """
        if not documents:
            print("[Chunker] No documents received to chunk.")
            return []
        chunks = self.splitter.split_documents(documents)
        print(f"[Chunker] Created {len(chunks)} chunks from {len(documents)} document(s).")
        return chunks


# -----------------------------
# Embeddings: HuggingFace API
# -----------------------------
class HuggingFaceEmbeddingsWrapper:
    """
    Wrapper around HuggingFaceInferenceAPIEmbeddings.
    Prompts for API token if not set in environment.
    """

    def __init__(self, model_name: str = "BAAI/bge-base-en-v1.5"):
        # If no token set, request it interactively (or set HUGGINGFACEHUB_API_TOKEN env var beforehand).
        if 'HUGGINGFACEHUB_API_TOKEN' not in os.environ:
            hf_token = getpass("Enter your Hugging Face API token (HUGGINGFACEHUB_API_TOKEN): ")
            os.environ['HUGGINGFACEHUB_API_TOKEN'] = hf_token

        # Initialize the LangChain HuggingFace inference embeddings
        self.embeddings = HuggingFaceInferenceAPIEmbeddings(
            api_key=os.environ['HUGGINGFACEHUB_API_TOKEN'],
            model_name=model_name
        )

    def get_embeddings(self):
        """Return the embeddings object for use with LangChain vectorstores."""
        return self.embeddings


# -----------------------------
# Vector store: Chroma
# -----------------------------
class VectorStore:
    """Create and manage a Chroma vector store from documents and an embeddings object."""

    def __init__(self, embeddings):
        self.embeddings = embeddings
        self.vectorstore: Chroma | None = None

    def create_store(self, documents: List[Document], persist_directory: str | None = None) -> Chroma:
        """
        Create a Chroma vectorstore from the provided document chunks.
        Optionally persist to a directory (useful for reloading later).
        """
        if not documents:
            raise ValueError("[VectorStore] No documents provided to create the store.")
        self.vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=persist_directory  # set a path to persist if desired
        )
        print(f"[VectorStore] Created Chroma vectorstore with {len(documents)} documents.")
        return self.vectorstore


# -----------------------------
# Retriever: search similar chunks
# -----------------------------
class Retriever:
    """
    Wrap the vectorstore's retriever. Uses Maximum Marginal Relevance (MMR)
    to return diverse and relevant chunks.
    """

    def __init__(self, vectorstore: Chroma, k: int = 3):
        # search_type "mmr" encourages variety in returned results
        self.retriever = vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": k}
        )

    def get_relevant_documents(self, query: str) -> List[Document]:
        """Return relevant Document objects for the query."""
        return self.retriever.get_relevant_documents(query)


# -----------------------------
# Prompt manager
# -----------------------------
class PromptManager:
    """
    Create structured prompts (Zephyr-like format in this example).
    You can modify the system/user instructions to match the LLM style.
    """

    @staticmethod
    def create_zephyr_prompt(query: str, context: str = "") -> str:
        return f"""
<|system|>
You are an AI Assistant that follows instructions extremely well.
Please be truthful and give direct answers. Say "I don't know" if the user query is not in the provided context.
</s>
<|user|>
Context: {context}

Question: {query}
</s>
<|assistant|>
"""


# -----------------------------
# Response generation: LLM via HuggingFaceHub
# -----------------------------
class ResponseGenerator:
    """
    Initialize a HuggingFaceHub LLM via LangChain and create a RetrievalQA chain.
    """

    def __init__(self, model_id: str = "HuggingFaceH4/zephyr-7b-alpha"):
        # NOTE: Ensure HUGGINGFACEHUB_API_TOKEN is set if required by the repo.
        # model_kwargs can be adjusted for temperature, token limits, etc.
        self.model = HuggingFaceHub(
            repo_id=model_id,
            model_kwargs={
                "temperature": 0.5,
                "max_new_tokens": 512,
                "max_length": 64
            }
        )

    def create_qa_chain(self, retriever) -> RetrievalQA:
        """
        Create a LangChain RetrievalQA chain that uses the LLM + retriever.
        The chain_type "stuff" places all retrieved docs together as context for the LLM.
        Other chain types (map_reduce, refine) have different behaviors.
        """
        return RetrievalQA.from_chain_type(
            llm=self.model,
            retriever=retriever,
            chain_type="stuff"
        )


# -----------------------------
# Main RAG pipeline that wires everything
# -----------------------------
class RAGPipeline:
    """
    High-level pipeline that composes loader, chunker, embeddings, vector store,
    retriever, and generator into a usable RAG system.
    """

    def __init__(self, urls: List[str]):
        self.loader = WebContentLoader(urls)
        self.chunker = DocumentChunker()
        self.embeddings = HuggingFaceEmbeddingsWrapper()  # prompts for token if needed
        self.vectorstore = None
        self.retriever = None
        self.generator = None
        self.qa_chain = None

    def build(self, persist_directory: str | None = None):
        """
        Build the pipeline:
          - load web content,
          - chunk it,
          - embed chunks,
          - store embeddings in Chroma,
          - create retriever and QA chain.
        """
        documents = self.loader.load_content()
        if not documents:
            raise RuntimeError("[RAGPipeline] No documents loaded; cannot build pipeline.")

        chunks = self.chunker.create_chunks(documents)
        if not chunks:
            raise RuntimeError("[RAGPipeline] No chunks created; cannot build pipeline.")

        # Create vector store (optionally persisted)
        vector_store = VectorStore(self.embeddings.get_embeddings())
        self.vectorstore = vector_store.create_store(chunks, persist_directory=persist_directory)

        # Initialize retriever and generator components
        retriever_component = Retriever(self.vectorstore)
        self.retriever = retriever_component.retriever

        self.generator = ResponseGenerator()
        self.qa_chain = self.generator.create_qa_chain(self.retriever)

        print("[RAGPipeline] Build complete. Pipeline ready for queries.")

    def query(self, question: str) -> str:
        """
        Query the pipeline with a user question.
        Uses the RetrievalQA chain to retrieve context and generate a response.
        """
        if not self.qa_chain:
            raise RuntimeError("[RAGPipeline] Pipeline not built. Call build() before querying.")

        # Construct a prompt (context insertion can be done here if you prefer)
        prompt = PromptManager.create_zephyr_prompt(question, context="")  # could inject retrieved text here

        # RetrievalQA chains typically accept plain strings via .run()
        try:
            result = self.qa_chain.run(prompt)
            return result
        except Exception as e:
            # Production: more robust error handling & retries
            print(f"[RAGPipeline] Error during query: {e}")
            return "Error generating response."


# -----------------------------
# Example usage
# -----------------------------
if __name__ == "__main__":
    # Example URL(s). Replace with the pages you want to index.
    example_urls = [
        "https://www.geeksforgeeks.org/blogs/how-to-build-rag-pipelines-for-llm-projects/"
    ]

    # Instantiate pipeline
    rag = RAGPipeline(example_urls)

    # Build pipeline. Optionally pass persist_directory="chroma_db" to persist embeddings.
    try:
        rag.build(persist_directory=None)
    except Exception as ex:
        print(f"Failed to build RAG pipeline: {ex}")
        raise SystemExit(1)

    # Example query
    question = "What are the main stages of a RAG pipeline?"
    answer = rag.query(question)

    print("\n--- Query ---")
    print(question)
    print("\n--- Answer ---")
    print(answer)
