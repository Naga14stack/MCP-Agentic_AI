import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import faiss
from rank_bm25 import BM25Okapi
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate

# ==========================================
# 1. Mock Knowledge Base (Internal Data)
# ==========================================
DOCUMENTS = [
    "HR Policy 2026: Employees are allowed 25 days of paid vacation per year. Work from home is mandated 3 days a week.",
    "Project Orion Description: A top secret AI project leveraging Multi-Agent architectures to automate entire enterprise coding lifecycles.",
    "IT Support Guide: For hardware issues, submit a ticket via the Orion Portal. Software issues require local debugging first.",
    "Q3 Financial Report: The company saw a 45% increase in revenue due to the new RAG implementations deployed globally.",
    "Company Holidays: The office will be completely closed on Thanksgiving and Christmas, with limited hours on New Years Eve."
]

# ==========================================
# 2. Rebuild Indices Dynamically
# ==========================================
bm25 = None
index = None
vectorizer = None
embeddings = None

def rebuild_indices():
    global bm25, index, vectorizer, embeddings
    # BM25
    tokenized_corpus = [doc.lower().split(" ") for doc in DOCUMENTS]
    bm25 = BM25Okapi(tokenized_corpus)
    
    # FAISS
    vectorizer = TfidfVectorizer()
    embeddings = vectorizer.fit_transform(DOCUMENTS).toarray().astype('float32')
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

# Initialize on startup
rebuild_indices()

# ==========================================
# 3. Search Functions
# ==========================================

def sparse_search(query: str, k: int = 2) -> list:
    """Keyword-based search using BM25."""
    tokenized_query = query.lower().split(" ")
    scores = bm25.get_scores(tokenized_query)
    top_n_idx = np.argsort(scores)[::-1][:k]
    return top_n_idx.tolist()

def dense_search(query: str, k: int = 2) -> list:
    """Semantic/'Dense' search via FAISS and Vector Embeddings."""
    query_vec = vectorizer.transform([query]).toarray().astype('float32')
    distances, indices = index.search(query_vec, k)
    return indices[0].tolist()

def ingest_new_document(text: str):
    """Chunks text and re-indexes the RAG databases over it."""
    chunks = [chunk.strip() for chunk in text.split("\\n\\n") if len(chunk.strip()) > 20]
    if chunks:
        DOCUMENTS.extend(chunks)
        rebuild_indices()

# ==========================================
# 4. LLM Query Rewriter
# ==========================================
llm = ChatGoogleGenerativeAI(model="models/gemini-3.1-pro-preview", temperature=0.1)
rewrite_prompt = PromptTemplate.from_template(
    "You are an expert search engine query optimizer. Read the user's intent below and rewrite it "
    "into a single, highly-optimized search query containing only the most critical keywords. "
    "Do not include conversational text, just the keywords.\\n\\nUser Query: {query}\\n\\nOptimized Search Query:"
)
query_rewriter = rewrite_prompt | llm

# ==========================================
# 5. Hybrid Search Tool with RRF
# ==========================================
@tool
def internal_hybrid_search(query: str) -> str:
    """
    Advanced RAG Tool: Use this to search the internal company database for policies, projects, and reports.
    It automatically rewrites your query and utilizes Reciprocal Rank Fusion on Sparse/Dense algorithms.
    """
    # Step 1: Query Rewriting
    optimized_query_msg = query_rewriter.invoke({"query": query})
    cont = optimized_query_msg.content
    if isinstance(cont, list):
        if len(cont) > 0 and isinstance(cont[0], dict) and "text" in cont[0]:
            optimized_query = cont[0]["text"].strip()
        else:
            optimized_query = " ".join(str(c) for c in cont).strip()
    else:
        optimized_query = str(cont).strip()
    
    # Step 2: Parallel Search Execution
    # (Typically done concurrently, but sync here for clarity)
    bm25_indices = sparse_search(optimized_query, k=3)
    faiss_indices = dense_search(optimized_query, k=3)
    
    # Step 3: Reciprocal Rank Fusion (RRF)
    # A mathematical way to combine lists. Scored as: 1 / (rank + 60)
    rrf_scores = {}
    for rank, doc_idx in enumerate(bm25_indices):
        if doc_idx not in rrf_scores:
            rrf_scores[doc_idx] = 0
        rrf_scores[doc_idx] += 1.0 / (rank + 60)
        
    for rank, doc_idx in enumerate(faiss_indices):
        if doc_idx not in rrf_scores:
            rrf_scores[doc_idx] = 0
        rrf_scores[doc_idx] += 1.0 / (rank + 60)
        
    # Sort by RRF score descending
    sorted_doc_indices = sorted(rrf_scores.keys(), key=lambda idx: rrf_scores[idx], reverse=True)
    
    # Retrieve final top 2 docs
    final_docs = [DOCUMENTS[idx] for idx in sorted_doc_indices[:2]]
    
    # Format Observation for the Agent
    observation = f"--- Original Query: '{query}' ---\\n"
    observation += f"--- Rewritten Optimized Query: '{optimized_query}' ---\\n\\n"
    observation += "--- FUSED RESULTS (BM25 + FAISS) ---\\n"
    for i, doc in enumerate(final_docs):
        observation += f"{i+1}. {doc}\\n"
        
    return observation
