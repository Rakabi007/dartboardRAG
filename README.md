# Dartboard RAG: High-Fidelity Retrieval-Augmented Generation via Optimal Relevant Information Gain

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![FAISS](https://img.shields.io/badge/Vector%20DB-FAISS-green.svg)](https://github.com/facebookresearch/faiss)
[![LangChain](https://img.shields.io/badge/Framework-LangChain-orange.svg)](https://github.com/langchain-ai/langchain)

A production-grade, mathematically optimized Python implementation of the **Dartboard RAG** retrieval algorithm. This project addresses the critical industry challenge of **semantic redundancy** and **context window crowding** in Retrieval-Augmented Generation pipelines. By maximizing a joint probabilistic objective of **Relevant Information Gain (RIG)**, Dartboard retrieves highly relevant yet maximally diverse document chunks, outperforming traditional top-$k$ and heuristic search methods (like MMR) on complex, multi-faceted queries.

This implementation is mathematically grounded in the research paper:  
> **"Better RAG using Relevant Information Gain"** (Pickett et al., arXiv:2407.12101)

---

## 📖 Theoretical Foundation

### The Challenge: Redundancy in Dense Retrieval
In standard RAG pipelines, naive top-$k$ similarity retrieval often returns highly redundant document chunks. For example, if a knowledge base contains five slightly different sentences explaining the same fact, a semantic similarity search (using cosine similarity) will populate the LLM's context window with all five variations. This leads to:
1. **Factual Monoculture**: The LLM lacks diverse supporting contexts to answer multi-faceted questions.
2. **Context Window Inflation**: Unnecessary token usage, leading to higher operational costs and higher latency.
3. **Lost in the Middle**: Performance degradation when crucial information is drowned in redundant text.

### The Solution: Relevant Information Gain (RIG)
Traditional approaches like **Maximal Marginal Relevance (MMR)** rely on a heuristic linear trade-off parameter ($\lambda$) to balance similarity and diversity. In contrast, **Dartboard** derives diversity organically from a probabilistic framework.

We formulate the retrieval as choosing a subset of documents $G$ (of size $k$) from a candidate pool $C$ to maximize the coverage of the query's information space. Let $T$ be a latent informational target. The probability that target $T = t$ is relevant to query $q$ is modeled using a Gaussian/log-normal distribution over the cosine distance $d(t, q)$:

$$P(T = t \mid q, \sigma) \propto \exp\left(-\frac{d(t, q)^2}{2\sigma^2}\right)$$

Where $\sigma$ acts as a **relevance horizon** or temperature parameter.

The probability that target $t$ is covered by the selected subset $G$ is determined by its similarity to the *closest* selected document $g \in G$:

$$P(T = t \mid G, \sigma) = \max_{g \in G} P(T = t \mid g, \sigma)$$

The overall **Relevant Information Gain (RIG)** score for the selected set $G$ is the sum of coverage probabilities weighted by relevance:

$$\text{Score}(G) = \sum_{t \in C} P(T = t \mid G, \sigma) \cdot P(T = t \mid q, \sigma)$$

> [!NOTE]
> Under this formulation, **diversity is an emergent property**. Once a target region $t$ is covered by an element in $G$, the term $\max_{g \in G} P(T = t \mid g, \sigma)$ saturates near $1.0$. Consequently, adding more documents from the same region yields negligible marginal gain. The algorithm is naturally driven to select documents from *uncovered* regions that still have high query relevance, achieving a Pareto-optimal balance between relevance and diversity without heuristic interpolation.

---

## 🏗️ System Architecture

The project is structured into three highly decoupled, production-ready modules:

```mermaid
flowchart TD
    %% Ingestion Pipeline
    subgraph Ingestion [1. Ingestion Pipeline]
        PDF[PDF Source Document] --> PyPDF[PyPDFLoader Parsing]
        PyPDF --> Split[RecursiveCharacterTextSplitter]
        Split --> Clean[Tab to Space Clean-up]
        Clean --> Embed[OpenAI Embeddings Model]
        Embed --> FAISS[FAISS Vector Store Index]
        FAISS --> Disk[Serialize to Disk]
    end

    %% Retrieval & Optimization Pipeline
    subgraph Retrieval [2. Retrieval & Optimization Engine]
        Query[User Query] --> EmbedQuery[OpenAI Embeddings]
        EmbedQuery --> FAISSSearch[FAISS Cosine Similarity Search]
        FAISSSearch --> Candidates[Retrieve Candidate Pool: k * oversampling_factor]
        Candidates --> Distances[Compute Distances: Query-Doc & Doc-Doc Matrix]
        Distances --> LogProb[Convert to Log-Normal Probabilities: sigma]
        LogProb --> Greedy[Greedy Submodular Dartboard Selection]
        Greedy --> Context[Top-k Balanced Context]
    end

    %% Generation Pipeline
    subgraph Generation [3. Generation & LLM Reasoning]
        Context --> Prompt[Build Contextual Prompt]
        Prompt --> LLM[OpenAI GPT Generator]
        LLM --> Response[Articulated Factual Answer]
    end

    %% Flow connections
    Disk -.-> |Deserialization| FAISSSearch
```

---

## 🛠️ Detailed Component Breakdown

### 1. Document Ingestion Module (`ingestion.py`)
Responsible for document loading, semantic-preserving text splitting, text sanitization, high-dimensional vectorization, and local vector index serialization.

*   **Text Splitting Strategy**: Uses LangChain's `RecursiveCharacterTextSplitter` to maintain structural cohesion by recursively splitting on paragraphs, sentences, and words.
*   **Sanitization**: Tab characters are scrubbed via static cleaning methods (`replace_t_with_space`) to prevent vector embedding distortion.
*   **Vector Engine**: Powered by **FAISS (Facebook AI Similarity Search)** utilizing L2/Cosine space for sub-millisecond similarity lookups.

### 2. Dartboard Retrieval Module (`retrieval.py`)
The algorithmic core of the system. Implements the greedy submodular maximization of RIG in log-probability space to ensure strict numerical stability and prevent floating-point underflow.

#### Log-Space Numerical Stability
Probabilities can become extremely small, leading to numerical underflow. To prevent this, the search is conducted entirely in log-space:

$$\log P(T = t \mid x, \sigma) = -\log(\sigma) - \frac{1}{2}\log(2\pi) - \frac{d(t, x)^2}{2\sigma^2}$$

The sum of probabilities in the RIG score is computed using the **Log-Sum-Exp** trick to maintain float64 precision:

$$\log \sum_i e^{x_i} = x_{\max} + \log \sum_i e^{x_i - x_{\max}}$$

#### Dynamic Parameterization
To support fine-grained engineering overrides, our class introduces customizable weighting exponents:

$$\text{Score}(G \cup \{i\}) = \log \sum_{t \in C} \exp \left( w_r \cdot \log P(t \mid q, \sigma) + w_d \cdot \max_{g \in G \cup \{i\}} \log P(t \mid g, \sigma) \right)$$

Where $w_r$ is `relevance_weight` and $w_d$ is `diversity_weight`.

---

## 🚀 Getting Started

### Prerequisites
*   Python 3.8 or higher
*   OpenAI API Key (for embeddings and generation)

### Installation

1.  **Clone the Repository & Navigate**:
    ```bash
    git clone https://github.com/your-repo/dartboard-rag.git
    cd dartboard-rag
    ```

2.  **Create and Activate Virtual Environment**:
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate
    ```

3.  **Install Production Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

4.  **Configure Environment Variables**:
    Create a `.env` file in the root directory:
    ```env
    OPENAI_API_KEY=your_openai_api_key_here
    ```

---

## 💻 Code Recipes & API Usage

### Complete Workflow Integration (`main.py`)
Run the integrated end-to-end pipeline demonstration:
```bash
python main.py
```
This script will download OpenAI's GPT-4 System Card PDF, ingest and index it with high density, execute the Dartboard algorithm on complex evaluation queries, and print a head-to-head comparison of standard Top-$k$ vs. Dartboard retrieval.

### Advanced API Recipes

#### Phase 1: High-Performance Document Ingestion
```python
from ingestion import DocumentIngestion

# Initialize ingestion client
ingestion = DocumentIngestion()

# Process, chunk, and index source PDF
vector_store = ingestion.encode_pdf(
    path="data/gpt-4-system-card.pdf",
    chunk_size=800,        # Tailored chunk token limits
    chunk_overlap=150,     # Factual transition overlap
    density_multiplier=1   # Set >1 to simulate highly dense datasets for stress testing
)

# Persist vector index locally
ingestion.save_vector_store(vector_store, "vector_store_db")
```

#### Phase 2: Dynamic Retrieval & Querying
```python
from ingestion import DocumentIngestion
from retrieval import DartboardRetrieval

# Load the vector index
ingestion = DocumentIngestion()
vector_store = ingestion.load_vector_store("vector_store_db")

# Instantiate Dartboard retrieval engine
retrieval = DartboardRetrieval(
    vector_store=vector_store,
    diversity_weight=1.5,   # Emphasize diverse viewpoints
    relevance_weight=1.0,   # Relevance scaling base
    sigma=0.15              # Relevance horizon (temperature)
)

# Perform Dartboard search
query = "What cybersecurity risks did expert red teaming identify?"
selected_docs, scores = retrieval.get_context_with_dartboard(
    query=query,
    num_results=4,
    oversampling_factor=3   # Candidates pulled from index = 4 * 3 = 12
)

# Format and display retrieved contexts
retrieval.show_context(selected_docs, scores)

# Generate balanced factual answer
answer = retrieval.generate_answer(query, selected_docs)
print(f"\nEngine Answer:\n{answer}")
```

#### Scenario-Specific Parameter Configurations

| Use Case | `diversity_weight` | `relevance_weight` | `sigma` | Description |
| :--- | :--- | :--- | :--- | :--- |
| **Exploratory Search** | `3.0` | `1.0` | `0.20` | Broad background gathering. Retrieves distinct perspectives, ideal for summarizing high-level topics. |
| **Factual Specificity** | `1.0` | `3.0` | `0.05` | Precise, hyper-focused answer retrieval. Minimizes spatial dispersion, acts like standard top-$k$ with safety checks. |
| **Balanced (Default)** | `1.0` | `1.0` | `0.10` | Standard production configuration. Organically offsets redundant texts while preserving rigorous relevance. |

---

## 📈 Performance & Scaling Analysis

### Algorithmic Complexity

Let $k$ be the target retrieval count (`num_results`), $N$ be the candidate pool size ($k \times \text{oversampling\_factor}$), and $d$ be the embedding dimensionality (e.g., $1536$ for `text-embedding-3-small` / OpenAI default).

| Phase | Operation | Time Complexity | Space Complexity |
| :--- | :--- | :--- | :--- |
| **1. Index Search** | Initial candidate retrieval via FAISS | $\mathcal{O}(N \cdot d)$ | $\mathcal{O}(N)$ |
| **2. Matrix Setup** | Cosine similarity query-doc and pairwise doc-doc | $\mathcal{O}(N^2 \cdot d)$ | $\mathcal{O}(N^2)$ |
| **3. Optimization** | Iterative greedy submodular Dartboard selection | $\mathcal{O}(k \cdot N^2)$ | $\mathcal{O}(N^2)$ |

> [!TIP]
> **Production Scaling Recommendation**: Because the matrix construction and greedy search run in $\mathcal{O}(N^2)$, it is recommended to keep `oversampling_factor` between $2$ and $5$. An oversampling factor of $3$ provides an outstanding trade-off, supplying plenty of candidates for diversity optimization while running in sub-millisecond execution times.

---

## 🔬 Head-to-Head Comparison

| Feature | Naive Top-$k$ Retrieval | Maximal Marginal Relevance (MMR) | Dartboard Retrieval (Ours) |
| :--- | :--- | :--- | :--- |
| **Diversity Metric** | None (pure similarity) | Heuristic linear trade-off | Mathematically emergent via RIG |
| **Parameters** | None | Hard-to-tune lambda ($\lambda$) | Smooth physical temperature ($\sigma$) |
| **Redundancy Penalty** | None | Subtracts max similarity | Probabilistic coverage saturation |
| **Numerical Stability** | High | High | High (optimized Log-Sum-Exp) |
| **Performance Benchmark** | Baseline | Moderate improvement | **State-of-the-Art (RGB Benchmark)** |

---

## 🎓 References

*   **Academic Paper**: Marc Pickett, Jeremy Hartman, Ayan Kumar Bhowmick, Raquib-ul Alam, Aditya Vempaty. *"Better RAG using Relevant Information Gain."* arXiv:2407.12101, 2024.
*   **Vectorization Library**: [Facebook AI Similarity Search (FAISS)](https://github.com/facebookresearch/faiss).
*   **LLM Orchestration**: [LangChain Framework](https://github.com/langchain-ai/langchain).

---

## 📄 License

This implementation is licensed under the **MIT License**. It is ready for both commercial enterprise deployment and educational research. Feel free to open issues or submit pull requests to enhance the algorithm's performance or expand integration adapters.