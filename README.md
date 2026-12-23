# Multi-agent RAG demo

Learn agent interfaces and orchestration with one Python script, a local vLLM
chat server, FastEmbed, LangChain and LangGraph, and an actual Qdrant vector
database.

The catalogue is fictional. There are no paid APIs, web UI, custom framework,
external knowledge sources, or production storage requirements.

This demo reuses the local models already downloaded for the Agentic RAG System
project:

- Chat: vLLM serving `Qwen/Qwen2.5-7B-Instruct-AWQ` at `http://localhost:8001/v1`
- Embeddings: FastEmbed `BAAI/bge-small-en-v1.5` on CPU

The vLLM process is chat-only, so embeddings stay on CPU and do not compete
with the GPU chat model.

## 1. Setup (Linux, Python 3.13+)

Start the existing vLLM chat server if it is not already running. From the
Agentic RAG System directory:

```bash
./start_services.sh
```

That script starts Qdrant and vLLM. This demo can also keep Qdrant in local
in-memory mode, so only the vLLM chat server is required. Confirm the served
model with:

```bash
curl http://127.0.0.1:8001/v1/models
```

In the directory containing the Python script:

```bash
uv sync
uv run python multi_agent_rag_demo.py --mode both --trace
```

The default chat model is the Hugging Face ID already served by vLLM. The
default embedding model is the FastEmbed model already cached under
`/tmp/fastembed_cache`. Both can be overridden with `--model` and
`--embedding-model`. The existing vLLM server is started with Hermes tool
calling, and the demo uses that path for structured Pydantic outputs.

If using a corporate proxy, ensure localhost bypasses it (NO_PROXY).
If an import complains about SOCKS support, install `httpx[socks]` or correct
the proxy configuration. No LangSmith setup is required; do not enable its
tracing if you want processing and logs to remain local.

### Qdrant alternatives

By default the demo runs Qdrant in local in-memory mode. It performs actual
vector indexing and search using the Qdrant Python client, without Docker.
The collection disappears when the script exits.

To see the Qdrant REST API and dashboard, run a separate local service:

```bash
docker run --rm -p 127.0.0.1:6333:6333 -p 127.0.0.1:6334:6334 qdrant/qdrant
```

Then use the same script:

```bash
python multi_agent_rag_demo.py --mode rules --qdrant-url http://localhost:6333
```

Visit http://localhost:6333/dashboard while the server runs. Each script invocation
creates a uniquely named demo collection to avoid overwriting any of your existing
collections. In server mode, the collection remains until removed or the
ephemeral Docker container is stopped. Both supervisor runs share the same index
but have independent execution state.

## 2. Complete architecture

```mermaid
flowchart TD
    KB[Five catalogue records] --> EM[FastEmbed embeddings]
    EM --> DB[(Qdrant vector index)]
    U[CLI question] --> SUP[Supervisor]
    SUP -->|select| P[Plan]
    SUP -->|select| R[Retrieve]
    SUP -->|select| A[Answer]
    SUP -->|select| G[Ground and cite]
    SUP -->|select| E[Evaluate and reflect]
    P --> SUP
    R --> SUP
    A --> SUP
    G --> SUP
    E --> SUP
    R <-->|vector search| DB
    SUP -->|approved or retry limit| F[Final answer or abstention]
```

All nodes read shared state. Each returns a patch to that state, then hands
control back to the supervisor. The supervisor decides which worker runs next.
The conditional LangGraph edges dispatch execution.

## 3. Agent interfaces and API calls

| Agent | Reads from state | Returns to state | Main API |
|---|---|---|---|
| Supervisor | last_node, feedback, retries, approval | next_node, retries | Python rules or structured LLM call |
| Query planner | question, feedback, previous queries | intent, queries | ChatOpenAI structured output with Plan |
| Retriever | queries, retries, evidence | evidence | store.as_retriever().invoke(query) |
| Answer generator | question, evidence, feedback | claims | ChatOpenAI with Draft |
| Grounding and citations | claims, evidence | grounded, grounding_issues | Python ID validation, then ChatOpenAI with Grounding |
| Evaluation and reflection | question, claims, grounding results, evidence | approved, recommended, feedback | ChatOpenAI with Evaluation |

Each specialist also returns its own name in last_node.

### A. An agent's Python interface

The important pattern is simply:

```python
def plan(state: State):
    result = ask(llm, Plan, "Write short retrieval queries.",
                 question=state["question"])
    return {"intent": result.intent,
            "queries": result.queries,
            "last_node": "plan"}
```

The full script adds feedback and previous queries. The Pydantic Plan schema
defines the LLM output. The TypedDict State defines the graph's common contract.
LangGraph supplies state to the function and merges its returned dictionary.
The next node does not need to call the previous node directly.

### B. Calling vLLM through LangChain

```python
llm = ChatOpenAI(model="Qwen/Qwen2.5-7B-Instruct-AWQ",
                 base_url="http://localhost:8001/v1",
                 api_key="not-needed",
                 temperature=0,
                 max_tokens=2048,
                 use_responses_api=False)
plan_result = llm.with_structured_output(
    Plan, method="function_calling", strict=True
).invoke("Find the widths and warranties of P40KA and P60KA.")
print(plan_result.queries)
```

The wrapper sends OpenAI-compatible chat requests to the local vLLM server.
Function calling requests a structured response, and LangChain parses it
into the specified Pydantic class. Model formatting and correctness can still
fail.

### C. Calling Qdrant through LangChain

```python
embeddings = FastEmbedder("BAAI/bge-small-en-v1.5")
store = QdrantVectorStore.from_documents(
    documents, embeddings,
    location=":memory:",
    collection_name="catalogue"
)
retriever = store.as_retriever(search_kwargs={"k": 2})
docs = retriever.invoke("P40KA width and keys")
for doc in docs:
    print(doc.page_content, doc.metadata["source_id"])
```

FastEmbed embeds the documents during indexing, and embeds a search query when
the retriever is invoked. Qdrant performs similarity search and returns
documents and metadata. The retrieval worker merges results across queries by
source ID. On a retry the search can retrieve more results (k increases).

This demo uses dense semantic search, not sparse/hybrid search or reranking.

### D. Calling LangGraph

```python
workflow = StateGraph(State)
workflow.add_node("supervisor", supervisor)
workflow.add_node("plan", plan)
# ... register the remaining workers ...
workflow.add_edge(START, "supervisor")
workflow.add_edge("plan", "supervisor")
# ... all workers return to supervisor ...
workflow.add_conditional_edges(
    "supervisor", lambda state: state["next_node"],
    {"plan": "plan", "retrieve": "retrieve", "answer": "answer",
     "ground": "ground", "evaluate": "evaluate", "end": END}
)
graph = workflow.compile()
result = graph.invoke(initial_state(question, max_retries=2))
```

The actual CLI uses graph.stream(..., stream_mode="updates") instead of
graph.invoke so you can inspect each node's output as it executes. Both APIs
use the same graph. The CLI mirrors overwritten state fields from the streamed
patches to print the final result.

## 4. Compare the two supervisor strategies

| | Rules supervisor | LLM supervisor |
|---|---|---|
| Dispatch | Python rule_route | LLM structured Route |
| Successful path | Fixed mandatory stages | Same mandatory stages |
| Recovery | Follows evaluator recommendation and safe fallback | Chooses among allowed recovery nodes |
| Additional LLM calls | None for supervisor | One per supervisor visit, including mandatory stages |
| Control | Predictable routing logic | Model-based choice within permitted routes |
| Common protections | Citation validation, approval gate, max retries | Same protections; illegal valid-schema route falls back to rules |

Both use the exact same specialist nodes, model and evidence store.
The LLM supervisor is constrained deliberately: it cannot skip generation,
grounding or evaluation, nor end a rejected answer early before retries run
out. Calling the supervisor model at singleton routing steps is intentionally
redundant for demonstrating the API; actual flexibility occurs during recovery.

Run each independently:

```bash
python multi_agent_rag_demo.py --mode rules --trace
python multi_agent_rag_demo.py --mode llm --trace
```

## 5. Walk through a query

Question: Compare P40KA and P60KA: widths, included keys and warranty.

Example state snapshots (illustrative rather than an actual vLLM transcript):

1. Planner returns:

```json
{
  "intent": "compare cabinet specifications",
  "queries": ["P40KA width keys", "P60KA width keys", "P40KA P60KA warranty"]
}
```

2. Retriever returns evidence, including:

```json
[
  {"source_id":"S1","product":"P40KA","text":"Compact cabinet P40KA: 400 mm wide, 300 mm deep, 600 mm high. Two keys included. Steel construction."},
  {"source_id":"S2","product":"P60KA","text":"Large cabinet P60KA: 600 mm wide, 400 mm deep, 800 mm high. Four keys included. Steel construction."},
  {"source_id":"S4","product":"WARRANTY","text":"P40KA and P60KA have a two-year warranty. P40EL has a one-year warranty."}
]
```

3. Generator returns claims with source IDs:

```json
{
  "claims": [
    {"text":"P40KA is 400 mm wide and includes two keys.","source_ids":["S1"]},
    {"text":"P60KA is 600 mm wide and includes four keys.","source_ids":["S2"]},
    {"text":"Both have a two-year warranty.","source_ids":["S4"]}
  ]
}
```

4. Grounding checks that the IDs exist in retrieved evidence, then sends
each claim and only its cited records for semantic verification.

5. Evaluator checks whether the question has been answered completely. The
final approval gate also requires grounded, nonempty claims.

6. Supervisor ends once approved. The terminal renders claims and citation
markers from structured data, followed by the actual source text.

Expected final answer, assuming relevant retrieval and successful model checks:

- P40KA is 400 mm wide and includes two keys. [S1]
- P60KA is 600 mm wide and includes four keys. [S2]
- Both have a two-year warranty. [S4]

## 6. Observe the retry loop

```bash
python multi_agent_rag_demo.py --mode both --force-retry --trace
```

This deliberately appends a claim referencing FAKE-ID on the first draft.
The grounding worker rejects it using Python, not an LLM. The evaluator
recommends recovery. The supervisor may revise the answer, replan, or retrieve
more evidence, but a new draft must go through grounding and evaluation.

Illustrative trace:

```text
[supervisor] updated: next_node, retries | retries=0
[plan] updated: intent, queries, last_node | retries=0
[retrieve] updated: evidence, last_node | retries=0
  Sources: S1, S2, S4
[answer] updated: claims, last_node, approved, grounded | retries=0
[ground] updated: grounded, grounding_issues, last_node | retries=0
  Grounding: ["Invalid citation(s) ['FAKE-ID']: Deliberate demo fault."]
[evaluate] updated: approved, recommended, feedback, last_node | retries=0
  [supervisor] answer: Rule-based routing
[supervisor] updated: next_node, retries | retries=1
[answer] updated: claims, last_node, approved, grounded | retries=1
[ground] updated: grounded, grounding_issues, last_node | retries=1
  Grounding: PASS
[evaluate] updated: approved, recommended, feedback, last_node | retries=1
  Evaluation: PASS
  [supervisor] end: Rule-based routing
```

Test the fail-closed behavior with zero permitted retries:

```bash
python multi_agent_rag_demo.py --mode rules --force-retry --max-retries 0
```

Expected: no draft is published; a message says a complete answer could not
be verified before the retry limit. The default maximum is two recovery
attempts after the initial attempt.

## 7. More experiments

```bash
python multi_agent_rag_demo.py --mode rules --question "What is the warranty of P40EL?"
python multi_agent_rag_demo.py --mode llm --question "What is the price of P40KA?"
python multi_agent_rag_demo.py --mode both --model Qwen/Qwen2.5-7B-Instruct-AWQ --trace
python multi_agent_rag_demo.py --help
```

Price isn't in the demo catalogue. The model should ultimately abstain if
it cannot verify a complete response, but LLM judgment is not infallible.

## 8. Verification and limitations

- Syntax checked with Python 3.13.
- Live runs against the existing vLLM server and FastEmbed cache produced a
  grounded cited comparison for both the rules and LLM supervisors.
- The LLM supervisor still cannot skip mandatory stages; illegal proposed
  routes fall back to the Python rules.
- Embedding retrieval quality can vary with the small local catalogue; the
  live runs retrieved the relevant P40KA, P60KA and warranty records.
- Citation ID validation is deterministic. Semantic grounding and completeness
  rely on model judgments and can be wrong. The demo cannot guarantee that
  all published claims are true.
- Failed HTTP/model/schema calls raise errors rather than using the semantic
  retry loop; production would need separate transport/schema error policies.
- No conversation memory, concurrent retrieval, access controls, document
  parsing, PDF page links, durable graph checkpoints or monitoring. These
  are intentional omissions for readability.

## Official API documentation

- LangGraph Graph API: https://docs.langchain.com/oss/python/langgraph/use-graph-api
- ChatOpenAI structured outputs: https://reference.langchain.com/python/langchain-openai/chat_models/base/ChatOpenAI/with_structured_output
- vLLM OpenAI-compatible server: https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html
- Qdrant/LangChain local mode: https://qdrant.tech/documentation/integrations/langchain/
- Qdrant quickstart: https://qdrant.tech/documentation/quick_start/
