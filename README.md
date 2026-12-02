# Local AI Lab

A private, offline AI assistant that runs open-source LLMs on a consumer laptop GPU, with document question answering (RAG), a GPU benchmark and a retrieval evaluation harness.

Everything runs locally through [Ollama](https://ollama.com). No API keys, no cloud, and no data leaves the machine. The whole client is a single dependency-free HTML file.

<!-- Demo video: add a 30 second screen recording here (chat, PDF question with citations, benchmark tab). -->

## Why this project

Most "chat with your PDF" demos stop at the UI. This one also measures how well it works:

- **How fast** different models run on an 8 GB laptop GPU (tokens/sec, time to first token, cold-load time, VRAM).
- **How often retrieval finds the right page** for a question (Hit@1, Hit@4, MRR).
- **How often the final answer contains the expected facts** (keyword-graded answer accuracy).

## Features

| Area | What it does |
|---|---|
| Chat | Streaming responses, multiple models, saved conversations, markdown and code rendering, collapsible reasoning for "thinking" models, per-reply tokens/sec |
| RAG | PDF and text ingestion, page-aware chunking, local embeddings, cosine similarity search, inline citations with page numbers and similarity scores |
| Benchmark | Cold-starts each selected model and records load time, time to first token, prompt and generation throughput, VRAM and GPU offload percentage. Exports a Markdown table |
| Evaluation | Runs a JSON question set against a document. Reports Hit@1, Hit@4 and MRR for retrieval and keyword-graded accuracy for answers. Exports a Markdown table |
| Monitoring | Live view of the loaded model, VRAM in use and how much of it is on the GPU |

## Architecture

```mermaid
flowchart LR
    subgraph Browser["index.html (single file, no build step)"]
        UI[Chat UI] --> RAG
        PDF[PDF / text upload] --> CH[Page-aware chunker<br/>900 chars, 150 overlap]
        CH --> IDX[(In-memory vector index)]
        RAG[Retriever<br/>cosine top-4] --> IDX
        BENCH[Benchmark runner]
        EVAL[Eval harness<br/>Hit@k, MRR, answer accuracy] --> RAG
    end
    subgraph Ollama["Ollama server (localhost:11434)"]
        EMB[nomic-embed-text]
        LLM[Chat LLMs<br/>llama3.2, qwen3.5, gemma4]
    end
    GPU[(NVIDIA RTX 4060 Laptop<br/>8 GB VRAM)]
    CH -- /api/embed --> EMB
    RAG -- /api/embed --> EMB
    UI -- /api/chat, streamed --> LLM
    BENCH -- /api/chat, /api/ps --> LLM
    EMB --- GPU
    LLM --- GPU
```

**Request flow for a document question**

1. Each page of the PDF is extracted with pdf.js and split into overlapping chunks, so every chunk keeps its page number.
2. Chunks are embedded with `nomic-embed-text` and held in memory.
3. The question is embedded, compared against every chunk by cosine similarity, and the top 4 chunks are inserted into the system prompt as numbered excerpts.
4. The model is instructed to cite excerpts as `[1]`, `[2]` and to say so when the excerpts do not contain the answer.
5. The UI shows each cited chunk with its source page and similarity score.

## Results

Hardware: NVIDIA GeForce RTX 4060 Laptop GPU (8 GB), ASUS TUF A15, Windows 11, Ollama.

### Benchmark

Prompt: *"Explain in about 150 words how a GPU speeds up training a neural network compared to a CPU."* Temperature 0, up to 300 generated tokens. Each model is unloaded, then loaded with a one-token warm-up request (cold load); speeds are measured on the warm model.

| Model | Params | Quant | File size | Cold load (s) | First token, warm (s) | Generation (tok/s) | Weights read per second* | On GPU |
|---|---|---|---|---|---|---|---|---|
| llama3.2:3b | 3.2B | Q4_K_M | 1.9 GB | 4.1 | 0.05 | **104.9** | ~199 GB/s | 100% |
| qwen3.5:4b | 4.2B | Q4_K_M | 3.1 GB | 6.1 | 0.21 | **70.5** | ~219 GB/s | 100% |
| gemma4:12b | 11.9B | Q4_K_M | 7.5 GB | 14.8 | 0.57 | **24.0** | ~180 GB/s | 100% |

\* Generation speed × model file size: an estimate of how many bytes of weights the GPU streams from memory per second while decoding.

**Repeatability.** Generation speed varied by under 3% across three separate runs (llama3.2:3b 102.3 / 103.5 / 104.9 tok/s; qwen3.5:4b 70.4 / 70.0 / 70.5; gemma4:12b 24.0 / 23.4 / 24.0).

**Prompt processing** measured 2,668 / 207 / 97 tok/s respectively, but the benchmark prompt is only about 38 tokens, so these figures are dominated by fixed overhead and are indicative only.

### RAG evaluation

Document: my MSc final project report (*Autonomous Drone-Based Inspection System Using Computer Vision*, 86 pages, 216 chunks). I wrote 20 factual questions about it, each labelled with the page or pages that contain the answer and the key facts a correct answer must mention ([`eval/fpr_eval_set.json`](eval/fpr_eval_set.json)). Embeddings: `nomic-embed-text`. Generator: `qwen3.5:4b`, temperature 0. Chunks of 900 characters with 150 overlap, top 4 retrieved.

| Retrieval | Hit@1 | Hit@4 | MRR | Answer accuracy |
|---|---|---|---|---|
| Dense (embeddings only) | **50%** | **80%** | **0.63** | **85%** |
| Hybrid (embeddings + BM25, reciprocal rank fusion) | 45% | 70% | 0.57 | 75% |

With 20 questions, one question is 5 percentage points, so the gap between the two methods is two questions on Hit@4. It is a consistent direction across every metric, not a statistically strong result.

### Observations

- **Decoding is memory-bandwidth bound.** Generation speed falls almost exactly in proportion to model size: all three models stream roughly 180 to 220 GB/s of weights, about 70 to 85% of the RTX 4060 Laptop GPU's ~256 GB/s memory bandwidth. Each new token requires reading every weight once, so on this hardware, model size in bytes predicts speed better than parameter count or architecture.
- **A 12B model fits in 8 GB, just.** gemma4:12b (7.5 GB at Q4_K_M) ran fully on the GPU, with `nvidia-smi` showing 7.6 of 8.2 GB in use. There is no headroom for a larger model or a much longer context without spilling to the CPU.
- **`ollama ps` under-reported VRAM.** For gemma4:12b it reported 1.0 GB on the GPU while `nvidia-smi` showed about 7.4 GB in use. The benchmark now flags any model whose reported VRAM is far below its file size, and VRAM figures in this README come from `nvidia-smi`.
- **First-request warm-up distorts naive benchmarks.** Measuring on the first request after loading recorded prompt speeds as low as 4 tok/s for the newer models, because one-off warm-up work was counted as prompt processing. Separating a warm-up request from the measured run fixed this.
- **Dense retrieval found the right page in the top 4 for 16 of 20 questions.** The four misses were all questions whose answers are specific numbers (surface size and resolution, crack dimensions, the motion-blur speed limit, the detector threshold). In several of them the retriever ranked pages from the report's source-code appendix above the methodology text, because the code uses the same terms (for example `max_blur_px` for the motion-blur question).
- **Naive hybrid search made retrieval worse, not better.** Adding BM25 with equal-weight rank fusion lowered Hit@4 from 80% to 70% and answer accuracy from 85% to 75%. Likely causes: no stop-word handling, so common question words such as "what" and "simulated" drive the keyword scores; 29 of the 86 pages are a code appendix full of matching identifiers; and fusion gives the weaker ranking equal weight. Stop-word removal, excluding or down-weighting appendix pages, and weighted fusion are the next experiments.
- **Answer accuracy (85%) was higher than Hit@4 (80%).** Some questions were answered correctly without the labelled page being retrieved, because key figures are repeated elsewhere in the report (the abstract restates most headline results) and because keyword grading accepts any answer that mentions the expected facts.
- **Thinking models need a different grading setup.** The first evaluation run scored 0% answer accuracy because `qwen3.5:4b` spent its whole 400-token budget on hidden reasoning and returned empty answers. Requesting answers without the reasoning phase (`think: false`) and raising the budget fixed it, and the harness now shows each graded answer so a 0% score can be checked by eye.

## Getting started

1. Install Ollama from [ollama.com/download](https://ollama.com/download).
2. Allow the page to call the local Ollama API (browser CORS), then restart Ollama:
   - Windows: `setx OLLAMA_ORIGINS "*"` then quit Ollama from the system tray and start it again
   - macOS: `launchctl setenv OLLAMA_ORIGINS "*"` then restart the Ollama app
3. Pull a chat model and an embedding model:
   ```
   ollama pull llama3.2:3b
   ollama pull nomic-embed-text
   ```
4. Open `index.html` in Chrome or Edge.

PDF parsing loads pdf.js from a CDN the first time it is used. Plain text, Markdown and code files work fully offline.

## Running an evaluation

Create a JSON file with questions about a document you have added in the sidebar:

```json
{
  "doc": "lecture.pdf",
  "questions": [
    { "q": "What does the learning rate control?", "page": 4, "keywords": ["step size", "gradient"] }
  ]
}
```

- `page` is the page that contains the answer. For text files use `"evidence": "exact phrase from the document"` instead.
- `keywords` are facts a correct answer must mention. An answer passes if it contains at least half of them.

See [`eval/example_eval_set.json`](eval/example_eval_set.json).

**Metrics**

- **Hit@k**: share of questions where a chunk from the correct page is among the top k retrieved chunks.
- **MRR** (mean reciprocal rank): average of 1 / rank of the first correct chunk. 1.0 means the right chunk was always ranked first.
- **Answer accuracy**: share of answers that contain at least half of the expected keywords. This is a cheap proxy, not a full correctness judgement.

## Limitations and next steps

- The vector index lives in memory and is rebuilt per session. A persistent store (IndexedDB) would avoid re-embedding.
- The first hybrid (dense + BM25) attempt underperformed dense search on this document. Stop-word handling, metadata filters for appendices and a cross-encoder re-ranker are the next things to measure.
- The evaluation set has only 20 questions, written by the author of the document. A larger, independently written set would give tighter conclusions.
- Keyword grading can miss correct paraphrases and accept loosely correct ones. An LLM-as-judge grader would be more robust.
- Scanned PDFs need OCR, which is not included.
- `OLLAMA_ORIGINS="*"` lets any web page call the local Ollama API. For daily use, restrict it to the origin you serve the page from.

## Tech

Vanilla JavaScript, HTML and CSS (no framework, no build step) · Ollama REST API with NDJSON streaming · pdf.js · nomic-embed-text · Llama 3.2, Qwen 3.5, Gemma 4 and other open-weight models

## License

MIT
