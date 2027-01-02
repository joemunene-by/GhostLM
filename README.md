<p align="center">
 <img src="assets/ghostlm_banner.png" alt="GhostLM" width="640">
</p>

<p align="center">
 <img src="https://github.com/joemunene-by/GhostLM/actions/workflows/ci.yml/badge.svg" alt="CI">
 <img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License">
 <img src="https://img.shields.io/badge/python-3.10%2B-blue.svg" alt="Python">
 <img src="https://img.shields.io/badge/PyTorch-2.0%2B-orange.svg" alt="PyTorch">
</p>

# GhostLM

A decoder-only language model written and trained from scratch: tokenizer, attention, optimizer, training loop, evaluation and serving. No pretrained weights and no `AutoModel.from_pretrained`. It is a small generalist (general knowledge, code, math) whose deepest domain is cybersecurity.

The repository is the whole system, not only the model: a multi-domain corpus pipeline, PyTorch, MLX and JAX/TPU trainers, a statistical eval suite, a tool-using agent runtime, retrieval, and four ways to serve it.

## Status

As of 2026-12-29.

| | |
|---|---|
| **Published models** | [`GhostLM-base-2b`](https://huggingface.co/Ghostgim/GhostLM-base-2b), 349M parameters, base pretrained. [`ghost-small-gen`](https://huggingface.co/Ghostgim/ghost-small-gen), 45M parameters |
| **Latest run** | `ghost-base` finished its 30,000-step pretrain from scratch: about 123M tokens seen, final validation loss 3.8658 (perplexity about 47.7). An earlier version of this page said 7.9B; the Batch row under ghost-base explains why |
| **Hardware** | ghost-base trained on a single free Kaggle Tesla T4 in resumable chunks. Smaller models train on a 16 GB Mac mini M4 |
| **Next** | Chat SFT on ghost-base, and a short continued pretrain that adds the code and cybersecurity data the base mix left out, each measured before and after |
| **Tests** | 662, run on Python 3.10 and 3.13 in CI |

## What is in the box

- **Model.** Pre-norm transformer with RoPE, SwiGLU, RMSNorm, grouped-query attention, QK-norm, intra-document attention masking, a KV cache, and an optional mixture-of-experts feed-forward. Every layer is hand-written in [`ghostlm/model.py`](ghostlm/model.py).
- **Three training backends.** PyTorch (CUDA, MPS, multi-GPU DDP), an MLX port that is about twice as fast on Apple Silicon, and a JAX port for TPU. All read the same checkpoints.
- **Optimizers.** AdamW, Muon and NorMuon, with cosine or warmup-stable-decay schedules and a multi-stage domain curriculum.
- **Unattended training.** A supervisor that trains whenever the machine is idle, pauses for memory pressure, resumes from its own checkpoints, evaluates on a schedule and backs up to Hugging Face.
- **Corpus pipeline.** Collectors for 27 sources, near-duplicate removal, benchmark decontamination, and a leakage-proof train/val split.
- **Evaluation.** GhostBench: debiased multi-permutation scoring with bootstrap confidence intervals and paired significance tests.
- **Agent runtime.** A tool-calling loop over any checkpoint, with nine security tools and cite-tagged answers.
- **Retrieval.** A hybrid retriever: exact lookup for CVE, CWE, CAPEC and ATT&CK IDs, dense search for everything else.
- **Ghost Code.** A terminal agent that audits your machine's security, scans code for secrets and vulnerabilities, and fixes things with your approval.
- **Serving.** A chat web app, an HTTP API that speaks the OpenAI, Anthropic, Gemini and Ollama wire formats, an MCP server, and a CLI.

## Quick start

```bash
git clone https://github.com/joemunene-by/GhostLM.git
cd GhostLM
make install
make test
```

Train the smallest model end to end on a CPU:

```bash
make data          # collect and build the corpus
make pretokenize   # optional: memory-mapped token files, instant startup
make train-tiny    # 14.7M parameters
make chat
```

Run the agent with no checkpoint and no network, to see the tool loop work:

```bash
python -m ghostlm.agent --query "What is CVE-2017-0144?" --offline
```

Run the chat app, which downloads `ghost-small-gen` on first use:

```bash
pip install -e '.[serve]'
python -m ghostlm.app --port 8091
```

`make help` lists every target.

## Models

| Model | Parameters | Shape | Status |
|---|---:|---|---|
| ghost-tiny | 14.7M | 2 layers, 256 wide | Reference implementation. Trains on a CPU |
| ghost-small-gen | 45M | 6 layers, 512 wide | Published. First generalist checkpoint |
| **ghost-base** | **349M** | **30 layers, 960 wide** | **Published as [GhostLM-base-2b](https://huggingface.co/Ghostgim/GhostLM-base-2b). Base pretrain done** |
| ghost-1b | 2.1B total, 1.2B active | 24 layers, 1536 wide, 4 experts | Preset defined, untrained |
| ghost-3b | 6.0B total, 3.3B active | 32 layers, 2048 wide, 4 experts | Preset defined, untrained |

### ghost-base

| | |
|---|---|
| Layers, width | 30, d_model 960, d_ff 3936 (SwiGLU) |
| Attention | 15 query heads, 5 key/value heads (GQA), QK-norm, attention gate, value residual |
| Position, norm | RoPE, RMSNorm, pre-norm blocks |
| Context | 1,024 tokens |
| Tokenizer | GPT-2 BPE plus 7 special tokens |
| Optimizer | NorMuon with cautious weight decay, warmup-stable-decay schedule (2,000-step warmup, final 20% linear decay), peak LR 3e-4 |
| Batch | 4,096 tokens per step (batch 4, context 1,024). The run also set gradient accumulation 64, but the trainer splits one batch into that many pieces rather than fetching more, so it added no data |
| Budget | 30,000 steps, about 123M tokens (about 6% of the 2.0B-token corpus) |
| Parameters | 348.8M trainable (tied input and output embeddings) |

Design notes are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/ghost_base_spec.md](docs/ghost_base_spec.md).

## Training pipeline

```mermaid
flowchart LR
    A[Dense pretrain] --> B[4 domain experts]
    B --> C[Merge into MoE]
    C --> D[Train router]
    D --> E[Chat SFT]
```

1. **Dense pretrain.** One 349M model on the full mixed corpus.
2. **Domain experts.** Four branches (cybersecurity, code, math, general) each continue from the last flat-learning-rate checkpoint on one domain.
3. **Merge.** The branches become the experts of a mixture-of-experts model ([`scripts/btx_merge.py`](scripts/btx_merge.py)).
4. **Router.** The routers, attention and norms train on mixed data with the experts frozen.
5. **Chat SFT.** The merged model is fine-tuned on conversation, tool use and cited answers.

The phase plan lives in [`scripts/background/phases.py`](scripts/background/phases.py). Each phase resumes from its own checkpoints, so the run survives pauses, crashes and reboots. Setup and operating notes are in [docs/mac_background_training.md](docs/mac_background_training.md).

Measured on the M4, ghost-base trains at about 775 tokens per second with MLX, against about 410 with PyTorch MPS. Peak trainer memory is 8.7 GB. The published ghost-base run used a free Kaggle Tesla T4 instead, at about 4.9 seconds per 4,096-token step (about 840 tokens per second), in 11-hour chunks that resume from the previous chunk's checkpoint.

## Corpus

The published ghost-base run trained on about 2.0B unique tokens of general text, sampled by a curriculum in proportion to each domain's size:

| Domain | Unique tokens | Share |
|---|---:|---:|
| General web | 1.10B | 55% |
| Diverse web | 0.60B | 30% |
| Math | 0.20B | 10% |
| Knowledge | 0.10B | 5% |

That mix has no code and no security corpora. The separate four-domain corpus below (500M-token target, 490M after cleaning) includes code; the run used it as its held-out validation set, and it is the starting point for the continued pretrain.

| Domain | Tokens | Share |
|---|---:|---:|
| General web | 210M | 42% |
| Code | 150M | 30% |
| Math | 70M | 14% |
| Knowledge | 70M | 14% |

Security depth is not baked into the base corpus. It is added afterwards in the cybersecurity expert phase. General-web text comes from FineWeb-Edu and other filtered web sources, code from permissively licensed repositories, math from open-web-math, and knowledge from Wikipedia. The security corpora (NVD, MITRE ATT&CK, CAPEC, CWE, OWASP, Exploit-DB, NIST SP 800, security RFCs, CTF writeups) feed the expert phase. Per-source counts, licenses and reproduction commands are in [CORPUS.md](CORPUS.md).

## Results

All multiple-choice numbers use debiased text scoring: the log-probability of each option's text under several option orderings, so letter bias cannot help. Chance is 25%.

### ghost-small-gen (45M, published)

Full benchmark sets. Details and confidence intervals in [docs/scorecard.md](docs/scorecard.md).

| Benchmark | n | Accuracy |
|---|---:|---:|
| ARC-Easy | 2,365 | 27.2% |
| ARC-Challenge | 1,165 | 24.3% |
| OpenBookQA | 500 | 27.4% |
| SecQA | 210 | 34.3% |
| CTF eval | 30 | 63.3% |

### ghost-base (349M, published)

The finished generalist pretrain, step 30,000, on the full benchmark sets with 4 answer-order permutations. The interval is a 95% bootstrap over questions. The CTF set was not rerun.

| Benchmark | n | Accuracy | 95% CI |
|---|---:|---:|---:|
| ARC-Easy | 2,365 | 25.6% | 24.0-27.1 |
| ARC-Challenge | 1,165 | 28.2% | 26.0-30.5 |
| OpenBookQA | 500 | 30.9% | 27.4-34.6 |
| SecQA | 210 | 52.4% | 46.5-58.1 |
| Math | 150 | 22.5% | 16.2-29.3 |

### ghost-base, prior cyber-corpus run (349M)

These numbers are from the earlier cyber-weighted run (the October pretrain), on 200-question samples (30 for CTF, 120 for math), so the intervals are wide.

| Benchmark | Step 1,501 | Step 3,076 |
|---|---:|---:|
| SecQA | 43.5% | 58.5% |
| OpenBookQA | 31.8% | 35.8% |
| ARC-Challenge | 21.5% | 25.3% |
| ARC-Easy | 27.3% | 25.3% |
| CTF eval | 70.0% | 61.7% |
| Math | 25.8% | 17.5% |

### What the numbers mean

- Security knowledge is the clear signal: SecQA is 52.4% on the generalist base, even though its pretrain mix had no security corpora.
- ARC-Challenge and OpenBookQA are now above chance, which the 45M model and the earlier run were not. ARC-Easy and math are still at chance.
- The base is not instruction-tuned. Free-form generation is fluent but often factually wrong and repetitive. This is why the chat app answers from retrieved sources and cites them, and why chat SFT is the next step.
- The earlier ghost-small line showed the same pattern: steady gains on multiple choice, near zero on free-form fact recall. That history, with every table, is in [docs/project_history.md](docs/project_history.md).

## Using a model

**Chat app.** A local web app with streaming, retrieval, citations and server-side chat history. See [docs/web_app.md](docs/web_app.md).

```bash
python -m ghostlm.app --port 8091
```

**HTTP API.** Any client built for OpenAI, Anthropic, Gemini or Ollama can point at it unchanged. Tool calls run server-side.

```bash
python -m ghostlm.agent.server --checkpoint <checkpoint.pt> --port 8000
```

**MCP server.** Exposes the model, the agent loop, and deterministic NVD and MITRE lookups to any MCP client. The checkpoint loads on first use. See [docs/mcp.md](docs/mcp.md).

```bash
claude mcp add ghostlm -- python3 scripts/mcp_server.py --checkpoint <checkpoint.pt>
```

**Agent CLI.** Tool-using loop with a JSON trace. Tools use their real upstream APIs when keys are set and fall back to an offline cache.

```bash
python -m ghostlm.agent --query "Explain T1059" --checkpoint <checkpoint.pt>
```

**Ghost Code.** A terminal agent for securing your machine and your code, in the style of Claude Code. `/audit` checks the machine (firewall, disk encryption, open ports, remote access, startup items, accounts, SSH), `/scan` checks a project for leaked secrets and risky code, and it reads, edits and runs things with your approval. It is built to run on GhostLM. Until the chat and agent training phases finish there is no GhostLM checkpoint that can drive it, so Ghost Code is not yet available for use. During training it is exercised against a stand-in local model through any OpenAI-compatible endpoint. See [docs/ghost_code.md](docs/ghost_code.md).

```bash
pip install -e '.[code]'
ghost
```

<p align="center">
 <img src="assets/ghost_code_demo.gif" alt="Ghost Code scanning a project, finding three hardcoded secrets and fixing a command injection" width="760">
</p>

<p align="center"><sub>A test run made to check that the agent works before GhostLM can drive it: a real session against a stand-in local 8B model (qwen3 on Ollama), played at 3x speed.</sub></p>

The ghost above the input box acts out what the agent is doing, and wanders off for a nap when there is nothing to do.

<p align="center">
 <img src="assets/ghost_mascot.gif" alt="The Ghost Code mascot thinking, reading, searching, writing, running a command, inspecting security, answering, waiting and idling" width="620">
</p>

**Export.** Pickle-free safetensors with a SHA-256 and config.

```bash
python scripts/export.py --format safetensors
```

## Repository layout

```
ghostlm/            Core library
  model.py          Transformer, attention variants, MoE
  mlx_model.py      MLX port of the decoder
  trainer.py        PyTorch training loop
  muon.py           Muon and NorMuon optimizers
  curriculum.py     Multi-stage domain curriculum
  rag.py            Hybrid retriever
  identity.py       Single source for the assistant's persona
  agent/            Tool-using runtime, HTTP server, teacher client
  app/              Chat web app
  code/             Ghost Code, the terminal security and coding agent
ghostbench/         Evaluation suite
scripts/            Training, data, eval and export CLIs
  background/       Supervisor, phase plan, dashboard
data/               Collectors, corpus manifests, tokenizers
tests/              662 tests
docs/               Design notes, runbooks, findings
```

## Documentation

| Topic | Where |
|---|---|
| Architecture | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) |
| ghost-base spec | [docs/ghost_base_spec.md](docs/ghost_base_spec.md) |
| Training on a Mac in the background | [docs/mac_background_training.md](docs/mac_background_training.md) |
| Training on a rented GPU | [docs/ghost_base_gpu_runbook.md](docs/ghost_base_gpu_runbook.md) |
| Corpus | [CORPUS.md](CORPUS.md), [docs/dataset.md](docs/dataset.md) |
| Evaluation and scorecard | [docs/scorecard.md](docs/scorecard.md), [docs/capability_atlas.md](docs/capability_atlas.md), [RESULTS.md](RESULTS.md) |
| Chat tuning and teacher data | [docs/chat_tuning.md](docs/chat_tuning.md), [docs/teacher_sft.md](docs/teacher_sft.md) |
| Retrieval | [docs/rag.md](docs/rag.md) |
| Web app, MCP | [docs/web_app.md](docs/web_app.md), [docs/mcp.md](docs/mcp.md) |
| Ghost Code | [docs/ghost_code.md](docs/ghost_code.md) |
| Model card | [MODEL_CARD.md](MODEL_CARD.md) |
| History, changelog | [docs/project_history.md](docs/project_history.md), [CHANGELOG.md](CHANGELOG.md) |

## Roadmap

1. Finish the ghost-base pipeline on the Mac: pretrain, experts, merge, router, chat tuning.
2. Retrain ghost-base on a GPU with the full token budget. This is the largest single quality gain available.
3. Long context (16K) through a RoPE rebase and a long-form fine-tune.
4. ghost-1b, trained as a mixture-of-experts from the first step.

Milestones, compute estimates and corpus targets are in [ROADMAP.md](ROADMAP.md).

## Why from scratch

Two reasons. A model trained with security text in its tokenizer and weights from the start treats CVE IDs, shell one-liners and technique names as ordinary vocabulary, where a fine-tune of an aligned model has to work against its prior. And the project is a study in how these systems are built: every component is readable in this repository, with nothing hidden behind a library call.

GhostLM is not competing with large models. It aims to be a small, transparent generalist with real security depth, measured with care and described accurately.

## Related

[`ghostloop`](https://github.com/joemunene-by/ghostloop) applies the same agent runtime, fail-closed safety gates and paired-comparison evaluation to robot motion primitives.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT. See [LICENSE](LICENSE).

## Author

**Joe Munene**, [Complex Developers](https://github.com/joemunene-by). Built in Nairobi, Kenya.
