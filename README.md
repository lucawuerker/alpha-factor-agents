# Alpha Factor Agents

**Literature-grounded language-model agents for alpha factor research** — a
framework in which LLM agents read the quantitative-finance literature, form
economic hypotheses, implement them as code, and evolve them, while a fixed
deterministic harness decides what survives. The agents never grade their own
proposals, every evaluated candidate feeds a multiple-testing correction, and
the final factor collections are judged on a walk-forward record no part of
the search could adapt to.

The framework accompanies the paper *"Grounding Beats Search: An Ablation
Study of Literature-Grounded Language-Model Agents for Alpha Factor
Research"* (arXiv preprint forthcoming) and the underlying Imperial College
London MSc thesis. The paper is the condensed version; the full thesis
([`MasterThesisLucaWuerker(06059154).pdf`](<MasterThesisLucaWuerker(06059154).pdf>))
carries the complete specification of the framework, the technical proofs,
all agent prompt templates, and the extended analyses. The central empirical
finding shapes the design: **the component that carries the performance is
not the evolutionary loop but the grounding of ideas in a knowledge graph of
the literature** — grounded ideation alone matches the full evolutionary
system at a fraction of the cost, while an ungrounded state-of-the-art model
produces alpha collections indistinguishable from selected noise.

## The research loop

```
 arXiv corpus ──► knowledge graph ──► gap queries: which documented economic
     │            (paper → mechanism      mechanisms does no factor exploit yet?
     │             → factor → field)                │
     │                                              ▼
     │                              grounded hypotheses (cited papers,
     │                              expected sign, optional adversarial review)
     │                                              │
     │                                              ▼
     │                              code generation + validation
     │                              (schema, field scope, causality gate)
     │                                              │
     ▼                                              ▼
 deterministic evaluator ◄────────── candidate factor programs
 · LOCO marginal value to the combined forecast
 · residual-IC independence          │ NSGA-II selection, mechanism-group
 · parsimony (canonical AST)         │ population, LLM mutation/crossover
 · structural novelty                │ guided by deterministic reflection
 · deflated statistics, trial count  ▼
 · progressive reveal ──► prequential walk-forward record
```

Two benchmarks run through the *identical* evaluator: a genetic-programming
formula miner over a fixed typed grammar, and the 101 published formulaic
alphas.

## Installation

```bash
git clone <this-repo>
cd alpha-factor-agents
python -m venv venv
./venv/bin/pip install -r requirements.txt
cp .env.example .env    # add your OPENAI_API_KEY (and/or ANTHROPIC_API_KEY)
```

The default data path is the free yfinance provider — no data subscription is
needed to run the framework. Configure universe, date range and provider with:

```bash
./venv/bin/python -m quant_fund_agent.setup
```

## Quickstart

**Guided walkthrough (recommended first contact):**
`notebooks/evolution_walkthrough.ipynb` runs one full research generation from
a fresh clone — knowledge graph, paper index and embeddings are committed, and
only an API key is needed (a pass costs ~$1–2 under a hard cost ceiling). It
also reads the committed checkpoint of `L4_terra_s0`, the paper's main
evolution run, so you can inspect real surviving factors and their lineage.

**A small live evolution run:**

```bash
./venv/bin/python run_factor_evolution.py --name demo --retrieval graphrag \
  --mechanism-groups 2 --demes-per-group 2 --generations 3 --max-cost-usd 5
```

**One-shot research (no evolution):**

```bash
./venv/bin/python run_factor_research.py --name oneshot-demo --target-factors 10
```

**The GP baseline (no LLM, no API key):**

```bash
QF_USE_MCP=0 ./venv/bin/python run_gp_factor_mining.py --name gp-demo --generations 5
```

Each run writes a self-contained *prerun* under `data/workspaces/` (factor
code, evaluation diagnostics, lineage, walk-forward record).
`run_model_comparison.py --preruns a,b` compares factor sets on IC, diversity
and combined-signal tracks.

## Extending the knowledge graph

The graph is data, not configuration — point the harvester at your own
literature and the agents research inside it:

```bash
# 1. harvest papers (arXiv queries defined in the script, scope-tagged)
./venv/bin/python scripts/populate_papers.py

# 2. embed the corpus (OpenAI embeddings; token-aware batching)
./venv/bin/python scripts/rebuild_embeddings.py

# 3. extract the semantic layer and build the graph
./venv/bin/python scripts/build_knowledge_graph.py

# 4. after runs: link surviving factors back into the graph
./venv/bin/python scripts/link_factors_into_graph.py
```

Mechanism communities, gap queries and group briefs are recomputed from
whatever graph is active (`QF_GRAPH_PATH` pins a frozen snapshot for
comparable experiments — the paper's snapshot is committed under
`data/knowledge/frozen/`).

## Bring your own data

All panel loading goes through the provider abstraction in
`quant_fund_agent/data/` (yfinance, FMP, AlphaVantage, a local FMP archive,
LOBSTER-style CSVs). A provider declares its fields and tiers; the researcher
is automatically restricted to fields the configured feed can serve, and
point-in-time alignment (filing dates, membership masks) is enforced in the
data layer. Adding a provider means implementing one class.

## Reproducing the paper

The ablation ladder and model-comparison runs are specified as resumable plans
in `matrix/` and driven by `run_ablation_matrix.py`:

```bash
./venv/bin/python run_ablation_matrix.py --plan matrix/terra_wf_ladder.yaml --preflight-only
```

Note that the paper's main runs use a local point-in-time FMP archive
(licensed vendor data, not distributable); the free yfinance/FMP paths run the
same code on reconstructable universes. `effective_factors/` contains the full
implementations of the factors selected in the paper, per collection and for
the union book, with `selection_summary.json` documenting the selection.

## Tests

```bash
./venv/bin/python -m pytest tests
```

## Citation

If you use this framework, please cite the paper (BibTeX to follow once the
preprint is up).

## License

MIT — see `LICENSE`.
