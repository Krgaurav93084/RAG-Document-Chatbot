# Local validation — 2026-11-29

Tested the exact GitHub files (Git blob IDs: app.py `8d3a03cd6186c638dbe34916dabbc42898458436`; evaluation.py `dfb22fa059766c6c0c3193bb56b8e4aa973fb74e`) in a local Python environment, without an OpenAI API key.

- Four synthetic queries over four bundled documents: all retrieval assertions passed.
- Recall@3: 1.0; Precision@3: 0.3333 (fixed denominator of three); MRR: 1.0.
- Department-filter, zero-relevance abstention, invented-citation rejection and valid-citation checks passed.
- FastAPI TestClient: relevant and irrelevant query requests both returned HTTP 200 with expected citation/abstention behavior.

These are small synthetic smoke tests, not a real-world retrieval benchmark, generation faithfulness test, security audit, production access-control verification, or cloud deployment test. No live LLM call was tested.

Reproduce: `python evaluation.py` after installing dependencies in README.
