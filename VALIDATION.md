# Validation

Completed in the Linux/Python environment:

- `python -m pytest -q`: 53 passed (one environment-level pytest plugin deprecation warning).
- `node --check static/app.js`: passed.
- `python evaluate.py`: completed; all ranking and supervised reports regenerated.
- Ranking rerun after the final cold-start fallback change.
- `python main.py --skip-plots`: completed, including regression, classification, clustering and association-rule demonstrations.
- Flask route tests cover home, static assets, search, movie details, recommendations, posters and personalized requests.
- Hybrid tests cover invalid JSON/profiles, favourite exclusion, component score arithmetic, genre filtering, cold start, known collaborative cosine and training-only interaction fitting.

Limits: browser interaction/mobile visual verification could not run. Playwright browser download returned 403; the installed Chromium launcher points to a missing binary. The Windows launcher was inspected but not executed on Windows. No claim of production readiness or broad recommendation superiority is made.

Benchmark details and raw outputs are in `evaluation_results/`. Only 25 users qualify for ranking evaluation. See the report for exact comparisons and caveats.

Mode update: DOM interaction tests passed using jsdom; see MODE_FIX.md.
