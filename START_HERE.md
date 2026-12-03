# Matinee — start here

Updated recommendation selector: see `MODE_FIX.md`. Stop the old server before starting this copy.

1. Extract the whole ZIP. Do not run it inside the ZIP viewer.
2. On Windows, install Python 3.10+ and double-click `START_WINDOWS.bat`.
3. Open http://127.0.0.1:8502 after the server starts.

The Windows launcher creates a local virtual environment and installs dependencies. Internet is needed for installation. Posters and Google fonts may use the internet; local fallback artwork and movie recommendations work without it after setup. No API key is needed.

Manual setup (Windows, macOS or Linux):

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python web_app.py
```

## Three-minute demo

1. Search for Toy Story using “Find movies similar to”. Select a title to see content-based recommendations.
2. Open a film card and select “Add to my favourites”. Repeat with a second film.
3. In “A little more you”, click “Find my next film”. Read the explanations below the cards.
4. Switch among content, audience tastes and hybrid to demonstrate the model differences.
5. Refresh: your favourites remain in this browser. Clear them to demonstrate the popularity fallback.
6. Open `evaluation_results/Evaluation-Report.md` for actual measured results.

Use the genre and region controls before clicking “Find my next film” to filter personal results. Clicking normal catalog filters returns to catalog browsing. Favourites are stored in browser localStorage; the recommendation request sends their movie IDs to your local server, which does not save the profile.

## Files to read

- `VIVA_GUIDE.md`: simple explanation, formulas, viva answers and limitations.
- `README.md`: architecture, APIs, evaluation and commands.
- `CHANGES.md`: improvements in this release.
- `evaluation_results/`: reproducible metrics and chart.

If port 8502 is busy, stop the previous Matinee server first. Keep this folder together; the included `data/` files are required. The included Flask server is for a local academic demonstration, not a production deployment.
