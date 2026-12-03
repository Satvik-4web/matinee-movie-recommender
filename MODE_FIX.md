# Recommendation mode fix

The mode selector now refreshes recommendations automatically, both after choosing a single film and when using favourites. Single-film requests now use the selected model rather than always calling the legacy similar-film endpoint. Effective mode/fallback appears directly above results. CSS/JS URLs have a new version to avoid stale cached code.

Carry On Jatta has zero recorded ratings in the bundled data. Audience/hybrid recommendations therefore deliberately fall back to content; identical results are expected and explained. No ratings or differences have been fabricated. Toy Story (ID 1) produces different rankings in all three modes in regression tests.

## Install this update

Stop the running server with Ctrl+C. Extract this ZIP to a new folder, run START_WINDOWS.bat from that folder, then open http://127.0.0.1:8502 and press Ctrl+F5. Avoid starting the old folder's server. Browser favourites remain available on the same localhost address.

## Validation

53 Python tests pass. JavaScript syntax check passes. A jsdom interaction test verifies single-film endpoint selection, all dropdown change events, fallback notice and favourites flow. This checks DOM behaviour, not rendered visual layout.

To reproduce UI event checks, install Node.js, run `npm install --no-save jsdom` in the project folder, then `node tests/mode-switch.cjs`. For backend checks run `python -m pytest -q`.
