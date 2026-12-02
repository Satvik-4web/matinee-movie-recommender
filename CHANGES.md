# Improvements in this release

- Multi-film favourites in the actual web app, persisted in the browser.
- Sparse item-based collaborative filtering trained on recorded likes (rating >= 3.5).
- Three selectable recommendation modes: content, collaborative, hybrid.
- Fixed, explainable hybrid weights: 45% content, 50% collaborative, 5% log-popularity. Weights were not tuned on test outcomes.
- Cold-start fallback: no favourites → popularity; no collaborative candidate signal → content.
- Selected favourites excluded from results; genre and region filters supported by the personalized API.
- Per-card explanations and raw component scores, with no accuracy/probability claims.
- Strict JSON validation, bounded profile size, deterministic movie-ID tie breaks.
- Chronological comparison of seven methods, including profile-content and collaborative ablations on the same users.
- Five-fold out-of-fold target statistics for the supervised laboratory's training features.
- Windows launcher, setup guide, viva notes, regenerated evaluation and automated tests.

Preserves previous catalog repairs, sparse TF-IDF index, complete title search, fallback posters, request cancellation and syllabus laboratory. Original similar-film ranking remains available for continuity and comparison. The source workspace/repository was not overwritten or pushed.
