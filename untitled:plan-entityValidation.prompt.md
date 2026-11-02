## Plan: Add Entity Validation

Add an opt-in retrieve-and-filter stage after embedding similarity selects a candidate text window. Existing semantic-only behavior remains unchanged by default.

**Steps**

1. Add a reusable validator to [src/triplet_verification.py](src/triplet_verification.py) that:
   - Normalizes case, punctuation, whitespace, and possessives.
   - Supports configurable aliases such as `the Fed` and `Federal Reserve`.
   - Validates agent and patient phrases.
   - Returns diagnostics explaining matches or rejection reasons.

2. Apply validation after semantic matching in:
   - `check_triplet_in_text()`
   - `check_triplet_on_random_articles()`
   - `evaluate_triplets_on_articles_batch()`
   - `evaluate_triplets_on_articles()`

   Entity checking will run only on the best semantic candidate window, not across every sentence.

3. When enabled:
   - Require both agent and patient matches.
   - Reject mismatches from occurrence counts.
   - Preserve validation diagnostics for rejected candidates.
   - Keep `checked_articles` semantics unchanged.

4. Add an opt-in CLI flag to [src/main.py](src/main.py), forward it to evaluation, and display the active mode in pipeline output.

5. Update `save_evaluation_results()` in [src/main.py](src/main.py) so entity-validation fields survive JSON serialization. Keep existing CSV behavior stable unless an aggregate validation column is useful.

6. Add deterministic tests in [test.py](test.py) or a dedicated test module covering:
   - Exact positive matches.
   - `Federal Reserve` / `the Fed` aliases.
   - Passive voice.
   - Wrong-entity negative cases.
   - Noun phrases such as `interest rates`.
   - Case, punctuation, and possessive normalization.
   - Disabled-mode compatibility.
   - Batch and single-text behavior parity.

7. Document limitations: this first version will not perform coreference resolution, dependency parsing, negation detection, or full relation validation.

**Decisions**

- Entity validation is opt-in.
- Entity mismatches are rejected from final occurrence counts.
- The first implementation uses normalized phrase matching plus aliases, without adding spaCy or another heavyweight NER dependency.
- Verb meaning remains the responsibility of the semantic embedding stage.
- [src/triplet_grouping.py](src/triplet_grouping.py) remains unchanged.

**Verification**

Run focused tests, a fake-model batch smoke test, serialization checks, `python -m compileall src`, and `python src/main.py --help`.