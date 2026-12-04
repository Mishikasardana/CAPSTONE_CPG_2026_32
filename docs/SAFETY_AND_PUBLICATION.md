# Confidentiality, model attribution and publication controls

This is a proposed **private** research repository. Prior to any push, verify the actual GitHub repository visibility through GitHub UI or `gh repo view`. A source-only snapshot is **not automatically safe for public release**.

- **Excluded:** model checkpoints, weight binaries, tokenizer binary caches, original datasets, private evaluation prompts, raw generations, keys, `.env` files, source-rights documents and model download credentials.
- **Included:** carefully selected research Python/C++ scripts, numerical diagnostic and experiment launchers, reviewed source manifests, and evidence-limited Markdown reports. The browser demo source and launchers have been removed from this checkout.
- **Potential disclosure:** hardcoded historical DGX paths, baseline model names and run names remain embedded in unmodified research scripts. Review this material for patent/contractual constraints even in a private repo.
- **Checkpoint hash:** the SHA-256 of the packed checkpoint appears in README for integrity verification, but it is not permission to redistribute it.
- **Unresolved:** no open-source license granted; actual training data permissions are user-reported; raw GPU run reports not inspected; full T-MAC parity fails; independent human blind scoring not supplied.
- **Reviewer-facing artifacts:** author-identifying private GitHub repositories should not be automatically presented as anonymous submissions. Check current venue-specific rules independently.

A static scan of this snapshot checks common secret patterns and blocked file types, but no automated scanner can certify absence of sensitive content. Human review is mandatory before pushing.

- Older Git staging launchers are retained only under `scripts/windows/legacy/` for historical provenance; use the Step 219 launcher.
