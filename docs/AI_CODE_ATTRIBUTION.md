# AI and Code Attribution — MedRestore Gen

## 1. Scope

This document discloses AI-assisted work and code reuse in the MedRestore Gen project, based only on evidence available in the repository.

## 2. AI assistance used

Evidence in the repository indicates the use of AI assistants (ChatGPT/OpenAI and Freebuff) for analysis, coding, testing, and writing support. Exact scope and extent are not fully quantified in available records; treat as `TO BE CONFIRMED` where unspecified.

- ChatGPT/OpenAI: referenced in project materials as an AI assistant for coding and analysis support.
- Freebuff: used for repository auditing, documentation, and remediation work (including this Phase 4.16 documentation pass).

## 3. What AI did NOT do

- No AI tool independently ran training or evaluation.
- No AI tool performed an independent review that produced new experimental results.
- Ruflo MCP integration was available, but no LLM provider was configured (no `ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN`, `OPENROUTER_API_KEY`, or `OLLAMA_API_KEY`), so the intended independent Ruflo agent review could not be completed. This is a documented limitation, not an independent review.

## 4. Code reuse and dependencies

- External libraries used: PyTorch, NumPy, SciPy, scikit-learn, matplotlib, OpenCV, pydicom, h5py, tqdm, etc. (full snapshot: `environment/requirements-lock-windows.txt`).
- Fiche 04 references `scikit-image` and `MONAI`; neither is installed in the recorded environment. The project does not depend on them in this environment.
- `denoising-diffusion-pytorch` is referenced as a resource; reuse/derivation must be declared per file if applicable (`TO BE CONFIRMED`).

## 5. Human oversight

All experimental design, protocol freeze, model selection, and final scientific interpretation were human-directed and recorded in phase reports. AI assistance was advisory; humans retained decision authority.

## 6. Unresolved items

- Per-file AI authorship or assistance tags: `TO BE CONFIRMED`.
- Exact list of AI-generated code segments: `TO BE CONFIRMED`.
- License compatibility of any reused third-party code: `TO BE CONFIRMED`.