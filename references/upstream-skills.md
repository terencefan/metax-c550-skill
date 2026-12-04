# Existing open-source MetaX skills

Discovery checked against GitHub repository trees on 2026-12-04. These skills
address narrower tasks; no complete C550 deployment/communication/telemetry
operations skill was identified in the inspected trees. This is not proof that
none exists elsewhere. Read current contents and licenses before reuse.

| Source | Useful scope | Relationship to this skill |
| --- | --- | --- |
| [MetaX-MACA/vLLM-metax skills](https://github.com/MetaX-MACA/vLLM-metax/tree/master/.agents/skills) | Environment checking, model adaptation, attention, registry and patch upgrades, model trimming and branch ports | Official framework engineering guidance; does not establish SGLang or site orchestration behavior |
| [MetaX-MACA/mcoplib optimized-cuda-kernels](https://github.com/MetaX-MACA/mcoplib/tree/main/Skills/optimized-cuda-kernels) | C500-family kernel optimization and benchmarking | Use when working on kernels; do not reuse its hardware assumptions as measured C550 results |
| [DeepLink-org/DeepEval-Skills metax-nlp-operator](https://github.com/DeepLink-org/DeepEval-Skills/tree/main/skills/MetaX/nlp/metax-nlp-operator) | MetaX NLP operator accuracy/performance evaluation | Community operator evaluation; distinct from end-to-end inference and interconnect tests |

The public skill here contains original operational guidance and a standalone
benchmark. It references upstream skills rather than installing or copying
their executable workflows automatically.
