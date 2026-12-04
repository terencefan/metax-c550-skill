# MetaX C550 skill

A vendor-independent Agent Skill for MACA runtime checks, SGLang/vLLM image
selection and bounded memory/communication measurements on MetaX C550 GPUs.
It is not an official MetaX product.

Install for Codex:

```bash
git clone https://github.com/terencefan/metax-c550-skill.git ~/.codex/skills/metax-c550
```

Invoke `$metax-c550`, or let the agent select it for C550 inference work.
Start with [SKILL.md](SKILL.md). Existing upstream skills are listed in
[references/upstream-skills.md](references/upstream-skills.md).

The benchmark's CPU path has been smoke-tested; GPU paths still need validation
on real C550 hardware. No theoretical peak or unrelated vendor result is
presented as an actual benchmark. Site addresses, allocation IDs and credentials
are intentionally outside this public skill.
