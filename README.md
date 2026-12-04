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

GPU copy, native MACA transfer and eight-rank collective paths have been exercised
on one eight-C550 system. See the [measured baseline](references/c550-measurements-2026-12-04.md)
for samples, conditions and limitations. These observations are not universal
hardware guarantees or model-inference measurements. Site addresses, allocation IDs and credentials
are intentionally outside this public skill.

A two-node, 16-rank C550 AllReduce run also verified IB/GDRDMA. See
[RDMA setup](references/rdma.md) and the
[sanitized measurements](references/c550-rdma-measurements-2026-12-04.md).

Experimental Flash 1017 model and cache integration boundaries are recorded in
[the compatibility notes](references/flash1017-compatibility.md). Joint P/D,
speculative decoding and cache-restore acceptance remain pending.
