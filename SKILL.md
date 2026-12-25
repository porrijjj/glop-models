---
name: glop-models
description: Make, revise or review 3D game assets through staged handoffs and visual validations. Use when gathering references, shaping a Blockout in plain clay, or reviewing a 3D model handoff.
---

# 3D models

This skill structures 3D game asset work into stages with independent reviews and visual evidence.

**Current coverage:** Only the **Reference** and **Blockout** stages are covered so far. Later stages listed in `area.json` (Refinement through LODs) do not have guides or tools yet; tell the user and stop if asked to run them.

## Where to start

Install the requirements once: `pip install -r core/requirements.txt -r tools/requirements.txt` (Python 3.12 or newer).

Read `area.json` for the asset types, tags, stages, validations and tools. In the guides, `glop` stands for `python core/glop.py`: `glop help` lists its commands, and `glop help COMMAND` explains one. Use it to hand in files and save results and reviews, never writing those into `asset.json` by hand. Only `live`, `parts` with their `steps`, `tools` and `sources` are written there by hand, as `core/schema/asset.schema.json` and `core/schema/files.schema.json` describe. An asset's `tags` in `asset.json` (one required **Reference set** tag, plus optional technique tags and `multi-part`) pick the matching rules and suggested tools (suggestions, never bans). Run any script in `tools/` with `--help` for usage.

Read only the guide for your current task:

- **Gathering, matching or reviewing references:** read `guides/references.md`.
- **Making a Blockout or changing an existing model:** read `guides/making.md`.
- **Reviewing a Blockout handoff:** read `guides/reviewing.md`.

Tools in `tools/` are optional aids. The stage rules, required validations in `area.json` and an independent review are mandatory.
