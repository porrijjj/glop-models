---
name: glop-models
description: Make, revise or review 3D game assets through staged handoffs and visual validations. Use when gathering references, shaping a Blockout or Refinement in plain clay, or reviewing a 3D model handoff.
---

# 3D models

This skill structures 3D game asset work into stages with independent reviews and visual evidence.

**Current coverage:** Only the **Reference**, **Blockout** and **Refinement** stages are covered so far. Later stages listed in `area.json` (Game mesh through LODs) do not have guides or tools yet; tell the user and stop if asked to run them.

## Where to start

Install the requirements once: `pip install -r core/requirements.txt -r tools/requirements.txt` (Python 3.12 or newer).

Read `area.json` for the asset types, tags, stages, validations and tools. Run any script in `tools/` with `--help` for usage.

In the guides, `glop` stands for running this skill's `core/glop.py` by its full path from the project's folder (for example, `python /path/to/glop-models/core/glop.py ...`). In a new project that has no dashboard yet, run `glop sync --project FOLDER` once first (for example, `glop sync --project .` from the project's folder); otherwise the first `glop add` cannot find the project. `glop help` lists all commands, and `glop help COMMAND` explains any one command.

## Creating and updating an asset

- **Create the asset once:** run `glop add asset "Name" --type TYPE --in FOLDER --description "..."` (`--description` becomes `about` in `asset.json`). Write in `about` what the asset is for and how close the camera comes in play and in cutscenes (ask the user if unknown).
- **Set tags:** pass `--tag TAG` on `glop add asset` (repeatable), or update later with `glop set NAME`. Use `--reference-set TAG` for the required **Reference set** tag, and `--tags TAG` for optional technique tags and `multi-part`. Because `--tags` replaces every tag outside **Reference set**, repeat `--tags` for every tag you want to keep each time (for example, `glop set NAME --tags organic --tags cloth --tags multi-part`). Tags pick the matching rules and suggested tools (suggestions, never bans).
- **Use `glop` for hand-ins and reviews:** always use `glop hand-in`, `glop result` and `glop review`, never writing those into `asset.json` by hand. On `glop hand-in`, always pass `--stage STAGE`, and pass `--part PART` whenever handing in a single part (without `--part`, the files count as the whole asset). Only `live`, `parts`, a step for each part and stage in the asset's own `steps` (such as `{"stage": "blockout", "part": "lid"}`), `tools` and `sources` are edited in `asset.json` by hand, as `core/schema/asset.schema.json` and `core/schema/files.schema.json` describe.
- **Reviewing:** reviews must be independent (never review your own work). Inspect the handed-in files first before reading notes, earlier reviews (`reviews.json` beside `asset.json`) or running `glop show` (which prints handoff notes and the latest review). Record each finding with `glop result` and then your verdict with `glop review`, both for the revision handed in (`glop help result` and `glop help review` show how).

## Pick your guide

Read only the guide for your current task:

- **Gathering, matching or reviewing references:** read `guides/references.md`.
- **Making a Blockout or changing an existing model:** read `guides/making.md`.
- **Making a Refinement after Blockout approval:** read `guides/refining.md`.
- **Reviewing a Blockout or Refinement handoff:** read `guides/reviewing.md`.

Tools in `tools/` are optional aids. The stage rules, required validations in `area.json` and an independent review are mandatory.
