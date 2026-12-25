# glop-models

A skill for making and changing 3D game assets.

**Early work, no release yet.** Reference, Blockout and Refinement have guides, validations and tools, including tools to shape, brush and crease plain clay. Reference and Blockout have been tried on several assets; later stages in `area.json` (Game mesh through LODs) have no guides or tools yet.

## Install

Download `glop-models.zip` from [Releases](https://github.com/porrijjj/glop-models/releases) and unpack it into your agent's skills folder. For Claude Code that is `~/.claude/skills`. There is no release yet.

GitHub's own source code downloads leave out [glop](https://github.com/porrijjj/glop), which the skill needs. To work from the source instead, clone it with `--recurse-submodules`.

## What's inside

- `SKILL.md` is where the agent starts.
- `area.json` lists the asset types, tags, stages, validations and tools.
- `guides/` holds four short guides: `references.md` for gathering and reviewing references, `making.md` for making a Blockout, `refining.md` for making a Refinement and `reviewing.md` for reviewing Blockout or Refinement.
- `explained/` holds a short page with pictures for each validation and tool: what it shows and what to look for.
- `tools/` holds the tools. Together with `core/`, they need Python 3.12 or newer and `pip install -r core/requirements.txt -r tools/requirements.txt`.
- `core/` is glop, pinned to an exact version.

## License

[MIT](LICENSE)
