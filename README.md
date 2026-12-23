# glop-models

A skill for making and changing 3D game assets.

**Not ready to use yet.** The stages, Blockout validations and Blockout review tools are in place. Modeling tools and workflow instructions are still to come.

## Install

Download `glop-models.zip` from [Releases](https://github.com/porrijjj/glop-models/releases) and unpack it into your agent's skills folder. For Claude Code that is `~/.claude/skills`. There is no release yet.

GitHub's own source code downloads leave out [glop-core](https://github.com/porrijjj/glop-core), which the skill needs. To work from the source instead, clone it with `--recurse-submodules`.

## What's inside

- `SKILL.md` is where the agent starts.
- `area.json` lists the stages, validations and tools.
- `tools/` holds the tools. They need Python 3.12 and `pip install -r tools/requirements.txt`.
- `core/` is glop-core, pinned to an exact version.

## License

[MIT](LICENSE)
