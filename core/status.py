"""Refuse an asset that breaks the rules, or work out the status of each step.

python status.py AREA.json ASSET.json [--files ROOT]
"""
import argparse
import json
from graphlib import CycleError, TopologicalSorter
from hashlib import sha256
from pathlib import Path

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parent
WORDS = json.loads((ROOT / "words.json").read_text("utf-8"))


class Invalid(ValueError):
    """The data breaks a rule. The message lists every problem found."""


def problems(schema, value, at):
    for e in Draft202012Validator(schema).iter_errors(value):
        yield f"{'.'.join([at, *map(str, e.absolute_path)])}: {e.message}"


def shape(name, value):
    found = list(problems(json.loads((ROOT / "schema" / f"{name}.schema.json").read_text("utf-8")), value, name))
    if found:
        raise Invalid("\n".join(found))


def unique(rows, what):
    ids = [r["id"] for r in rows]
    return [f"{what} listed twice: {i}" for i in sorted({i for i in ids if ids.count(i) > 1})]


def check_area(area):
    shape("area", area)
    stages = {s["id"] for s in area["stages"]}
    found = unique(area["stages"], "stage") + unique(area["checks"], "check") + unique(area["tools"], "tool")
    retired = {old: word for word, entry in WORDS.items() for old in entry["not"]}
    for row in area["stages"] + area["checks"] + area["tools"]:
        old = row["name"].casefold()
        if old in retired:
            found.append(f"{row['id']}: say {retired[old]}, not {old}")
    for row in area["checks"] + area["tools"]:
        found += [f"{row['id']}: unknown stage {s}" for s in row["stages"] if s not in stages]
    if found:
        raise Invalid("\n".join(found))


def key(step):
    return f"{step['part']}.{step['stage']}"


def plan(area, asset):
    """Map each step to the steps it waits for: the part's previous planned stage, plus `after`."""
    order = [s["id"] for s in area["stages"]]
    parts = {p["id"] for p in asset["parts"]}
    steps = {key(s): s for s in asset["steps"]}
    found = unique(asset["parts"], "part")
    found += [f"part {p['id']}: unknown parent {p['parent']}" for p in asset["parts"] if p.get("parent", p["id"]) not in parts]
    if len(steps) != len(asset["steps"]):
        found.append("a step is listed twice")
    waits = {}
    for k, s in steps.items():
        if s["part"] not in parts or s["stage"] not in order:
            found.append(f"{k}: unknown part or stage")
            continue
        earlier = [f"{s['part']}.{o}" for o in order[: order.index(s["stage"])] if f"{s['part']}.{o}" in steps]
        waits[k] = sorted({*earlier[-1:], *s.get("after", [])})
        found += [f"{k}: waits for unknown step {w}" for w in waits[k] if w not in steps]
    if found:
        raise Invalid("\n".join(found))
    try:
        return steps, waits, list(TopologicalSorter(waits).static_order())
    except CycleError as e:
        raise Invalid(f"steps wait for each other: {' > '.join(e.args[1])}") from None


def revisions(steps, waits, order):
    """A step's revision covers its files and everything upstream, so an upstream change reopens it."""
    out = {}
    for k in order:
        lines = sorted(f"{f['path']} {f['sha256']}" for f in steps[k].get("files", []))
        lines += [f"{w} {out[w]}" for w in waits[k]]
        out[k] = sha256("\n".join(lines).encode()).hexdigest()
    return out


def check_report(area, step, at):
    """A current approval has to be earned. Return every reason it was not."""
    report, rules = step["report"], area["approval"]
    checks = {c["id"]: c for c in area["checks"] if step["stage"] in c["stages"]}
    found, seen = [], set()
    for r in report["results"]:
        name = (r["check"], r.get("where"))
        if r["check"] not in checks:
            found.append(f"{at}: {r['check']} is not a check for this stage")
        elif checks[r["check"]]["evidence"] and "evidence" not in r:
            found.append(f"{at}: {r['check']} needs evidence")
        if name in seen:
            found.append(f"{at}: {r['check']} reported twice for the same place")
        seen.add(name)
    review = report.get("review")
    if not review:
        return found
    if review["by"].strip().casefold() == step["maker"].strip().casefold():
        found.append(f"{at}: the maker cannot review their own work")
    if review["kind"] not in rules["by"]:
        found.append(f"{at}: this area needs a review by {' or '.join(rules['by'])}")
    if review["verdict"] == "approved":
        outcomes = {r["outcome"] for r in report["results"]}
        missing = [c["id"] for c in checks.values() if c["required"] and c["id"] not in {r["check"] for r in report["results"]}]
        found += [f"{at}: approved without {c}" for c in missing]
        if "fail" in outcomes:
            found.append(f"{at}: approved with a failed result")
        if "open" in outcomes and rules["open_results"] == "block":
            found.append(f"{at}: approved with an open result")
    return found


def step_status(step, revision, waiting):
    report = step.get("report")
    if waiting:
        return "waiting"
    if "files" not in step:
        return "ready"
    if report and report["revision"] != revision:
        return "changed"
    if report and (report.get("review", {}).get("verdict") == "needs changes" or any(r["outcome"] == "fail" for r in report["results"])):
        return "needs changes"
    return "approved" if report and "review" in report else "in review"


def own_data(area, asset):
    rows = [("asset", asset, "asset")]
    for s in asset["steps"]:
        rows.append(("step", s, key(s)))
        report = s.get("report", {"results": []})
        rows += [("result", r, f"{key(s)}.{r['check']}") for r in report["results"]]
        rows += [("review", report["review"], f"{key(s)}.review")] if "review" in report else []
    for kind, row, at in rows:
        schema = area.get("data", {}).get(kind)
        if schema:
            yield from problems(schema, row.get("data", {}), f"{at} data")
        elif "data" in row:
            yield f"{at}: this area declares no {kind} data"


def check_files(asset, root):
    root = Path(root).resolve()
    for s in asset["steps"]:
        report = s.get("report", {"results": []})
        rows = s.get("files", []) + [f for r in [*report["results"], report.get("review", {})] for f in r.get("evidence", [])]
        for f in rows:
            path = root / f["path"]
            if not path.is_file():
                yield f"{key(s)}: missing {f['path']}"
            elif sha256(path.read_bytes()).hexdigest() != f["sha256"]:
                yield f"{key(s)}: {f['path']} is not the recorded file"


def status(area, asset, root=None):
    """Return {step: {status, revision, waiting}} or raise Invalid."""
    check_area(area)
    shape("asset", asset)
    if asset["area"] != area["id"]:
        raise Invalid(f"asset belongs to {asset['area']}, not {area['id']}")
    steps, waits, order = plan(area, asset)
    revision = revisions(steps, waits, order)
    found = list(own_data(area, asset))
    for k, s in steps.items():
        if "report" in s:
            found += check_report(area, s, k)
    if root:
        found += check_files(asset, root)
    if found:
        raise Invalid("\n".join(found))
    out = {}
    for k in order:
        waiting = [w for w in waits[k] if out[w]["status"] != "approved"]
        out[k] = {"status": step_status(steps[k], revision[k], waiting), "revision": revision[k], "waiting": waiting}
    return {k: out[k] for k in steps}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("area", type=Path)
    ap.add_argument("asset", type=Path)
    ap.add_argument("--files", type=Path, metavar="ROOT", help="also confirm every listed file on disk")
    args = ap.parse_args()
    try:
        result = status(*(json.loads(p.read_text("utf-8")) for p in (args.area, args.asset)), args.files)
    except Invalid as e:
        raise SystemExit(f"Invalid\n{e}")
    for name, row in result.items():
        print(f"{name:20} {row['status']:14} {'for ' + ', '.join(row['waiting']) if row['waiting'] else ''}".rstrip())
