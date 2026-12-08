"""What the baseline beam did on each atlas task, recorded through the stack debugger.

    cd ~/repos/wandering-light
    systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0 -- \
      uv run python experiments/traced_values/beams.py checkpoints/traced-values-20261207
        # -> RUN/atlas-beams.jsonl, one line per sampled dev task; resumes.
        #    RUN/atlas-beams.provenance.jsonl gets one line per batch run.

Runs `solve.BEST`'s search (its checkpoint, beam, depth, guard and state cap)
under the debugger's observer, which reads and never steers. The library is
not replayed, so a task the baseline solved from its library is searched
afresh here. Each line keeps the policy's first-op ranking, the leading node
of every layer and whether the search matched the baseline's row.
"""

import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from atlas import NAME, OUT, file_sha256, recorded, sample  # noqa: E402
from trace_values import git_head  # noqa: E402

from wandering_light.solve import BEST  # noqa: E402
from wandering_light.stack_debugger.cli import TRACED_MANIFEST  # noqa: E402
from wandering_light.stack_debugger.context import DebugContext  # noqa: E402
from wandering_light.stack_debugger.session import (  # noqa: E402
    SearchSettings,
    build_session,
)
from wandering_light.stack_debugger.trace import OP_NAMES  # noqa: E402
from wandering_light.stack_policy_hub import fetch_stack_policy  # noqa: E402

STACK_CHARS, FIRST_OPS = 160, 6


def summary(payload, row, recorded):
    task, result, layers = (
        payload["task"],
        payload["result"],
        payload["trace"]["layers"],
    )
    outputs = task["outputs"]

    def lead(depth, node):
        states = node["states"]
        stack = states[0]
        if len(stack) > STACK_CHARS:
            stack = stack[: STACK_CHARS - 1] + "…"
        hits = sum(s == o for s, o in zip(states, outputs, strict=True))
        return [depth, " ".join(node["program"]), stack, hits]

    rows = [
        lead(layer["depth"], layer["nodes"][0]) for layer in layers if layer["nodes"]
    ]
    if layers and layers[-1]["retained"]:
        last = layers[-1]["retained"][0]
        rows.append(lead(layers[-1]["depth"] + 1, last))
    # A search that fits on its first op returns before the policy scores the root.
    root = layers[0]["scores"][0] if layers and layers[0]["scores"] else None
    first = sorted(
        (
            (op, v)
            for op, v in zip(OP_NAMES, root or [None] * len(OP_NAMES), strict=True)
            if v is not None
        ),
        key=lambda item: -item[1],
    )

    same = (
        {
            k: (result[k], row[k])
            for k in ("termination", "depth", "expansions")
            if result[k] != row[k]
        }
        if row
        else {}
    )
    return {
        "id": task["behaviour"],
        "index": task["index"],
        "result": {
            k: result[k]
            for k in (
                "termination",
                "depth",
                "expansions",
                "seconds",
                "program",
                "shown",
                "solved",
            )
        },
        "baseline_source": row and row["source"],
        "matches_baseline": None if row is None else not same,
        "differs": same,
        "first_ops": [[op, round(math.exp(v), 4)] for op, v in first[:FIRST_OPS]],
        "legal_first_ops": len(first),
        "lead": rows,
        **recorded,
    }


def main():
    run = Path(sys.argv[1]).resolve()
    raw = (run / "best-dev.json").read_bytes()  # hash the bytes compared against
    baseline, baseline_sha = json.loads(raw), hashlib.sha256(raw).hexdigest()
    rows = baseline["rows"]
    by_id = {r["behaviour"]: r for r in rows}
    out = run / "atlas-beams.jsonl"
    done = {row["id"] for row in recorded(out)}
    context = DebugContext.load(
        corpus_manifest=TRACED_MANIFEST,
        split="dev",
        checkpoint=fetch_stack_policy(BEST.repo_id, BEST.revision),
        max_state_atoms=BEST.max_state_atoms,
    )
    dev_sha = "sha256:" + file_sha256(OUT / f"{NAME}_dev.jsonl.gz")
    settings = SearchSettings(
        beam_width=BEST.beam_width,
        max_depth=BEST.max_depth,
        guard=BEST.guard,
        max_state_atoms=BEST.max_state_atoms,
    )
    todo = [
        i for i in sample(context.tasks, rows) if context.tasks[i].behaviour not in done
    ]
    # One line per batch, so rows kept from an earlier batch keep their own record.
    with (run / "atlas-beams.provenance.jsonl").open("a") as handle:
        batch = {
            "commit": git_head(),
            "system": BEST.describe(),
            "settings": settings.to_dict(),
            **context.provenance,
            "ids": [context.tasks[i].behaviour for i in todo],
        }
        handle.write(json.dumps(batch) + "\n")
    print(f"{len(todo)} tasks to search, {len(done)} already recorded", flush=True)
    with out.open("a") as handle:
        for n, index in enumerate(todo, 1):
            session = build_session(
                context.scorer,
                context.tasks,
                index,
                settings=settings,
                provenance=context.provenance,
            )
            # No baseline row (a score file older than the payload): keep the
            # trace and say so, rather than stop.
            line = summary(
                session.to_dict(),
                by_id.get(context.tasks[index].behaviour),
                {
                    "dev_sha256": dev_sha,
                    "baseline_sha256": baseline_sha,
                    "settings": settings.to_dict(),
                },
            )
            handle.write(json.dumps(line, separators=(",", ":")) + "\n")
            handle.flush()
            print(
                f"{n}/{len(todo)} dev {index} {line['result']['termination']} "
                f"{line['result']['seconds']} s"
                + (
                    ""
                    if line["matches_baseline"]
                    else " NO BASELINE ROW"
                    if line["matches_baseline"] is None
                    else f" DIFFERS {line['differs']}"
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
