"""Warm, owner-routed reviews after a stream of ungraded first submissions."""

import multiprocessing as mp
import time
import traceback
from multiprocessing.connection import wait

from . import inverses
from .search import SearchMemory, Solver


def _worker(link, parent, config, rules, eligible):
    parent.close()
    saved = {}
    recompute = getattr(config, "recompute_retries", False)
    try:
        while True:
            update, request = link.recv()
            if update is not None:
                words, policy = update
                solver = Solver(
                    words,
                    lazy=config.lazy,
                    cache_calls=config.cache_calls,
                    early_joins=getattr(config, "early_joins", False),
                    refine_joins=getattr(config, "refine_joins", False),
                    delay_by_type=getattr(config, "delay_by_type", False),
                    inverses=inverses.align(rules, words)
                    if rules is not None
                    else None,
                )
            cpu, start = time.process_time(), time.monotonic()
            retry = isinstance(request, str)
            key = request if retry else request.behaviour
            if not retry:
                saved[key] = (
                    request,
                    config.attempts,
                    None if recompute else SearchMemory(),
                )
            task, cap, memo = saved[key]
            costs = policy(task.inputs, task.outputs) if policy is not None else None
            row = solver.solve(
                task.inputs,
                task.outputs,
                attempts=cap,
                costs=costs,
                joins=config.joins,
                memory=memo,
            )
            if row["termination"] in {"timeout", "error"}:
                raise RuntimeError(f"{key}: {row['termination']}")
            submitted = row["program"] is not None
            if retry or (submitted and eligible is not None and key not in eligible):
                saved.pop(key)
                if memo is not None:
                    memo.close()
            elif not submitted:
                saved[key] = task, config.retry_attempts, memo
            row.update(
                behaviour=key,
                graded=False,
                shown=None,
                solved=None,
                submitted=submitted,
                attempt_limit=cap,
                search_seconds=time.monotonic() - start,
                search_cpu_seconds=time.process_time() - cpu,
            )
            link.send(row)
    except EOFError:
        pass
    except Exception:
        link.send(traceback.format_exc())
    finally:
        for _, _, memo in saved.values():
            if memo is not None:
                memo.close()
        link.close()


def _work(rows):
    fields = (
        "attempts",
        "executions",
        "join_attempts",
        "retained",
        "search_seconds",
        "search_cpu_seconds",
    )
    return {field: sum(row.get(field, 0) for row in rows) for field in fields}


class DeferredSearch:
    """Collect ordered practice rows, then call finish once with the frozen fit.

    Pass only shown tasks. Workers keep declines and eligible answers
    locally until the second solve, including when a learned name changes meaning.
    """

    def __init__(self, config, inverse_rules, *, workers=8, eligible=None):
        self.review = getattr(config, "review_answers", "none")
        if workers < 1 or config.retry_attempts <= 0:
            raise ValueError("positive worker count and retry cap required")
        if self.review == "early" and eligible is None:
            raise ValueError("early review needs the IDs of the first half of requests")
        if self.review not in {"none", "early", "all"}:
            raise ValueError("unrecognized review mode")
        self.eligible = {"none": (), "early": eligible, "all": None}[self.review]
        self.config = config
        self.rules = inverse_rules
        self.workers = workers
        self.owner = {}
        self.finished = False

    def __enter__(self):
        ctx = mp.get_context("fork")
        self.pool = {}
        try:
            for _ in range(self.workers):
                link, end = ctx.Pipe()
                with end:
                    worker = ctx.Process(
                        target=_worker,
                        args=(end, link, self.config, self.rules, self.eligible),
                    )
                    worker.start()
                self.pool[link] = worker
        except BaseException as exc:
            self.__exit__(type(exc), exc, None)
            raise
        return self

    def __exit__(self, error, *_):
        # Later forks inherited earlier parent endpoints. Close in reverse order.
        for link, child in reversed(self.pool.items()):
            link.close()
            if error or not self.finished:
                child.terminate()
            child.join()
        if not error and self.finished and any(p.exitcode for p in self.pool.values()):
            raise RuntimeError("deferred search worker exited abnormally")

    def _batch(self, items, words, policy, retry):
        # First pass: one shared iterator lets any idle lane take the next task.
        # Review: only the owning process can use its memoized values.
        if retry:
            lanes = {link: [] for link in self.pool}
            for key in items:
                lanes[self.owner[key]].append(key)
            queues = {link: iter(lane) for link, lane in lanes.items()}
        else:
            queues = dict.fromkeys(self.pool, iter(items))
        active = set()

        def assign(link, update=None):
            if (job := next(queues[link], None)) is not None:
                link.send((update, job))
                active.add(link)

        for link in self.pool:
            assign(link, (words, policy))
        waiting = {}
        head = 0
        while active:
            for link in wait(active):
                row = link.recv()
                if isinstance(row, str):
                    raise RuntimeError(f"deferred worker failed:\n{row}")
                active.remove(link)
                assign(link)
                key = row["behaviour"]
                if not retry:
                    if key in self.owner:
                        raise ValueError(f"duplicate request: {key}")
                    self.owner[key] = link
                row["carry_worker"] = list(self.pool).index(link)
                waiting[key] = row
            while head < len(items):
                key = items[head] if retry else items[head].behaviour
                if key not in waiting:
                    break
                yield waiting.pop(key)
                head += 1
        assert head == len(items) and not waiting

    def practice(self, tasks, words, policy):
        if self.finished:
            raise RuntimeError("practice already closed")
        return self._batch(list(tasks), words, policy, False)

    def finish(self, first_rows, words, policy, meta):
        """Use the frozen review menu once per selected request, without observation."""
        if self.finished:
            raise RuntimeError("reviews already complete")
        first = list(first_rows)
        if (
            len(first) != len(self.owner)
            or {r["behaviour"] for r in first} != self.owner.keys()
        ):
            raise ValueError("expected every first pass exactly once")
        keys = [
            r["behaviour"]
            for r in first
            if not r["submitted"]
            or self.eligible is None
            or r["behaviour"] in self.eligible
        ]
        repeated = {r["behaviour"]: r for r in self._batch(keys, words, policy, True)}
        declines = [repeated[r["behaviour"]] for r in first if not r["submitted"]]
        reviews = [
            repeated[r["behaviour"]]
            for r in first
            if r["submitted"] and r["behaviour"] in repeated
        ]
        last = max((row.get("stream_stage", 0) for row in first), default=0)
        stage = meta.get("stream_groups", last + 1)
        stats = meta["deferred"] = {
            "workers": self.workers,
            "review_answers": self.review,
            "first_attempts": self.config.attempts,
            "retry_attempts": self.config.retry_attempts,
            "retry_stage": stage,
            "first_rows": len(first),
            "retried": len(declines),
            "reviewed": len(reviews),
            "revised": 0,
            "pending_bytes": (
                0
                if getattr(self.config, "recompute_retries", False)
                else sum(
                    r["memory"]["bytes"] for r in first if r["behaviour"] in repeated
                )
            ),
            "first_work": _work(first),
            "retry_work": _work(declines),
            "review_work": _work(reviews),
            "total_work": _work(first + declines + reviews),
        }
        self.finished = True
        stages = {u["stage"] for u in meta.get("updates", [])}
        for first_row in first:
            key = first_row["behaviour"]
            origin = first_row.get("stream_stage", 0)
            row = first_row | {
                "stream_stage": origin,
                "original_stage": origin,
                "menu_stage": origin if origin in stages else 0,
            }
            if key not in repeated:
                yield row
                continue
            candidate = repeated[key]
            candidate.update(
                original_stage=origin,
                stream_stage=stage,
                menu_stage=stage if "final_update" in meta else 0,
            )
            if row["submitted"]:
                better = (
                    candidate["submitted"] and candidate["attempts"] < row["attempts"]
                )
                stats["revised"] += int(better)
                yield (candidate if better else row) | {
                    "first_pass": row,
                    "review_candidate": candidate,
                    "revised": better,
                    "review_stage": stage,
                }
            else:
                yield candidate | {"first_pass": row}
