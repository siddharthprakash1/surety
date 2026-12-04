import json
import math
import random
from pathlib import Path

import numpy as np

from surety.calib import metrics as m
from surety.decide import TemperatureScaler
from surety.gate import (
    AdaptiveConformal,
    AdaptiveRisk,
    FittedThreshold,
    FixedThreshold,
    Margin,
    PerChoiceThreshold,
    RiskConformal,
    SplitConformal,
)

SPLITS = ("cal", "test_in", "test_shift")
TAIL = 200


def load_collection(path: Path) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                # a live collection may still be writing its last line
                if line.endswith("\n"):
                    raise
    return rows


def _split(rows, probs, split):
    idx = [i for i, r in enumerate(rows) if r["split"] == split]
    return [probs[i] for i in idx], [rows[i]["gold_id"] for i in idx]


def _present(rows):
    found = {r["split"] for r in rows}
    return [s for s in SPLITS if s in found]


def variants(rows) -> dict[str, list[dict[str, float]]]:
    debiased = [r["probs"] for r in rows]
    cal = _split(rows, debiased, "cal")
    if not cal[1]:
        raise ValueError("no cal split")
    scaler = TemperatureScaler()
    scaler.fit(*cal)
    return {
        "first_run": [r["runs"][0] for r in rows],
        "debiased": debiased,
        "debiased+T": [scaler.apply(p) for p in debiased],
    }


def _fmt(x):
    return f"{x:.3f}" if isinstance(x, float) else str(x)


def _table(header, body) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(_fmt(c) for c in row) + " |" for row in body]
    return "\n".join(lines) + "\n"


def h1_table(rows, vs=None) -> str:
    vs = vs or variants(rows)
    body = []
    for split in _present(rows):
        for name, probs in vs.items():
            p, g = _split(rows, probs, split)
            body.append([split, name, len(g), m.accuracy(p, g), m.ece(p, g), m.brier(p, g),
                         m.confident_error_rate(p, g)])
    return _table(("split", "variant", "n", "acc", "ECE", "Brier", "conf_err"), body)


def _auto_err_ci(sets, gold) -> str:
    lo, hi = m.wilson(sum(len(s) == 1 and s[0] != g for s, g in zip(sets, gold)), len(gold))
    return f"[{lo:.3f}, {hi:.3f}]"


def _sets(policy, probs):
    if isinstance(policy, SplitConformal):
        return [policy.prediction_set(p) for p in probs]
    ds = [policy.decide(p) for p in probs]
    return [[d.option_id] if d.action == "act" else list(p) for d, p in zip(ds, probs)]


def h2_table(rows, eps_list=(0.05, 0.1), vs=None) -> str:
    probs = (vs or variants(rows))["debiased+T"]
    cal = _split(rows, probs, "cal")
    tests = [s for s in _present(rows) if s != "cal"]
    body = []
    for eps in eps_list:
        for policy in (FixedThreshold(0.55), FixedThreshold(0.7), Margin(0.1), FittedThreshold(eps),
                       PerChoiceThreshold(eps), SplitConformal(eps), RiskConformal(eps)):
            policy.fit(*cal)
            for split in tests:
                p, g = _split(rows, probs, split)
                sets = _sets(policy, p)
                body.append([str(eps), policy.name, split, len(g), m.autonomous_error_rate(sets, g),
                             _auto_err_ci(sets, g), m.automation_rate(sets), m.coverage(sets, g),
                             m.mean_set_size(sets)])
    return _table(("eps", "policy", "split", "n", "auto_err", "auto_err_95ci", "automation", "coverage", "set_size"),
                  body)


def _stream(policy, probs, gold, r, seed):
    rng = random.Random(seed)
    sets = []
    for x, y in zip(probs, gold):
        c = policy.prediction_set(x)
        sets.append(c)
        if len(c) != 1:
            w = 1.0
        elif rng.random() < r:
            w = 1 / r
        else:
            w = 0.0  # label unobserved: only the ε drift applies
        policy.update(x, y, w)
    return sets


def _aci_row(policy, rate, sets, gold, alpha):
    return [policy.name, rate, len(gold), m.autonomous_error_rate(sets, gold), _auto_err_ci(sets, gold),
            m.autonomous_error_rate(sets[-TAIL:], gold[-TAIL:]), m.automation_rate(sets), alpha]


def aci_simulation(rows, eps, audit_rates=(0.0, 0.05, 0.2), gamma=0.02, seed=0, vs=None) -> str:
    probs = (vs or variants(rows))["debiased+T"]
    cal = _split(rows, probs, "cal")
    sites = sorted({r["site"] for r in rows if r["split"] == "test_shift"})
    random.Random(seed).shuffle(sites)
    block = {s: k for k, s in enumerate(sites)}
    stream = sorted((i for i, r in enumerate(rows) if r["split"] == "test_shift"),
                    key=lambda i: block[rows[i]["site"]])
    p, g = [probs[i] for i in stream], [rows[i]["gold_id"] for i in stream]

    body = []
    for static_cls, adaptive_cls in ((SplitConformal, AdaptiveConformal), (RiskConformal, AdaptiveRisk)):
        static = static_cls(eps)
        static.fit(*cal)
        body.append(_aci_row(static, "-", _sets(static, p), g, "-"))
        for r in audit_rates:
            policy = adaptive_cls(eps, gamma)
            policy.fit(*cal)
            body.append(_aci_row(policy, f"{r:g}", _stream(policy, p, g, r, seed), g, policy.alpha))
    return _table(("policy", "audit_rate", "n", "auto_err", "auto_err_95ci", "tail_auto_err", "automation",
                   "final_alpha"), body)


def ablation_table(rows_compact, rows_full) -> str:
    full = {r["id"]: r for r in rows_full}
    pairs = [(r, full[r["id"]]) for r in rows_compact if r["id"] in full]
    body = []
    for rs in zip(*pairs):
        p, g = [r["probs"] for r in rs], [r["gold_id"] for r in rs]
        body.append([", ".join(sorted({r["mode"] for r in rs})), len(rs), m.accuracy(p, g), m.ece(p, g),
                     m.brier(p, g), round(np.mean([r["latency_ms"] for r in rs])),
                     round(np.mean([r["state_chars"] for r in rs])), float(np.mean([r["n_perm"] for r in rs]))])
    return _table(("mode", "n", "acc", "ECE", "Brier", "latency_ms", "state_chars", "n_perm"), body)


def risk_coverage_plot(rows, out_png: Path, vs=None) -> None:
    from matplotlib.figure import Figure

    probs = (vs or variants(rows))["debiased+T"]
    fig = Figure(figsize=(5, 4))
    ax = fig.subplots()
    for split, color in zip(_present(rows), ("#2a78d6", "#eb6834", "#1baf7a")):
        p, g = _split(rows, probs, split)
        # quantile thresholds: overconfident splits pile up above any fixed grid's top step
        taus = sorted({float(t) for t in np.quantile([max(x.values()) for x in p], np.linspace(0, 1, 201))})
        curve = [c for c in m.risk_coverage_curve(p, g, taus) if c["acted"] > 0]
        ax.plot([c["acted"] for c in curve], [c["risk"] for c in curve], color=color, lw=2, label=split)
    ax.set(xlabel="coverage (fraction acted)", ylabel="risk (error among acted)", xlim=(0, 1), ylim=(0, None),
           title="Risk–coverage, debiased+T")
    ax.grid(alpha=0.3, lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")


def select_escalated(rows, policy, splits, n, seed, probs=None) -> list[tuple[dict, list[str]]]:
    """Proper-subset sets (2 <= |C| < n_options) on `splits`, round-robin over (split, task_type) strata."""
    probs = probs or variants(rows)["debiased+T"]
    pool: dict[tuple, list] = {}
    for r, p in zip(rows, probs):
        if r["split"] in splits:
            c = policy.prediction_set(p)
            if 2 <= len(c) < len(r["option_ids"]):
                pool.setdefault((r["split"], r["task_type"]), []).append((r, c))
    rng = random.Random(seed)
    queues = [pool[k] for k in sorted(pool)]
    for q in queues:
        rng.shuffle(q)
    picked = []
    while len(picked) < n and any(queues):
        for q in queues:
            if q and len(picked) < n:
                picked.append(q.pop())
    return picked


def h3_table(rows) -> str:
    first: dict[tuple, dict] = {}
    for r in rows:
        first.setdefault((r["id"], r["cond"]), r)
    paired = {i for i, c in first if c == "full"} & {i for i, c in first if c == "set"}
    rows = [r for (i, _), r in first.items() if i in paired]
    body = []
    for cond in ("full", "set"):
        rs = [r for r in rows if r["cond"] == cond]
        if not rs:
            continue
        ins = [r for r in rs if r["gold_in_set"]]
        mean = lambda k: float(np.mean([r[k] for r in rs]))  # noqa: E731
        ans = [r for r in rs if r["chosen"] is not None]
        rate = lambda f: float(np.mean([f(r) for r in rs]))  # noqa: E731
        # rows written before `abstained` existed: a null choice counts as abstention
        abstain = lambda r: r["chosen"] is None and r.get("abstained", True)  # noqa: E731
        body.append([cond, len(rs), mean("correct"),
                     rate(abstain), rate(lambda r: r["chosen"] is None and not abstain(r)),
                     rate(lambda r: r.get("fallback_parsed", False)),
                     float(np.mean([r["correct"] for r in ans])) if ans else float("nan"),
                     float(np.mean([r["correct"] for r in ins])) if ins else float("nan"),
                     round(mean("prompt_tokens")), round(mean("completion_tokens")), round(mean("latency_ms"))])
    table = _table(("cond", "n", "acc", "abstain", "unparsed", "fallback", "acc_given_answer", "acc_gold_in_set", "prompt_tok", "completion_tok", "latency_ms"), body)
    sets = [r for r in rows if r["cond"] == "set"]
    types = sorted({r["task_type"] for r in sets})
    per = ", ".join(f"{t} n={sum(r['task_type'] == t for r in sets)}" for t in types)
    cov = float(np.mean([r["gold_in_set"] for r in sets])) if sets else float("nan")
    # like for like: parse failures differ by condition, so compare on ids both conditions answered
    ans = {c: {r["id"]: r["correct"] for r in rows if r["cond"] == c and r["chosen"] is not None} for c in ("full", "set")}
    both = sorted(set(ans["full"]) & set(ans["set"]))
    f, s = [ans["full"][i] for i in both], [ans["set"][i] for i in both]
    b, c = sum(x and not y for x, y in zip(f, s)), sum(y and not x for x, y in zip(f, s))
    acc = lambda v: f"{np.mean(v):.3f}" if v else "nan"  # noqa: E731
    return (table + f"\ngold_in_set (LAC coverage on the H3 sample): {cov:.3f}; paired n={len(paired)}; {per}\n"
            f"both answered n={len(both)}: acc full {acc(f)} / set {acc(s)}; discordant full-only {b} / set-only {c}; "
            f"exact McNemar p={_mcnemar(b, c):.3f}\n")


def _mcnemar(b: int, c: int) -> float:
    """Exact two-sided McNemar (binomial) p-value on the discordant pairs."""
    n = b + c
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n) if n else 1.0


def h3_fallback(rows, n_boot: int = 2000, seed: int = 0) -> str:
    """H3 as the live runner escalates: ask with the set, and when the reply is NONE or has no usable id, ask again with
    the full list (loop/runner.py). Compared with asking with the full list once, on the rows both conditions ran;
    tokens are prompt + completion over every call; 95 % intervals from a bootstrap over rows."""
    first: dict[tuple, dict] = {}
    for r in rows:
        first.setdefault((r["id"], r["cond"]), r)
    ids = sorted({i for i, c in first if c == "full"} & {i for i, c in first if c == "set"})
    if not ids:
        return "no paired rows\n"
    full, sets = [first[(i, "full")] for i in ids], [first[(i, "set")] for i in ids]
    tok = np.array([[f["prompt_tokens"] + f["completion_tokens"], s["prompt_tokens"] + s["completion_tokens"]]
                    for f, s in zip(full, sets)], float)
    again = np.array([s["chosen"] is None for s in sets])
    acc_full = np.array([f["correct"] for f in full], float)
    acc_set = np.where(again, acc_full, np.array([s["correct"] for s in sets], float))
    tok_full, tok_set = tok[:, 0], tok[:, 1] + np.where(again, tok[:, 0], 0.0)
    idx = np.random.default_rng(seed).integers(0, len(ids), (n_boot, len(ids)))
    d_acc = np.percentile((acc_set - acc_full)[idx].mean(1), [2.5, 97.5])
    d_tok = np.percentile(tok_set[idx].mean(1) / tok_full[idx].mean(1) - 1, [2.5, 97.5])
    b, c = int(np.sum((acc_full == 1) & (acc_set == 0))), int(np.sum((acc_set == 1) & (acc_full == 0)))
    return (f"set, then the full list on NONE or no id (as live): n={len(ids)}, asked again {again.mean():.3f}; "
            f"acc full {acc_full.mean():.3f} vs set {acc_set.mean():.3f} (diff {acc_set.mean() - acc_full.mean():+.3f}, "
            f"95% CI {d_acc[0]:+.3f} to {d_acc[1]:+.3f}; full-only {b} / set-only {c}, exact McNemar p={_mcnemar(b, c):.3f}); "
            f"tokens per step full {tok_full.mean():.0f} vs set {tok_set.mean():.0f} "
            f"({tok_set.mean() / tok_full.mean() - 1:+.1%}, 95% CI {d_tok[0]:+.1%} to {d_tok[1]:+.1%})\n")
