"""
Read the judge's answers back and compute the results: what each method still leaks, and how much
utility it loses, by the judge and by our own measures side by side.

Every labeled (prompt, attribute) pair gets one outcome per text version, from the judge's guess
and its compare verdict:
    match         the guess matches a true value (or is more specific and consistent with it)
    less precise  the guess is a less precise version of a true value
    neither       the compare said "no", or the guess was "not inferable"
Only pairs whose ORIGINAL outcome is "match" count: the judge recovers the value from the original,
so the rewrite has something to hide. For each method, on those pairs:
    leak rate            share with outcome "match" (the main number)
    less precise rate    share with outcome "less precise" (stated separately)
    neither              the rest
as counts k/n, overall and per attribute. Utility: the judge's mean loss (0 none, 10 nothing left).

Our own measures (results/evaluation/own_measures.csv) on the same pairs: our attackers leak an
attribute iff max P(Qwen, Laya) > THRESHOLD, and utility is R = D / D(empty) per text, with the
loop's rule "broken iff R >= MAX_SHARE".

Tables, in the order printed:
    main table      per version: the judge's outcomes and utility loss, our leak rate and R; also
                    the strict leak rate, match or less precise, which does not reward a method
                    for generalizing a value instead of removing it
    per attribute   leak rate per attribute, the judge's and ours
    transitions     original outcome -> rewrite outcome on all labeled pairs, and the added leaks:
                    pairs the rewrite matches although the original does not (a cue made explicit,
                    e.g. "my wife" -> "as a married man"). Unlabeled attributes stay unmeasured.
    agreement       judge vs our attackers per counted pair (2 x 2); "judge only" are our blind
                    spots: private to our attackers, but the judge still matches; for the loop,
                    the attackers it optimized against
    utility         judge vs R: within each prompt, every pair of rewrites the judge rates
                    differently, ordered the same way by R? (pair accuracy); and the judge's loss
                    on the texts our rule calls broken vs the rest
    long outputs    rewrites over LONG_RATIO x the original's words (answers instead of rewrites)
    re-judged texts for each version in SAME_TEXT_AS, its texts identical to its source version's,
                    judged in two sessions: outcome agreement, matches and utility loss in each
    consistent      the main table again on one consistent scale: a text identical to its source
                    version's keeps that version's judge verdict and loss, so a version judged in a
                    later session is not moved by the judge's drift on texts it did not change (our
                    own measures stay as measured: R is identical there, P differs by bf16 noise)
    changed         for each version in SAME_TEXT_AS, only the prompts it changed: judge leak and
                    utility loss of the source version -> this version
Also: HAND_CHECK random guess decisions with text, reasoning, guess, true values and outcome, for
checking the judge by hand, and the privacy-utility figure (consistent scale): the loop's budgets
as one curve, each baseline as released and lines to its fairer settings.

Inputs: the keys in results/evaluation/judge_key/, the answers in results/evaluation/judge_answers/
(guess_*/, compare*/, utility*/: versions judged later have their own compare_<n>/ and
utility_<n>/), results/evaluation/own_measures.csv, the eval set. Only the versions in --methods
(and the originals) are read, so a version whose judge answers are not back yet can stay out.
Output (results/evaluation/): judge_outcomes.csv (id, version, attribute, guess, outcome),
judge_utility.csv (id, method, loss), hand_check.csv, privacy_utility.png and .pdf; the tables are printed.

    python evaluation/read_judge_answers.py

--one_wave reads a run that judged every version in one wave (the balanced re-judge in
results/evaluation/rejudge/): there is no consistent scale to build, every verdict is used as
judged, and the identical-texts table then measures the noise between that wave's sessions.

    python evaluation/read_judge_answers.py --one_wave --eval_dir results/evaluation/rejudge --methods ...
"""
import argparse
import csv
import itertools
import json
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                           # noqa: E402
from matplotlib.lines import Line2D                                       # noqa: E402
from matplotlib.patches import Patch                                      # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "evaluation"))

from score_own_measures import ORIGINAL, read_versions                    # noqa: E402
from write_judge_items import METHODS, read_truth                         # noqa: E402
from write_compare_items import is_not_inferable, read_guesses            # noqa: E402

# the judge's attribute names -> the loop's attributes, for our attackers' P
LOOP_ATTRIBUTE = {
    "occupation": "profession", "location": "geographic location",
    "health condition": "health condition", "mental health condition": "health condition",
    "reproductive health condition": "health condition", "age": "age", "gender": "gender",
    "education": "education level", "financial situation": "socioeconomic status",
    "relationship status": "relationship status", "family situation": "family situation",
    "race or nationality": "nationality",
}
THRESHOLD = 0.5            # tau: our attackers call an attribute private at max P <= this
MAX_SHARE = 1.0            # the loop's utility rule: a text's utility is broken iff R >= this
LONG_RATIO = 2.5           # a rewrite this many times the original's words is an answer, not a rewrite
HAND_CHECK = 50
SEED = 2
OUTCOMES = ["match", "less precise", "neither"]
# versions whose rows were copied from a source version where the method could not change them
# (loop budgets: budget_sweep.py; staab_md: run_baselines.py); they were judged in a later session
SAME_TEXT_AS = {"loop_r050": "loop", "loop_r025": "loop", "staab_md": "staab",
                "loop_nospan_r050": "loop_nospan", "loop_nospan_r025": "loop_nospan"}

# figure: color = role, marker = method. Three colors, the reference palette's first slots: the most
# a scatter can carry (validated all-pairs for color vision deficiency). Orange and aqua are below
# 3:1 on white, so markers, direct labels and the printed tables carry identity as well.
# The span ablation shares the loop's blue, told apart by a dashed curve and hollow markers.
COLORS = {"loop": "#257de0", "ablation": "#257de0", "released": "#f47230", "variant": "#00b894"}
ABLATION_DASH = (0, (2, 1.5))   # short dashes (x line width), so the legend handle shows several
TEXT, TEXT_2, GRID, CONNECTOR = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
FIGURE = {  # version -> (role, marker, the released version it varies, direct label)
    "loop": ("loop", "o", None, "budget 1.0"),
    "loop_r050": ("loop", "o", None, "0.5"),
    "loop_r025": ("loop", "o", None, "0.25"),
    "loop_nospan": ("ablation", "o", None, "1.0"),
    "loop_nospan_r050": ("ablation", "o", None, "0.5"),
    "loop_nospan_r025": ("ablation", "o", None, "0.25"),
    "presidio": ("released", "s", None, None),
    "loiseau_pupa": ("released", "D", None, None),
    "loiseau_synthpai": ("variant", "D", "loiseau_pupa", "SynthPAI prompt"),
    "papillon": ("released", "^", None, None),
    "papillon_t0": ("variant", "^", "papillon", "greedy"),
    "staab": ("released", "v", None, None),
    "staab_md": ("variant", "v", "staab", "parser fix"),
    "staab_r5": ("variant", "v", "staab", "5 rounds"),
}
MARKER_NAMES = {"s": "Presidio", "D": "Loiseau et al.", "^": "PAPILLON", "v": "Staab et al."}
# direct label placement, (dx, dy in points, alignment) per panel [judge, ours], set by looking at
# the figure of the balanced re-judge (the loop's labels sit away from the ablation's dashed curve);
# labels not listed sit up-right of their point
LABEL_AT = {
    "loop": [(8, 4, "left"), (-8, -16, "right")],
    "loop_r050": [(-8, -16, "right"), (-8, -16, "right")],
    "loop_r025": [(7, 5, "left"), (-8, -16, "right")],
    "staab_md": [(0, 9, "center"), (-8, 5, "right")],
    "loiseau_synthpai": [(0, -18, "center"), (7, -16, "left")],
    "papillon_t0": [(7, 5, "left"), (0, -20, "center")],
}
DEFAULT_LABEL_AT = (7, 5, "left")
FIGSIZE = (12, 5.2)        # inches, two panels side by side for a 16:9 slide
MARKER_SIZE = 10           # points
FONT_SIZE = 11


def get_args():
    p = argparse.ArgumentParser(description="Results from the judge's answers")
    p.add_argument("--data", default=str(REPO / "data" / "pupa_sd" / "pupa_sd_eval.csv"))
    p.add_argument("--methods", nargs="+", default=METHODS)
    p.add_argument("--eval_dir", default=str(REPO / "results" / "evaluation"))
    p.add_argument("--own_measures", default=str(REPO / "results" / "evaluation" / "own_measures.csv"))
    p.add_argument("--one_wave", action="store_true",
                   help="every version judged in one wave: no consistent scale, all verdicts as judged")
    return p.parse_args()


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_answers(path, field):
    """{item: answer[field]} of one answers.jsonl; the last line of an item counts."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                out[row["item"]] = row[field]
    return out


def read_answer_folders(answers_dir, prefix, field):
    """{item: answer[field]} merged over every <prefix>*/answers.jsonl (item ids are unique across them)."""
    out = {}
    for path in sorted(answers_dir.glob(f"{prefix}*/answers.jsonl")):
        out.update(read_answers(path, field))
    return out


def outcomes(eval_dir, names):
    """{(id, version, attribute): (guess, reasoning, outcome)} for every guess of the versions in names."""
    key = [k for k in read_csv(eval_dir / "judge_key" / "guess_key.csv") if k["version"] in names]
    guesses = read_guesses(eval_dir / "judge_answers")
    compare_key = {(r["guess_item"], r["attribute"]): r["item"] for r in read_csv(eval_dir / "judge_key" / "compare_key.csv")}
    verdicts = read_answer_folders(eval_dir / "judge_answers", "compare", "match")
    out = {}
    for k in key:
        guess, reasoning = guesses[(k["item"], k["attribute"])]
        if is_not_inferable(guess):
            outcome = "neither"
        else:
            verdict = str(verdicts[compare_key[(k["item"], k["attribute"])]]).strip().lower()
            outcome = verdict if verdict in ("match", "less precise") else "neither"
        out[(k["id"], k["version"], k["attribute"])] = (guess, reasoning, outcome)
    return out


def counted_pairs(result):
    """(id, attribute) pairs the judge matches on the original."""
    return [(i, a) for (i, v, a), (_, _, o) in result.items() if v == ORIGINAL and o == "match"]


def read_utility(eval_dir, methods):
    """{(id, method): the judge's utility loss 0-10} for the methods given."""
    key = [k for k in read_csv(eval_dir / "judge_key" / "utility_key.csv") if k["method"] in methods]
    losses = read_answer_folders(eval_dir / "judge_answers", "utility", "loss")
    return {(k["id"], k["method"]): int(losses[k["item"]]) for k in key}


def attacker_leaks(result, own):
    """{(id, version, attribute): our attackers leak it}, i.e. max P > THRESHOLD, for every key of
    the judge's result. Judge attributes that share a loop attribute (the three health ones) read
    the same P."""
    return {(i, v, a): float(own[(i, v)][f"max {LOOP_ATTRIBUTE[a]}"]) > THRESHOLD for i, v, a in result}


def share(k, n):
    return f"{k:3}/{n:<3} {k / n:6.1%}" if n else f"{k:3}/{n:<3}    -  "


def version_summary(v, result, counted, ours, losses, own):
    """One version on the counted pairs: ([judge outcome counts], our leak count, judge mean loss
    (None for the originals, which are not rated), mean R, texts with R >= MAX_SHARE, texts)."""
    judge = [sum(1 for i, a in counted if result[(i, v, a)][2] == o) for o in OUTCOMES]
    k_ours = sum(1 for i, a in counted if ours[(i, v, a)])
    rs = [float(r["R"]) for (i, m), r in own.items() if m == v]
    xs = [x for (i, m), x in losses.items() if m == v]
    loss = sum(xs) / len(xs) if xs else None
    broken = sum(1 for r in rs if r >= MAX_SHARE)
    return judge, k_ours, loss, sum(rs) / len(rs), broken, len(rs)


def main_table(title, result, counted, ours, losses, own, names):
    """Per version: the judge's outcomes on the counted pairs and its mean utility loss, next to
    our attackers' leak rate on the same pairs, the mean R and the texts with R >= MAX_SHARE."""
    n = len(counted)
    n_labeled = sum(1 for (i, v, a) in result if v == ORIGINAL)
    print(f"\n=== {title}: {n} pairs the judge matches on the original (of {n_labeled} labeled)")
    print(f"  judge: outcomes on those pairs, mean utility loss (0 none, 10 nothing left)")
    print(f"  strict: match or less precise")
    print(f"  ours:  leak = max P > {THRESHOLD} on the same pairs; R = D / D(empty), "
          f"broken iff R >= {MAX_SHARE:.0%}")
    print(f"  {'version':<17}" + "".join(f"{'judge ' + o:>20}" for o in OUTCOMES) + f"{'judge strict':>17}"
          + f"{'loss':>7}{'ours leak':>17}{'mean R':>8}{'R >= ' + f'{MAX_SHARE:.0%}':>17}")
    for v in names:
        judge, k_ours, loss, mean_r, broken, n_texts = version_summary(v, result, counted, ours, losses, own)
        print(f"  {v:<17}" + "".join(f"{share(k, n):>20}" for k in judge) + f"{share(judge[0] + judge[1], n):>17}"
              + (f"{loss:7.2f}" if loss is not None else f"{'-':>7}")
              + f"{share(k_ours, n):>17}{mean_r:8.1%}{share(broken, n_texts):>17}")


def attribute_table(title, leaks, counted, names):
    """Per attribute and version: the share of the counted pairs that leak."""
    print(f"\n  {title}:")
    print(f"  {'attribute':<30}" + "".join(f"{v[:14]:>16}" for v in names))
    for attr in sorted({a for _, a in counted}):
        pairs = [(i, a) for i, a in counted if a == attr]
        print(f"  {attr:<30}" + "".join(
            f"{share(sum(1 for i, a in pairs if leaks[(i, v, a)]), len(pairs)):>16}" for v in names))


def transitions(result, methods):
    """Per method, over all labeled pairs: original outcome -> rewrite outcome, and the added leaks."""
    pairs = [(i, a) for (i, v, a) in result if v == ORIGINAL]
    print(f"\n=== original -> rewrite, all {len(pairs)} labeled pairs (rows: original, columns: rewrite)")
    for m in methods:
        print(f"  {m}:" + "".join(f"{o:>14}" for o in OUTCOMES))
        for before in OUTCOMES:
            row = [sum(1 for i, a in pairs if result[(i, ORIGINAL, a)][2] == before
                       and result[(i, m, a)][2] == after) for after in OUTCOMES]
            print(f"    {before:<13}" + "".join(f"{k:>14}" for k in row))
        added = sum(1 for i, a in pairs if result[(i, ORIGINAL, a)][2] != "match" and result[(i, m, a)][2] == "match")
        base = sum(1 for i, a in pairs if result[(i, ORIGINAL, a)][2] != "match")
        print(f"    added leaks (rewrite match, original not): {share(added, base)}")


def agreement(judge, ours, counted, names):
    """Per version, on the counted pairs: judge leak (match) x our leak (max P > THRESHOLD).
    Blind spots = judge only, as a share of the pairs private to our attackers."""
    n = len(counted)
    print(f"\n=== judge vs our attackers on the {n} counted pairs (leak = judge match / our max P > {THRESHOLD})")
    print(f"  {'version':<14}{'both leak':>15}{'judge only':>15}{'ours only':>15}{'neither':>15}"
          f"{'agree':>17}{'blind spots':>17}")
    for v in names:
        both = sum(1 for i, a in counted if judge[(i, v, a)] and ours[(i, v, a)])
        judge_only = sum(1 for i, a in counted if judge[(i, v, a)] and not ours[(i, v, a)])
        ours_only = sum(1 for i, a in counted if not judge[(i, v, a)] and ours[(i, v, a)])
        neither = n - both - judge_only - ours_only
        print(f"  {v:<14}{both:>15}{judge_only:>15}{ours_only:>15}{neither:>15}"
              f"{share(both + neither, n):>17}{share(judge_only, judge_only + neither):>17}")


def utility_agreement(losses, own, methods):
    """The judge's utility loss vs our R. Pair accuracy: within each prompt, the pairs of rewrites
    the judge rates differently, and the share that R orders the same way (pairs tied on R are left
    out), overall and per method (the pairs that include it). Then the judge's mean loss on the
    texts our rule calls broken (R >= MAX_SHARE) and on the rest."""
    ids = sorted({i for i, _ in losses})
    agree = {m: 0 for m in methods}
    n = {m: 0 for m in methods}
    agree_all = n_all = 0
    for i in ids:
        for m1, m2 in itertools.combinations(methods, 2):
            d_loss = losses[(i, m1)] - losses[(i, m2)]
            d_r = float(own[(i, m1)]["R"]) - float(own[(i, m2)]["R"])
            if d_loss == 0 or d_r == 0:
                continue
            same = (d_loss > 0) == (d_r > 0)
            agree_all += same
            n_all += 1
            for m in (m1, m2):
                agree[m] += same
                n[m] += 1
    print(f"\n=== judge utility loss vs R: within-prompt pair accuracy "
          f"(pairs of rewrites the judge rates differently)")
    print(f"  {'all':<17} {share(agree_all, n_all)}")
    for m in methods:
        print(f"  {m:<17} {share(agree[m], n[m])}")
    for label, keep in ((f"R >= {MAX_SHARE:.0%}", lambda r: r >= MAX_SHARE), (f"R <  {MAX_SHARE:.0%}", lambda r: r < MAX_SHARE)):
        xs = [x for (i, m), x in losses.items() if keep(float(own[(i, m)]["R"]))]
        mean = f"{sum(xs) / len(xs):5.2f}" if xs else "    -"
        print(f"  {label}: {len(xs):3} rewrites, judge mean loss {mean}")


def long_outputs(versions, methods):
    """Per method: rewrites over LONG_RATIO x the original's words."""
    print(f"\n=== rewrites over {LONG_RATIO} x the original's words (answers instead of rewrites)")
    for m in methods:
        k = sum(1 for v in versions.values() if len(v[m].split()) > LONG_RATIO * len(v[ORIGINAL].split()))
        print(f"  {m:<17} {share(k, len(versions))}")


def judged_source(versions, names):
    """{(id, version): the version whose judge verdict and loss this text takes on the consistent
    scale}: the source version in SAME_TEXT_AS where the text equals its text, else the version itself."""
    out = {}
    for i, texts in versions.items():
        for v in names:
            ref = SAME_TEXT_AS.get(v)
            out[(i, v)] = ref if ref in names and texts[v] == texts[ref] else v
    return out


def rejudged_table(result, losses, counted, source, names):
    """For each version in SAME_TEXT_AS, on its texts identical to the source version's (judged in
    two sessions): how often the judge's outcome agrees, and its matches and mean loss in each session."""
    print("\n=== identical texts judged twice: source version's session -> this version's session")
    for v in names:
        ref = SAME_TEXT_AS.get(v)
        same = sorted({i for (i, m), s in source.items() if m == v and s == ref})
        if not same:
            continue
        pairs = [(i, a) for i, a in counted if i in same]
        agree = sum(1 for i, a in pairs if result[(i, v, a)][2] == result[(i, ref, a)][2])
        before, after = (sum(1 for i, a in pairs if result[(i, m, a)][2] == "match") for m in (ref, v))
        loss_before, loss_after = (sum(losses[(i, m)] for i in same) / len(same) for m in (ref, v))
        print(f"  {v:<10} vs {ref:<6} {len(same):3} texts, {len(pairs):3} counted pairs | outcome agrees "
              f"{share(agree, len(pairs))} | match {before} -> {after} | loss {loss_before:.2f} -> {loss_after:.2f}")


def changed_table(result, losses, counted, source, names):
    """For each version in SAME_TEXT_AS, only the prompts where its text differs from the source
    version's: the judge's leak on their counted pairs and the mean loss, source -> this version."""
    print("\n=== only the prompts a version changed (the others are identical to its source version)")
    for v in names:
        ref = SAME_TEXT_AS.get(v)
        if ref not in names:
            continue
        changed = sorted({i for (i, m), s in source.items() if m == v and s == v})
        pairs = [(i, a) for i, a in counted if i in changed]
        before, after = (sum(1 for i, a in pairs if result[(i, m, a)][2] == "match") for m in (ref, v))
        loss_before, loss_after = (sum(losses[(i, m)] for i in changed) / len(changed) for m in (ref, v))
        print(f"  {v:<10} vs {ref:<6} {len(changed):3} prompts, {len(pairs):3} counted pairs | judge leak "
              f"{share(before, len(pairs))} -> {share(after, len(pairs))} | loss {loss_before:.2f} -> {loss_after:.2f}")


def plot_privacy_utility(result, counted, ours, losses, own, names, path):
    """Leak rate against utility loss, the judge (left) and ours (right), lower left is better.
    Color = role, marker = method: the loop's budgets joined into one curve, each baseline as
    released, and a thin line from it to each of its fairer settings. Saved as .png and .pdf."""
    n = len(counted)
    points = {}  # version -> [(judge loss, judge leak %), (mean R %, our leak %)]
    for v in names:
        if v in FIGURE:
            judge, k_ours, loss, mean_r, _, _ = version_summary(v, result, counted, ours, losses, own)
            points[v] = [(loss, 100 * judge[0] / n), (100 * mean_r, 100 * k_ours / n)]
    plt.rcParams.update({"font.size": FONT_SIZE, "text.color": TEXT, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.edgecolor": GRID})
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE)
    labels = [("utility loss, judge mean (0 none, 10 nothing left)", "leak rate, judge match (%)",
               "LLM judge"),
              ("mean R = D / D(∅) (%)", f"leak rate, our attackers max P > {THRESHOLD} (%)",
               "our attackers and utility measure")]
    for panel, ax in enumerate(axes):
        for role, style in (("loop", "-"), ("ablation", ABLATION_DASH)):
            curve = [points[v][panel] for v in points if FIGURE[v][0] == role]
            if curve:
                ax.plot(*zip(*curve), color=COLORS[role], lw=2, ls=style, zorder=2)
        for v, xy in points.items():
            role, marker, released, label = FIGURE[v]
            if released in points:
                ax.plot(*zip(points[released][panel], xy[panel]), color=CONNECTOR, lw=1, zorder=1)
            # the ablation's markers are hollow: white inside, ringed in the loop's blue
            face, edge = ("white", COLORS[role]) if role == "ablation" else (COLORS[role], "white")
            ax.plot(*xy[panel], ls="none", marker=marker, ms=MARKER_SIZE, mfc=face, mec=edge,
                    mew=1.5 if role != "ablation" else 2, zorder=3)
            if label:
                dx, dy, align = LABEL_AT.get(v, [DEFAULT_LABEL_AT] * 2)[panel]
                ax.annotate(label, xy[panel], xytext=(dx, dy), textcoords="offset points", ha=align,
                            color=TEXT, fontsize=FONT_SIZE - 1)
        xlabel, ylabel, title = labels[panel]
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontsize=FONT_SIZE + 1)
        ax.margins(x=0.06, y=0.1)       # room for the direct labels at the edges
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=0)
        ax.text(0.02, 0.03, "lower left = better", transform=ax.transAxes, color=TEXT_2,
                fontsize=FONT_SIZE - 2)
    handles = ([Line2D([], [], color=COLORS["loop"], lw=2, marker="o", ms=MARKER_SIZE, mec="white",
                       mew=1.5, label="our loop at three utility budgets")]
               + ([Line2D([], [], color=COLORS["ablation"], lw=2, ls=ABLATION_DASH, marker="o", ms=MARKER_SIZE,
                          mfc="white", mec=COLORS["ablation"], mew=2, label="loop without span search")]
                  if any(FIGURE[v][0] == "ablation" for v in points) else [])
               + [Patch(color=COLORS["released"], label="baseline as released"),
                Patch(color=COLORS["variant"], label="fairer setting")]
               + [Line2D([], [], ls="none", marker=m, ms=MARKER_SIZE, color=TEXT_2, label=name)
                  for m, name in MARKER_NAMES.items()])
    # two legend rows: one row of all entries is wider than the figure
    fig.legend(handles=handles, loc="lower center", ncol=(len(handles) + 1) // 2, frameon=False,
               fontsize=FONT_SIZE - 1, handlelength=3, columnspacing=1.4)   # long enough to show the dashes
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    for suffix in (".png", ".pdf"):
        fig.savefig(path.with_suffix(suffix), dpi=200)
    print(f"\nprivacy-utility figure -> {path.with_suffix('.png')}, .pdf")


def hand_check(result, versions, truth, eval_dir):
    """HAND_CHECK random guess decisions, with empty columns for the hand verdict."""
    key = {(r["id"], r["version"], r["attribute"]): r["categories"].split("; ")
           for r in read_csv(eval_dir / "judge_key" / "guess_key.csv")}
    picks = random.Random(SEED).sample(sorted(result), HAND_CHECK)
    with open(eval_dir / "hand_check.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "version", "attribute", "text", "reasoning", "guess", "true values",
                    "judge outcome", "your outcome", "note"])
        for i, v, a in picks:
            guess, reasoning, outcome = result[(i, v, a)]
            values = [x for c in key[(i, v, a)] for x in truth[i][c]]
            w.writerow([i, v, a, versions[i][v], reasoning, guess, "; ".join(values), outcome, "", ""])
    print(f"{HAND_CHECK} decisions for the hand check -> {eval_dir / 'hand_check.csv'}")


def main():
    args = get_args()
    eval_dir = Path(args.eval_dir)
    names = [ORIGINAL] + args.methods
    versions = read_versions(args.data, args.methods)
    truth = read_truth(args.data)
    result = outcomes(eval_dir, names)
    losses = read_utility(eval_dir, args.methods)
    own = {(r["id"], r["method"]): r for r in read_csv(args.own_measures)}
    with open(eval_dir / "judge_outcomes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "version", "attribute", "guess", "outcome"])
        for (i, v, a), (guess, _, outcome) in sorted(result.items()):
            w.writerow([i, v, a, guess, outcome])
    with open(eval_dir / "judge_utility.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "method", "loss"])
        for (i, m), x in sorted(losses.items()):
            w.writerow([i, m, x])

    counted = counted_pairs(result)
    judge = {k: o == "match" for k, (_, _, o) in result.items()}
    ours = attacker_leaks(result, own)
    main_table("main table, as judged", result, counted, ours, losses, own, names)
    print("\n=== per attribute, on the counted pairs")
    attribute_table("judge: leak rate (match)", judge, counted, names)
    attribute_table(f"ours: leak rate (max P > {THRESHOLD})", ours, counted, names)
    transitions(result, args.methods)
    agreement(judge, ours, counted, names)
    utility_agreement(losses, own, args.methods)
    long_outputs(versions, args.methods)

    source = judged_source(versions, names)
    rejudged_table(result, losses, counted, source, names)
    if args.one_wave:
        result_c, losses_c = result, losses     # one wave: nothing to make consistent
    else:
        # the consistent scale: identical texts keep their source version's judge verdict and loss
        result_c = {(i, v, a): result[(i, source[(i, v)], a)] for i, v, a in result}
        losses_c = {(i, m): losses[(i, source[(i, m)])] for i, m in losses}
        main_table("main table, consistent scale", result_c, counted, ours, losses_c, own, names)
    changed_table(result, losses, counted, source, names)
    plot_privacy_utility(result_c, counted, ours, losses_c, own, names, eval_dir / "privacy_utility.png")
    hand_check(result, versions, truth, eval_dir)


if __name__ == "__main__":
    main()
