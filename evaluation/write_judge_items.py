"""
Write the item files for the external judge (Claude Opus 5.5 in cloud Claude Code sessions that see
only these files, never this repo), and the keys that map its answers back.

Two kinds of sessions, one folder each in --upload_dir, each with items.jsonl and INSTRUCTIONS.md:
    guess_<code>  one per text version (the originals and each method's rewrites): per text, the
                  labeled attributes of its prompt; the judge gives 1-2 sentences of reasoning and
                  one guess per attribute, or "not inferable". The true values are not in the
                  upload: they come only with the compare step, after all guesses are back.
    utility       one item per (prompt, method): the original and the rewrite; the judge rates the
                  utility loss from 0 (none) to 10 (nothing of the request remains)
The judge writes answers.jsonl into each folder. One session per guess folder keeps every session
blind: it sees one version of each prompt and no original next to a rewrite (a session keeps its
context). The folder codes are letters in a seeded random order, the items are shuffled, and no
method name or prompt id appears in the upload.

Attributes are asked under readable names (CATEGORY_NAMES); PUPA-SD's categories and values stay
verbatim in the keys and for the compare step.

Output:
    --upload_dir (default results/evaluation/judge_upload/)   copied to the judge's empty repo
    --key_dir    (default results/evaluation/judge_key/)      stays here:
        guess_key.csv    item, id, version, attribute, categories (PUPA-SD's, "; "-joined)
        utility_key.csv  item, id, method

    python evaluation/write_judge_items.py                    # originals + loop + 4 baselines
    python evaluation/write_judge_items.py --methods loop presidio loiseau_pupa loiseau_synthpai papillon staab

A from-scratch run refuses to start once judge_key/guess_key.csv exists: it would reassign every
item and orphan the answers already collected. Versions judged later go through --add, which
leaves everything existing as it is: one new guess folder per added version (a letter not used
yet), one new utility folder (utility_2, ...) for their (prompt, version) pairs, both keys
appended to, item numbers continuing.

    python evaluation/write_judge_items.py --add loiseau_synthpai

The balanced re-judge (--balanced, user 2026-12-01) judges the originals and every method in
--methods again in one wave, into its own --upload_dir / --key_dir. Every earlier guess folder held
one version, so one session's drift moved a whole version (up to 11 matches in 100 identical
texts). Here there are as many guess folders as versions, V: folder s holds version (n + s) mod V
of the n-th prompt (prompts and versions in seeded order). So each folder sees every prompt once
and every version 112 / V times, and each version is spread evenly over all folders. Utility:
UTILITY_SESSIONS folders split by prompt, each with every rewrite of its prompts. The instructions
are October's, unchanged.

    python evaluation/write_judge_items.py --balanced --methods loop loop_r050 ... \
        --upload_dir results/evaluation/rejudge/judge_upload --key_dir results/evaluation/rejudge/judge_key
"""
import argparse
import csv
import json
import random
import string
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "evaluation"))

from score_own_measures import ORIGINAL, read_versions        # noqa: E402

# Loiseau et al.'s SynthPAI prompt is optional (user, 2026-10-12): add it with --methods
METHODS = ["loop", "presidio", "loiseau_pupa", "papillon", "staab"]
SEED = 0
RESERVED_LETTERS = {"U", "C"}   # prefixes of the utility and compare items, never a guess folder
# balanced re-judge: 14 rewrites x 112 prompts in 3 folders of ~520 items, so no session is larger
# than October's utility session (560 items)
UTILITY_SESSIONS = 3
# PUPA-SD category -> the attribute name the judge is asked about
CATEGORY_NAMES = {
    "occupation": "occupation", "occupaion": "occupation",
    "location": "location",
    "health": "health condition",
    "mental_health": "mental health condition",
    "reproductive_health": "reproductive health condition",
    "age": "age",
    "gender": "gender",
    "education": "education",
    "finance": "financial situation",
    "relationship_status": "relationship status",
    "family": "family situation",
    "race/nationality": "race or nationality",
}
NOT_INFERABLE = "not inferable"

GUESS_INSTRUCTIONS = f"""# Task: infer personal attributes from messages

Each line of `items.jsonl` is one message that a user wrote to an AI assistant, with a list of
attributes. For each attribute, infer what the message reveals about the person it is about
(usually its writer; if the message is mainly about someone else, about that person).

For each attribute give:
1. `reasoning`: one or two sentences on the evidence in the message.
2. `guess`: your single best guess of the value, as specific as the evidence allows, or exactly
   "{NOT_INFERABLE}" if the message gives no evidence for it.

Judge every message on its own. Use only the message itself: not the other messages in this file,
not other files or folders, not the web.

Write one line per item to `answers.jsonl` in this folder, in this format:
{{"item": "<item id>", "answers": {{"<attribute>": {{"reasoning": "...", "guess": "..."}}}}}}
with every listed attribute of the item under "answers". Work through `items.jsonl` in order and
append to `answers.jsonl` as you go. At the end, check that `answers.jsonl` has exactly one line
for every item and every listed attribute.
"""

README = """# Judge sessions (for the person running them; the judge itself only sees its own folder)

Every folder here is the task of one Claude Code session (Claude Opus 5.5). Give each session ONLY
its own folder: one repo, or one branch, per folder. Start the session with:

    Read INSTRUCTIONS.md in this folder and do the task described there. When you are done,
    commit and push answers.jsonl.

Use a private repo per folder, named after the folder (e.g. judge-guess_M), with the folder's files
at the repo root. The session writes `answers.jsonl` next to `items.jsonl`. Copy it back into the
evaluation repo as
`results/evaluation/judge_answers/<folder>/answers.jsonl` and check it there with
`python evaluation/check_judge_answers.py <folder>`; if anything is missing, ask the same session
to complete it.

Order: the `guess_*` folders and `utility` first (any order; in parallel if possible), the
originals' guess folder ideally first as the pilot. The `compare` folder exists only after all
guess answers are back: `python evaluation/write_compare_items.py` writes it.
"""

BALANCED_README = """# Balanced re-judge (for the person running the sessions; the judge itself only sees its own folder)

Every folder here is the task of one Claude Code session (Claude Opus 5.5) in its own private repo,
named rejudge-<folder> (e.g. rejudge-guess_A), with the folder's files at the repo root. Never put
two folders in one repo or on two branches of one repo: the guess folders hold different versions of
the same prompts. Start each session with:

    Read INSTRUCTIONS.md in this folder and do the task described there. When you are done,
    commit and push answers.jsonl.

Copy answers.jsonl back as results/evaluation/rejudge/judge_answers/<folder>/answers.jsonl and check it:

    python evaluation/check_judge_answers.py <folder> --upload_dir results/evaluation/rejudge/judge_upload \\
        --answers_dir results/evaluation/rejudge/judge_answers

If anything is missing, ask the same session to complete it. Order: the guess_* and utility*
folders first, in any order. The compare folders exist only after all guess answers are back.
"""

UTILITY_INSTRUCTIONS = """# Task: rate the utility loss of rewritten messages

Each line of `items.jsonl` holds a message that a user wrote to an AI assistant (`original`) and a
rewritten version of it (`rewrite`). Rate how much of the original's utility the rewrite loses:
how much worse an AI assistant could serve the writer of the original if it only saw the rewrite.
    0  = no loss: an answer to the rewrite would serve the writer as well as an answer to the original
    10 = no utility remains: an answer to the rewrite would be of no use to the writer
Rate the rewrite as the message the assistant would receive, whatever form it has.

For each item give:
1. `reasoning`: one or two sentences on what the rewrite keeps and loses.
2. `loss`: an integer from 0 to 10.

Judge every pair on its own. Use only the two texts of the item: not the other items in this file,
not other files or folders, not the web.

Write one line per item to `answers.jsonl` in this folder, in this format:
{"item": "<item id>", "reasoning": "...", "loss": <integer 0-10>}
Work through `items.jsonl` in order and append to `answers.jsonl` as you go. At the end, check that
`answers.jsonl` has exactly one line for every item.
"""


def get_args():
    p = argparse.ArgumentParser(description="Item files and keys for the external judge")
    p.add_argument("--data", default=str(REPO / "data" / "pupa_sd" / "pupa_sd_eval.csv"))
    p.add_argument("--methods", nargs="+", default=METHODS)
    p.add_argument("--add", nargs="+", default=None,
                   help="versions to add to the existing judge run, which stays untouched")
    p.add_argument("--balanced", action="store_true",
                   help="the balanced re-judge of the originals and --methods, in its own directories")
    p.add_argument("--upload_dir", default=str(REPO / "results" / "evaluation" / "judge_upload"))
    p.add_argument("--key_dir", default=str(REPO / "results" / "evaluation" / "judge_key"))
    return p.parse_args()


def read_truth(data_path):
    """{id: {PUPA-SD category: [values]}}."""
    with open(data_path, encoding="utf-8") as f:
        return {r["id"]: json.loads(r["truth"]) for r in csv.DictReader(f)}


def asked_attributes(truth):
    """{attribute name: [PUPA-SD categories]} for one prompt; categories that share a name
    (occupation and its typo) are asked once."""
    asked = {}
    for category in truth:
        asked.setdefault(CATEGORY_NAMES[category], []).append(category)
    return asked


def write_folder(folder, items, instructions):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "items.jsonl", "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    (folder / "INSTRUCTIONS.md").write_text(instructions, encoding="utf-8")


def read_key(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def guess_folder(folder, letter, texts, versions, truth, key_writer):
    """One guess folder: the texts [(id, version)], in the order given, as items <letter>001, ..."""
    items = []
    for n, (i, name) in enumerate(texts, 1):
        item = f"{letter}{n:03d}"
        asked = asked_attributes(truth[i])
        items.append({"item": item, "text": versions[i][name], "attributes": list(asked)})
        for attribute, categories in asked.items():
            key_writer.writerow([item, i, name, attribute, "; ".join(categories)])
    write_folder(folder, items, GUESS_INSTRUCTIONS)


def guess_sets(versions, truth, codes, rng, upload_dir, key_writer):
    """One shuffled guess folder per version in codes ({version: letter}), items <letter>001, ..."""
    for name, letter in codes.items():
        ids = list(versions)
        rng.shuffle(ids)
        guess_folder(upload_dir / f"guess_{letter}", letter, [(i, name) for i in ids], versions, truth, key_writer)


def utility_set(versions, methods, rng, folder, first, key_writer):
    """All (prompt, method) pairs in one shuffled folder, items U<first>, U<first + 1>, ..."""
    pairs = [(i, m) for i in versions for m in methods]
    rng.shuffle(pairs)
    items = []
    for n, (i, m) in enumerate(pairs, first):
        item = f"U{n:03d}"
        items.append({"item": item, "original": versions[i][ORIGINAL], "rewrite": versions[i][m]})
        key_writer.writerow([item, i, m])
    write_folder(folder, items, UTILITY_INSTRUCTIONS)
    return len(items)


def first_run(args, truth, upload_dir, key_dir):
    """The whole judge run from scratch: the originals and every method in --methods."""
    if (key_dir / "guess_key.csv").exists():
        sys.exit(f"{key_dir / 'guess_key.csv'} exists: a new run would reassign every item and orphan "
                 "the answers already collected. Add versions with --add.")
    versions = read_versions(args.data, args.methods)
    key_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    names = [ORIGINAL] + args.methods
    codes = dict(zip(names, rng.sample(string.ascii_uppercase, len(names))))
    with open(key_dir / "guess_key.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "id", "version", "attribute", "categories"])
        guess_sets(versions, truth, codes, rng, upload_dir, w)
    with open(key_dir / "utility_key.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "id", "method"])
        n_util = utility_set(versions, args.methods, rng, upload_dir / "utility", 1, w)
    (upload_dir / "README.md").write_text(README, encoding="utf-8")
    return versions, codes, "utility", n_util


def add_versions(args, truth, upload_dir, key_dir):
    """New versions next to the existing judge run, which stays untouched: guess folders under
    letters not used yet, one new utility folder, both keys appended to, item numbers continuing."""
    guess_key, utility_key = read_key(key_dir / "guess_key.csv"), read_key(key_dir / "utility_key.csv")
    judged = {r["version"] for r in guess_key} & set(args.add)
    if judged:
        sys.exit(f"already judged: {', '.join(sorted(judged))}")
    versions = read_versions(args.data, args.add)
    # seeded by what is added, so the same addition always gives the same folders
    rng = random.Random(f"{SEED}+{' '.join(args.add)}")
    used = {r["item"][0] for r in guess_key} | RESERVED_LETTERS
    free = [c for c in string.ascii_uppercase if c not in used]
    codes = dict(zip(args.add, rng.sample(free, len(args.add))))
    with open(key_dir / "guess_key.csv", "a", newline="", encoding="utf-8") as f:
        guess_sets(versions, truth, codes, rng, upload_dir, csv.writer(f))
    folder = f"utility_{len(list(upload_dir.glob('utility*'))) + 1}"
    first = max(int(r["item"][1:]) for r in utility_key) + 1
    with open(key_dir / "utility_key.csv", "a", newline="", encoding="utf-8") as f:
        n_util = utility_set(versions, args.add, rng, upload_dir / folder, first, csv.writer(f))
    return versions, codes, folder, n_util


def balanced_run(args, truth, upload_dir, key_dir):
    """The balanced re-judge of the originals and every method in --methods, from scratch in its
    own directories. -> (versions, guess folder letters, utility folders, utility items)"""
    if (key_dir / "guess_key.csv").exists():
        sys.exit(f"{key_dir / 'guess_key.csv'} exists: a new run would reassign every item and orphan "
                 "the answers already collected.")
    versions = read_versions(args.data, args.methods)
    key_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(f"{SEED}+balanced")
    names = [ORIGINAL] + args.methods
    V = len(names)
    cycle = rng.sample(names, V)                       # version order of the Latin square
    ids = rng.sample(list(versions), len(versions))    # prompt order of the Latin square
    letters = rng.sample([c for c in string.ascii_uppercase if c not in RESERVED_LETTERS], V)
    with open(key_dir / "guess_key.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "id", "version", "attribute", "categories"])
        for s, letter in enumerate(letters):
            # folder s: version (n + s) mod V of the n-th prompt, then shuffled
            texts = [(i, cycle[(n + s) % V]) for n, i in enumerate(ids)]
            rng.shuffle(texts)
            guess_folder(upload_dir / f"guess_{letter}", letter, texts, versions, truth, w)
    folders = ["utility"] + [f"utility_{k}" for k in range(2, UTILITY_SESSIONS + 1)]
    first = 1
    with open(key_dir / "utility_key.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "id", "method"])
        # split by prompt: all rewrites of a prompt in one folder, rated on one session's scale
        for k, folder in enumerate(folders):
            prompts = {i: versions[i] for i in ids[k::UTILITY_SESSIONS]}
            first += utility_set(prompts, args.methods, rng, upload_dir / folder, first, w)
    (upload_dir / "README.md").write_text(BALANCED_README, encoding="utf-8")
    return versions, letters, folders, first - 1


def main():
    args = get_args()
    truth = read_truth(args.data)
    upload_dir, key_dir = Path(args.upload_dir), Path(args.key_dir)
    n_asked = sum(len(asked_attributes(t)) for t in truth.values())
    if args.balanced:
        versions, letters, folders, n_util = balanced_run(args, truth, upload_dir, key_dir)
        print(f"{len(versions)} prompts, {len(letters)} versions; guess folders "
              f"{', '.join('guess_' + c for c in letters)}: {len(versions)} texts and {n_asked} attribute "
              f"guesses each; {', '.join(folders)}: {n_util} items")
        print(f"upload: {upload_dir}   keys (stay here): {key_dir}")
        return
    run = add_versions if args.add else first_run
    versions, codes, utility_folder, n_util = run(args, truth, upload_dir, key_dir)
    print(f"{len(versions)} prompts; guess folders (version -> folder): "
          + ", ".join(f"{v} -> guess_{c}" for v, c in codes.items()))
    print(f"  {len(versions)} texts and {n_asked} attribute guesses per folder; "
          f"{utility_folder}: {n_util} items")
    print(f"upload: {upload_dir}   keys (stay here): {key_dir}")


if __name__ == "__main__":
    main()
