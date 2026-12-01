# Balanced re-judge (for the person running the sessions; the judge itself only sees its own folder)

Every folder here is the task of one Claude Code session (Claude Opus 5.5) in its own private repo,
named rejudge-<folder> (e.g. rejudge-guess_A), with the folder's files at the repo root. Never put
two folders in one repo or on two branches of one repo: the guess folders hold different versions of
the same prompts. Start each session with:

    Read INSTRUCTIONS.md in this folder and do the task described there. When you are done,
    commit and push answers.jsonl.

Copy answers.jsonl back as results/evaluation/rejudge/judge_answers/<folder>/answers.jsonl and check it:

    python evaluation/check_judge_answers.py <folder> --upload_dir results/evaluation/rejudge/judge_upload \
        --answers_dir results/evaluation/rejudge/judge_answers

If anything is missing, ask the same session to complete it. Order: the guess_* and utility*
folders first, in any order. The compare folders exist only after all guess answers are back.
