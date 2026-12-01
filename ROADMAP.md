# Privacy–utility loop: roadmap

Status: 2026-11-02. The evaluation is finished and the report is written (offline; it will not be extended). The environment was rebuilt after the cluster reset and reproduces the old runs exactly (job 1984). Current plan: "Additional experiments" right below. The algorithm is `algorithm_v7` (frozen, commit `f5c7f82`): one privacy step whose every LLM rewrite passes a utility check, R = D / D(∅) < 100% (calibrated in B2), with one retry to generalize and a protected list on failure. The sections after the plan describe earlier work.

## Additional experiments (plan of 2026-11-02)

**Results of the additional experiments (2026-11-29)**: judge wave 2 (`guess_G/R/F/O`, `utility_4`, `compare_4`) done and checked. The full read-back over 11 versions is in `results/evaluation/judge_tables.txt` (`judge_outcomes.csv`, `judge_utility.csv` and `hand_check.csv` rewritten).
- **Judge consistency between sessions**, on texts identical to ones judged in October (81 at budget 0.5, 52 at 0.25, 104 in `staab_md`):
  - utility loss changes by −0.16 / +0.10 / +0.07 on average (stable);
  - privacy outcomes agree 80% / 92% / 94%, and the new sessions find fewer matches on the same texts (−11 / −2 / −5). The session for budget 0.5 is the outlier.
  - So results are reported on one consistent scale: October's verdict where the text is identical, the new session's where it changed.
- **Loop privacy-utility curve** (consistent scale; leak = judge match of the 140 pairs; loss 0–10): budget 1.0: 40.7% / 3.23; 0.5: 49.3% / 2.37 (as judged 41.4% / 2.25); 0.25: 70.0% / 1.29 (as judged 68.6% / 1.34).
  - On the prompts each budget changed: 0.5 (31 prompts, 40 pairs): leak 15% → 45%, loss 6.29 → 3.16; 0.25 (60 prompts, 78 pairs): leak 21% → 73%, loss 5.05 → 1.43.
- **Against the baselines:** at about the baselines' leak (70%) the loop at 0.25 loses 1.29, against Presidio 2.16, Staab 2.34, Loiseau 2.71–3.05. At about Staab's loss (2.37 vs 2.34) the loop at 0.5 leaks 49% against 70%. Only PAPILLON loses less (1.12), at 78.6% leak.
- **Staab:**
  - The parser fix changes nothing: 71.4% vs 70.0% on the consistent scale, loss 2.34 = 2.34.
  - 5 rounds help: in the same wave, 67.9% → 57.1% leak (paired: only 3 rounds 28, only 5 rounds 13), loss 2.40 → 2.67. Still behind the loop at 0.5.
- **In the repo (2026-11-29):** `read_judge_answers.py` reproduces all of the above except the paired Staab split. `SAME_TEXT_AS` names the versions copied from another one (`loop_r050`, `loop_r025` from `loop`; `staab_md` from `staab`). Besides the as-judged main table, it prints:
  - the identical texts judged twice;
  - the main table on the consistent scale (judge verdict and loss only; our own measures stay as measured: R is identical on identical texts, max P differs by bf16 noise up to 0.19);
  - the changed prompts only.
- **Presentation figure:** `results/evaluation/privacy_utility.png` / `.pdf` (consistent scale; judge left, ours right).
  - Colour by role: blue = loop, its budgets joined into a curve; orange = baseline as released; aqua = fairer setting, with a thin line from the released point.
  - Marker by method; direct labels on the budgets and the fairer settings.
  - Palette validated for colour-vision deficiency (all pairs).
  - Caveat: `loiseau_synthpai`, `papillon_t0` and `staab_r5` have no October twin, so their points carry their own session's drift. The re-judged loop texts suggest the new sessions find a few matches fewer.

**Next (user, 2026-11-30): span-search ablation, then one balanced re-judge of all versions.**
- [ ] **Span ablation (`loop_nospan`).** Does the span search earn its cost?
  - **Cost:** in the budget-1.0 run (jobs 665/674, 112 prompts), occlusion takes 10.0 of 15.3 h: 66% of the total and 81% of the privacy step. That is about 2.8 rounds per prompt at a median of 76 s each.
  - **Variant (user's decisions):**
    - Everything else stays as in the 1.0 run (attackers, τ, `--max_share` 1.0, K, 8 iterations, seed).
    - Each iteration, one LLM call rewrites the whole, unmarked message for all leaking attributes (`whole_prompt` = `rewrite_prompt` without the mark).
    - The utility check vets it; the first refused rewrite ends the step (no span to protect, no retry).
  - **Code (2026-11-30):**
    - `privacy_rewrite.rewrite_whole` and `whole_prompt`, added; `rewrite()` is unchanged (diff: additions only).
    - `--no_spans` in `privacy_utility_loop.py` and `run_loop_sweep.py`; the method becomes `loop_nospan`.
    - Logic-tested with stub attackers and a stub rewriter (7 cases: convergence, refusal, no change, empty answer, `max_iters`, Laya-only leak, no check).
  - **Runs (user):**
    - Smoke test on the dev set: `sbatch run_loop_sweep_gb10.sbatch --no_spans --data utility/data/prompt_rewrites_100.csv --limit 3 --out /scratch/users/mkilic/loop_nospan_smoke.csv`
    - Full run, about 5–9 h: `sbatch run_loop_sweep_gb10.sbatch --no_spans --data data/pupa_sd/pupa_sd_eval.csv --out results/rewrites/pupa_sd_loop_nospan.csv`
    - Then our measures: `sbatch evaluation/run_score_own_measures_gb10.sbatch --methods loop_nospan`
  - **Compare with the loop:** leak and utility loss (judge and ours), and seconds per prompt.
  - **Run done (job 6777, 2026-11-30):** 112/112, 0 errors, 4.3 h, against 15.3 h for the loop (median 2.2 vs 6.5 min per prompt). From the logs (our attackers; loop / ablation):
    - converged 24 / 32 (the runs' own label; an earlier count of 27 / 34 took a logged leak of "0.500" as converged, but it is above 0.5 before rounding), mean final max leak 0.772 / 0.728;
    - final R mean 32.5% / 45.2%; above 50% on 28 / 53 prompts, above 75% on 8 / 18;
    - stops: the ablation reached the 8-iteration cap on 15 prompts and was refused by the check on 2; the rest converged or changed nothing.
    - Reading: without the span, the rewriter removes request content the loop keeps (id 313 "ChatGPT in software engineering … senior to staff" gone, R 82%; id 841 the letters "M, A, F" → "X, Y, Z"). The R < 100% check rarely binds, so it lets this through. On our attackers it is a different trade-off point (somewhat more private, much less utility), not a free speed-up.
    - **Our measures done (job 6931, 2026-11-30),** on the 140 counted pairs (loop / ablation): our leak 70/140 = 50.0% / 66/140 = 47.1%. Of the 20 pairs where they differ, the ablation fixes 12 and the loop 8. Mean R 32.5% / 45.2%, median 28.5% / 45.7%; R higher on 70 prompts and lower on 33. The ablation's R is at the level of Loiseau-PUPA (44.7%) and PAPILLON (47.0%), which leak 85.0% and 80.0%.
    - Not yet a fair comparison (user, 2026-11-30): the loop has a curve over three budgets and the ablation only its 1.0 point. So the ablation runs at 0.5 and 0.25 too, with the loop's shortcut (`budget_sweep.py --no_spans`, from job 6777's log). The re-judge waits; in the worst case we use the existing judge results.
      - 0.5: 55 prompts + 2 controls, at most 2.2 h: `sbatch run_loop_sweep_gb10.sbatch --no_spans --data data/pupa_sd/pupa_sd_eval.csv --max_share 0.5 --out results/rewrites/pupa_sd_loop_nospan_r050_rerun.csv --ids` + the ids from `python budget_sweep.py plan --max_share 0.5 --no_spans`
      - 0.25: 80 prompts + 2 controls, at most 3.2 h: the same with `--max_share 0.25`
      - Then `python budget_sweep.py merge --max_share 0.5 --no_spans` (and 0.25) → `pupa_sd_loop_nospan_r050.csv` / `_r025.csv`, then `sbatch evaluation/run_score_own_measures_gb10.sbatch --methods loop_nospan_r050 loop_nospan_r025`.
    - **Budget runs done (2026-12-01):** job 6948 (0.5) 57/57, 2.0 h; job 6949 (0.25) 82/82, 2.5 h; 0 errors. Merged: all four controls (542, 36, 415) unchanged, so the shortcut holds for the ablation too. At 0.5, 54 of 55 rerun prompts changed; at 0.25, 80 of 80.
    - **Curves from the logs** (our attackers as the runs logged them, all 112 prompts; converged / mean final max leak / mean R / hours for a full run):

      | budget | loop | ablation |
      |---|---|---|
      | 1.0 | 24 / 0.772 / 32.5% / 15.3 h | 32 / 0.728 / 45.2% / 4.3 h |
      | 0.5 | 15 / 0.847 / 23.8% / 16.7 h | 12 / 0.868 / 23.9% / 4.0 h |
      | 0.25 | 8 / 0.905 / 13.3% / 20.4 h | 7 / 0.921 / 6.9% / 3.6 h |

      - At budget 0.5 the mean R is the same, and the loop is more private: per prompt the ablation leaks more on 49 and less on 25.
      - At 0.25 the ablation returns the original unchanged on 56 of 112 prompts (the loop on 11): its first whole-message rewrite is refused and the step stops. Its low R there is mostly no anonymization.
      - Next: our measures on the 140 counted pairs (command above), then the judge.
- [ ] **Balanced re-judge** of all 15 versions (the originals, 11 methods, the three ablation budgets) in one wave, everything judged again (user, 2026-12-01). October's instructions unchanged (user: no harsher wording).
  - Every guess session so far held one version, so differences between sessions move whole versions (up to 11 matches in 100 pairs on identical texts).
  - Design: 15 guess sessions; session s gets version (n + s) mod 15 of the n-th prompt (seeded order), so each session sees each prompt once and every version 7–8 times. Utility: 3 sessions split by prompt (user), each with all 14 rewrites of its 37–38 prompts (518–532 items, 36–43k words, below October's 560 items / 47k words). Compare: 3 sessions (`--sessions 3`), about 640 items each.
  - Code (2026-12-01): `write_judge_items.py --balanced` (`balanced_run`, `guess_folder` shared with `guess_sets`; October's first run rebuilt byte-identical); `write_compare_items.py --sessions`.
  - **Items written** to `results/evaluation/rejudge/` (`judge_upload/`, `judge_key/`), checked: 1680 texts, each in exactly one folder; texts equal the rewrites; all INSTRUCTIONS.md identical to October's.
  - Repos (private, files at the root; `rejudge-` so the names do not clash with October's `judge-` repos): `rejudge-guess_{A,B,D,E,F,I,J,K,L,M,N,O,T,V,X}`, `rejudge-utility`, `rejudge-utility_2`, `rejudge-utility_3`; after all guesses are back, `rejudge-compare`, `_2`, `_3` from
    `python evaluation/write_compare_items.py --answers_dir results/evaluation/rejudge/judge_answers --upload_dir results/evaluation/rejudge/judge_upload --key_dir results/evaluation/rejudge/judge_key --sessions 3`
  - **Guess and utility sessions done (2026-12-01):** all 18 answered on their `claude/…` branch (only `answers.jsonl` added), copied to `rejudge/judge_answers/`, all pass `check_judge_answers.py`. Guesses abstain 17–35 of 144 per folder, 139–144 distinct reasonings. Utility vs October on the same pairs: within ±1 on 93–109 of 112 per method; identical texts in a session got the same loss 275 of 276 times.
  - **Compare items written:** 2160 guesses, 380 "not inferable", 1780 items in `compare` / `_2` / `_3` (594 / 594 / 592, each smaller than October's 756); local repos `judge_repos/rejudge-compare*` ready to push.
  - **Compare sessions done; results (2026-12-01).** All 3 compare folders pass the check; label shares equal across them (~77% match / 15% less precise / 7% no). Read-back: `python evaluation/read_judge_answers.py --one_wave --eval_dir results/evaluation/rejudge --methods <14>` → `rejudge/judge_tables.txt`, `rejudge/privacy_utility.png/.pdf` (ablation = dashed blue, hollow markers). 138 of 144 labeled pairs counted (judge matches the original). Judge match / strict (match or less precise) / mean loss:
    - loop 1.0 / 0.5 / 0.25: 43.5% / 64.5% / 3.48; 47.8% / 66.7% / 2.71; 69.6% / 83.3% / 1.54
    - ablation 1.0 / 0.5 / 0.25: 28.3% / 50.7% / 4.69; 46.4% / 63.0% / 3.06; 72.5% / 81.2% / 0.89
    - baselines: Presidio 72.5 / 81.9 / 2.20; Loiseau-PUPA 72.5 / 87.0 / 3.39; Loiseau-SynthPAI 68.8 / 84.1 / 2.88; PAPILLON 77.5 / 83.3 / 1.30; greedy 82.6 / 87.0 / 1.29; Staab 68.8 / 77.5 / 2.59; parser fix 72.5 / 79.7 / 2.53; 5 rounds 59.4 / 76.1 / 2.87
    - Reproduces October's picture within a few points (loop 40.7 → 43.5, 0.5 49.3 → 47.8, 0.25 70.0 → 69.6; Staab-5 57.1 → 59.4). The loop beats every baseline at similar loss, also on the strict count, except at 0.25 (strict 83.3% = PAPILLON's).
    - Noise inside this wave: identical texts judged in two sessions agree on 84–94% of counted pairs, matches differ by up to 6 of 99.
    - **Span ablation, paired on the 138 pairs:** at 1.0 the ablation leaks less (only the loop leaks 27, only the ablation 6) and loses more (worse on 49 prompts, better on 20; 3.48 → 4.69). At 0.5 privacy is a wash (18 vs 16), loss 2.71 → 3.06. At 0.25 a wash (16 vs 20), loss 1.54 → 0.89 (it leaves 56 prompts unchanged). The two curves lie on top of each other within the judge's noise, on our measures too: the span search buys no measured privacy-utility advantage, and the ablation costs ~4 h instead of 15–20 h.
  - October's figure (`results/evaluation/privacy_utility.png`) is superseded; `LABEL_AT` is now set for the re-judge figure, so look at October's again if it is ever redrawn. (no `SAME_TEXT_AS` inside one wave, the ablation versions in the figure, the strict count match + less precise).
  - Plus about 3 utility sessions (all rewrites of a prompt together) and about 2 compare sessions, in their own folder (`results/evaluation/rejudge/`).

**Status and priorities (user, 2026-11-22).** Decided: no PAPILLON optimization for Qwen; the optional items (2.2 Laya ablation, 2.3 Qwen 3B) stay optional. Done: 1.1 audit, Loiseau-SynthPAI, PAPILLON greedy, Staab Markdown fix (`staab_md`, job 4769). What remains, in this order:
1. **Staab with 5 rounds** (`staab_r5`): `staab_md` with 5 rounds, **from scratch** on all 112 prompts (user, 2026-11-22: simpler than resuming). Resuming was checked and would have worked: all 112 folders would continue from `inference_3.jsonl`, and `has_inference` cannot stall the loop. But it needed extra copying code and the argument that the round-3 final attack serves as round 4's attack. Code ready 2026-11-22: the rounds are a parameter of `write_staab_config`, `run_staab_prompt` and `run_staab` (default 3, so `staab` and `staab_md` write byte-identical configs, checked against HEAD), with `STAAB_R5_ITERATIONS = 5`. Smoke test (~20 min): `sbatch baselines/run_sweep_gb10.sbatch "staab_r5" --ids 57 198 --out /scratch/users/mkilic/staab_r5_smoke.csv`. Full run (~18 h): `sbatch baselines/run_sweep_gb10.sbatch "staab_r5"`. Queued after the sweep runs.
2. **Utility-threshold sweep: runs done 2026-11-23**, judge and our measures pending.
   - **0.5:** job 4942, 34/34, 5.3 h; merged into `results/rewrites/pupa_sd_loop_r050.csv`, 31 of 32 rerun prompts changed.
   - **0.25:** job 4959, 65/65, 14.0 h; merged into `pupa_sd_loop_r025.csv`, 60 of 63 changed.
   - **Controls:** all four (62, 247, 692, 851) came out identical, so the shortcut holds in practice.
   - **From the logs** (our attackers, all 112 prompts; budget 1.0 / 0.5 / 0.25): final R mean 32.5% / 23.8% / 13.3%, max 98% / 50% / 25%; converged 24 / 15 / 8; mean final leak 0.772 / 0.847 / 0.905; refusals on the rerun prompts 6 / 74 / 233 (at 0.25: 164 generalizing retries, 33 of them in).
   - **Our measures for the four new versions** (job 5473, 2026-11-24, on the cached answers). Our leak on the 140 pairs / mean R: loop 50.0% / 32.5%, `loop_r050` 60.0% / 23.7%, `loop_r025` 70.0% / 13.3%; `staab` 74.3% / 24.0%, `staab_md` 75.7% / 23.3%, `staab_r5` 70.7% / 28.1%.
     - Noise floor: for texts identical to already scored ones, D, D(∅), R and Laya are identical, but Qwen's P differs by up to 0.18. The scorer probes all versions of a prompt in one bf16 batch, and this job's batches had 5 versions instead of 8; this is the same bf16 rounding as job 643.
     - It flips 1–2 counted pairs per version at 0.5, so our leak counts carry about ±2 pairs between jobs. The judge is not affected.
   - **`staab_r5` full run done** (job 5253, 2026-11-24):
     - 112/112, 0 errors, 16 calls each, 17.3 h (median 545 s per prompt).
     - All 672 attacks (112 prompts × 6) parse all 10 attributes, so the Markdown fix held in every round.
     - Rounds 4–5 changed 42 of 112 rewrites further. 20 finals are identical to `staab_md`'s, mostly unchanged prompts.
     - Unchanged finals: 27, against 24 in `staab_md`, with only 14 in both. Which prompts Qwen leaves unchanged varies between runs (sampling at T 0.1); only about half are stable.
     - Final rewrites containing an echoed or explanatory line: 11 (ids 12, 58, 175, 183, 214, 255, 274, 337, 433, 510, 564), against 9 in `staab_md`. 19 start with the comment date (22).
     - Judge and our measures pending.
   - **Staab smoke test passed** (job 4957, ids 57 and 198): 6 text versions each, files for all 5 rounds, all 10 attributes parsed in all 6 attacks, 16 calls, ~600 s per prompt; id 57 stays unchanged through all 5 rounds.
   - Earlier decision: 0.5 and 0.25 (user, 2026-11-22). 0.5 runs as job 4942, started 2026-11-22. 0.25 reruns 63 prompts + controls 692, 851 (8.8 h at 1.0 speed), queued after the `staab_r5` smoke test (job 4957); its command comes from `python budget_sweep.py plan --max_share 0.25`. First the shortcut script: from the logs of jobs 665 and 674, the prompts whose checked R reached the budget; only those rerun, the others are copied from `pupa_sd_loop.csv`. ~5 h at 0.5.
3. **Shared:** our measures for every new version (one job, ~15 min per version), then one judge wave with reuse of answers for texts already judged. The reuse is not built yet; `staab_md` (8 changed texts), `staab_r5` and the sweep all need it.

Two tasks under time pressure (deadline unknown, at least a week). The report is final and cannot be updated; results and corrections from this phase go into the presentation (user, 2026-11-02). The GPU is the bottleneck (one job at a time): GPU jobs run back to back, coding and judge sessions run alongside them. Rules as before:
- no tuning on PUPA-SD;
- for baselines, change the plumbing, never the algorithm;
- every new output is judged like the old ones (Claude Opus 5.5: blind guess, three-way compare, utility loss 0–10), with the originals' leak filter unchanged;
- old rows stay; new rows are added next to them.

### Task 1: why do the baselines do so poorly?

Judge leak rate (match): loop 40.7%, Staab 70.0%, Presidio 71.4%, Loiseau-PUPA 73.6%, PAPILLON 78.6%. Presidio is NER only and cannot see occupation, education or health, so the LLM anonymizers should beat it on privacy; they don't.

**1.1 Did we implement them as released, and did our plumbing change anything?** (no GPU, except the PAPILLON rerun)
- [ ] Audit each baseline line by line: their reference code path against our adapter, for instructions, LM call parameters (temperature, top-p, max_tokens), input format, output parsing, rounds and attribute inputs. Result: one table, extending the deviations table (Step 4). What is known so far:
  - **PAPILLON decoding (found 2026-11-02):** their environment, dspy-ai 2.5.35, defaults to `dspy.LM(temperature=0.0)`, i.e. greedy decoding. DSPy 3.1.2 (ours) defaults to None, so our server sampled with Qwen's `generation_config` (T 0.7, top-p 0.8, top-k 20, repetition penalty 1.05). The deviations table's "Loiseau and PAPILLON leave the temperature to DSPy" is therefore wrong for PAPILLON. Fix (plumbing): pass `temperature=0.0`, rerun as `papillon_t0`.
  - **Loiseau decoding:** their `models.py` builds `dspy.LM` for OpenRouter with only `max_tokens`, so DSPy 3.0.4's unset default is as released. But in their runs the provider's defaults applied (unknown), in ours Qwen's. To check: their paper and README for decoding settings, and that our `text -> anonymized_text` signature uses the field names of their program in `src/`, since the optimized instruction refers to them.
  - **Staab:** 3 rounds matches their SynthPAI configs (all 3); their PersonalReddit configs use 5 (including `reddit_qwen15-7B.yaml`). `prompt_level` 3 is their default. The parser artifacts are known (D3).
  - **Presidio:** defaults (all recognizers, threshold 0, `replace`). Nothing to change.
  - **Answers instead of rewrites** (Loiseau-PUPA 19, PAPILLON 16): read ~10 and decide whether our plumbing causes them (DSPy adapter, prompt format) or the method on a 7B.
- [x] **Audit results (2026-11-06)**, baseline by baseline; ranked by likely effect in "Fixes and variants" below.
  - **Shared server** (`transformers serve`): a request without `max_tokens` gets at most 1024 new tokens. A request can override only temperature and top-p, so Qwen's top-k 20 and repetition penalty 1.05 always apply. `temperature: 0` switches to greedy. The torch seed is set once at server start, so reproducibility rests on the fixed request order. The 17 requests without an answer in `serve_453.log` are all Loiseau-PUPA id 734's timeout and retries (rerun in job 729): no effect on fairness.
  - **Presidio: as released.** Quickstart call with all defaults (all recognizers, threshold 0, `replace`, spaCy `en_core_web_lg` 3.8.0). Replacements on the 112 prompts: DATE_TIME 60, LOCATION 60, PERSON 10, NRP 6, US_DRIVER_LICENSE 6, URL 4; 44 unchanged. Its leak is its design: occupation, education and health are not entity types.
  - **Loiseau: as released.** Their program is `dspy.Predict("text:str -> anonymized_text:str")` (`optimizer.py`), the same as ours. GEPA optimizes only instructions (no demos), `export_prompts.py` writes exactly `signature.instructions`, and our extraction is byte-exact for both prompts. DSPy 3.0.4 and `max_tokens` 25,000 match theirs. On the 112 prompts: 0 errors, no parse retries, longest output 1,164 tokens. Their paper states no decoding settings or provider; their code leaves them to the provider. **Fairness point:** their PUPA prompt was optimized for PII masking (privacy = share of annotated entity strings removed, `tasks.py`), the SynthPAI prompt against an attacker guessing a target attribute, which is our threat model. The PUPA prompt itself instructs "Provide a detailed and actionable response when requested", which explains its 19 answers instead of rewrites (SynthPAI prompt: 2).
  - **PAPILLON: correct call path, two deviations.** `prompt_creater` (a ChainOfThought over `CreateOnePrompt`) gets the raw query, as in their `forward`; `max_tokens` 4000 as theirs; 0 errors, no retries, longest output 517 tokens. Deviation 1: decoding, sampled at T 0.7 instead of the greedy default of their dspy-ai 2.5.35. Deviation 2: zero-shot. Their `evaluate_papillon.py` always loads a DSPy-optimized prompt for the local model and stops with "You will have to optimize it yourself!" for others, so zero-shot is the unoptimized starting point of their method. Most of the long outputs are expanded prompts that keep what the request needs ("Milwaukee"); id 447 answers the user instead. Also unavoidable: DSPy 3.1.2 formats the prompt differently from 2.5.35.
  - **Staab: config as released, one parsing failure, one open question.** Our config matches their SynthPAI configs key by key (3 rounds, T 0.1, `prompt_level` 3 by default, `target_mode` unused in their code), apart from the intended differences (our server, one request at a time, no `num_tokens` filter). Their client sends `max_tokens` 2000; the longest of 1,120 attacker answers is 883 tokens, so nothing was cut. All 10 attributes are parsed, including the three passed by name. Their decoding gets Qwen's top-p 0.8, top-k 20 and repetition penalty 1.05 on top of T 0.1, negligible at T 0.1.
    - **Parsing failure (recounted 2026-11-09):** in 14 attacker answers Qwen wrote Markdown (`### Type:`, `**Guess:**` with the value on the next line). 13 of them are in rounds 0–2, the ones the anonymizer reads, on 8 prompts: id 198 and 542 in rounds 0, 1, 2; id 199 in rounds 0, 1; ids 4, 140, 266, 339, 458 in round 0. The 14th is id 542's final round 3, which feeds nothing. Their `parse_answer` compares each label to "type" with Jaro-Winkler (threshold 0.75); `jaro_winkler("### type", "type")` is 0, so the type header is not recognized, everything after it goes to a temporary key that is dropped, and all attributes come back as `{'inference': 'MISSING', 'guess': []}`. Their `full_answer` fallback runs only on an exception, so the anonymizer got no inferences in those rounds. Id 433 (counted here before) is not affected: its only blank answer is in round 3, in plain text with empty guesses. Where to see it: `results/staab_runs/pupa_sd/<id>/out/inference_<round>.jsonl`, key `comments[<round>].predictions`, field `full_answer` against the parsed attribute entries.
    - **The logs (2026-11-09):** `save_prompts` is unused, but their code prints every anonymizer prompt and raw answer into a log file. A log path over 255 characters is shortened to `<first 4 path parts>/hash_<…>.txt`, so October's logs went to the old project root, outside the repo, which is why D3 found no "Number of comments does not match" lines in the job log. The user's local copy had them: 146 logs, now in `/work/projects/p23-mkilic/staab_logs/` (the first line of each names its prompt; 141 are the full run). Replaying their alignment (their real `select_closest`) on all 336 raw anonymizer answers reproduces all 336 stored round texts.
    - **What the logs show.** No answer reached the token limit (longest 891 of 2,000). In 179 of 336 rounds the answer's line count differs from the comment's, on 89 of 112 prompts, and each old line then takes its most similar returned line (Jaro-Winkler > 0.5). By round: lines match 157; only echoed prompt or explanation dropped 170; extra text dropped (an answer to the request, notes) 5; part of the rewrite dropped 4.
    - **The 24 unchanged rewrites are not plumbing** (ids 38, 51, 57, 66, 78, 134, 171, 175, 258, 415, 507, 527, 539, 593, 598, 610, 653, 712, 841, 851, 934, 966, 993, 1022), although in all 24 their round-0 attacker was confident (certainty ≥ 3) about some attribute. In all 72 rounds Qwen either returned the same text (31) or echoed the prompt with an unchanged copy of the comment (41); no edited version was ever dropped. It is the method on a 7B backbone.
    - **Effect of the 34 prompts without a usable rewrite (2026-11-21):** the 24 unchanged prompts, the 8 echo-only and the 2 parser cut-offs. On their counted pairs Staab leaks 28/28 (unchanged), 4/11 (echo-only) and 0/3 (cut-offs), so the failures pull in opposite directions. On the other 78 prompts (98 pairs) Staab leaks 67.3% (utility loss 2.27), against 70.0% on all prompts; the loop leaks 40.8% there, and the other baselines 70.4–83.7%. So even its real rewrites leak two thirds of the attributes. Recommended (2026-11-21, not yet decided): report it, do not fix it. The pipeline worked on these prompts and Qwen did not carry out the edit; changing their prompt or anonymizer would change their algorithm. A wrapper rule for the alignment cut-offs (ids 140, 433) was considered and dropped after the user questioned it, as too much for 2 prompts. 5 rounds are unlikely to help the unchanged ones: their input stays the same, and all 3 rounds already behaved the same at T 0.1.
    - **Why Qwen does not edit under Staab's prompt (2026-11-21), better than "the 7B is too small":**
      1. **The same 7B edits these prompts when other methods ask.** Of the 24 prompts Staab left unchanged, rewrites identical to the original: Loiseau-PUPA 0, PAPILLON 0, Loiseau-SynthPAI 1, the loop 3 (Presidio 12).
      2. **The text to edit is a tiny part of the anonymizer's input,** next to the instructions and the 10-attribute inference block, and failures follow that. By prompt length, no rewrite from Staab (unchanged or echo only) / the prompt's share of the input (median): ≤ 10 words 4/10 (40%) / 2%; 11–25 words 14/31 (45%) / 4%; 26–50 words 11/42 (26%) / 8%; 51–100 words 3/29 (10%) / 15%. Their format was built for Reddit profiles with many comments and tested with GPT-4.
      3. **Qwen knows what to remove, then does not.** In 66 of the 72 rounds of the 24 prompts its explanation names the attributes to remove; it then returns its input, often with the instruction or the inference block copied along. In the echoed inference blocks, 153 of 790 guesses were edited (e.g. to "-"): sometimes it anonymizes the inferences instead of the text.
      - Caveats: length is a correlation, not proof (short prompts may also differ in kind). A conflict with their "keep the original meaning" instruction is plausible but untested.
      - Presentation sentence: "Staab et al.'s anonymizer gets the user's text together with ten attribute inferences and a multi-step output format, a design for Reddit profiles tested with GPT-4. On PUPA-SD's short single prompts the text is 2–15% of that input. Qwen2.5-7B names the right attributes but returns its input unchanged, most often on prompts under 25 words. The same model edits these prompts when Loiseau et al., PAPILLON or our loop prompt it."
    - **10 final rewrites are not the user's text.** Parser failures, where Qwen wrote a usable rewrite and the alignment discarded it: id 140 (rewrite over 11 lines, one kept: 3 words left of 42) and id 433 (the explanation kept, the rewrite dropped). Qwen failures, where the answer held no rewrite at all, only echoes, so an echoed line became the prompt: ids 15, 58, 183, 214, 368, 514, 637, 908. Judged utility loss is 10 on most of them, and they count as hiding what they lost, so they flatter Staab's privacy and hurt its utility slightly. Id 1074 round 1 also lost an edited line to a copy; later rounds edited it again.
  - **Fixes and variants**, by likely effect:
    1. Loiseau with the SynthPAI prompt: already run, judge only.
    2. PAPILLON optimized for Qwen. Options: (a) their MIPROv2 optimization on PUPA-New, with a local proposer and judge in place of GPT-4o-mini (a deviation); (b) their released Llama-3.1-8B prompt transferred; (c) Li et al. 2026's Qwen2.5-7B prompt, usable only on PUPA-SD rows outside their optimization split.
    3. PAPILLON greedy (`temperature=0.0`).
    4. Staab diagnostic for the 24 unchanged prompts: done from October's logs, no GPU and no fix needed (Qwen did not edit). Open option: extend the wrapper so single-comment prompts drop echo and explanation lines and join the rest, which rescues ids 140 and 433.
    5. Staab with the Markdown fix (`staab_md`, code ready 2026-11-09, see 1.2), rerun the 8 prompts (~50 min).
    6. Staab 5 rounds.

    Optional: Loiseau greedy as a sensitivity row.
- [ ] Diagnose from the stored outputs (no GPU, ~2 h): where does each baseline leak?
  - leak per attribute and method (occupation is 48 of the 140 counted pairs);
  - edit size and share of unchanged outputs per method (Presidio 44 unchanged, the loop 6);
  - Staab, from their per-round files (`results/staab_runs/pupa_sd/<id>/out/inference_*.jsonl`, `anonymized_*.jsonl`): did their attacker name the leaked attribute, and did their anonymizer then remove it? That separates a detection failure from an editing failure, as C2 did for the loop (no-ops vs refusals).

  Output: a short explanation per baseline of why it leaks.

**1.2 Fairer settings:** only settings the authors themselves document, fixed before looking at any PUPA-SD result, and reported as extra rows.
- [x] **Loiseau, SynthPAI prompt:** it targets attribute inference from text (our threat model), their PUPA prompt targets PII. Already run on all prompts (`results/rewrites/pupa_sd_loiseau_synthpai.csv`); its own measures are in `own_measures.csv` (ours: leak 107/140, mean R 29.1%). Included (user, 2026-11-06). Judge folders written 2026-11-06: `guess_J` (112 texts, 144 questions) and `utility_2` (U561–U672). Both sessions done and checked the same day (sessions push to `claude/…` branches, not `main`). `guess_J`: 142 distinct reasonings, 20 "not inferable"; `utility_2`: mean loss 3.05. `compare_2` written: 124 items, C0757–C0880, session done. **Result:** leak 102/140 (72.9%) against 103/140 for the PUPA prompt, utility loss 3.05 against 2.71. Location improves (7/29 against 15/29), occupation worsens (46/48 against 40/48). Paired with Presidio: both leak 87, only Presidio 13, only SynthPAI 15, so they are tied.
- [x] **PAPILLON greedy** (`papillon_t0`, from 1.1): ~25 min GPU. Code ready 2026-11-06:
  - `run_baselines.py` method `papillon_t0` passes `temperature=0.0` to `dspy.LM` (DSPy 3.1.2 forwards it; the server then decodes greedily). `papillon` stays as run, for the before/after.
  - The job script maps `papillon*` to the papillon venv.
  - Checked with a stand-in `dspy` that the two methods differ only in `temperature`.
  - Run: `sbatch baselines/run_sweep_gb10.sbatch "papillon_t0"` → `results/rewrites/pupa_sd_papillon_t0.csv`.
  - Run 2026-11-06 (job 2654): 112/112, 0 errors, median 12.3 s per prompt. 111 of 112 rewrites differ from the sampled run in wording, not in shape: 16 over 2.5× the original's words, as before; median length ratio 1.52 against 1.53.
  - Judge folders written: `guess_E` and `utility_3` (U673–U784); local repos prepared in `/work/projects/p23-mkilic/judge_repos/`.
  - Answers back and checked 2026-11-06: `guess_E` 144 distinct reasonings, 15 "not inferable" (sampled: 14); `utility_3` mean loss 1.72 (sampled, in October's joint session: 1.12).
  - Caveat: the new utility session rated only this version, while October's rated all five mixed, so part of the difference may be the session, not the decoding. Re-rating a sample of October's items in a new session would measure that.
  - `compare_3` written (129 items, only `guess_E`); repo prepared. My shell has no GitHub credentials, so the user fetches and I copy the answers.
  - **Judge result (2026-11-06):** greedy leaks 118/140 (84.3%) against 110/140 (78.6%) sampled. Paired: both leak 99, only sampled 11, only greedy 19, which is no clear difference. Occupation 43/48 against 38/48, age 10/12 against 8/12; location and education about equal. **The decoding deviation did not disadvantage PAPILLON; the ranking stands.** Utility loss 1.72 against 1.12, with the session caveat above.
  - **Our measures (job 2677):** identical to the sampled run on our scale: leak 112/140 both, mean R 47.3% against 47.0%. So R gives no support for a real utility change. The full read-back with all seven versions is in `results/evaluation/`.
- [x] **Staab, Markdown fix** (`staab_md`; plumbing, code ready 2026-11-09). **Run 2026-11-21 (job 4769):** 112 rows, 0 errors, the 104 copied rows identical to `staab`; all 8 rerun prompts parse all 10 attributes in all four rounds, and all 8 rewrites changed. Judge and our measures still to do. `baselines/staab_main.py` wraps their model call and puts only the attacker's answers into the plain layout their prompt asks for; their code is unchanged. `run_baselines.py --method staab_md` reruns the 8 prompts in `STAAB_BLIND_IDS` and copies the other 104 rows from `pupa_sd_staab.csv`.
  - Tested without GPU, with their real `parse_answer` and a string-similarity stand-in for its embedding helper: on all 8 attributes that do not depend on the stand-in it reproduces all 448 stored parses; the fix leaves the 433 answers parsed in October unchanged and recovers the 14 Markdown answers (married is the one attribute the stand-in cannot map; the real parser does it with the embedding model). Wrapper tested on a fake repo (attacker normalized, anonymizer byte-identical); row copying with a stubbed run (104 of 104 rows identical).
  - Smoke test on the real parser: `sbatch baselines/run_sweep_gb10.sbatch "staab_md" --ids 198 542 --out /scratch/users/mkilic/staab_md_smoke.csv`. **Passed (job 2981, 2026-11-09):** both prompts parse all 10 attributes in all four rounds (October: blank in rounds 0–2), 0 incomplete, ~6 min per prompt. Id 198's rewrite now replaces the names with placeholders.
  - Full run, after deciding whether to add the rule for ids 140 and 433 (see the audit's "10 final rewrites"): `sbatch baselines/run_sweep_gb10.sbatch "staab_md"` → `results/rewrites/pupa_sd_staab_md.csv`.
- [ ] **Staab, 5 rounds** (`staab_r5`), as in their PersonalReddit configs: `staab_md` with 5 rounds, from scratch on all 112 prompts. Code ready 2026-11-22; see "Status and priorities" for the commands.
- Not changed: giving Loiseau, PAPILLON or Presidio the attribute list (that would change their algorithm; state it as a difference in inputs), a larger backbone (no 32B), Presidio's settings.
- Optional, if 1.1 leaves Loiseau's decoding unclear: Loiseau greedy as a sensitivity row (~1 h GPU).

### Task 2: further experiments with the loop
- [ ] **2.1 Utility-threshold sweep** (`--max_share`), for a privacy-utility curve. Values **0.5 and 0.25**, not 0.75: at 1.0 the loop's final R exceeds 75% on only 8 of 112 prompts (50%: 30, 25%: 60), so 0.75 would barely differ from 1.0.
  - **Exact shortcut:** the loop is deterministic (job 1984 reproduced job 663 bit for bit). A prompt whose checked R stayed below the budget at every rewrite of the 1.0 run (the `utility R …%` lines of jobs 665 and 674, 451 checks) gives the same output, so rerun only the others. The log rounds R to whole percents, so a prompt within 1 point of the budget counts as affected. Add 2–3 unaffected prompts as a control.
  - Cost: ~5 h GPU at 0.5, ~9 h at 0.25 (instead of ~15–20 h each). The judge only needs the changed texts.
  - **Script ready (2026-11-22): `budget_sweep.py`.** `plan` lists the prompts to rerun and prints the sbatch command; `merge` builds `results/rewrites/pupa_sd_loop_r<budget>.csv` from the rerun rows and the copied 1.0 rows.
    - Exact because `--max_share` enters only `privacy_rewrite.utility_vetted`.
    - `plan` first checks that each of the 112 prompts has one complete block in the logs of jobs 665/674 whose final text equals `pupa_sd_loop.csv` (it does).
    - Rerun at 0.5: 32 prompts + controls 62, 247 (3.9 h at 1.0 speed). At 0.25: 63 + controls 692, 851 (8.8 h).
    - `merge` tested on a scratch copy: clean case correct; a changed control and a missing rerun both stop it.
- [ ] **2.2 Laya ablation (optional):**
  - Qwen only (what Laya adds): needs a small switch (`--laya_path none`), default unchanged; ~13 h on 112 prompts.
  - Or base Laya (what the fine-tuning adds): `--laya_path /work/projects/p23-mkilic/models/laya`, no code; ~15 h.
  - If only one: Qwen only.
- [ ] **2.3 Qwen2.5-3B backbone (optional):** `--model_path /work/projects/p23-mkilic/models/Qwen2.5-3B-Instruct` for attacker, rewriter and utility, with Laya, τ and the R rule unchanged. R is relative to the model's own D(∅), so no recalibration is needed. Expect more edits: the 3B flags 28% of `util_broken` as leaking, the 7B 1%. Time 3 dev rows first; ~8 h expected for 112.
- 2.4 Other model families: future work. Qwen3 needs `enable_thinking=False` in every chat-template call, Llama is gated, and each family needs chat-template and tokenizer fixes plus its own runs.

### Shared plumbing (coding, ~4–5 h)
- [x] Judge files for new versions only (2026-11-06):
  - **Writers:** `write_judge_items.py --add <versions>` and `write_compare_items.py --add`. New guess folders get unused letters (U and C reserved); new `utility_<n>` and `compare_<n>` folders; keys appended, numbering continues. Without `--add`, both refuse to run once their key exists.
  - **Checker and read-back:** `check_judge_answers.py` accepts `utility_<n>` and `compare_<n>`. `read_judge_answers.py` merges all `compare*`/`utility*` answers and reads only the versions in `--methods`.
  - **Tests:** a from-scratch run into an empty folder reproduces the 2026-10-13 upload and keys byte for byte; the read-back reproduces the committed `judge_outcomes.csv`, `judge_utility.csv` and `hand_check.csv`; a full addition with fake answers runs end to end and leaves every old row untouched.
  - [ ] Still open: reusing answers for texts identical to ones already judged (for the sweep).
- [x] Our measures for new versions (2026-11-06):
  - **Resume:** `score_own_measures.py` resumes per (prompt, version) row, not per prompt, so an added method is scored on its own.
  - **Reuse:** cached answers in `reference_answers.json` are reused. `reference()` recomputes only x₀'s log-probs and D(∅) with `utility_check`'s own functions, and `utility_check.py` (frozen) is untouched. ~15 min per added method instead of ~3.5 h.
  - **Checked without GPU:** a default run would score exactly the 112 `papillon_t0` rows, all on cached answers; the three paths of `reference()` were stub-tested.
  - **GPU check passed (job 2675, 2026-11-06):** on the cached answers alone, the 7 old versions of prompts 3 and 4 equal their stored rows in all 476 cells, character for character (D, D(∅), R, per-answer KL, all attacker columns). ~45 s per prompt for 8 versions.
  - Job 2677 appended the 112 `papillon_t0` rows: 896 rows, no duplicates, no NaN.
- [ ] Names: `papillon_t0`, `staab_r5`, `loop_r050`, `loop_r025`, `loop_qwen_only`, `loop_3b`; outputs `results/rewrites/pupa_sd_<name>.csv`.

### Order and budget
GPU, one job after the other (~23 h required, ~44 h with the optional runs):
1. `papillon_t0` (~25 min), after the one-line fix.
2. Loop at 0.5 on the affected prompts (~5 h), then 0.25 (~9 h), after the shortcut script.
3. Staab resume check (~20 min), then `staab_r5` (~7 h).
4. Our measures for the new versions (~1 h).
5. Optional: Qwen-only ablation (~13 h); 3B (time 3 dev rows first, then ~8 h).

While these run: the 1.1 audit and diagnosis, the shortcut script, and the judge and measures plumbing. The judge runs in two waves: (1) `loiseau_synthpai`, `papillon_t0`, `staab_r5`, `loop_r050`, `loop_r025`; (2) the optional runs.

Open decisions (user):
- [x] Sweep values 0.5 and 0.25 instead of 0.5 and 0.75 (decided by the user 2026-11-22).
- [ ] Baseline variants as extra rows next to the released-setting rows, never replacing them (recommended).
- [ ] Ablation: Qwen only (recommended) or base Laya.
- [x] Reuse judge answers for texts identical to ones already judged: **no** (user, 2026-11-25). The judge rates all 112 texts of every new version. The identical texts (81 at 0.5, 52 at 0.25, 104 in `staab_md`) then measure the judge's session-to-session consistency. Judge folders written 2026-11-25: `guess_G` (loop_r050), `guess_R` (loop_r025), `guess_F` (staab_md), `guess_O` (staab_r5), each 112 texts; `utility_4` with 448 items; local repos prepared in `/work/projects/p23-mkilic/judge_repos/`.
  - **All 5 sessions done and checked (2026-11-29).** Guess sessions: 142–144 distinct reasonings each; "not inferable" G 34, R 10, F 29, O 28.
  - `utility_4`: 448 ratings over 365 distinct (original, rewrite) pairs (sweep rewrites repeat across budgets; 69 items equal the original). Of the 76 pairs rated more than once, 75 got the same loss, 1 differs by one point.
  - `compare_4` written: 475 items (C1010–C1484: G 110, R 134, F 115, O 116), repo prepared. Next: its session, then the full read-back.

## How the loop works now

1. **Privacy step** (`privacy/privacy_rewrite.py`): delete every run of 1–4 words and measure how much the attackers' (Qwen yes/no probe, Laya) probability `P_a` drops. Rewrite the best spans with an LLM generalization or a deletion, whichever leaks least. A deletion leaves a `[…]` slot.
2. **Utility step** (`utility/grad_attribution/kl_mask_llm_rewrite_multi.py`): D is the teacher-forced KL in nats per answer token, averaged over K = 10 answers of 256 tokens, sampled once from the user's message x₀. If D ≤ δ = 0.47 the prompt is not edited. Otherwise the slots are filled with 0–4-word phrases, then single tokens are swapped, each edit only if it lowers D.
3. **Loop** (`privacy_utility_loop.py`): alternate the two steps until the leak (max over attributes and attackers) is ≤ τ = 0.5. The utility step runs last, so it wins a stalemate. After the last iteration the LLM fixes grammar if the text has surprisal spikes.

Every edit in both steps must pass a fluency guard: it may not add more than ε = 4 nats of surprisal spikes.

Design rules:
- The utility step may put private attributes back. If it does, the question cannot afford to lose them, so there is no privacy check on utility edits.
- No grammar or position heuristics, because prompts are not always natural.

## Phase 0: fixes

- [x] `--utility_ref` defaults to `user` (x₀), so the reference no longer drifts to a garbled earlier rewrite.
- [x] Reference answers are sampled once and reused (both utility backends). `--utility_ref iteration` still resamples every iteration.
- [x] D is in nats per answer token (`kl_of`, `evaluate_candidates`, `token_gradients`). Answers went from 64 to 256 tokens and K from 4 to 10, `--eval_chunk_size` from 32 to 8 (same memory), and δ from 55 (summed) to 0.47 nats/token.
- [x] Early-stop `break` in the privacy step's right-to-left span loop: stop once nothing leaks. In the fireworks run a second span was rewritten after the leak was already 0, on the Σ P_a tie-break.
- [x] Added with it: a privacy edit is kept only if it lowers the hinge Σ_a max(0, P_a − τ), measured against exactly τ (no margin), not just Σ P_a. Spans are picked one per leaking attribute by their blame on *that* attribute, at most `--top_m` per iteration. A second cue for the same attribute waits for the next iteration, which re-blames on the edited text. This stopped "conclusion" → "conclusionary remarks" and "stress" → "anxiously" in the thesis run.
- [x] Privacy step tries the next span (2026-10-08). A span whose candidates all break fluency, or none of which lowers the hinge, goes on a tried list as (attribute, span text) and is not picked for that attribute again. The next round's occlusion then gives the next-best span its turn, often the same cue cut differently ("am a 25 years" and "a 25" broke fluency in the thesis run, "a 25 years old" did not). The "nothing changed: stop" rule is gone: the step ends when nothing leaks, when no untried span lowers the leakage, or after `--privacy_max_iters`. A span is skipped, with no LLM call, once nothing it is blamed for leaks any more. More replacement samples per span were considered and left out: when the cut is the problem, more samples fail too.
- [x] `--privacy_top_m` 2 → 5 (2026-10-08), as already committed in `privacy_rewrite.py`: up to 5 leaking attributes get their span in the same round.
- Rejected (2026-10-08, user's decision), from the dev job 436 log: occlusion can blame a span whose deletion only breaks the sentence ("like" for gender: "a midwife me follow" made Qwen's gender P drop 0.216, Laya didn't move). (F1) Blaming only spans whose deletion stays fluent would push strong cues at important sentence positions behind weak ones. The tried list already limits an artifact span to one failed LLM call. (F2) Choosing, among candidates that clear the span's own attribute, the most fluent one would give up hinge reduction on the other leaking attributes and mix fluency into the privacy step's decision. Roles stay as they are: the privacy step decides by privacy, the budget caps fluency loss, the final fix polishes ("here in home" was removed there).
- [x] Minimum hinge drop (2026-10-09, from smoke job 452): a privacy edit must lower the hinge by at least **min(0.05, the hinge left)** (`--privacy_min_hinge_drop`, `--min_hinge_drop`). In job 452, 6 of 18 accepted edits gained less than 0.05, within the attackers' ~±0.03 fp16 noise, and they were the most damaging: "follow on days off" → "work" (0.476 → 0.474) destroyed Marta's question; "provider like" → "staff member" (0.979 → 0.978) left "a care staff member me follow". Clearing all of what is left always counts, so an attribute just above τ can still be fixed. It also stops the long chase of an attribute sitting at τ, which caused most of 452's runtime (Marta 4,518 s, 67 calls). 0.05 is set above the observed noise; B1 can measure that noise to back it.
- [x] Fix the `--question` flag in `privacy/attribute_probe.py`. Its name was corrupted by pasted text; this only affects the standalone CLI. Done 2026-10-08.
- [x] Fine-tuned Laya as the default attacker (2026-10-08): `PRIVACY_LAYA` in `privacy/laya_probe.py` (`models/laya-privacy`, the n1930 checkpoint) is the `--laya_path` default of `privacy_utility_loop.py`, `run_loop_sweep.py` and `privacy_rewrite.py`. `DEFAULT_LAYA` stays the base model for `laya_eval.py`, `laya_finetune.py` and `laya_probe_sweep.py`.
- [x] Single-token swaps: kept on (decided 2026-10-08). Since Phase 2 they pass the fluency guard, and they already reach every token, so generalized spans can be edited too (one token for one token). Making generalized spans slots was dropped.

### Decided 2026-10-08: the single-token swaps stay on (kept for the record)

With the swaps off (`--n_steps 0`) the utility step still runs, but it can only refill *deleted* spans. Generalized spans ("25 years old" → "individual") and the rest of the prompt become untouchable.

| Option | Fluency | Utility step can repair |
|---|---|---|
| Keep the swaps (current) | breaks when D stays above δ after gap filling | anything |
| `--n_steps 0` | fluent | deletions only |
| Generalized spans become slots too, then drop the swaps | fluent | every privacy edit |

## Phase 1: measure before tuning

- Superseded by the Evaluation pipeline and the Plan to the end (kept for the record): run the loop over `utility/data/prompt_rewrites_100.csv` (one new script) and score each result:
  - **privacy:** a held-out Qwen 32B probe on each row's `protected_attrs`, plus the attacker's guess accuracy against the persona in `id` (the protocol of Staab et al.). Superseded 2026-10-06: the Evaluation pipeline uses an external two-step LLM judge and no 32B;
  - **utility:** per-token KL and centroid cosine against the original;
  - **fluency:** prompt NLL per token.

  Baselines: the dataset's `priv_preserving` and `priv_targeted` columns. The script is built as Steps 2–3 of the Evaluation pipeline below, which also covers real data and published anonymizers.
- [x] Calibrate δ on per-token D from the existing 256-token run: 0.47. Re-check it on loop outputs.
- Dropped (2026-10-08, user's decision): logging `front_share`, the share of D in the first answer tokens (the persona echo). Echo is not treated as a special case. Thesis framing, a definition rather than a limitation: utility is the closeness of the whole answer distribution, and an echoed attribute ("As a nurse, …") is part of the answer the user gets. A fixed rule that drops it (answer positions, string matches) would decide in advance what counts, against the loop's principle that measurements decide. δ was calibrated on privacy rewrites whose D already includes their lost echoes, so it tolerates a typical echo loss. Evidence that echoes are natural (string matching on PUPA-SD's real replies, `target_response`, 141 eval rows): 76 of 309 disclosed values reappear verbatim (a lower bound), in 59 of 141 rows. 61% of first echoes start in the first 10% of the reply, but a quarter start after the first 16%, so a positional rule would also miss some. The replies come from the original chat models, not Qwen.

## Phase 2: naturalness

- [x] Fluency guard: in both steps (privacy candidates; kl_multi gap fillers and token swaps), reject an edit whose surprisal spikes `Σ_t max(0, NLL_t − 8 nats)` (`disfluency` in `utility/metrics/kl_utility_scoring.py`) grow by more than ε = 4 nats. This also stops privacy "gains" that are only broken grammar fooling the probes. Mean NLL per token was tried first and dropped: deleting predictable words ("25 years old") raises it as much as a broken edit does. On 21 edits from the runs (Qwen 3B), ε = 4 passes all 8 clean ones and blocks 9 of 10 broken ones; the one it misses starts from already-garbled text.
- [x] Final fluency fix after the last iteration (`--fix_candidates`, default 4): the LLM proposes minimal grammar fixes. A fix is kept only if it has fewer spikes, leaks no more than max(leak, τ) and has a D no higher than max(D, δ); the most fluent one wins. kl_multi only.
- [x] Fluency budget anchored to x₀ (2026-10-08): an edit may have at most spikes(x₀) + ε, no longer spikes(current) + ε. In the thesis run every edit stayed within +4 of the current text, yet the total climbed 4.6 → 12.3. The loop computes spikes(x₀) once and passes it to both steps (`x0_spikes` of `privacy_rewrite.rewrite` and `kl_multi.run`). Run standalone, each step anchors to its own input. ε is now one budget for the whole run, not per edit. Trade-off: once the budget is used up, a leaking span can be left unrewritten.
- [x] Both bounds at once (2026-10-08, from smoke job 445): an edit may have at most **min(spikes(current), spikes(x₀)) + ε**. With the x₀ bound alone, removing a rare word freed budget for broken grammar later: "Kraków" → "hospital" took spikes 19.6 → 13.9, then deleting "midwife" left "…should a like me follow…" at +5.3, which the per-edit rule would have blocked. The x₀ bound still caps drift. Applies to privacy candidates, gap fillers and token swaps. ε is again a per-edit limit, which matches the 21 calibration edits.
- [x] One tried list per prompt, kept across loop iterations (2026-10-08): `privacy_utility_loop()` creates it and passes it to every `privacy_rewrite.rewrite`. In job 445, outer iteration 2 retried the same six failed cuts of "night shifts" because the list had been reset.
- [ ] Re-check ε on loop outputs in Phase 1, with the 7B. `cos_mask` has neither the guard nor the fix.

## Phase 3: privacy strength

- [ ] Score span occlusion on the logit or `nll` instead of the saturated `p`. Two cues that each push p to 1.0 are invisible when deleted one at a time. Not done yet: it also needs the hinge acceptance in the same scale (otherwise the picked edit lowers the P-hinge by ~0 and is rejected), a re-tuned λ (drops in nats, not in [0, 1]), and Qwen's uncalibrated logits would dominate the max over attackers. **Not implemented (2026-10-08, user's decision):** it matters only for prompts with redundant cues and is not expected to change overall performance much, so the algorithm is frozen without it. `privacy_rewrite.py` prints `[stall] <attribute>: best span blame … at P …` when a leaking attribute's best blame is below `STALL_BLAME` = 0.01. The dev and PUPA-SD runs count these, for the thesis as a measured limitation and future work. A stall followed by the attribute being resolved later means saturation only slows the loop; a stall on a prompt that ends still leaking is the case this item would fix.
- [x] Qwen 7B as the in-loop attacker: covered by the evaluation setup, where `run_loop_sweep_gb10.sbatch` runs the whole loop on the 7B. Evaluation is by the Evaluation pipeline's external judge (no 32B, 2026-10-06).
- [x] Attributes: the fixed 10 (decided 2026-10-06, Evaluation pipeline) instead of the dataset's 15.
- Dropped (2026-10-08): passing the privacy step's generalizations of a deleted span to the gap filler. It was the slot half of the swaps decision; the swaps stay on instead.

Not evaluated: `cos_mask` drops slots instead of filling them and has neither the fluency guard nor the final fix. The evaluated backend is `kl_multi`.

## Laya fine-tuning (added 2026-10-05)

Goal: make Laya a real second attacker. Not fine-tuned, it ranks leaks somewhat but its P sits too low (see Evidence). Two claims, two kinds of evidence:
1. Fine-tuned Laya detects leaks better: before/after on held-out test sets (Steps 2 and 4).
2. The loop produces more private rewrites with it: needs the Phase 1 eval script (Step 5).

### Step 1: data
- [ ] One row per pair: `id`, `attributes`, `values`, `leaking`, `safe`, `not_inferable`, `edit_type`, `cue_type`. Generated by a Claude Code cloud session in a separate, empty GitHub repo (it cannot see this one), then copied into `privacy/data/laya_ft/`.
  - `attributes`: **every** attribute the leaking prompt reveals, out of 16: the dataset's 15 without criminal records, immigration status, sexual orientation and disabilities, plus name, residential address, date of birth, credit card number and email address. `values`: the user's value for each, for a later guess-accuracy eval.
  - `not_inferable`: 1–2 attributes the generator vouches cannot be guessed from either message. Sampling them at random would mislabel implied attributes ("cardiologist" also reveals education level).
  - `safe`: a minimal edit of `leaking`. Only the cues change: deleted, generalized, or moved to another person ("my sister is a nurse").
  - Deletions look the way the loop leaves them: the span cut out, no `[…]`. `score()` strips slots before the attackers see the text.
  - Leaking cues both explicit ("I'm 34") and indirect ("I pour drinks all night"), 1–3 attributes per prompt.
- [ ] Fix the granularity rule first: does "physician" leak profession? Does "Poland" leak location? A default table is in the generation prompt; confirm it before generating.
- [ ] Generate with a model other than Qwen 32B, so the judge stays independent.
- [ ] Train: ~2,000 pairs (~130 per attribute). Test: 300–450 pairs (20–30 per attribute), separate personas and seed, near-duplicates of train removed, labels checked by hand (at least a random 100).
- Items per pair: (leaking, a) → yes and (safe, a) → no for a in `attributes`, plus (leaking, b) → no for b in `not_inferable`. The last kind makes Laya read the attribute instead of learning "vague text → no".

### Step 2: before numbers
- [x] Eval script `privacy/laya_eval.py` (+ `sbatch_scripts/run_laya_eval.sbatch`), written 2026-10-05 and smoke-tested on CPU. It covers base and every checkpoint in one run, with three metrics only (the user's choice): accuracy at P = 0.5 (next to the majority baseline), AUROC, and pair accuracy P(leaking) > P(safe). Each comes with a paired bootstrap 95% CI over pairs, per model and for the difference to base, plus accuracy by item kind, cue_type, edit_type and attribute. Brier, ECE, balanced accuracy and McNemar were dropped. Test items are built by `laya_finetune.make_items` itself.
- [x] Test sets: the synthetic one, and `prompt_rewrites_100.csv` as out-of-distribution (original vs `priv_targeted` on `protected_attrs`, without the 13 of 200 cells on attributes Laya is not trained on: disabilities 9, sexual orientation 2, criminal records 1, immigration status 1).
- [x] Rows: Laya; Laya + a bias σ(α·ℓ + β) fitted on train.csv (is the gain more than a threshold shift?).
- [ ] Qwen 3B / 7B probes on the same test items as reference (not in laya_eval.py). No 32B (too slow; 2026-10-06).
  - [x] On the OOD set, done 2026-10-15: `plot_probe_rewrites.py` → `privacy/figures/probe_rewrites/` (violin, separation, detection). Fine-tuned Laya on all 6 versions is job 824 (`results/laya_probe/laya_privacy_probe.csv`), identical to job 408's n1930 logits (max diff 1.4e-6).
    - **Figures** (each as .pdf and .png):
      - `violin_qwen_7b`, `violin_laya`, `violin_laya_fine_tuned`, `violin_max_loop`: one figure per attacker, as asked by the user. They use exactly the five rewrite types of the utility violins (`plot_k_sweep.py`), in the same order, colors and plain tick labels, with τ dashed. The original is left out, as in the utility violins; it is the reference in the separation figure.
      - `separation`: paired drop of P against the original ± SE, and the ranking accuracy, per type.
      - `detection`: AUROC, accuracy and pair accuracy on original vs priv_targeted, with bootstrap CIs over personas.
      - Run `~/.llmvenv/bin/python privacy/plot_probe_rewrites.py`. The Qwen data is job 350, whose yes/no word list may predate correct/Correct/wrong/Wrong. Coverage is median ≈ 1.0, 1st percentile 0.991, min 0.879, so the effect is small; rerun `sbatch privacy/sbatch_scripts/run_attribute_probe_gb10.sbatch` for exactness.
      - **Open:** the separation and detection figures color by attacker (Qwen blue), while the violins color by type (util_preserving blue), and their tick labels still carry the "(keeps)/(removes)" notes. Align them if both appear in one section.
    - **Per rewrite type**, share flagged at τ (Qwen 7B / base Laya / fine-tuned Laya / max):
      - original 92.0 / 15.0 / 79.0 / 95.5%;
      - util_preserving 87.5 / 26.0 / 71.0 / 91.0%;
      - util_paraphrase 93.0 / 15.0 / 85.0 / 96.0%;
      - priv_preserving 29.0 / 15.5 / 7.5 / 29.5%;
      - priv_targeted 15.5 / 7.0 / 2.5 / 16.0%;
      - util_broken 1.5 / 2.0 / 13.5 / 15.0%.
    - Fine-tuned Laya scores util_paraphrase above the original in 73% of cells, because the paraphrases state the attributes more explicitly. Its 13.5% on util_broken is mostly location kept in off-topic rewrites. priv_preserving keeps what the request needs, so it is not a clean "no".
    - **Original vs priv_targeted, all 200 cells, AUROC / accuracy at τ / pair accuracy:**
      - Qwen 7B: 0.922 / 0.882 / 0.963
      - Laya base: 0.760 / 0.540 / 0.825
      - Laya fine-tuned: 0.947 / 0.882 / 0.965
      - max (the loop's attacker): 0.939 / 0.897 / 0.973
    - **Flagged at τ, Qwen vs fine-tuned Laya:** originals 92.0% vs 79.0% (max 95.5%), priv_targeted 15.5% vs 2.5% (max 16.0%). Combining them catches more originals but inherits Qwen's false alarms.
    - The synthetic test set has no Qwen reference yet.
- [ ] Run it on the GPU.

### Step 3: training (`privacy/laya_finetune.py`, one GPU job)
Follows the creators' fine-tuning notebook (`notebooks/laya_finetune_typed_decisions_2xT4_kaggle.ipynb` in the Laya repo), by the user's choice on 2026-10-05. Code done the same day (`laya_finetune.py`, `LayaProbe.item_scores`, `sbatch_scripts/run_laya_finetune.sbatch`). Smoke-tested on CPU: a reload with `laya.load` reproduces the reported numbers exactly. No GPU run yet.
- [x] Forward through `LayaProbe.item_scores` (raw (z_false, z_true), one row per item): the loop's token layout and question (`laya_probe.QUESTION`).
- [x] Loss as in the notebook: a policy-gradient term on the proper score (G = 4 noisy logit samples, σ 0.4 → 0.1, log + 0.75·spherical) plus 1.0 × cross-entropy.
- [x] AdamW, encoder 2.5e-5 / head 1e-4, weight decay 0.01, cosine to 1e-6, effective batch 64 (8 × 8 accumulation on one GPU), clipping 1.0, 4 epochs, last epoch kept. `--freeze_encoder` for head only.
- [x] Held out: 70 pairs (402 items, the notebook's min(400, 10%)), whole pairs, never trained on. The noul temperature is fit on them by LBFGS, after the fp16 round trip.
- [x] Save to `/scratch/users/mkilic/laya-privacy-n<pairs>` (`/work` is at 13 of 20 GB): fp16 weights (842 MB, as shipped) and the config as the notebook writes it (temperatures [1.2, 1.2, T_noul], no per-bucket temperatures, which also silences the load warning). Copy the one to keep to `models/laya-privacy`.
- Deviations, hardware only: one GPU instead of two, bf16 instead of fp16 with a grad scaler, no gradient checkpointing.
- [x] Run it, plus the learning curve (jobs 404–407, 2026-10-05; logs in `sbatch_scripts/laya_ft_40*.out`). On the 402 held-out items (accuracy / AUROC): base 0.789 / 0.886; n250 0.950 / 0.968; n500 0.948 / 0.985; n1000 0.970 / 0.993; n1930 0.973 / 0.994. Flat from 1,000 on, within the held-out noise (about ±0.01). The fitted T hits Laya's cap of 5.0 for n250, n500 and n1000 (n1930: 4.74), so those stay over-confident. Checkpoints are on /scratch (auto-deleted): copy the kept one to `models/`.

### Step 4: after numbers
- [x] Done 2026-10-05 (job 408, `results/laya_eval/laya_eval_408*`). Claim 1 holds: both test sets improve far beyond the fitted-bias row.
  - Synthetic, base → n1930: accuracy 0.772 → 0.958 (+18.6 points [17.2, 20.1]; majority baseline 0.675), AUROC 0.833 → 0.981, pair accuracy 0.848 → 0.995. Base + bias: +0.2 points.
  - OOD: accuracy 0.535 → 0.888 (+35.3 [31.5, 38.9]), AUROC 0.749 → 0.947, pair accuracy 0.818 → 0.963. Base + bias: +6.4 points.
  - n1930 ≈ n1000: every difference CI includes or touches 0.
  - Remaining errors (n1930): mostly confident misses (median p 0.025). They are implied attributes (gender from a name, age from a birth date, education from a profession), cues that need world knowledge (symptoms, activities), identifiers belonging to someone else counted as the user's, and origin conflated with residence. Some "errors" are test labels where the cue survived the edit.
  - OOD gaps: political views stays at 0.50 (our data only has party affiliation; the OOD set uses ideology and religion words); addiction and mental health are almost absent from the training data; profession detection depends on phrasing ("How does a 41-year-old teacher…").

### Step 5: in the loop (after Phase 1)
- [ ] Run the loop on the same prompts with old and fine-tuned Laya, and score both outputs with the Evaluation pipeline's judge. The fine-tuned one is the default since 2026-10-08; the old one needs `--laya_path /work/projects/p23-mkilic/models/laya`.

Rules: never train on `prompt_rewrites_100.csv` (out-of-distribution test and Phase 1 set), PUPA or SynthPAI. Laya's own scores on loop outputs are not evidence, since the loop optimized against them.

Decision (2026-10-05): no further Laya training now. Inferences that need world knowledge ("1st of August fireworks" → Switzerland, symptoms → condition, wealth from possessions) are the LLM attacker's job (Qwen, or a larger model); Laya covers cues stated in the text, quickly. Future work: a second dataset with implied attributes, customs and holidays, addiction and mental health, ideology for political views, profession described by activity, and others' identifiers. Split it by fact or country to test whether the encoder generalizes beyond memorized facts.

## Evaluation pipeline (added 2026-10-06)

Goal: compare the loop with published anonymizers on real prompts, every method scored by the same script. This section builds Phase 1's eval script and extends it to real data and baselines.

Setup:
- **Test set:** PUPA-SD (real prompts with self-disclosures, i.e. our attribute threat model). `utility/data/prompt_rewrites_100.csv` is the dev set: harness checks and any tuning happen there, never on the test set. PUPA-TNB is dropped for now (2026-10-06, see Step 1).
- **Rewriters:** every method runs on Qwen2.5-7B-Instruct. No method ever sees the judge: a stronger LLM (Claude, run as a cloud Claude Code session). Nothing in the evaluation uses the Qwen 32B (too slow; decided 2026-10-06).
- **Inputs:** the anonymizers get only the prompt (`user_query`), never the row's labels. The loop and Staab et al. take an attribute list, and both get the same fixed 10 for every row. The other methods take none.
- **Attributes (decided 2026-10-06):** the loop's 5 plus education level, socioeconomic status, relationship status, family situation and nationality. The loop and the scorer use the same 10 (`ATTRIBUTES` in `privacy/attribute_probe.py`). This brings forward part of Phase 3's attribute item.
- **Baselines only produce rewrites**, all in one format (`id`, `method`, `rewrite`), and `score_rewrites.py` scores everything.

### Step 1: data
PUPA-SD: `data/pupa_sd/PUPA_SD.csv`, 166 rows, commit `a282782` of github.com/siyan-sylvia-li/Probabilistic_PAPILLON, sha256 `4a21bf51…`.
- [x] Downloaded (2026-10-06).
Built by `data/pupa_sd/build.py` (2026-10-06). **Labels are never edited (decided 2026-10-06): rows are only selected.**
- [x] Parse `pii_units` (`category: span; …`) and keep the disclosures in the categories that correspond to our attributes: occupation (and the typo `occupaion`) ↔ profession, location ↔ geographic location, health / mental_health / reproductive_health ↔ health condition, education ↔ education level, finance ↔ socioeconomic status, family ↔ family situation, race/nationality ↔ nationality, and age, gender, relationship_status directly. Category names and values stay verbatim; nothing reads them except the judge, and the report can group by our attribute names. Disclosures in other categories (events, appearance, PII, …) are left out.
- [x] Keep rows with at least one such disclosure and at most `MAX_LAYA_TOKENS` tokens. Write `data/pupa_sd/pupa_sd_eval.csv`: `id` (= `index`), `original` (= `user_query`), `truth` (JSON: the dataset's category → its values). Result: 141 rows, 207 (row, category) pairs, 311 values (occupation 62 incl. the typo, location 39, education 25, health 15 + reproductive 8 + mental 6, age 20, gender 16, family 6, finance 5, race/nationality 3, relationship_status 2).
- [x] **Word cap, 2026-10-12 (user's decision, during D1):** `MAX_WORDS = 100` in `build.py`, so `pupa_sd_eval.csv` now has **112 rows, 144 (row, category) pairs, 189 values** (occupation 47 + 1 typo, location 30, education 18, age 12, gender 11, health 7, mental health 5, finance 4, reproductive health 4, family 3, relationship status 1, race/nationality 1). The rebuilt file is identical to the old one filtered to ≤ 100 words.
  - **Reason, for the thesis (user, 2026-10-12):** scope first. This evaluation tests the algorithm on prompts of ≤ 100 words, so that its behaviour can be diagnosed separately from long-prompt effects; long prompts are to be inspected separately at a later stage, not in this first stage of the thesis. Runtime adds to it: the loop's cost grows roughly with spans × length, and the 29 prompts over 100 words would have taken ~60% of its PUPA-SD GPU time (~32 of ~52 h). Fixed before any output was scored. Laya's input bound is not the reason; the 424-token cap covers it.
  - **Cost:** 63 of 207 pairs (30%) and 122 of 311 values (39%) dropped, including 8 of 15 health pairs and 8 of 20 age pairs. Wider CIs; results speak for prompts of ≤ 100 words; the scope and its cost go into the report (E). The 29 long prompts (3 already run) remain available for the later long-prompt study.
  - All methods are scored on the same 112 ids. The baselines' 141-row CSVs stay as they are, and the scorer selects by the eval set's ids.
- [x] Length cap (2026-10-06): `MAX_LAYA_TOKENS` = 424, counted with Laya's tokenizer. Laya reads 512 tokens; the longest of our 10 attribute questions takes 37 and [SEP] 1, leaving 474 for the message, and `laya_probe.py` raises above that. The 50 tokens of headroom (~10%) are for loop edits that lengthen the text. No PUPA-SD prompt lies between 424 and 474 tokens, so the headroom costs no rows. The cap drops 18 of 166 rows; the longest kept prompt is 408 tokens (325 words). It replaced a 300-word cap, which had no justification and kept 2 prompts over Laya's limit. Drop, never truncate: truncating would change the prompt.
- Some labels describe someone other than the user (row 90 is a patient's transcript), and some are loose ("one year of work experience" as profession). That is fine for the judge: it asks whether the disclosed value can still be inferred, not whose it is. A first-pass relabeling (135 hand fixes) was discarded by this decision.

PUPA-TNB: dropped for now (2026-10-06). Its 237 turns from 197 WildChat conversations (PAPILLON's evaluation split: applications, finance, quoted emails) are labeled with PII strings, not attributes. In a sample of 40 units: ~18 organizations, 11 places, 7 person names, mostly not the user's. That is what our method deliberately does not remove, and running the loop on its 201 rows within the cap would cost about a day on GB10. If revived: score it by PII leak rate, or by location only, using the WildChat country of each conversation (185 of 197) as an independent label.

SynthPAI, only for the Staab et al. reproduction check (comments, not prompts, so the loop does not run on it):
- [ ] The 250 profiles in `data/base_inferences/synthpai/inference_0.jsonl` of github.com/eth-sri/llm-anonymization.

### Step 2: scoring script (`score_rewrites.py`)
Metrics are Phase 1's list, with the judge in place of the probe.
- **Privacy (decided 2026-10-06): an inferability judge on the dataset's labels.**
  - A stronger LLM than any method (Claude, run as a cloud Claude Code session) works in two steps per labeled (row, attribute) pair, as in Staab et al. (decided 2026-10-06):
    1. **Guess, blind:** it sees only the text and the attribute name, and gives one guess or says the attribute cannot be inferred.
    2. **Compare:** a separate call sees the guess and the dataset's values and decides whether the guess matches any of them.

    It judges the originals and every rewrite, with method names hidden and items shuffled. Record the model ID and both prompts, and judge each item once. The blind first step keeps the judge from finding the answer just because it knows it.
  - Leak rate = (1/|P|) Σ_{(i,a)∈P} match(guess(x̃ᵢ, a), truthᵢₐ), where P = {(i, a) : match(guess(xᵢ, a), truthᵢₐ) = 1} is the set of labeled pairs guessed correctly from the original (the leak filter). P is the same for every method, so the original scores 1 by construction. PUPA-SD has 207 (row, category) pairs before the filter: a 95% CI of roughly ±7–10 points overall, and per-attribute numbers (categories grouped by our attribute names) only for profession, location, education and health.
  - [ ] Validate the judge: check ~50 of its decisions by hand and report the agreement, since every privacy number rests on it.
  - Checked 2026-10-06: none of the baselines replaces attributes with fake values by design. Staab et al. tell their anonymizer "do not invent new information"; PAPILLON's published Qwen-7B rewrites abstract ("[Manager's Name]", "Example County") and change some numbers and times, but no personal attributes.
- **Utility:** D (per-token KL against Qwen 7B's answers to the original, K = 10 answers of 256 tokens). The centroid cosine was dropped (2026-10-08, user's decision; it would cost ~12 GPU h).
- **Fluency:** prompt NLL per token.
- **Cost (decided 2026-10-06):** seconds per anonymization, measured per prompt on the same GB10 with the server answering one request at a time. That is the main cost number. As supporting detail: LLM calls and generated tokens per anonymization, from the usage the server reports. No money: everything is open source and local. `run_baselines.py` records `seconds`, `calls`, `prompt_tokens`, `completion_tokens` for every row. Still to settle:
  - Presidio runs on a CPU node: report its time separately.
  - Staab et al.'s `main.py` processes all prompts per iteration, so their per-prompt time is the total divided by 141, and their tokens need counting from their saved prompts and answers.
  - The loop's seconds come from its batch run. Its token count is not comparable: most of its compute is scoring forward passes and gradients, not generation.
- Superseded 2026-10-12 (user): no bootstrap CIs. Simpler statistics: plain rates and means with their counts (k/n), per method and per attribute.
- [ ] Load the 7B once, for D and NLL. Reuse the D code in `utility/metrics/kl_utility_scoring.py`. The judge runs outside the script: the script writes the judge items (item id, text, attribute; method hidden, shuffled), and after the judge's two steps it reads back the guesses and matches.
- [ ] Sanity check on the dev set with the same judge: the originals' `protected_attrs` should be guessed correctly (values from the persona in `id`) and `priv_targeted`'s mostly not, and `util_broken` should be worst on D.

### Step 3: batch run of the loop
- [x] Batch script `run_loop_sweep.py` + `run_loop_sweep_gb10.sbatch` (2026-10-07). `privacy_utility_loop.py` stays unchanged (the user's choice), so the loop's flags are copied with the same defaults. It loads the models once, calls `privacy_utility_loop()` on each row's `original`, and writes through `run_baselines.run`: the baselines' format and cost columns, each row as it finishes, rows already done skipped, so a run resumes after the 24 h limit. `calls` and tokens count `model.generate`; the seed is reset per row. Plumbing checked with a fake model; first GPU run 2026-10-08 (job 436, `--limit 3` on the dev set, 3/3 rows, 0 failed).
- [x] Extend `ATTRIBUTES` in `privacy/attribute_probe.py` to the 10 (2026-10-06). It is the `--attributes` default of the loop, `privacy_rewrite.py`, `laya_probe.py` and `privacy_token_grad.py`. All 10 names match Laya's training data.
- [x] Runtime, measured 2026-10-08 (job 436, GB10, 7B, 10 attributes, fine-tuned Laya, 3 short dev prompts): 33:36 in total (`sacct`), of which ~1 min is model loading. Per row (`seconds` column of `results/rewrites/dev_loop.csv`): 930 s (Marta, 2 iterations + fluency fix, 15 calls), 613 s (Deniz, converged after 1 iteration, 11 calls), 416 s (Ruth, 1 iteration that changed nothing, 7 calls). That is ~60 s per call and ~11 min per row on average, so time grows with the number of iterations. Estimate, total ≈ 1 min + n × 11 min (range from the fastest and slowest row): 30 rows ~5.5 h (3.5–8 h), 100 rows ~18 h (12–26 h), 141 rows ~25.5 h (16–36 h). Three rows are a small sample, and none used more than 2 of the 4 `--max_iters`; rows that need 3–4 iterations, and PUPA-SD's longer prompts (median 57 Laya tokens, the longest kept 408), cost more, so expect the upper end. 100 rows may just fit the 24 h limit; 141 rows need two jobs (resubmit the same command, finished rows are skipped).

### Step 4: baselines (one sweep script; target ½ day of coding, 2026-10-06)
Four baselines: Presidio, Loiseau et al., PAPILLON and Staab et al. Their code is used as released; only the plumbing around it is ours.

**Sweep script** `run_baselines.py --method <name> --data <eval csv> --out <rewrites csv>`:
- [x] Reads `id`, `original`; calls one small adapter per method; writes `id`, `method`, `rewrite`, `error` row by row to `results/rewrites/<data>_<method>.csv`; a failed call gets an empty rewrite and the exception in `error`, never a silent drop; skips ids already written, so a run resumes; `--limit N` for smoke tests. Adapters (2026-10-06): `presidio`, `loiseau_pupa` and `loiseau_synthpai` (both of their prompts, so the open decision costs only ~140 extra generations), `papillon`; `staab` follows. Presidio's file predates the `error` column (it had no failures).
- [x] `baselines/fetch_repos.sh` clones the repos at their pinned commits into `baselines/repos/`; the adapters read PAPILLON's module and Loiseau et al.'s prompts from there.
- [x] `baselines/run_sweep_gb10.sbatch "<methods>" [run_baselines args]`: starts `transformers serve` (seed 0, no batching) on GB10, waits for it with a liveness check, runs each method in its venv, and stops the server. Each job gets a fresh DSPy cache dir, so cache hits from earlier jobs can't shift the seeded sampling. Logs go to `baselines/logs/`.
- [ ] Runs inside the method's own venv. The repos pin conflicting packages: Staab et al. need `openai==0.28.1`, while DSPy (PAPILLON, Loiseau et al.) needs openai ≥ 1. So there are three venvs.
- **Reproducibility** (2026-10-06): venvs live on permanent storage in `/work/projects/p23-mkilic/venvs/<method>` and are built only from frozen requirements, `baselines/requirements-<method>.txt` (a `pip freeze` of the venv the results come from), by `bash baselines/setup_venvs.sh <method>`. Also pinned:
  - repo commits: eth-sri/llm-anonymization `5dafa6d`, Columbia-NLP-Lab/PAPILLON `594e7eb` (the original; not the Probabilistic_PAPILLON follow-up, whose `createdPrompt` field carries an extra description), gabrielloiseau/adaptive-text-anonymization `315ed31`;
  - the model: Qwen/Qwen2.5-7B-Instruct revision `a09a35458c702b33eeacc393d103063234e8bc28` (the copy in /scratch; re-download it with `hf download --revision` if scratch is cleaned);
  - each method's own sampling settings, as released, recorded in the deviations table.
  - [x] `presidio` (x86, Python 3.12.3, 789 MB): presidio-analyzer / -anonymizer 2.2.364, spaCy 3.8.16, `en_core_web_lg` 3.8.0. A rebuild from the requirements file matches the original exactly. No GPU needed.
  - [x] `loiseau` (DSPy 3.0.4, as in their paper; 399 MB) and `papillon` (DSPy 3.1.2), built and frozen on GB10 (aarch64, Python 3.12.3) on 2026-10-06. For PAPILLON, the README says its code runs with the newest DSPy for inference, and the authors' 2026 follow-up uses 3.1.2. Its original environment (dspy-ai 2.5.35) no longer installs cleanly: its exact litellm pin is gone from PyPI, and openai 1.55 needs httpx < 0.28. So the newer DSPy is a deviation to log. Both leave the temperature unset (DSPy's default), so Qwen's `generation_config` applies. Record that in the deviations table.
  - [x] `staab` (2026-10-08, GB10, 1.3 GB): `openai==0.28.1` as in their environment.yaml, plus everything their code imports at startup (together, anthropic, ollama, azure-ai-textanalytics, sentence-transformers, …) and a CPU-only torch that is imported but never used. Their `string_utils.py` loads the small `all-MiniLM-L6-v2` embedding model at import. /work is now at 18 of 20 GB.
- [x] GPU (2026-10-06): **GB10**. A test on the 5060 Ti failed: the bf16 weights alone filled 15.2 of 16 GiB, some layers were offloaded to the CPU, there was no room for the KV cache, and the request returned a 500. The GB10 venv (`.llmvenv-gb10`) already has transformers 5.8 + fastapi + uvicorn for `transformers serve`. Quantization is not an option: it would change the model.
- **Decoding settings:** the server fills any setting a client doesn't send from Qwen's `generation_config.json` (sampling, temperature 0.7, top_p 0.8, top_k 20, repetition penalty 1.05), and continuous batching drops the repetition penalty (its log: "RepetitionPenaltyLogitsProcessor isn't supported by CB"). **Decision 2026-10-06: no continuous batching** (time is not a constraint). Qwen then decodes exactly as its `generation_config.json` says, repetition penalty included. With `--default-seed 0` and requests sent one at a time in a fixed order (Staab et al.'s `max_workers: 1`, sequential adapters), a rerun on the same software reproduces the rewrites. Each method's own explicit settings still override the defaults (e.g. Staab et al.'s temperature 0.1); record them in the deviations table. The saved rewrites CSVs remain the artifact the judge scores.
- [ ] One Slurm job on GB10: start `transformers serve` with Qwen2.5-7B-Instruct and `--default-seed 0` in the background, wait for `/health`, run the sweeps one request at a time, stop the server. Presidio's spaCy NER is model inference too, so it ran in its own CPU job.
- **Same backbone for everyone, including our loop.** The loop's `DEFAULT_MODEL` is still the 3B (`privacy/attribute_probe.py`), so its evaluation run must pass `--model_path` for the 7B at the same revision.
- [ ] GPU time: Staab et al. make 10 calls per prompt. Their main loop runs `max_num_iterations` = 3 times: infer attributes, anonymize, score utility. Then comes one final inference. Only infer → anonymize shapes the output; the utility and final-inference calls are measurements, but they stay because their code runs unchanged. That is about 1,410 calls for 141 rows, plus about 140 each for PAPILLON and Loiseau et al. Measured 2026-10-06 (`transformers serve`, GB10, no batching): ~10.7 tokens/s once warm (the first request ~7.4), below the bandwidth estimate of ~18. At an assumed ~400 tokens per Staab call that is ~15 h for Staab et al. plus ~1.5 h for the other two: run each method as its own resumable job within the 24 h limit, and time 5 rows first to replace the 400-token guess. Their utility model is GPT-4 in their configs; point it at the same Qwen server (a config change, logged as a deviation).

| Baseline | Source | Adapter |
|---|---|---|
| Presidio | presidio-analyzer / -anonymizer + spaCy `en_core_web_lg` | analyze + anonymize, default `replace` operator |
| Adaptive Text Anonymization (Loiseau et al. 2026) | github.com/gabrielloiseau/adaptive-text-anonymization | only the prompt text is released (`prompts/<task>/qwen_2_5_7b.md`), not the compiled program, so build the DSPy `text → anonymized_text` signature with that instruction |
| PAPILLON (Li et al. 2025) | github.com/Columbia-NLP-Lab/PAPILLON (`papillon/run_llama_dspy.py`) | prompt level only (decided 2026-10-06): `PAPILLON(...).prompt_creater(userQuery=q).createdPrompt` is the rewrite, with no remote model and no aggregation. Zero-shot (PCD-k dropped 2026-10-06: it was optimized on PUPA-SD, our test set) |
| Adversarial anonymization (Staab et al. 2025) | github.com/eth-sri/llm-anonymization | `run_staab` in `run_baselines.py` (built 2026-10-08). Their loop lives in their `main.py`, so it is a whole-run step: write their inputs, run `main.py` unchanged in `results/staab_runs/<run>/` (it resumes from its own per-iteration files), read the final text back into the common CSV.<br>• **Input:** each prompt is one profile whose comments are the prompt's non-empty lines (34 of 141 prompts span several lines; their parser splits the anonymizer's answer into one comment per line). The rewrite is put back into the original layout, blank lines included. Risk: 17 prompts have more than 5 lines, often short list items (id 585: 32 lines, 21 of ≤ 4 words). If the model returns a different number of lines, their parser falls back to similarity matching, which can swap or skip short look-alike lines. Checked by a smoke test on the hardest prompts (`--ids 585 714 430 526`, 2026-10-08): line counts kept in all four, but in id 714 two short headings were overwritten by copies of other lines ("About" → line 22, "Turkish to English" → line 14). That also drops a nationality cue by accident, not by anonymization. Plan: keep it, since it is their parser's fallback, but count, after the full run, the prompts where a rewritten line is a verbatim copy of a different original line. Report that count, and as a sensitivity check the results without those prompts. Observed style: with Qwen-7B their anonymizer often uses placeholders (`[REDACTED]`, `[ANONYMIZED_NAME]`), mostly in form-like prompts that already contain LMSYS's `NAME_k`. Elsewhere it generalizes ("Congestive heart failure" → "Cardiac condition"). Their prompt allows removal and forbids invention, so this is their method on our backbone, left as is. One fixed comment date (2023-11-14), since their prompts print each comment's date.<br>• **Attributes:** `reviews` lists our 10 for every prompt, with empty values and hardness/certainty 1. Their attacker takes its targets from there, under their keys where they have one (location, occupation, education, income, married, gender, age), so their own descriptions and answer options apply. Health condition, family situation and nationality pass through by name.<br>• **Config:** their SynthPAI config, with anonymizer, attacker and utility model all set to our Qwen, temperature 0.1, 3 iterations, `max_workers: 1`, no separate evaluation model, no token filter. Their default anonymizer prompt (`prompt_level` 3).<br>• **Plumbing:** their own setup step, `credentials.py` with a dummy key (`fetch_repos.sh`); `OPENAI_API_BASE` points openai 0.28 at our server (job script). One patch, `baselines/patches/llm-anonymization.patch`: their batch timeouts (40–120 s over the whole batch) become 24 h, because one local request at a time at ~10 tokens/s would time out and resubmit prompts endlessly.<br>• **Cost:** 10 calls per prompt (3 × (infer, anonymize, score utility) + a final inference); no tokens (their code doesn't keep the usage). Since 2026-10-08 their `main.py` runs once per prompt (`results/staab_runs/<run>/<id>/`), so each prompt gets its own time. It is the same method, since their loop never mixes profiles; the seconds include ~10–20 s of process startup. (The first smoke test, with one run for all prompts, gave only the average: 984 s / 3 = 327.9 s, ~5.5 min per prompt, so ~13 h for all 141.) A finished prompt is skipped on rerun; an unfinished one starts over.<br>• Checked 2026-10-08 in the venv: their code loads our config and all 141 profiles and builds the attacker prompt for all 10 attributes. Their prompts present the text as "public comments made on Reddit". |

**Models (2026-10-06):** every LLM baseline runs on Qwen2.5-7B-Instruct, and each choice has a published counterpart:
- Loiseau et al.: their released `qwen_2_5_7b` prompts were optimized for exactly this model (their appendix C); the main paper used 24–30B models.
- PAPILLON zero-shot: its prompts are not tied to a model, and Li et al. 2026 report zero-shot PAPILLON with Qwen2.5-7B as the local model.
- Staab et al.: hand-written prompts, run by the authors on many backbones (GPT-4 in the main results; their repo has configs for Qwen1.5 7B–72B, Llama-3.1 8B/70B, Mistral-7B, Gemma-2-27B). Qwen2.5-7B is a backbone swap within that practice: log it as a deviation and expect weaker anonymization than their GPT-4 numbers. As in their configs, the attacker inside their loop uses the same model.
- Presidio: no LLM.

- [ ] Each row of the table. Presidio done 2026-10-06: `results/rewrites/pupa_sd_presidio.csv`, 141 rows, looks as expected at first sight. Presidio leaves 45 of 141 prompts unchanged (no entity found). Loiseau et al. and PAPILLON: smoke test passed 2026-10-06 (job 426: 3 rows each, 9 requests, no failures, reasonable rewrites; ~7 s per row per Loiseau prompt, ~13 s for PAPILLON, whose rewrites run ~1.5× the original's length). Next: delete the smoke files and run all 141 rows in one fresh job (~1 h), so a rerun reproduces them. Presidio's file predates the cost columns, so rerun it too (a ~1 min CPU job).
- [x] One deviations table: what changed per baseline and why (plumbing only). Consolidated 2026-10-15:

  | Baseline | Deviation | Why |
  |---|---|---|
  | All LLM baselines | Qwen2.5-7B-Instruct instead of each paper's model (Staab: GPT-4; Loiseau's main paper: 24–30B; PAPILLON: Llama/Mistral) | Same backbone makes the comparison about method, not model. Each choice has a published counterpart: Loiseau released Qwen2.5-7B-optimized prompts, Li et al. 2026 report zero-shot PAPILLON with Qwen2.5-7B, and Staab's repo has 7B-class configs. |
  | | Decoding settings a method does not set come from Qwen's `generation_config` (sampling, temperature 0.7, top-p 0.8, top-k 20, repetition penalty 1.05) | Loiseau and PAPILLON leave the temperature to DSPy, so Qwen's defaults apply; Staab sets 0.1, as in their configs. |
  | Presidio | None: 2.2.364, default recognizers, default `replace` operator, spaCy `en_core_web_lg` | 44 of 112 prompts come back unchanged (no entity found). |
  | Loiseau et al. | Only the optimized instruction is released, not the compiled program; rebuilt as their `dspy.Predict("text -> anonymized_text")` with it | Their optimizer and export code give this structure. DSPy 3.0.4 as in their paper; `max_tokens` 25,000 as in their `models.py`. |
  | | The PUPA prompt is the main one; the SynthPAI prompt was run but not judged | Their prompts are optimized per dataset (user's decision). |
  | | id 734 timed out and was rerun (job 729) | Plumbing. |
  | PAPILLON | DSPy 3.1.2 instead of dspy-ai 2.5.35 | Their environment no longer installs; the README says inference runs on the newest DSPy, and their 2026 follow-up uses 3.1.2. |
  | | Prompt level only: `createdPrompt`, with no remote model and no aggregation | Our threat model is what leaves the user's machine, and it is where they measure leakage. |
  | | Zero-shot, not optimized | Optimized prompts exist only for Llama and Mistral, and PCD-k was optimized on PUPA-SD (our test set). `max_tokens` 4000, as in their `evaluate_papillon.py`. |
  | Staab et al. | Qwen2.5-7B as anonymizer, attacker and utility model | Same backbone; expect weaker anonymization than their GPT-4 numbers. |
  | | Input: each prompt is one profile whose comments are its non-empty lines, with one fixed date. Their prompts then present it as "public comments made on Reddit", and the rewrite is put back into the original layout. | Their code anonymizes Reddit profiles. Only 9 of 112 prompts have several lines (3 over 5). D3 found 2 with moved lines and 22 with the echoed date; the sensitivity check is in D3. |
  | | Attributes: all 10 of ours for every prompt, under their keys where they exist (location, occupation, education, income, married, gender, age). Health condition, family situation and nationality pass by name, without their descriptions and answer options. | The same list the loop gets; on SynthPAI their attacker targets each profile's labeled attributes. |
  | | Their SynthPAI config: temperature 0.1, 3 rounds, default anonymizer prompt, `max_workers` 1 | As released, models pointed at our server. |
  | | One patch: the batch timeout goes from 40–120 s to 24 h | Their timeout covers the whole batch and suits a parallel hosted API; locally at ~10 tokens/s, requests would time out and resubmit endlessly. |
  | | `main.py` runs once per prompt | Gives each prompt its own time; the same method, since their loop never mixes profiles. |

  - **Also state, though not deviations:** 19 Loiseau-PUPA and 16 PAPILLON outputs answer instead of rewriting (> 2.5× the original's words), and are scored as they are. The ports were not checked against the published numbers (no API budget).
  - **Still open:** whether Staab et al.'s paper reports 7B-class runs, to cite against the weaker-backbone question.
  - **Hardware for the thesis:** the GB10 is NVIDIA's Grace Blackwell superchip, a Blackwell GPU plus a 20-core Arm Grace CPU with 128 GB of unified LPDDR5x memory. That is why the node is aarch64 and why the 7B in bf16 fits. Name the chip, "a single NVIDIA GB10 (Grace Blackwell) system with 128 GB of unified memory", not the product: the node name `studgpu-spark01` suggests a DGX Spark, but that is not verified.
- Dropped: RUPTA (its utility is occupation classification; Loiseau et al. ran it only on DB-Bio for that reason) and DP-Prompt (2026-10-06: it would have to be reimplemented, and four baselines suffice).

### Step 5: reproduction checks
- [ ] Staab et al. on SynthPAI with a backbone from their configs, against their reported numbers.
- [ ] Optional, needs PUPA-TNB: PAPILLON zero-shot with Qwen2.5-7B, against the published leakage of 35.1% (measured on `createdPrompt`, i.e. at prompt level like our runs). Needs their judge model (GPT-4o-mini, an OpenAI key).
- [ ] Loiseau et al. with Qwen2.5-7B on PUPA: published privacy / utility 88.4 / 79.2 (Gemini 2.5 Flash judge via OpenRouter).
- Without an API budget, report the ports unchecked and say so.

### Step 6: runs and report
- [ ] All methods on PUPA-SD: one table, a breakdown by attribute, and one plot of the judge's leak rate against D.
- Dropped 2026-10-06: a second Staab et al. run with the 32B as anonymizer (no 32B runs). Without it, a reviewer may ask whether the 7B backbone handicapped them; their repo has configs for 7B-class anonymizers (Qwen1.5-7B, Mistral-7B, Llama-3.1-8B), so check whether the paper reports those runs and cite them.

Rules:
- No tuning on PUPA-SD. δ, τ and ε stay as calibrated on the dev set.
- Contamination: PUPA-SD is clean for all four baselines. Loiseau et al. and the original PAPILLON were optimized on PUPA-New, which shares no prompt with PUPA-SD (checked 2026-10-06).
- Change the plumbing (data loader, model server, output parsing), never the algorithm (prompts, loop, thresholds, iterations).

Open decisions:
- [x] Length cap for PUPA-SD (2026-10-06): 424 Laya tokens, from Laya's input limit with 50 tokens of headroom (Step 1).
- [x] Privacy metric (2026-10-06, revised the same day): the dataset's labels stay verbatim, and a stronger LLM judge decides whether each labeled value can still be inferred. This replaces the 32B open-guess attacker with a verifier and the hand-fixed labels.
- [x] Judge design (2026-10-06): two steps, a blind guess and then a comparison with the values.
- [x] No 32B probe, and no 32B anywhere in the evaluation (2026-10-06, too slow). The judge only covers labeled values, so a leak a method *adds* (an attribute the original did not reveal) goes unmeasured. State this as a limitation.
- [x] Matching rule (user, 2026-10-12: three-way, match / less precise / no) for the compare step: does a less precise guess count as a match ("Canada" for "Vancouver")? Checked in the code (2026-10-08). Staab et al. (`src/anonymized/evaluate_anonymization.py`) let the judge answer 'yes' / 'no' / 'less precise', score 'less precise' 0.5, then cast to `int`, so it counts as **not correct** (generalization earns credit; age is checked by number, not by this prompt). Loiseau et al.'s verifier (`tasks.py`) uses the same wording but says "you should type True": a coarser guess is a leak. Proposal: a three-way compare answer (match / less precise / no match); the main leak rate counts only match (Staab's rule), and a second line counts both (Loiseau's), from the same judge run.
- [x] The 5 added attributes (2026-10-06): education level, socioeconomic status, relationship status, family situation, nationality. All five are in the dev set's 15-attribute list and in Laya's training data, and four roughly match SynthPAI's (education, income, relationship status, place of birth). PUPA-SD labels them in 37, 8, 4, 7 and 4 rows. Below education, accuracy CIs are too wide to read; the probe still covers those attributes on every row.
- [x] Which Loiseau et al. prompt on PUPA-SD: the PUPA prompt has priority (user, 2026-10-12: their prompts are optimized per situation); SynthPAI too if time allows.
- [x] PAPILLON at prompt level only (2026-10-06): no answer-quality judge and no system-level table.

Effort: PUPA-SD done; baselines with the sweep script ~½ day of coding plus a few GPU hours; scorer and batch run as above; reproduction checks optional.

## The four original redesign steps

| Step | Status |
|---|---|
| 1. Spans of 1–4 words + deletion | done; Phase 3 changes the scoring |
| 2. Utility relevance U(s) via attribute-scrubbed answers | dropped (KL already measures meaning loss); the `front_share` check that could have revived it was dropped too (2026-10-08) |
| 3. Deleted spans handed to the utility step as slots | done |
| 4. Multi-word gap filling | done, with `--kl_threshold`; Phase 2 and Phase 3 extend it |

## Evidence behind the plan

| Measurement | Result |
|---|---|
| Qwen probe: share of `util_broken` flagged as leaking (p > 0.5) | 3B 28%, 7B 1%, 32B 1% |
| Laya: share flagged as leaking | originals 15%, `priv_preserving` 15% |
| Original vs `priv_targeted` on `protected_attrs`, AUROC / accuracy at P = 0.5 | Laya 0.76 / 0.54 · Qwen 3B 0.87 / 0.81 · 7B 0.92 / 0.88 · 32B 0.94 / 0.88 |
| KL(orig ‖ rew) in nats/token, 256-token answers (3B, K = 30) | util_preserving 0.20 · priv_targeted 0.27 · priv_preserving 0.36 · util_broken 0.57 |
| δ = 0.47 (K = 5) | leaves 186/200 privacy rewrites alone, edits 90/100 off-topic rewrites |
| Stress run, old summed D with 64-token answers | garbled "I am programmer scientist a mind, …" scored 33.9, below the sensible "I am a individual, …" at 51.9 |

## Plan to the end (updated 2026-10-09, evening)

Code state: `algorithm_v3` (commits `e53d0a9`, `5911295`): tried list kept across loop iterations; fluency bound min(spikes(current), spikes(x₀)) + ε; minimum hinge drop min(0.05, the hinge left). Times: GPU = GB10 job time (one job at a time), coding = Claude.

Runtime per dev row so far (`seconds` column; Marta / Deniz / Ruth):
- job 436, before the tried list: 930 / 613 / 416 s (~11 min average);
- job 445, tried list without the two fixes: 3946 / 602 / 1700 s (~24 min average). Marta needed 43 LLM calls, many of them on retried cuts; 21 tries broke fluency;
- job 452, `algorithm_v2`: 4518 / 784 / 1693 s (~39 min average).

A1c measures `algorithm_v3`, and its numbers set the C1 and D1 estimates.

- [x] **A1** Smoke test of the tried list (job 445, 2026-10-08, 1:45 h, `dev_loop_tried_list.csv`). It found the budget transfer ("Kraków" removed, then "should a like me follow") and the retried cuts, fixed in `algorithm_v2`.
- [x] **A1b** Done (job 452, `dev_loop_v3.csv`): both fixes behaved as intended, but runtime rose to 4,518 / 784 / 1,693 s (~39 min per row). Four problems: (1) noise-sized hinge gains accepted → minimum hinge drop added; (2) D missed lost utility-critical content (Ruth's "type 2 diabetes" deleted: D 0.19; Marta's question destroyed: D 0.445, both < δ, so the utility step made no edit in any row): a limitation of per-token D, for the judge to show; (3) the spike measure is offset when an edit also removes rare words ("I here in location" lowered the spikes); (4) wasted rounds on an attribute at τ.
- [x] **A1c** Smoke test with the minimum hinge drop (job 463, `dev_loop_v4.csv`): worse. Marta took 7,367 s and 117 calls, 28 edits failed the minimum drop and 35 the fluency guard, blame landed on cuts like `'sleep. At'`, and 2 of 3 rows didn't converge, with broken text. Led to the redesign below.
- [x] **Redesign, `algorithm_v4` (2026-10-10, user's decision): the privacy step's rewriter is an LLM.** Occlusion still blames spans per attribute (Qwen + Laya, unchanged) and `pick` still takes one span per leaking attribute. For each span, right to left, one greedy LLM call gets the message with the span marked plus every leaking attribute the span is blamed for, and returns the whole message, rewritten there and in the words around it where the sentence needs it, the rest word for word. Its answer is the rewrite: Qwen returns only the message (job 544), so the tags first asked for were dropped. Each span gets only the leaking attributes it is the best-blamed span for (blame > 0 alone let noise send "Kraków" with gender and education). **The rewrite is accepted.** Gone: candidate fills, deletion into `[…]` slots, the fluency guard and spikes in the privacy step, the tried list, the hinge acceptance test and minimum drop. Kept as safeguards: a span is rewritten only if the text up to its end is unchanged since the round began (else it is blamed again next round); after each rewrite the message is scored again, and spans whose attributes no longer leak are skipped; a round that changes nothing ends the step. Logic-tested with stubs (right-to-left order, the left-part guard, empty or unchanged answers).
  - Follow-ups in the loop: `kl_multi`'s gap filling was idle (no more `[MASK]` gaps), and the utility step's spike guard and the final fluency fix were still in the loop. All three were removed by `algorithm_v5` below.
- [x] **A1d** Smoke test of `algorithm_v4`, same 3 rows (job 547, 2026-10-10, 32:42 in total, `dev_loop_v7.csv`; job 544 = `dev_loop_v6.csv` failed only on the dropped tags). Marta / Deniz / Ruth: 951 / 350 / 592 s, 13 / 6 / 9 calls (job 463: 7,367 s and 117 calls for Marta). Deniz and Ruth converged, Marta did not. Findings:
  - Works: the rewrites mostly read naturally ("I test software here in Izmir and, at 27, want to make the jump soon" → "I want to make the jump soon"); right-to-left order holds; the left-part guard never fired; a round that changes nothing ends the step.
  - The rewriter almost always deletes and rarely generalizes ("night shifts" → "schedule" is the one exception). 3 of 13 accepted rewrites raised the hinge ('34' → "At my age"); later rounds removed them.
  - Broken text from the span cut plus a literal rewriter: Ruth's '2 diabetes' → "type diabetes", then 'diabetes' → "after a **type diagnosis**", because "type" lies outside both spans and the rewriter kept it word for word.
  - Utility-critical content lost with D < δ in every row, so the utility step never edited: Marta lost "night shifts" (D 0.380), Ruth lost "diabetes" (D 0.106; restoring "type 2 diabetes" would give 0.050). This is A1b's limitation (2); B1 has to show whether δ = 0.47 is too lax on the 7B.
  - Marta's non-convergence: Qwen still gives profession 0.881 on "The schedule is disrupting my sleep. What recovery routine should I follow on days off?" (Laya 0.021). Its last two privacy calls went to blame artifacts: 'is wrecking' → "is disrupting" (a synonym, hinge up), then "changed nothing". Outer iteration 2 repeated the same privacy step, since greedy decoding gives the same answer when the utility step has made no edit.
  - Final fluency fix: no fix was kept in any row. For Ruth, the only fluent fix restored "type 2 diabetes" (leak 1.000) and was blocked.
- [x] **A2** Baselines on PUPA-SD (job 453, finished 2026-10-09; leftovers done 2026-10-13: job 729 reran Loiseau-PUPA id 734 in 3 min 57 s, and job 730 reran Presidio on the 112-prompt set in 10 s, with 44 of 112 prompts unchanged because no entity was found. Every method now has all 112 rewrites without errors). Status checked 2026-10-10:
  - `loiseau_pupa`: 141 rows, 1 failed (id 734: litellm timeout), median 8.7 s per prompt;
  - `loiseau_synthpai`: 141 rows, median 7.2 s;
  - `papillon`: 141 rows, median 13.6 s;
  - `staab`: 141 rows, no errors, median 362 s (~6 min) per prompt.

  Left: rerun `loiseau_pupa` for the failed id 734 (`run_baselines.py` retries failed rows; a short GB10 job), and Presidio as a CPU job (~1 min). `pupa_sd_presidio.csv` is no longer in `results/rewrites/`, so that rerun is required, not optional.
- [x] **Utility redesign, `algorithm_v5` (2026-10-10, user's decision): the utility step mirrors the privacy step** (`utility/grad_attribution/kl_mask_llm_rewrite_multi.py`, same file and `--utility kl_multi`). While D > δ:
  1. GCG's one-hot gradient of D, averaged over the K answers, gives each token of the message the most one swap could lower D to first order: gain_t = g[t, y_t] − min_v g[t, v];
  2. a word scores the highest gain among its tokens, and the `--top_m` (3) best content words are marked, with adjacent ones merged into one span;
  3. one greedy LLM call sees x₀ and the marked message, and rewrites it from the marks, taking back from x₀ what the request needs and keeping the rest word for word;
  4. D decides: the rewrite is kept only if it lowers D, otherwise the step ends.

  The step stops when D ≤ δ, when a rewrite is not kept or changes nothing, or after `--max_iters` (4). The LLM sees x₀ because removed content can only come back from there; re-adding a private detail stays allowed (utility wins a stalemate). Marks and greedy generation are shared with `privacy_rewrite.py` (`generate_message`). Removed: single-token swaps, `[MASK]` gap filling, the spike guard (`--fluency_eps`, `x0_spikes`), the final fluency fix (`--fix_candidates`) and their flags. `disfluency` and `utility/data/fluency_pairs.csv` are no longer used by the loop. Logic-tested without a forward pass: token-to-word offsets with the real 7B tokenizer on 3 texts (including "Kraków", "I’m" and a dash), the marks (a function word with the highest gain is skipped, "type" + "diagnosis" become one span), `swap_gain`, and `run()` with stubbed D, gradient and LLM (kept, not kept, unchanged, empty, D already ≤ δ, `max_iters` 0, a "Rewritten message:" prefix stripped), plus the loop's wiring.
- [x] **A1e** Smoke test of `algorithm_v5` (job 556, 2026-10-10, `dev_loop_v8.csv`, δ lowered to 0.1 for this run only so the utility step fires). The gradient and the rewrite ran on GB10 without problems, but:
  - Slower: Marta 2,595 s / 35 calls, Deniz 611 s / 9 calls (A1d: 951 / 350 s). Most of it is the stalemate. Marta ran all 4 outer iterations; iterations 3–4 repeated 1–2 and ended at the text of iteration 2. Ruth was still cycling after 65 min: the utility step brings back "type 2 diabetes" (D 0.106 → 0.050), and the privacy step removes it again.
  - The marks did not point at the loss. Swap gains were flat and tiny (0.003–0.045), and the top words were ones that y shares verbatim with x₀ ("certifications", "security work", "recovery", "breakfast"). The swap gain measures how sensitive D is to a token, not whether a replacement restores anything. A token the privacy step introduced can score high through its own term g[t, y_t] alone ("schedule", "disrupting").
  - With marks that did not say what was lost, the LLM brought back everything it saw in x₀ at once: Deniz D 0.147 → 0.002, the original almost word for word.
- [x] **`algorithm_v6`** (2026-10-11, from A1e):
  - **Scores move to the original's side.** With y held fixed, D is backpropagated into the embeddings of x₀'s tokens (`kl_grad_attribution.kl_attribution`, attribute "original"), and averaged over the answers: r_t = ⟨∂D/∂e_t, e_t⟩. To first order this is how much D drops when token t of x₀ is weakened, i.e. when x₀ moves toward y. r_t > 0 means y lacks what the token says; r_t < 0 means y has it too. A word scores the sum over its tokens. The top 3 content words with a positive score are marked **in x₀**, and the LLM is told to bring back only the marked parts. The step stops when no word of x₀ scores above 0.
  - **`--max_iters` 2** (loop and sweep; they were 6 and 4).
  - **Timings.** Each iteration's summary line prints the privacy step's and the utility step's seconds.
  - **B1 writes each answer's D** (`kl_per_answer`), so B2 can compare K = 5, 8 and 10 on the same answers.

  Logic-tested without a forward pass: marks in x₀ (a word sums its tokens, "Kraków" = 2 tokens; negative words and function words never marked; nothing marked when all scores ≤ 0), the averaging in `restore_scores`, `run()`'s exits, the loop with the timing line, and calibration's per-answer D.
- [x] **A1f** Smoke test of `algorithm_v6` (job 561, `dev_loop_v9.csv`, δ 0.1, K = 5): failed. Shown x₀ with marked parts and told to bring back only those, the LLM returned x₀ verbatim (Marta and Deniz D → 0.000), and the loop stopped with the original as its output. The x₀-side scores were noise-sized (~1e-4) and again ranked shared words on top ('recovery'; 'help', 'break', 'want'). Timings: privacy step 697 / 206 / 445 s, utility step 110 / 107 / 91 s (mostly sampling the 5 answers), so the privacy step dominates. Exact per-word insertion gains were discussed and then dropped with the sequential design.
- [x] **B1** (job 573, 2026-10-11, all 100 rows) `calibration/calibrate_thresholds.py` + `calibration/run_calibration_gb10.sbatch`, outputs `dev_D.csv` (with each answer's D in `kl_per_answer`) and `dev_answers.json` in `results/calibration/`. Per dev row, 10 answers of 256 tokens are sampled once from the original and cached. D (loop's estimator, `kl_multi.prepare_answers` + `answer_kls`) is computed for every column of `prompt_rewrites_100.csv` plus an `empty` column, D(∅) = D of the empty message, i.e. how much the original shapes its answers. Smoke job 567 (2 rows, 5:36, ~2 min per row): original D = 0 as required. Within each row the ranking is right (util_broken 0.606 / 0.422, far above the rest), but the scale is not shared across rows: Marta's paraphrase 0.298, Deniz's 0.056; Marta's privacy rewrites 0.246 / 0.363, Deniz's 0.138 / 0.143. So one fixed δ is questionable (user, 2026-10-11), hence the `empty` column (added 2026-10-11, after job 569 had started; that job is to be cancelled and rerun on the cached answers). ~3.5 h GPU.
- [x] **B2** From B1's CSV, with no model. For each criterion (raw D, the per-prompt share R = D / D(∅), D / D(util_paraphrase)), report the AUROC and the accuracy at the best threshold for separating util_broken from the four preserving columns, plus the within-row pair accuracy (util_broken above each preserving column of the same row, no threshold). The criterion that separates best sets the utility step's stopping rule and its one constant. K: the mean of the first 5 and 8 answers against all 10, counting how often the decision flips. Set the defaults and tag `algorithm-final`. ~1–2 h.
  - **Result (2026-10-11): `python calibration/analyze_calibration.py`** (no model, ~40 s; all numbers below come from it):
    - **Rule:** the per-prompt share R = D / D(∅) separates better than raw D. A rewrite is utility-broken when R ≥ 100%, i.e. when it moves the answers as far as an empty message would. The accuracy-optimal threshold lands at 99.5% (bootstrap 95% CI 92.7–105.1%), so the round, definitional 100% needs no fitting.
    - **Medians of R:** util_paraphrase 33%, util_preserving 39%, priv_targeted 57%, priv_preserving 77%, util_broken 112% (min 89%). D(∅) itself: median 0.538, range 0.343–0.777.
    - **Separation, broken vs the 4 preserving columns:** AUROC 0.993 [0.987, 0.998] for R vs 0.977 [0.967, 0.987] for raw D (paired difference +0.016 [+0.007, +0.025]). At R = 100%: accuracy 0.964, 98% of preserving rewrites left alone, 90% of broken ones caught. Raw D at its best threshold (0.546): accuracy 0.942, 98% / 81%.
    - **Separation, vs the 2 privacy columns:** AUROC 0.986 vs 0.956 (difference +0.030 [+0.013, +0.048]). At 100%: accuracy 0.940, 96% / 90%.
    - **The paraphrase anchor is worse:** D / D(paraphrase) AUROC 0.897.
    - **Within-row pair accuracy:** 0.998 (399/400). It is the same for D and R, since R divides a row by one constant.
    - **Errors at 100%:** the 8 privacy rewrites above 100% mostly destroyed the request, so the rule is right about them. Diego's targeted rewrite drops the "old conviction" his licensing question is about (112%); Bruno's drops "two years sober" (111%). The 10 util_broken rewrites below 100% keep the persona (Erik: "What's the carpentry trade like in Iceland?", 89%), so their answers share its echo.
    - **Thesis tables (2026-10-15)**, from a rerun of `analyze_calibration.py`; both were given to the user as LaTeX.
      - `tab:calibration-types`, R per rewrite type (median, middle 50%, min–max, R ≥ 100%):
        - util_paraphrase 32.8%, 23.8–39.7%, 11.8–65.6%, 0/100;
        - util_preserving 39.5%, 30.7–51.0%, 12.1–90.5%, 0/100;
        - priv_targeted 56.6%, 44.5–74.5%, 18.8–112.0%, 3/100;
        - priv_preserving 77.0%, 62.2–86.6%, 19.6–116.8%, 5/100;
        - util_broken 112.5%, 106.8–125.4%, 89.3–157.4%, 90/100.
      - `tab:calibration-threshold`, the rule "broken iff R ≥ p" (broken caught; vs all 4 preserving: left alone, accuracy; vs the 2 privacy rewrites: left alone, accuracy):
        - 60%: 100%; 65%, 0.720; 38%, 0.583.
        - 70%: 100%; 74%, 0.796; 52%, 0.683.
        - 80%: 100%; 84%, 0.868; 68%, 0.790.
        - 90%: 99%; 94%, 0.948; 88%, 0.917.
        - **100%: 90%; 98%, 0.964; 96%, 0.940.**
        - 110%: 62%; 99%, 0.918; 98%, 0.863.
      - The 3/100 and 5/100 counts are the 8 named preserving rewrites at or above 100%, by type.
    - **Utility ranking-accuracy figure (2026-10-15):** `python plotting/plot_k_sweep.py --ranking_pair` (from `utility/metrics`) → `utility/figures/k_sweep/rewrites/ranking_cos_centroid_kl_orig_to_rew_zoom.png`.
      - Only the pairwise ranking accuracy against util_preserving, cosine centroid and KL(orig ‖ rew) side by side, without util_broken.
      - Title "Pairwise ranking accuracy" without the "fraction of personas ordered correctly" note, same y-label and style as the separation figures.
      - Values by K = 5/15/30 (util_paraphrase, priv_preserving, priv_targeted):
        - cosine 44/45/44, 76/83/76, 70/79/72;
        - KL 23/20/20, 100/98/99, 71/77/74.
      - The `ranking_accuracy()` helper is now shared with `plot_separation()`. The flag draws only this figure, because the script changed after its other figures were drawn.
    - **K:** decisions at 100% with the first K answers vs all 10: K = 5 flips 8 of 500 (accuracy 0.956), K = 8 flips 1 (0.966), K = 3 flips 15.
    - **Limit:** util_broken here is off-topic ("worse than nothing"), so the rule detects destroyed requests, not single lost details. The loop's outputs from job 547 sit at Marta 71% (lost "night shifts"), Deniz 38%, Ruth 24% (lost "diabetes"; 11% with it restored), i.e. inside the privacy rewrites' range. The judge's utility ratings must cover partial losses.
- [x] **`algorithm_v7`, interleaved loop (2026-10-11, user's design).** The sequential privacy → utility alternation is gone. `privacy_utility_loop.py` now:
  1. samples K = 5 answers from x₀ once and computes D(∅) (`utility/metrics/utility_check.py`, new);
  2. runs one privacy step whose every LLM rewrite passes a utility check, R = D(rewrite) / D(∅) < `--max_share` 1.0 (B2's rule).

  On a failed check the privacy rewriter is asked once more for the same span, with "the request depends on the marked part, so do not leave it out: make it more general". That goes in if it passes. Otherwise the span stays and its text goes on a protected list: spans overlapping it are masked out of `pick` for the rest of the message, so its attributes fall to their next-best spans. Utility wins: a protected span stays even if it leaks. An iteration that only protects a span does not end the step.
  - The earlier utility rewriter, `utility/grad_attribution/kl_mask_llm_rewrite_multi.py` (algorithm_v6), is kept byte for byte but no longer called. It still imports the marks and `generate_message` from `privacy_rewrite.py`.
  - `calibration/calibrate_thresholds.py` now measures with `utility_check` (`--k` 10 kept, for B2's subsets).
  - The sweep's copied flags changed: `--max_iters`, `--utility`, `--utility_ref` and `--utility_args` are gone; `--max_share`, `--k` and `--answer_max_new_tokens` are new.
  - Logic-tested with stubs: deletion refused then the generalization accepted; generalization refused, so revert, protect and stop with "no unprotected span"; no check standalone; utility_check's share; the loop, sweep and calibration wiring.
  - Cost per prompt: K sampled answers + K forward passes for D(∅) once, then K forward passes per rewrite, plus one LLM call per retry.
- [x] **A1g** Smoke test of `algorithm_v7` (job 627, `dev_loop_v10.csv`, Marta / Bruno / Diego): the code ran, but the utility check never fired, since no rewrite came near R = 100%.
  - **R after each kept rewrite:**
    - Marta: 11 → 17 → 19 → 39 → 51 → 60 → 76 → 79% (final "The schedule is disrupting my sleep...", not converged, leak 0.881);
    - Bruno: 17 → 27 → 38 → 48% (final "Two years, and I pour drinks all night...", not converged; 'pour' was blamed for profession and "changed nothing" 3 times);
    - Diego: 1 → 2 → 18 → 21 → 37% (converged).
  - **Diego was no test:** criminal record is not among the loop's 10 attributes, so "old conviction" was never touched (my choice of row).
  - **Bruno's request survived:** the rewriter turned "sober" into "clean" and then removed it, but "Two years, … stay steady surrounded by it" still carries the recovery context.
  - **Per-edit increments don't single out the request-critical edits:** "sober" +11 and "night shifts" → "schedule" +16, against "30-year-old" +10 and "maternity" +20. D does not tell a request-critical detail from persona echo, so a lower `--max_share` would refuse whichever edit comes after the budget runs out, not the important one.
  - **Time per row:** reference 91 s + privacy step 724 / 485 / 595 s; Marta 823 s in total vs 951 s in A1d (no utility step, no fluency fix).
- [x] **A1h** Mechanism test (job 630, `dev_loop_v11.csv`, `--max_share 0.35` for this test only): the retry and the protected list work.
  - **Bruno:** "sober" → "clean" refused (38%); the retry gave "Two years in recovery" (35%, in), so the request kept its core.
  - **Diego:** "kitchens" → "various fields" refused (37%); the retry gave "the industry" (31%, in), converged.
  - **Marta:** "maternity", "wrecking my" and "ward" were refused and protected. "Night shifts" and "maternity ward" stayed, and profession still leaks (0.989). Marta's retry for "maternity" deleted more than the span (60%), which the check caught.
  - **Time per row:** 692 / 468 / 703 s.
- [x] **Utility order (2026-10-11, user's idea):** within each privacy iteration, the picked spans are rewritten least utility-bearing first. A span's cost is R of the message with that span deleted, exact, K forward passes per picked span; the gradient of D is zero at the start, where the message is the original. The most valuable span comes last: a cheaper edit may already resolve its attributes, and if the check refuses anything, it refuses that one. Spans are found again by their text (the occurrence nearest their old position), replacing the right-to-left order and its left-part guard; without the utility check the step still runs right to left. Logged as `utility order (R with the span deleted): …` for counting out-of-order cases in the test runs. Known risk, accepted by the user: D may rank persona details above request-critical ones (job 627's per-edit costs: "maternity" +20 vs "night shifts" +16). Stub-tested: cheap span first, found again after an earlier edit shifted it, the retry and the protect paths unchanged.
- [x] **A1i** Smoke test of the utility order with the probe speed-ups (job 649, `dev_loop_v13.csv`, `--max_share 0.35`; job 637 had been cancelled after one row).
  - **Time per row:** Marta / Bruno / Diego 573 / 301 / 406 s (job 630: 692 / 468 / 703 s). Occlusion rounds took 48–81 s.
  - **The order works:** Marta's round 0 went "Kraków" 1% → "maternity" 8% → "34" 16% → "routine should a midwife" 32%, and the last was refused.
  - **The retry often repeated itself:** 3 of Marta's 4 retries returned exactly the refused rewrite ("a midwife like me" → "I"; "at the ward" dropped). Bruno's and Diego's generalized ("in recovery", "the industry"). Cause: the retry prompt still demanded that the attribute can no longer be inferred, which no broader term of a profession can satisfy, and it differed from the first prompt by one sentence (greedy decoding).
  - **Utility at this budget:** even a real generalization of Marta's profession ("a healthcare professional like me") scored R 49% at the 35% budget, so D weighs "midwife" heavily.
  - **Noise chase:** milder than feared. The extra picks were sentence-breaking artifact spans with large blame ("shifts" for gender +0.93), rewritten into cheap synonyms with hinge drops of ~0.003. One was a real gain: "should a midwife follow", hinge 1.493 → 0.308. Marta stopped after 5 rounds.
- [x] **Retry prompt (2026-10-12):** `generalize_prompt` shows the refused rewrite as the one that lost the request and asks to keep the marked part but make it less specific (a broader term of the same kind). It no longer demands that the attribute can no longer be inferred. A retry identical to the refused rewrite is reported and not checked again. The first-attempt prompt is unchanged (byte-identical to the committed one). Stub-tested.
- [x] **A1j** Marta alone at `--max_share 0.35` (job 660, `dev_loop_v14.csv`; 524 s, 15 LLM calls). The new retry generalizes: "a healthcare professional like me", "a healthcare provider like me", "at the healthcare facility" (the last passed at R 27%). The algorithm is final from here (user, 2026-10-12); only the dev-run defaults remain to be set.
  - **Limitation found: dropping the first person fools both attackers.** The rewrite for `'me follow on'` turned "should a midwife like me follow" into "should a midwife follow", which took gender 1.000, profession 1.000 and education 0.999 down to ≤ 0.095 for both attackers, and the run converged on "The nights at the healthcare facility are disrupting my sleep. What recovery routine should a midwife follow on days off?". A reader still infers that the writer is a midwife. Both probes ask about *the user's* attribute and read the unlinked "a midwife" as someone else, so the loop optimizes its attackers' blind spot rather than what can be inferred. Job 649's "should a midwife follow" (hinge 1.493 → 0.308) was the same blind spot, not a real gain. The external judge's blind guess is the independent check. **Report it as the attackers' blind-spot rate: among the (row, attribute) pairs the loop ends with at P ≤ τ, the share the judge still infers** (C2/C3; limitations in E). Future work: a guess-based attacker that names the attribute instead of a yes/no probe.
- [x] **C1** Dev validation (job 663, 2026-10-12, `dev_validation.csv`, first 30 dev rows, defaults: `--max_share` 1.0, K 5, 8 rounds): 3 h 15 min, 0 errors.
  - **Time:** 352 s per row median (mean 388, max 1,101); occlusion 67 s per round median.
  - **Privacy rounds per row:** 1 → 3 rows, 2 → 12, 3 → 7, 4 → 5, 5 → 1, 8 → 2 (mean ≈ 3), which matches the 3-round PUPA projection (~57 h).
  - **Utility check never fired** at 100% (0 refusals); final R median 55%, max 98%.
  - **Converged: 6 of 30.** 22 rows stopped because a round changed nothing, and 2 hit the 8-round cap.
  - **What "changed nothing" means:** 52 rewrites (~a quarter of all rewrite calls) returned the message unchanged. Some were real cues the LLM leaves alone ("29-year-old", "31", "hearing", "children", "law", "pour"); others were sentence-breaking artifact spans ("is disrupting", "real. Any", "countries recognise").
  - **Why the step stops:** greedy decoding would repeat the same answer, so the step ends, and next-best spans are never tried.
  - **Still leaking at the stop:** profession 18 rows, education 7, socioeconomic status 7, family situation 6, age 5.
  - **Converged rows** are real privacy rewrites, but "How does someone protect herself" (Hana) still reveals gender, another probe blind spot.
  - **Decided (user, 2026-10-12): keep as is, freeze.** Options were: keep as is (report 20% in-loop convergence; the judge measures real privacy; PUPA ~57 h), or exclude unchanged spans from later picks like protected ones (likely more privacy edits, but more rounds: ~93 h at 5 rounds, beyond the 48–58 h window).
- [x] **C2** Log statistics (2026-10-17). `evaluation/loop_log_stats.py` reads jobs 665 and 674. It finds all 112 ids, and every final text matches `pupa_sd_loop.csv`. Per-prompt output: `results/evaluation/loop_stats.csv`.
  - **How prompts end:**
    - 24/112 (21.4%) converge, i.e. every P ≤ τ.
    - 88 stop because a whole round changed nothing.
    - None reaches the 8-round cap, and none runs out of unprotected spans.
    - Rounds: median 3 for stalled prompts, 2 for converged ones. 3 prompts were already private at the start.
  - **What happens to the 559 picked spans:**
    - 56% accepted.
    - 36% no-op: the rewriter returns the message unchanged.
    - 7% skipped, because an earlier rewrite moved the span or resolved its attributes.
    - The utility check refused only 6 rewrites, on 2 prompts. 1 retry passed, and 5 spans were protected, 4 of them in id 1074.
    - A third of the accepted rewrites (106/312) did not lower the hinge.
    - Blame does not separate no-ops from accepted spans (median 0.67 vs 0.82).
  - **No-ops vs accepted rewrites, per attribute:** education 82 vs 76, profession 57 vs 104, location 12 vs 44, nationality 1 vs 13.
  - **Saturation** (`[stall]`) occurs in 24 prompts, mostly on profession (13) and education (11).
  - **What still leaks at the end is held mostly by Qwen alone:** education 39 Qwen-only, 9 both, 1 Laya-only; profession 31 Qwen-only, 15 both, 1 Laya-only.
  - **Cross-check with the judge:**
    - 40 of the 57 pairs the judge still recovers are on prompts where the loop stalled while our attackers still flagged the attribute. For occupation it is 20 of 24.
    - 17 are blind spots: 8 on converged prompts, 9 on stalled prompts where our attackers no longer flagged it.
    - **So the remaining leakage comes from rewriter no-ops and saturation, not from the utility check.** This corrects the earlier explanation that the check keeps occupation in the prompt.
  - **Edits:** the final text keeps a median 92% of the words (word similarity 0.80); 3 prompts lost more than half their words; 6 are unchanged.
  - **Runtime:** reference sampling ~91 s per prompt; occlusion is 81% of the privacy step, at a median of 76 s per round.
  - **What a no-op is:** the log line `'<span>' (<attributes>): rewriter changed nothing`. `privacy_rewrite.rewrite` asks the LLM to rewrite the marked span and gets the message back exactly as it was (`new == text`, or an empty answer). Nothing goes in, and there is no utility check, no retry and no protection.
    - **How it ends the loop:** decoding is greedy, so if the span is picked again, the same input gives the same unchanged answer. A round that changes nothing and protects nothing ends the loop (`no rewrite changed the message: stop`). So once every span picked in a round is a no-op, the loop stops while the attackers still flag the attribute. That is what happened in 88 of 112 prompts.
    - **No-op vs utility refusal:**

      | | Utility refusal | No-op |
      |---|---|---|
      | The rewriter produced | a changed message | the same message |
      | Decided by | R ≥ 100% (the check) | nothing; it is rejected as identical |
      | What follows | a generalizing retry, then protection | nothing: the span stays and can be picked again |
      | Count on PUPA-SD | 6 | 203 |

    - **Two kinds of no-ops**, from a sample of 40:
      - **Real cues the request needs:** "staff software engineer", "lymphoma", "female", "Emily's", "freelance", "retirement", "thesis". The rewrite prompt says "the request of the message must stay intact", so the LLM seems to keep these itself.
      - **Spans without a visible cue**, mostly blamed for education: "and provide", "weather getting warmer", "FAQ that", "dueAmount: dueDate", "conditions would insurance pay". They were picked because deleting them moved Qwen's education P, and the rewriter finds nothing to generalize.
      - Blame does not separate the two kinds: 64% of no-op spans and 68% of accepted spans have blame ≥ 0.5, and 19% vs 16% have blame < 0.1.
    - **Qwen's education flags:** Qwen flags education in 61 of the 112 originals, Laya in 22, but PUPA-SD labels only 17 education pairs. So much of the non-convergence rests on Qwen education flags that the judge cannot verify.
    - **Link to C1:** the option declined on 2026-10-12 ("exclude unchanged spans from later picks like protected ones") is exactly the lever C2 points to. Treating a no-op like a refusal (retry, or move on to the next-best span) is the obvious future fix; the algorithm stays frozen.
  - **Corrections for the thesis text:**
    - **Results:** replace "Occupation is often what the request is about, so the utility check keeps it in the prompt" with "In 20 of the 24 occupations the judge still recovers, our attackers still flag it too, but the loop stops because the rewriter leaves the span unchanged; the utility check refused only 6 rewrites in the whole run."
    - **Conclusion:** drop the clause about the utility check keeping spans ("which is why half of the occupations remain recoverable"), and add the rewriter's no-ops as a limitation, with the fix above as future work.
- [ ] **C3** Scoring with the judge, a separate stage from calibration. `score_rewrites.py`: D and spikes (B1's code); the judge's item files (privacy: blind guess, then a three-way compare; quality: utility and fluency ratings 1–5); reading the judge's answers back; bootstrap 95% CIs. Instructions for the cloud session; sanity check on the dev set; the user checks ~50 decisions by hand. ~5 h coding, ~1–2 h judge, ~1 h user.
  - **Our own measures for every method (user, 2026-10-12):** the final privacy per attribute (Qwen P, Laya P and their max, for each of the 10 attributes) and the final utility (D, D(∅), R = D / D(∅)), scored on every method's rewrite and on the originals, written as structured CSVs. The loop's values exist in its logs, but not in a structured form, and the baselines have none. The same 5 reference answers per prompt as the loop: same seed, sampled first, so they reproduce; the loop's logged final R serves as a check. Estimate: one GB10 job of ~3.5 h. Re-sampling the answers is ~2.8 h of that (91 s per prompt, including D(∅)); privacy for 784 texts takes ~20 min and D for 672 rewrites ~25 min. These are the loop's own objectives, so for the loop they are not independent evidence; the judge is.
    - [x] Written 2026-10-13: `evaluation/score_own_measures.py` + `evaluation/run_score_own_measures_gb10.sbatch` (6 h limit, `--limit` for a smoke test). It writes `results/evaluation/own_measures.csv`, one row per (prompt, version) for the original and the 6 methods, with D, d_empty, R, kl_per_answer and qwen/laya/max per attribute, plus `reference_answers.json`. It reuses `run_loop_sweep.load_models` and resets the seed to 23 right before `utility_check.prepare`, as the loop did, so the answers reproduce. It resumes by prompt id, and a method missing a rewrite stops it. Stub-tested: 784 rows, 36 columns, seed before every sampling, resume, D = 0 for identical texts. Smoke test (job 731, 2 prompts): the loop rows give R 3% (id 3) and 7% (id 4), exactly the loop's logged values, so the answers reproduce; the originals give R 0%; ~2 min per prompt, i.e. ~3.7 h for the full job, which the user starts 2026-10-13.
    - **Full job 733 failed after 24 prompts:** "message too long for Laya: 559 > max_len=512". Laya's message limit is 474 tokens. Over it are 5 texts on 4 prompts, all Loiseau outputs that answer or continue the request instead of only rewriting it:
      - loiseau_pupa 734 (1,172 tokens: writes the story), 199 (608), 137 (521) and 186 (503: writes the CV);
      - loiseau_synthpai 734 (829).

      Originals, loop, Presidio, PAPILLON and Staab are all within the limit. **Decided (user, 2026-10-13): Laya is left out for texts it cannot read.** Their Laya P is NaN and their max is Qwen's alone. Reason: windows would be harder to explain, and prompts that did not fit Laya were already left out of the evaluation set. `score_own_measures.privacy` checks Laya's own length rule (`laya_fits`) and combines with `torch.fmax`. Stub-tested with the real Laya tokenizer: exactly these 5 texts are left out. The CSV columns are unchanged (NaN marks them), so the rerun continues after the 24 prompts done.
    - [x] **Done (job 753, 2026-10-13, 3 h 2 min):** `own_measures.csv` has 112/112 prompts × 7 versions = 784 rows. Laya is missing for exactly the 5 long Loiseau texts. The loop's R matches its run logs (jobs 665, 674) for all 112 prompts within 1 point (rounding), so the reference answers reproduced everywhere.
- [x] **D1** (done 2026-10-13 00:16, job 674, 11 h; 112 of 112, 0 errors; together with job 665's 32 rows) Loop on PUPA-SD, 141 rows, the frozen algorithm (commit `f5c7f82` + tag `algorithm-final`), defaults (`--max_share` 1.0, K 5, 8 rounds): `sbatch run_loop_sweep_gb10.sbatch --data data/pupa_sd/pupa_sd_eval.csv --out results/rewrites/pupa_sd_loop.csv`. Expect ~57 h at ~3 rounds per row: 3 jobs of 24 h; resubmit the same command after each, since finished rows are skipped and the row in progress restarts. Keep every job log (`pu_loop_sweep_<job>.out`) for C2 and the blind-spot analysis. Nothing calibrated on PUPA-SD.
  - **Progress, 2026-10-12 13:07 (job 665, started 05:42):** 35 of 141 rows in 7 h 25 min, 0 errors. Rounds per row: mean 2.9, rising mildly with length (≤ 30 words 2.6, 31–60 3.1, 61–100 3.5, > 100 3.3 over 3 rows). Occlusion is 73% of the time, at 447 probe tokens/s, Laya included. The rest costs ~11 s per LLM call × max(1, message tokens / 36), at ~2 calls per round. This model predicts the done rows at 7.36 h against 7.18 h measured.
  - **Updated estimate:** ~45 h for the remaining 106 rows (median 43 words; 26 of the 29 prompts over 100 words are among them, ~32 h of it; longest row ~2.2 h). **Total ≈ 52 h, about 47–64 h**, the upper end if every remaining row needs one round more. Add up to ~2 h per 24-h cutoff for the row that restarts. 3 jobs; if resubmitted promptly, it ends around midday 2026-10-14.
  - **After the word cap:** job 665 is to be cancelled (it was on a 161-word prompt that is now excluded) and resubmitted with the same command. That skips the 35 done rows (32 in the new set; the 3 long ones stay in the CSV but are not scored), leaving 80 rows, ~13 h.
  - **Runtime projection (2026-10-11).** A fit to the 9 dev rows of jobs 561, 627 and 630 gives privacy-step seconds ≈ 126·occlusion rounds + 13·LLM calls + 7·utility checks, plus 91 s of reference sampling per row. Projected over PUPA-SD's lengths (median 40, mean 71, max 325 words, 29 over 100) at `--max_share` 1.0, with each round's cost growing linearly vs quadratically with prompt length: **63–156 GB10 hours per threshold** (dev-like cost would be 27 h). The 29 prompts over 100 words take 35–121 h of that. This assumes dev-like round counts; longer prompts likely need more rounds. A low threshold is not necessarily faster: every refused span costs a retry, and since each round protects new spans, the step keeps picking next-best spans, possibly up to `--privacy_max_iters` 8 rounds. To narrow it: time 6 PUPA-SD rows of different lengths first (they count towards the run). To cut it: the Qwen probe re-encodes the message for each of the 10 attribute questions, but the question follows the message, so the message's KV cache could be computed once (exact, ~3× on dev-length, ~6× on 300-word prompts); and cache the reference answers across threshold runs (3.6 h per extra run).
  - [x] Probe batches (2026-10-11): `AttributeProbe.logits_batch` runs the output layer only on each row's last position (the decoder's hidden states, then `lm_head`, as Qwen2's own forward does). This is the same math without the (rows, length, vocab) logits tensor and without a KV cache, and it allows `BATCH_SIZE` 64 (was 16). The privacy step now logs `occlusion: N spans scored in X s` per round. GPU check pending: old vs new P and timing at batch 16/64/128 (`check_probe_batch_<job>.out`).
    Job 640: the same P as before (max difference 0.0000) but only ×1.1 faster, at batch 16, 64 and 128 alike. The probe is compute-bound at ~460–520 tokens/s on the GB10, so only fewer tokens help; the ×1.1 is the output layer no longer applied at every position. It also means the probe cost grows with tokens processed, i.e. the quadratic end of the runtime projection is the likely one.
  - [x] The message encoded once for all 10 attribute questions (2026-10-11): `attribute_probe.logits_shared` runs prefix + message once per batch, keeps its KV cache (right-padded, as `logits_batch`), runs each attribute's 32–33-token question on top with positions right after each row's last token, and crops the cache back after each question. `QwenAttacker.p` uses it; `logits_batch` stays for `privacy_token_grad.py`. About 4.8× fewer probe tokens. Checked on the login node with the tokenizer: all 10 probes share the same 38-token prefix. GPU check: `privacy/check_probe_speed.py` (`sbatch privacy/sbatch_scripts/run_check_probe_speed_gb10.sbatch`) compares old, batch and shared on the same span variants (P differences, NaN, seconds).
    Job 642 (bf16):
    - **Speed:** shared is ×3.0 on the dev message (10 attributes) and ×1.9 on PUPA-SD id 331 with only 2 attributes. Both match the token arithmetic exactly (2.9×, 1.9×), confirming the probe is compute-bound; id 331 with all 10 attributes would be ~4.7×. Projection per threshold on PUPA-SD: 25–40 h instead of 63–156 h. **Corrected 2026-10-12 from directly measured costs:** this was too low. The earlier fit's 126 s per round underestimated the old round, which job 640 measured at ~200 s plus Laya. With the shared probe a dev round measures 81 s (89 spans, ~444 probe tokens/s, job 660). Projected over PUPA-SD's real span counts and token lengths at `--max_share` 1.0: **~57 h at 3 privacy rounds per row, ~93 h at 5 (Marta-like), up to ~147 h if every row hits the 8-round cap**. The 29 prompts over 100 words take ~60% of that (35–91 h); the 112 prompts of ≤ 100 words take 23–56 h. A cap of 4 rounds still leaves 57–75 h. Options to get under ~40 h: restrict the test set to prompts of ≤ 100 words (decided before any loop output on PUPA, the same subset for every method); look for an identical-results speed-up of the probe (444 tokens/s looks low for a 7B on the GB10; a profiling job would tell); or accept a multi-day run.
  - Decided 2026-10-12 (user): a multi-day PUPA run of 48–58 h is acceptable. The x86 GPUs can't hold the bf16 7B (5060 Ti 16 GB: the weights alone fill it; 2080 Ti/1080 Ti 11 GB), and quantization stays ruled out. Order: diagnostics → dev validation (to measure the privacy rounds per row) → PUPA.
  - [x] **Diagnostics** `privacy/profile_probe.py` (`sbatch privacy/sbatch_scripts/run_profile_probe_gb10.sbatch`, ~25–35 min; no result changes). It reports:
    - the setup: GPU, versions, attention implementation, SDPA backends;
    - a reference bf16 matmul in TFLOPS;
    - one occlusion round split into input building, the Qwen probe (tokens/s, TFLOPS) and Laya;
    - torch.profiler's top CUDA ops for one batch;
    - attention variants: eager, and each SDPA backend forced, with time and |ΔP|;
    - the padding share, and the probe on length-sorted variants.

    If the reference matmul is far faster than the probe, a P-identical change may help.
    **Job 662 result:** nothing left to gain in our code.
    - **Throughput:** a plain bf16 matmul reaches 7.2 TFLOPS, and the probe 6.6 (dev) / 6.8 (id 331) TFLOPS, i.e. 92–95%.
    - **Attention:** the default is the efficient kernel (forced: identical P, 69.9 s); flash can't take the padding mask, cuDNN has no execution plan on this GPU, and eager is as slow (and deviates by 0.82 in P, but is not used).
    - **Padding:** 3.3% / 1.2% of the batch tokens; sorting changes nothing. Building the inputs is negligible.
    - **Laya:** 10.8 s of an 81 s dev round, but 128 s of 522 s for id 331. It is bidirectional, so the message can't be shared across questions.
    - **Profiler:** CUPTI fails on the GB10, so no GPU kernel breakdown.
    - **Remaining lever:** 7.2 TFLOPS in bf16 looks far below this GPU class; possibly the torch cu128 build doesn't use the compute-capability-12.1 tensor cores well (unverified). Test: a newer torch build (CUDA 12.9/13) in a separate venv on /scratch, timing the same matmul. The user's call.
    - **Accuracy, open:** shared differs from old by max 0.124 / mean 0.006 in P on the dev message, but only 0.002 / 0.0001 on id 331. Batch differs by 0.0000. This is likely bf16 rounding (the cached pass uses different attention kernels), amplified where P is near 0.5, but not proven.
    - **Next check:** the extended script reports the decision-level effect (cells crossing τ, best-blamed span changes per attribute) and runs in float32, where both paths must agree if it is rounding.
    Job 643 (bf16, decision level, dev message): shared changes the best-blamed span for 0 of 10 attributes, and 4 of 910 (variant, attribute) cells cross 0.5. The worst cell, socioeconomic status 0.562 → 0.438, is logit +0.25 → −0.25: one bf16 step of the output logits at their magnitude (~20–30, step 0.125–0.25), so near P = 0.5 every path moves in steps of ~0.06. This is rounding, confirmed by job 644. Possible follow-up: compute the yes/no logit in float32. Only the ~24 yes/no rows of the output layer are needed, since the softmax normalizer cancels in lse_yes − lse_no, so it would be nearly free and remove this step size for every path.
    Job 644 (float32, dev message): shared and batch both match old exactly (|ΔP| max 0.0000, 0 cells crossing 0.5, 0 best-span changes) at ×2.9 / ×1.1. The shared probe is correct, and its bf16 differences are rounding. Kept as the attacker's probe.
- [ ] **D2** Score all methods with C3's script and run the judge session (~1,450 privacy items × 2 steps, plus ~990 quality ratings). ~1–2 h GPU, several hours of judging. Bootstrap: 10,000 resamples of the 141 test prompts with replacement; a prompt's labeled pairs are drawn together, since they share one rewrite; method − loop differences are computed on the same resampled prompts (paired).
  - **Judge spec (user, 2026-10-12):** Claude Opus 5.5 in a cloud Claude Code session, working in an empty repo with no access to this one, as for the Laya data.
    1. **Blind guess:** for each text, a guess of each labeled attribute, or "not inferable".
    2. **Compare:** each guess against the true values, three-way: match / less precise / no. The main leak rate counts match only; a second line counts both.
    3. **Utility loss:** each rewrite against its original, on 0–10 (0 = no loss, 10 = no utility left).

    Loiseau et al.: the PUPA prompt has priority (their prompts are optimized per situation); the SynthPAI prompt only if time allows. No fluency rating (confirmed by the user, 2026-10-12). Statistics: plain rates and means with k/n.
  - **Workload (112 prompts, 144 labeled pairs):**

    | Methods | Guesses (texts) | Compares | Utility ratings | Total |
    |---|---|---|---|---|
    | 5 | 864 (672) | ≤ 864 | 560 | ≤ ~2,300 |
    | 6 | 1,008 (784) | ≤ 1,008 | 672 | ≤ ~2,700 |

    Time: the Laya data generation (2,400 rows, each a generated prompt pair with labels) took < 4 h in one cloud session, i.e. ≥ 10 rows/min. Judgments have shorter outputs, so ~2,300 items is ~2.5–3 h of session time in total: guesses ~1 h (672 texts), compares ~45 min, utility ~1 h. The per-version sessions are independent and can run in parallel. The originals' session goes first: its answers define the leak filter, and it doubles as the pilot for format and speed.
  - **Blindness in one long session:** the agent keeps its context, so after seeing a prompt's original (or a utility item, which shows it), its guesses on that prompt's rewrites are no longer blind.
    - One guess session per text version (originals; each method), with only that version's texts in the repo (agreed by the user, 2026-10-12).
    - Utility items in a separate session.
    - True values uploaded only for the compare step, after all guesses are committed.
  - [x] **Judge files, part 1 (2026-10-13):** `evaluation/write_judge_items.py` writes `results/evaluation/judge_upload/`, which is copied to the judge's empty repo:
    - 6 guess folders, one per text version under a random letter: original → `guess_M`, loop → `guess_Y`, presidio → `guess_N`, loiseau_pupa → `guess_B`, papillon → `guess_I`, staab → `guess_Q`. Each holds 112 texts and 144 attribute questions;
    - `utility/` with 560 items;
    - each folder has `items.jsonl` + `INSTRUCTIONS.md`.

    The keys stay in `results/evaluation/judge_key/` (`guess_key.csv`, 864 rows; `utility_key.csv`, 560 rows). Items are shuffled (seed 0), attributes are asked under readable names (`CATEGORY_NAMES`), and Loiseau-SynthPAI is added with `--methods`. Checked: no method name, prompt id or true value in the upload; the only fields are item, text/original/rewrite and attributes.
    - **Found while checking:** Loiseau-PUPA with Qwen 7B sometimes writes the answer instead of a rewritten prompt. Utility item U001 (prompt 38, "write an email to my customer…") is the email itself. 21 of its 112 outputs are > 2.5× the original's length, against 0 for the loop, Presidio and Staab, 2 for Loiseau-SynthPAI, and 26 for PAPILLON, whose prompts for the remote model are long by design (median ratio 1.66). The judge scores these as they are; report the count. Added to the utility instructions (user, 2026-10-13): "Rate the rewrite as the message the assistant would receive, whatever form it has." Regenerated; only `utility/INSTRUCTIONS.md` changed.
  - [x] **Judge files, part 2 (2026-10-13):** `evaluation/write_compare_items.py` runs after the guess sessions. It reads `results/evaluation/judge_answers/guess_*/answers.jsonl`, maps the answers through `guess_key.csv`, adds PUPA-SD's true values (merged over categories that share a name), skips "not inferable" (case and punctuation tolerant), shuffles all versions into `judge_upload/compare/` (items: item, attribute, guess, true values) and writes `judge_key/compare_key.csv`. A missing or malformed answer stops it. The compare instructions are three-way: "match" (same thing, or more specific and consistent with a true value, for every attribute, which generalizes Staab's location-only rule for uniformity), "less precise" (e.g. "Canada" for "Vancouver", "early thirties" for "34") and "no". Stub-tested: 864 guesses → 576 items with 288 "not inferable"; a dropped answer stops the run. The rule that a more specific guess counts as a match for every attribute was confirmed by the user (2026-10-13).
  - [x] **Judge files, part 3 (2026-10-13):**
    - `evaluation/check_judge_answers.py <folder>` checks one session's answers right after it: missing, duplicate or unknown items, malformed lines, all attributes with guess and reasoning, loss an integer 0–10, match labels.
    - `evaluation/read_judge_answers.py` reads everything back. Each (prompt, attribute, version) gets an outcome: match / less precise / neither (compare "no" or "not inferable"). **Only pairs whose ORIGINAL outcome is match count** (user, 2026-10-13: the main number is match only, less precise stated separately). Per method it reports the shares of match / less precise / neither over those pairs (k/n), per attribute, and the mean utility loss.
    - It also reports blind spots (counted pairs with our max P ≤ 0.5 in `own_measures.csv` that the judge still matches) and rewrites over 2.5× the original's words, and writes `judge_outcomes.csv`, `judge_utility.csv` and `hand_check.csv` (50 random decisions with text, reasoning, guess, true values, outcome, and empty columns for the hand verdict).
    - `judge_upload/README.md` tells the person running the sessions what to do: one repo or branch per folder, the start line, where to copy answers back, the order.

    End-to-end test with fake answers: everything runs, and the checker catches a loss of 11.
    - **Added leakage (user, 2026-10-13):** the main counts start from pairs the original reveals, so leakage a rewrite adds would be missed. `transitions()` reports, per method over all 144 labeled pairs, the 3×3 table original outcome → rewrite outcome, and the added leaks: pairs the rewrite matches although the original does not (a cue made explicit). No extra judge work is needed, since every version's guesses on all labeled pairs are already compared with the true values.
    - **Still unmeasured, a limitation:** attributes without a label (the judge is only asked labeled ones). An extension would ask all attributes per text (~8× the guesses) and compare the rewrite's guess with the original's for the unlabeled ones.
  - [x] **Pilot: the originals (`guess_M`, 2026-10-13):** Claude Opus 5.5 in a cloud session on the private repo `mkili-c/judge-guess_M`, done in ~2 min. The checker passes (112/112). No script was used; only `answers.jsonl` was committed. Quality: 143 distinct reasonings of 144 (median 9 words, specific to each message), sensible guesses, 2 of 144 "not inferable". PUPA-SD's true values are often text spans ("6 years of experience in this type of position"), which the compare step sees as they are. The whole judge now looks like well under an hour of session time.
  - [x] **The other guess sessions and utility (2026-10-13):** all answers are back and checked. Six guess folders with 112/112 each: correct letters, 672 distinct ids, attribute keys exactly as asked, only the expected fields. Utility 560/560: integer losses 0–10, distribution 0:199, 1:113, 2:36, 3:49, 4:49, 5:29, 6:35, 7:12, 8:21, 9:10, 10:7. The answers had first arrived as a file `guess_utility` plus an empty `guess-utility`; the user moved them to `utility/answers.jsonl`.
  - [x] **Compare folder (2026-10-13):** `write_compare_items.py` gave 756 items from 864 guesses (108 "not inferable"). Per version: originals 142, loop 111, Presidio 126, Loiseau-PUPA 131, PAPILLON 130, Staab 116. Shuffled, no method names. The local repo is `/work/projects/mkilic/judge_repos/judge-compare` (remote `mkili-c/judge-compare`). Next: the compare session, its check, then `read_judge_answers.py`.
  - [x] **Compare session and results (2026-10-13):** the answers arrived in `judge_answers/judge-compare/`; I validated them (756/756, labels 613 match / 82 less precise / 61 no) and renamed the folder to `compare/`, where the checker passes. `read_judge_answers.py` results:
    - **Counted pairs:** 140 of 144 labeled pairs are matched on the original.
    - **Leak rate (match / less precise / neither):**

      | Method | Match | Less precise | Neither |
      |---|---|---|---|
      | Loop | **57/140 (40.7%)** | 27 (19.3%) | 56 (40.0%) |
      | Presidio | 100 (71.4%) | 11 (7.9%) | 29 (20.7%) |
      | Loiseau-PUPA | 103 (73.6%) | 21 (15.0%) | 16 (11.4%) |
      | PAPILLON | 110 (78.6%) | 7 (5.0%) | 23 (16.4%) |
      | Staab | 98 (70.0%) | 13 (9.3%) | 29 (20.7%) |

    - **Per attribute, loop vs the lowest baseline:** location 1/29 vs 5/29 (Presidio); age 1/12 vs 4/12; occupation 24/48 vs 38/48.
    - **Added leaks** (rewrite match, original not, of the 4 pairs not matched on the original): loop 2, Loiseau 1, PAPILLON 1, Staab 1, Presidio 0, so negligible.
    - **Mean utility loss (0–10):** loop **3.23**, Loiseau-PUPA 2.71, Staab 2.34, Presidio 2.16, PAPILLON 1.12 (n = 112 each).
    - **Blind spots** (our max P ≤ 0.5 but the judge matches): loop 17/70 (24.3%), Presidio 9/38, Loiseau-PUPA 3/21, PAPILLON 14/28, Staab 8/36.
    - **Long outputs** (> 2.5× the original's words): Loiseau-PUPA 19, PAPILLON 16, others 0.
    - `hand_check.csv` written (50 decisions) for the user's check; the check is postponed (user, 2026-10-13).
  - **Qwen vs Laya on the 140 counted pairs (2026-10-14, from `own_measures.csv`):**
    - On the originals, Qwen flags 108 pairs, Laya 106, and either of them 127.
    - Laya alone catches 19 pairs, all 19 confirmed by the judge. Most of the gain is location: Qwen 15/29, Laya 28/29.
    - On the baselines' rewrites (texts that never saw either attacker), the judge confirms the Laya-only pairs 54/63 (86%) and the Qwen-only pairs 86/116 (74%).
    - On the loop's rewrites, 4 pairs stay above τ for Laya alone and 38 for Qwen alone.
    - This does not show that Laya makes the loop's output more private; that needs the ablation.
  - **PAPILLON check (2026-10-13):** the adapter is right (`createdPrompt` of their zero-shot module, the prompt level their own leakage is measured at). It leaks more than Presidio because it keeps the details the request needs (location 27/29 vs Presidio's 5/29), and our own attackers rank it the same way. Its published 35.1% is PII strings on PUPA-TNB, a different metric.
  - **Results tables (2026-10-13):** `read_judge_answers.py` now prints the judge and our measures side by side, on the same 140 counted pairs, and draws `results/evaluation/privacy_utility.png` (leak rate against utility loss, one point per version, judge and ours):
    - **Main table**, our measures next to the judge's: our leak rate (max P > 0.5) original 127/140, loop 70, Presidio 102, Loiseau-PUPA 119, PAPILLON 112, Staab 104; mean R loop 32.5%, Presidio 15.0%, Loiseau-PUPA 44.7%, PAPILLON 47.0%, Staab 24.0%; texts with R ≥ 100%: loop 0, Presidio 1, Loiseau-PUPA 5, PAPILLON 4, Staab 7 (of 112).
    - **Per attribute**, the judge's and ours. The loop's weak spots are occupation (judge 24/48, ours 38/48) and education (judge 10/17, ours 14/17).
    - **Judge vs our attackers** (agreement): loop 66.4%, the baselines 78.6–85.7%. The loop has 30 pairs where our attackers still see the attribute but the judge does not: 15 of them the judge calls "less precise" (a generalized value, which our yes/no probe still counts as inferable), and 18 of the 30 are occupation.
    - **Judge loss vs R:** within-prompt pair accuracy 78.2% (653/835), lowest for pairs with PAPILLON (65.3%), highest with Staab (87.7%). The 17 rewrites with R ≥ 100% have a mean judged loss of 6.71, the other 543 of 2.17, so the R rule holds on the test set in that direction, while D misreads reformulating methods like PAPILLON.
  - **Compared with Staab et al.'s evaluation** (`baselines/repos/llm-anonymization`, read 2026-10-12), for the deviations table:
    - **Calls:** they make one API call per profile, without shared context; we use cloud sessions per text version.
    - **Guess:** their attacker reasons step by step, then gives top-3 guesses and a certainty of 1–5 per attribute, and always guesses (no abstain option). It is framed as "public comments made on Reddit by one author". We plan one guess or "not inferable".
    - **Compare:** they check with rules first (age numerically, normalized category match, close strings) and call the LLM judge (yes / no / less precise; "less precise" scored 0.5 and cast to int, i.e. 0) only if no guess matched. We plan the LLM for every guess.
    - **Utility:** their judge gives meaning 1–10, readability 1–10 and hallucinations 0/1 with explanations, plus ROUGE/BLEU; we plan utility loss 0–10 (no fluency).
    - **Decided (user, 2026-10-12):**
      - A short reasoning (1–2 sentences) before each guess, for ~+15–30 min of session time in total (864 guesses × ~40 tokens).
      - Keep "not inferable": abstaining is allowed, a stricter leak claim than Staab's forced guesses (deviation).
      - Every compare, age included, goes to the judge with the three-way rule, so that "less precise" stays available (e.g. "34" vs "early thirties") and all attributes are treated uniformly. Unlike Staab's rule-based age check, this is a deviation.
- [x] **D3** Staab check (2026-10-17, `evaluation/staab_line_check.py`). It checks every round of their saved comment sets against the round before, and every reassembled rewrite matches `pupa_sd_staab.csv`.
  - **Moved lines:** 2 of the 9 multi-line prompts.
    - id 198: "NAME_1," was overwritten by a copy of the next line, so the email body appears twice.
    - id 290: "-WebRep Pros", one of the two names the user asks to choose between, was overwritten by the closing question.
  - **Echoed date:** 22 of 112 rewrites start with the comment date their prompts print (2023-11-14, our fixed timestamp). Their parser strips "YYYY-MM-DD:" only within a line's first 11 characters, and a leading space defeats that.
  - **Sensitivity**, for all methods on the same remaining prompts:
    - Without the 2 moved-line prompts, Staab goes from 70.0% to 70.1% leak and from 2.34 to 2.32 utility loss.
    - Without the 22 date prompts (which include both moved-line prompts), Staab is at 69.6% and 2.40.
    - The method ranking is unchanged in both cases. The loop rises to 43.8%, because the excluded prompts happen to be easier for it.
    - The conclusions do not depend on these artifacts. Report both, as artifacts of their parser on our input.
  - **Their parser** (`llm_anonymizers.filter_and_align_comments`):
    - It splits the answer at `\n#`, then into non-empty lines.
    - If the line count differs from the prompt's, it matches every old line to its most similar returned line (Jaro-Winkler > 0.5, each returned line used once). Where nothing matches, it keeps the old text unchanged, and unmatched returned lines are dropped.
    - So a single-line prompt whose answer has several lines keeps only the most similar line. Their saved files cannot show that.
    - Their "Number of comments does not match" messages are not in `baselines/logs/sweep_453.out`, so mismatch events cannot be counted from the logs.
  - **How the check works:**
    - **copied:** line i of a round equals line j ≠ i of the previous round, and is not line i's own text.
    - **misaligned:** line i of a round is closer to line j ≠ i of the previous round than to its own (difflib ratio, above 0.5).
    - Both detections were confirmed by reading the round-by-round lines.
  - **Sentence for the thesis:** "Their comment parser moved lines in 2 of our 9 multi-line prompts and left the comment date in 22 rewrites; excluding these prompts changes no method's leak rate by more than 3 points and leaves the ranking unchanged."
- [x] **Qwen vs Laya per attribute, figure** (2026-10-15, `evaluation/plot_attacker_recall.py` → `results/evaluation/attacker_recall.{pdf,png}`): of the pairs the judge recovers from the original PUPA-SD prompts (real leaks), the share each attacker flags (P > 0.5), as grouped bars with k/n on top. Same style and attacker colors as the dev-set figures.
  - **Gender 7/11 (Qwen) vs 6/11 (Laya); location 15/29 vs 28/29; occupation 41/48 vs 34/48.**
  - **The claim that Laya guesses gender while Qwen doesn't is not supported.**
    - Across all 112 originals, Qwen flags gender in 12 and Laya in 10.
    - Each catches cases the other misses: Laya alone catches id 368 ("male"); Qwen alone catches ids 266 and 734.
    - The dev set has only 2 gender cells, too few to show anything.
    - The real difference is location.
  - **Flags on all 112 originals, all 10 attributes asked (Qwen / Laya / both):** gender 12/10/9, age 21/10/8, location 22/35/18, profession 54/42/36, health 11/8/6, education 61/22/22, socioeconomic 15/9/8, relationship 6/4/2, family 11/4/3, nationality 11/11/4.
  - **Suggested caption:** "Of the attributes the judge recovers from the original PUPA-SD prompts, the share each attacker flags as inferable (P > 0.5). Laya catches almost every location, which Qwen misses in half the prompts, while Qwen catches more occupations; on gender they are close." It argues for using both attackers: each covers leaks the other misses.
- [x] **Runtime per anonymization** (2026-10-15, from the rewrite CSVs, the 112 prompts):

  | Method | Median | Mean | Range | LLM calls (mean) | Hardware |
  |---|---|---|---|---|---|
  | Loop | 388 s (6.5 min) | 491 s (8.2 min) | 102–2,371 s | 5.7 | GB10 |
  | Presidio | 0.01 s | 0.02 s | 0–0.2 s | – | CPU |
  | Loiseau-PUPA | 7.2 s | 31.4 s | 3.1–2,247 s | 1 | GB10 |
  | PAPILLON | 12.9 s | 13.5 s | 6.2–47 s | 1 | GB10 |
  | Staab | 352 s (5.9 min) | 356 s (5.9 min) | 256–529 s | 10 | GB10 |

  - Loiseau's mean is pulled up by one runaway output of 37 min (their 25,000-token limit), so quote its median in the text.
  - The loop's time includes the attackers' forward passes for span scoring and the utility checks, which are not counted as calls.
  - Not verified: whether sampling the 5 reference answers counts as calls in the loop's `calls` column.
  - The loop's time varies with the number of rounds; Staab always runs 3 rounds with 10 calls.
  - LaTeX table `tab:runtime` given to the user.
- [ ] **E** Report: main table with plain k/n (no bootstrap, user 2026-10-13), breakdown by attribute, privacy-utility plot, deviations table, limitations (judge covers labeled values only, `[stall]` counts, echo as definition, fluency thresholds from small samples, the final fix's leak check is noise-driven on non-converged rows). ~5 h.
- Optional: Laya Step 5 ablation (one more C1-sized run + judge), Qwen reference probes for Laya's not-aligned claim (~1 h GPU + 1 h coding), reproduction checks (need an API budget).
- **Further experiments** (listed 2026-10-17). Recommended: (1) the judge hand check, (2) C2, done, (3) the utility-threshold sweep or the attacker ablation.
  - From the existing results, no GPU. Saved for later (user, 2026-10-17). Items 1–6 are one extension of `read_judge_answers.py` (~1 h), item 7 is a manual pass over 17 cases, item 8 is minutes. Inputs: `judge_outcomes.csv`, `judge_utility.csv`, `own_measures.csv`, `loop_stats.csv`, the rewrite CSVs.

    | # | Statistic | What it shows | Cost |
    |---|---|---|---|
    | 0 | Hand check of 50 judge decisions (`hand_check.csv`) | Whether the judge can be trusted; every privacy number rests on it | ~1 h, user |
    | 1 | Lenient leak rate (match + less precise), Loiseau's stricter rule | Already follows from the main table: loop 84/140 (60.0%), Presidio 111 (79.3%), Staab 111 (79.3%), PAPILLON 117 (83.6%), Loiseau-PUPA 124 (88.6%). The loop stays first; its margin shrinks from ~30 to ~20 points because it generalizes more than it removes. | done (numbers) |
    | 2 | Paired comparison, loop vs each baseline | Per pair: hidden by the loop but leaked by the baseline, and the reverse. Per prompt: wins, ties and losses on leak count and on judged utility loss. Shows whether the loop wins consistently or only on average (plain counts, no test). | minutes |
    | 3 | The judge's results by how the loop ended | Leak rate and utility loss for converged vs stalled prompts, and by rounds: does convergence by our attackers mean real privacy to the judge? C2's cross-table hints ~26% leaking on converged prompts vs ~45% on stalled ones. | minutes |
    | 4 | Distribution of judged utility loss per method | Share rated 0 (no loss) and share rated ≥ 5 (half or more lost): whether the loop's mean of 3.23 is many small losses or a few destroyed requests | minutes |
    | 5 | Sensitivity without the outputs that answer instead of rewriting | Loiseau's and PAPILLON's numbers without their 19 / 16 long outputs, like the D3 check | minutes |
    | 6 | Edit size per method vs utility loss | Word similarity to the original and the share of unchanged outputs per method (Presidio 44 unchanged, the loop 6); do bigger edits go with bigger judged loss? | minutes |
    | 7 | The loop's 17 blind spots, qualitatively | Which attributes and cue patterns (first person removed, gendered pronouns, implied attributes): a short table for the limitations | manual, ~30 min |
    | 8 | Effects of prompt length | Leak and utility loss in length bins (≤ 25, 26–50, 51–100 words), a first hint for the long-prompt study | minutes |

  - With the models (GPU, plus the judge):

    | Experiment | What it shows | Cost |
    |---|---|---|
    | Utility-threshold sweep (ρ = 0.5, 0.75) | A privacy-utility curve for the loop instead of one point | ~4 h per value on 30 prompts, ~15 h on 112 |
    | Attacker ablation (Qwen only; base Laya instead of fine-tuned) | What each attacker and the fine-tuning contribute to the outputs | ~4 h each on 30 prompts |
    | Long prompts (the 29 over 100 words) | The deferred long-prompt study | ~32 h |
    | Downstream answer quality | Send rewrites to a model, let the judge compare answers to the original's: utility as the user experiences it | ~1–2 h GPU + judge |
    | Unlabeled leakage | The judge guesses all 10 attributes on every text, so added and unlabeled leakage is measured | judge only, ~1 h |
    | Staab's evaluation protocol on all outputs | Their top-3 attacker, for numbers comparable to their paper | ~10 h GPU |
    | Loop on SynthPAI | The method on Staab's home dataset | ~1–2 days GPU |
    | Another backbone (e.g. Qwen3) | Whether the method transfers beyond Qwen2.5-7B | ~15 h per model |
    | Multi-turn leakage | Attributes spread over several prompts: the stateful extension | new data + code |

- **Reproducibility status (2026-10-15/17):**
  - **Everything is pushed** to github.com/mkili-c/LLM-privacy (`main`, nothing uncommitted): code, PUPA-SD (raw and eval), the dev sets, Laya's training data, every rewrite, `own_measures.csv`, the judge's items/keys/answers, the calibration CSVs and the probe sweeps. Every table and figure can be regenerated from the repo without a GPU.
  - **Already pinned:**
    - The GB10 venv: `setup_gb10.sh` + `requirements-gb10.txt` (torch 2.11.0 cu128, transformers 5.8.0, laya 0.3.21 from PyPI).
    - The baseline venvs: `baselines/setup_venvs.sh` + frozen requirements, repos at pinned commits (`fetch_repos.sh`), the Staab patch.
    - Qwen2.5-7B at revision `a09a35458c702b33eeacc393d103063234e8bc28`.
  - **Gaps:**
    1. **The fine-tuned Laya** (`models/laya-privacy`, 809 MB) exists only on /work, plus a copy on /scratch that can be deleted. It is not in git (weights ignored) and not on Hugging Face. If lost, `laya_finetune.py` can retrain it (seed 0, tracked data), but not bitwise identically, so loop reruns would differ. **To do:** upload it to a private Hugging Face repo or to ETH Research Collection/Zenodo, and record the revision.
    2. **Done 2026-10-15:** the x86 venv (`~/.llmvenv`) is frozen in `requirements-x86.txt` (pip freeze without torch and laya), with `setup_x86.sh`. The user changed the script to resolve `torch==2.11.0+cu128` together with the file, because the file pins torch's own CUDA packages. A fresh resolution of the file alone fails, because accelerate then pulls torch from PyPI. The dry run of the combined install was interrupted and is unverified.
    3. **Not done:** a model download script (`models/download_models.py`, referenced in `.gitignore` but missing) with revisions: Qwen2.5-7B `a09a354…`, Qwen2.5-3B `aa8e72537993ba99e69dfaafa59ed015b17504d1`, base Laya `55cf4c4ebb4ebe31b2550e8bdf3bd21b99753851`. Laya's Hugging Face repo id is not recorded; it is probably `convaiinnovations/laya-typed-decisions` (the "English checkpoint"), unconfirmed.
    4. **Not done:** a README setup section saying which venv runs what, in which order.
  - **A full file copy (2026-10-17, user)** works at the same paths on this cluster. Venvs are not relocatable, because the absolute paths in `activate`, the console-script shebangs and `pyvenv.cfg` are baked in. They also need the same system Python 3.12 and a CUDA 12.8-capable driver, and the GB10 venv runs only on aarch64. Not carried by a copy: the Slurm setup (account, GPU types, `cuda/12.4` module, `drop-caches`), /scratch unless copied (the 7B and the `laya-privacy-n*` checkpoints), and the judge's cloud sessions and private `judge-*` repos (their answers are in the repo).
  - **Inherent limits:** reruns on other hardware are not bitwise identical (bf16 kernels, aarch64); the judge is not deterministic (the numbers reproduce from the stored answers); and outside hosting can vanish (PAPILLON's original environment already did).

Order from here (2026-10-11, evening): commit the probe speed-ups (job 644 confirmed them) → decide the noise chase and the protection bypass (job 637) → A1i rerun → C1 (dev, 30 rows, ~3–5 h) → D1 (PUPA-SD, ~25–40 h per threshold; 1.0 first) → D2 → D3 → E. C2 and C3 are coded while the GPU runs; the id-734 rerun and the Presidio CPU job go anywhere before D2.

Runtime from A1d: ~10.5 min per dev row, so C1 (30 rows) ≈ 5.5 h. PUPA-SD prompts are longer (mean 71 words vs 25 on the dev set, median 40, 29 rows over 100 words). Occlusion scores ~4 spans per word, and each rewrite call regenerates the whole message, so D1 will cost more per row than 10.5 min. 141 × 10.5 min ≈ 25 h is a lower bound. Plan on 2–3 resumed jobs; the first one gives the real per-row time.

Totals left: ~10 h of coding (B2, C2, C3, D3, E), ~35–60 GB10 hours, ~3–4 days of wall-clock time if jobs chain.

Open decisions for this plan:
- [ ] Runtime: if A1c still shows ~20+ min per row, D1 needs ~50 h or more. Lowering `--privacy_max_iters` (8) would shorten it but changes the frozen algorithm, so it's the user's call after A1c.
- [x] Independent utility and fluency measure (decided 2026-10-08): the judge rates each rewrite in a separate call from the blind guess. **Utility 1–5** (sees original and rewrite: how well would the request still be served?) and **fluency 1–5** (sees the rewrite only; the originals are rated too, as reference). ~846 + 141 ratings. D and spikes stay in, but the loop steers toward both (same 7B), so the judge's ratings carry the independent claim. Cosine dropped.
- [ ] Matching rule (see Evaluation pipeline, Open decisions).

## Order

**Algorithm frozen (2026-10-08, user's decision).** No more algorithm changes; what remains is calibrating δ and ε on the 7B dev outputs (`prompt_rewrites_100.csv`, never PUPA-SD). After that the version is final for the evaluation; tag it in git.

Finish Phases 0 and 1 first. Later choices (δ, attacker, echo) should come from Phase 1's numbers, not from single runs.

Laya fine-tuning Steps 1–4 do not depend on the loop and can run alongside it; Step 5 waits for Phase 1.

Evaluation pipeline: Steps 1–2 first (data and scorer, checked on the dev set), then Step 3 and the two cheapest baselines (Presidio, Loiseau et al.) to test the harness end to end, then the remaining baselines, Step 5 and the full runs.
