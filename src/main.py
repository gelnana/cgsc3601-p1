import time

import pandas as pd

from preprocess import Processor
from experiment import Agreement, Analysis, Evaluate, Export, Run, Trials
from models import Baseline, WSLC, WSLC_I, WSLC_C, WCLS
from actr import Fit
from stats import Profile, Significance, Strategy

from argparse import ArgumentParser
from pathlib import Path

from concurrent.futures import ProcessPoolExecutor, as_completed

INPUT = Path("raw/")
OUTPUT = Path("data/output.xlsx")

STATS = ["win_stay_rate", "lose_stay_rate", "counter_rate", "cramers_v", "mean_rt"]
COHORT_MODELS = {"none": (Baseline,), "WCLS": (WCLS,), "WSLC": (WSLC_I, WSLC_C)}


def _thread(key, candidates, target, calib_frame, holdout_frame):
    fit = Fit.select(candidates, calib_frame, target)
    predicted = Profile.simulate(fit, holdout_frame)
    return key, predicted, fit


def _parallel(tasks):
    # delegate each model/participant fit to cores, so this doesn't take >1hr
    total = len(tasks)
    start = time.monotonic()
    results = []
    with ProcessPoolExecutor() as pool:
        futures = [pool.submit(_thread, *task) for task in tasks]
        for n, future in enumerate(as_completed(futures), 1):
            results.append(future.result())
            elapsed = time.monotonic() - start
            eta = elapsed / n * (total - n)
            print(f"  fit {n}/{total} done - elapsed {elapsed/60:.1f}m, ETA {eta/60:.1f}m", flush=True)
    return results


def run(trials, output_path="data/clusters.xlsx", calib_bounds=(1, 241), holdout_bounds=(241, 481)):
    # one half fits strategies, the other evaluates model
    calibration = trials.partition(*calib_bounds)
    holdout = trials.partition(*holdout_bounds)

    # summarize participant behaviour on calibration trials
    summary = Analysis(Profile.from_frame).run(calibration)
    # adjust for false positives + flag outcome-driven patterns
    significance = Significance(summary["p_value"], alpha=0.05)
    summary["q_value"] = significance.q_values
    summary["outcome_dependent"] = significance.flag
    # cluster only on significant outcome-dependence
    win_stay = significance.mask(summary["win_stay_rate"]) # % playing same move after win
    lose_stay = significance.mask(summary["lose_stay_rate"]) # % playing same move after loss
    counter = significance.mask(summary["counter_rate"]) # % post-loss shifts that beat opponent's last move
    summary["cluster"] = Strategy.classify(win_stay, lose_stay, counter)
    summary["max_stay_rate"] = summary[["win_stay_rate", "lose_stay_rate"]].max(axis=1) # how `sticky` this player is, or tendency to play same move overall

    # compare each player's calibrated behavior against holdout trials
    observed = {key: Profile.from_frame(group.frame) for key, group in holdout.groups()}

    # map Model × Cohort
    models = {cls.__name__: cls for cls in (Baseline, WSLC, WSLC_I, WSLC_C, WCLS)}

    comparisons = []
    # run each ACT-R model against participant data and evaluate it
    for name, model in models.items():
        predicted = Run(Profile.simulate).begin(model, holdout)
        result = Evaluate(STATS).compare(
            predicted, observed, cohorts=summary["cluster"], group_keys=trials.group_keys
        )
        result["model"] = name
        comparisons.append(result)

    # combine all model eval rows into a single table.
    comparison = pd.concat(comparisons, ignore_index=True)

    # keep only each cohort's candidate model(s) at stock parameters, pre-tune baseline 
    cohort = {cls.__name__: cohort for cohort, classes in COHORT_MODELS.items() for cls in classes}
    matched = comparison[comparison["model"].map(cohort) == comparison["cohort"]]
    agreement = Agreement(STATS).test(matched)

    # fit only cohorts with strategem
    fit_models = {cohort: classes for cohort, classes in COHORT_MODELS.items() if cohort != "none"}
    calib_frames = {key: group.frame for key, group in calibration.groups()}
    tasks = []
    for key, group in holdout.groups():
        candidates = fit_models.get(summary["cluster"].loc[key])
        if candidates is None:
            continue
        # this participants's calibration behavior, to fit against
        target = Profile(**{field: summary.loc[key, field] for field in Profile.__dataclass_fields__})
        tasks.append((key, candidates, target, calib_frames[key], group.frame))

    fit_predicted, fitted_model, fit_params = {}, {}, []
    for key, predicted, fit in _parallel(tasks):
        fit_predicted[key] = predicted
        fitted_model[key] = fit.model_cls.__name__ # record which candidate won
        fit_params.append({
            **dict(zip(trials.group_keys, key)),
            "fitted_model": fit.model_cls.__name__,
            "noise": fit.noise,
            "reward": fit.reward,
            "threshold": fit.threshold,
            "latency": fit.latency,
            "decay": fit.decay,
            "ter": fit.ter,
            "baselevel_decay": fit.baselevel_decay,
            "log_lik": fit.log_lik,
        })
    fit_params = pd.DataFrame(fit_params)

    fit_compare = Evaluate(STATS).compare(
        fit_predicted, observed, cohorts=summary["cluster"], group_keys=trials.group_keys
    )
    # record which candidate won per player
    fit_compare["fitted_model"] = fit_compare.set_index(trials.group_keys).index.map(fitted_model).values
    fit_agree = Agreement(STATS).test(fit_compare)

    # mean agreement per cohort/model
    breakdown = comparison.pivot_table(
        index="cohort",
        columns="model",
        values=[f"{stat}_error" for stat in STATS],
        aggfunc="mean",
    )
    breakdown["n"] = comparison.drop_duplicates(subset=trials.group_keys).groupby("cohort").size()

    # aggregate & export trial logs
    trials_sheet = trials.frame.join(summary[["outcome_dependent"]], on=trials.group_keys)

    Export(output_path).write(
        {
            "participants": summary,
            "trials": trials_sheet,
            "comparison": comparison,
            "breakdown": breakdown,
            "agreement": agreement,
            "fitted_comparison": fit_compare,
            "fitted_agreement": fit_agree,
            "fitted_params": fit_params,
        },
        participants={"merge_cells": False},
        trials={"merge_cells": False},
        comparison={"index": False},
        agreement={"index": False},
        fitted_comparison={"index": False},
        fitted_agreement={"index": False},
        fitted_params={"index": False},
    )

    fit_series = pd.Series(fitted_model, name="fitted_model")
    fit_series.index.names = trials.group_keys
    return summary["cluster"], fit_series


def main():
    parser = ArgumentParser()
    parser.add_argument("-i", "--input", default=INPUT, help="Set the input directory")
    parser.add_argument("-o", "--output", default=OUTPUT, help="Set the output.xlsx path location")
    args = parser.parse_args()

    out_path = Path(args.output)
    fold_path = out_path.with_name("clusters_fold2.xlsx")
    full_path = out_path.with_name("clusters_full.xlsx")

    if out_path.exists():
        print(f"{out_path} already exists, skipping preprocessing")
    else:
        try:
            Processor(args.input).run(out_path)
        except Exception as exc:
            raise SystemExit(f"Processing failed: {exc} :( ") from exc

    trials = Trials.from_excel(out_path, group_keys=["player", "session"], time_key="trial_num")
    cluster_fold1, fitted_model_fold1 = run(trials)  # fold 1
    cluster_fold2, fitted_model_fold2 = run(trials, fold_path, calib_bounds=(241, 481), holdout_bounds=(1, 241))  # fold 2 - flipped

    # cross-fold reliability metric
    cluster_kappa = Strategy.reliability(cluster_fold1, cluster_fold2)
    print(f"Cohen's Kappa reliability of cluster label across folds: {cluster_kappa:.3f}")
    fitted_model_kappa = Strategy.reliability(fitted_model_fold1, fitted_model_fold2)
    print(f"Cohen's Kappa reliability of fitted submodel across folds: {fitted_model_kappa:.3f}")

    # per-participant stats computed directly over the full session
    full_summary = Analysis(Profile.from_frame).run(trials)
    Export(full_path).write({"participants": full_summary}, participants={"merge_cells": False})

if __name__ == "__main__":
    main()
