"""CPU analysis for the held-out decision, including common-prefix cluster bootstrap."""
import csv
import io
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from mvp import ARM_NAMES, atomic_json


LABELS = ("post_functional", "post_carry")
MIN_EFFECT = 0.10


def mean(values):
    return float(np.mean(values)) if len(values) else None


def percent(value):
    return "—" if value is None else f"{value:.1%}"


def estimate(deltas):
    if not len(deltas):
        return None
    values = np.asarray(deltas)
    rng = np.random.default_rng(381)
    boot = values[rng.integers(0, len(values), size=(4000, len(values)))].mean(axis=1)
    return dict(delta=float(values.mean()), low=float(np.quantile(boot, 0.025)),
                high=float(np.quantile(boot, 0.975)), n=len(values))


def feature_matrix(row, rich):
    """Four candidate rows, with continue represented at zero phase shift."""
    shared = np.asarray(row["state"])
    target = np.asarray(row["target"])
    continuation = np.array([shared[0], target[0, 1], 0, 0, target[0, 4], target[0, 5]])
    targets = np.vstack((continuation, target))
    arm = np.eye(4)
    geometry = np.column_stack((np.tile(shared[:3], (4, 1)), targets[:, :3], arm))
    if not rich:
        return geometry
    return np.column_stack((geometry, np.tile(shared[3:], (4, 1)), targets[:, 3:]))


def mask(row):
    return np.r_[True, row["valid"]].astype(bool)


def outcomes(row, key):
    return np.asarray([row["arm_results"][name][key] for name in ARM_NAMES[:4]], dtype=float)


def fit(rows, key, rich):
    batches = [(feature_matrix(row, rich)[mask(row)], outcomes(row, key)[mask(row)].mean(axis=1)) for row in rows]
    if not batches:
        return None
    x = np.vstack([pair[0] for pair in batches])
    y = np.concatenate([pair[1] for pair in batches])
    if np.all(y == y[0]):
        return None
    # Equal weight per original episode, including when targets are masked.
    weight = np.concatenate([np.full(len(value), 1 / len(value)) for _, value in batches]) / len(rows)
    mu, scale = x.mean(axis=0), x.std(axis=0).clip(1e-5)
    x = np.column_stack((np.ones(len(x)), (x - mu) / scale))

    def loss(beta):
        z = x @ beta
        reg = 0.01
        val = np.dot(weight, np.logaddexp(0, z) - y * z) + reg * np.sum(beta[1:] ** 2) / 2
        grad = x.T @ (weight * (expit(z) - y))
        grad[1:] += reg * beta[1:]
        return val, grad

    result = minimize(loss, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success:
        return None
    return dict(mu=mu.tolist(), scale=scale.tolist(), weights=result.x.tolist(), rich=rich)


def predict(model, row):
    x = feature_matrix(row, model["rich"])
    z = (x - np.asarray(model["mu"])) / model["scale"]
    beta = np.asarray(model["weights"])
    return expit(beta[0] + z @ beta[1:])


def best(scores, available):
    return int(np.where(available, scores, -np.inf).argmax())


def nearest(row):
    distance = np.array([t[0] for t in row["target"]])
    phase_penalty = 0.03 * np.abs([t[2] for t in row["target"]])
    # Keep going when no alternative scores better than the current tracking error.
    return best(-np.r_[row["state"][0], distance + phase_penalty], mask(row))


def compare(dev, test, all_test, key):
    models = {"geometry": fit(dev, key, False), "physical": fit(dev, key, True)}
    fixed_values = [[] for _ in range(4)]
    for row in dev:
        for i, valid in enumerate(mask(row)):
            fixed_values[i].append(outcomes(row, key)[i if valid else 0].mean())
    fixed = int(np.argmax([mean(v) for v in fixed_values])) if dev else 0
    names = ["continue", "duplicate", "nearest", "best_fixed", "oracle",
             *[name for name, model in models.items() if model is not None]]
    rates = {name: [] for name in names}
    candidate_rates = {name: [] for name in ARM_NAMES[:4]}
    candidate_handoffs = {name: [] for name in ARM_NAMES[1:4]}
    calibration = {name: [] for name, model in models.items() if model is not None}
    disagreements = []
    oracle_selections = []
    optimistic_headroom = []
    choices_by_id = {}
    for row in test:
        y = outcomes(row, key)
        split = y.shape[-1] // 2
        evaluation = y[:, split:]
        available = mask(row)
        duplicate = np.asarray(row["arm_results"]["continue_duplicate"][key][split:], dtype=float)
        disagreements.append(np.mean(duplicate != evaluation[0]))
        sel = dict(continue_arm=0, nearest=nearest(row), best_fixed=fixed if available[fixed] else 0,
                   oracle=best(y[:, :split].mean(axis=-1), available))
        optimistic_headroom.append(evaluation[available].mean(axis=1).max()
                                   - evaluation[sel["best_fixed"]].mean())
        oracle_selections.append(sel["oracle"])
        rates["continue"].append(evaluation[0].mean())
        rates["duplicate"].append(duplicate.mean())
        for name, model in models.items():
            if model is None:
                continue
            p = predict(model, row)
            sel[name] = best(p, available)
            true = evaluation[available]
            scores = p[available, None].clip(1e-7, 1 - 1e-7)
            calibration[name].append((
                np.mean((scores - true) ** 2),
                -np.mean(true * np.log(scores) + (1 - true) * np.log(1 - scores)),
            ))
        for name in ("nearest", "best_fixed", "oracle", *calibration):
            rates[name].append(evaluation[sel[name]].mean())
        for arm, name in enumerate(ARM_NAMES[:4]):
            if available[arm]:
                candidate_rates[name].append(evaluation[arm].mean())
                if arm:
                    hits = np.asarray(row["arm_results"][name]["hit_step"][split:]) >= 0
                    candidate_handoffs[name].append(hits.mean())
        choices_by_id[row["episode_id"]] = sel
    contrasts = {}
    for lhs, rhs in (("oracle", "nearest"), ("oracle", "best_fixed"), ("oracle", "continue"),
                     ("physical", "nearest"), ("physical", "best_fixed"), ("physical", "continue"),
                     ("geometry", "nearest"), ("physical", "geometry"), ("duplicate", "continue")):
        if lhs in rates and rhs in rates:
            contrasts[f"{lhs}_minus_{rhs}"] = estimate(np.asarray(rates[lhs]) - np.asarray(rates[rhs]))
    end_to_end = {}
    clean_contrasts = {}
    outcome_key = key.replace("post_", "")
    for method in ("continue_arm", "nearest", "best_fixed", *calibration):
        values = []
        clean_deltas = []
        for row in all_test:
            arm = choices_by_id.get(row["episode_id"], {}).get(method, 0)
            trials = row["arm_results"][ARM_NAMES[arm]][outcome_key]
            midpoint = len(trials) // 2
            value = np.mean(trials[midpoint:])
            values.append(value)
            if row["mode"] == "natural" and not row.get("initial_perturb"):
                control = row["arm_results"]["continue"][outcome_key]
                clean_deltas.append(value - np.mean(control[midpoint:]))
        end_to_end[method] = mean(values)
        if method != "continue_arm":
            clean_contrasts[method] = estimate(clean_deltas)
    return dict(
        test_n=len(test), dev_n=len(dev), counts={
            mode: sum(row["mode"] == mode for row in test) for mode in ("natural", "impulse")
        }, rates={name: mean(values) for name, values in rates.items()},
        rates_by_mode={
            mode: {name: mean([value for row, value in zip(test, values) if row["mode"] == mode])
                   for name, values in rates.items()}
            for mode in ("natural", "impulse")
        },
        candidate_rates={name: dict(rate=mean(values), n=len(values)) for name, values in candidate_rates.items()},
        candidate_handoff={name: mean(values) for name, values in candidate_handoffs.items()},
        tie_break_fixed_arm=ARM_NAMES[fixed], contrasts=contrasts,
        control_disagreement=mean(disagreements), any_anchor_success=any(
            value > 0 for name, values in candidate_rates.items() if name != "continue" for value in values
        ), oracle_arm_counts={name: oracle_selections.count(i) for i, name in enumerate(ARM_NAMES[:4])},
        calibration={name: dict(brier=mean([p[0] for p in perf]), nll=mean([p[1] for p in perf]))
                     for name, perf in calibration.items()}, end_to_end=end_to_end,
        clean_contrasts=clean_contrasts, optimistic_headroom=estimate(optimistic_headroom), models=models,
    )


def benchmark(stages):
    baseline = stages.get("baseline", {})
    rows = baseline.get("rows", [])
    metrics = ("task_success", "paper_success", "lift_success", "fell_in_clip", "functional", "carry")
    nominal = {}
    for name in ("stoch", "stoch_perturb", "reference_45", "reference_85"):
        episodes = stages.get(name, {}).get("rows", []) if name.startswith("reference") else [
            row for row in rows if row["cell"] == name
        ]
        nominal[name] = dict(n=len(episodes), **{key: mean([ep[key] for ep in episodes]) for key in metrics})
    from_real_anchor = {}
    for condition in ("stoch", "stoch_perturb"):
        eligible = [row for row in rows if row["cell"] == condition and row["real_anchor_step"] >= 0]
        from_real_anchor[condition] = dict(n=len(eligible), **{
            key: mean([row[f"real_anchor_{key}"] for row in eligible]) for key in ("functional", "carry")
        })
    # Compare to the published Fix6 v1 cell results, tolerating ordinary GPU rerun variability.
    historical = {"stoch": (1/96, .938, 1., .104), "stoch_perturb": (0., .354, .542, .271)}
    consistent = all(nominal[cell]["n"] == 96 and all(
        abs(nominal[cell][metric] - expected) <= tolerance
        for metric, expected, tolerance in zip(metrics, rates, (0.08, 0.12, 0.12, 0.12))
    ) for cell, rates in historical.items())
    return dict(nominal=nominal, real_anchor=from_real_anchor, v1_consistent=consistent,
                anchor_bank_size=len(baseline.get("bank", [])), geometry=baseline.get("geometry"))


def decide(manifest, missing, baseline, coverage, results):
    real = baseline["real_anchor"]["stoch"]
    if manifest["profile"] == "smoke":
        return "Smoke test only", "This reduced run checks the runner and outputs. Use the one-day profile for a research decision."
    if missing:
        return "Incomplete", f"{len(missing)} planned stage(s) are missing. Resume or inspect the worker logs."
    if not baseline["v1_consistent"]:
        return "Check baseline reproduction", "At least one v1 cell departed from the recorded Fix6 rates or sample counts."
    if real["n"] < 24:
        return "Insufficient nominal anchors", "Fewer than 24 clean episodes reached the post-grasp anchor criterion."
    if real["functional"] >= .50:
        primary = "post_functional"
    elif real["carry"] >= .50:
        primary = "post_carry"
    else:
        return "Improve nominal continuation first", "Fix6 finished from fewer than half of clean post-grasp anchors under both endpoints."
    result = results[primary]
    scope = "functional completion" if primary == "post_functional" else "the carry-resumption proxy"
    if result["test_n"] < 100 or coverage["test_matched_fraction"] < .70 or result["control_disagreement"] > .10:
        return "Inconclusive paired comparison", (
            f"{scope} is supported by nominal continuation, but the matched sample or duplicate-control agreement "
            "missed the pilot quality threshold."
        )
    if not result["any_anchor_success"]:
        return "Improve the recovery controller first", (
            f"No phase-targeted branch completed {scope} after handoff on the held-out bank."
        )
    contrasts = result["contrasts"]
    effect = contrasts.get("physical_minus_nearest")
    clean = result["clean_contrasts"].get("physical")
    if (effect and effect["delta"] >= MIN_EFFECT and effect["low"] > 0
            and contrasts["physical_minus_best_fixed"]["low"] > 0
            and contrasts["physical_minus_continue"]["low"] > 0):
        if clean is None or clean["delta"] < -0.05:
            return "Promising with a clean-start tradeoff", (
                f"The learned selector improved {scope} after failure, but the clean-start point estimate "
                "missed the −5 pp pilot guardrail or could not be calculated."
            )
        return "Promising learned selection", (
            f"On {scope}, learned selection cleared +10 pp over nearest and beat fixed selection and continuing "
            "in the paired intervals. The clean-start point estimate met the −5 pp guardrail."
        )
    oracle = contrasts.get("oracle_minus_best_fixed")
    if (oracle and oracle["delta"] >= MIN_EFFECT and oracle["low"] > 0
            and contrasts["oracle_minus_continue"]["low"] > 0
            and contrasts["oracle_minus_nearest"]["low"] > 0):
        return "Promising candidate headroom", (
            f"Independent oracle rerolls show useful headroom on {scope} over the simple selectors. "
            "The fitted estimator has yet to clear the learned-selection bar."
        )
    optimistic = result["optimistic_headroom"]
    if optimistic and optimistic["high"] < MIN_EFFECT:
        return "Deprioritize this controller and target bank", (
            f"On {scope}, even choosing the best target using the evaluation repeats left less than +10 pp "
            "of headroom over the fixed selector chosen on development, within the paired uncertainty."
        )
    return "Inconclusive target selection", f"The held-out intervals on {scope} leave open effects near the +10 pp threshold."


def csv_artifacts(out, rows, nominal):
    columns = ["episode_id", "split", "mode", "trigger_step", "matched", "injected", "arm", "trial",
               "initial_perturb", "failure_type", "target_frame", "candidate_valid", "functional", "carry", "hit_step", "dead",
               "post_functional", "post_carry"]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns)
    writer.writeheader()
    for row in rows:
        arms = row["arm_results"]
        for name, trials in arms.items():
            index = ARM_NAMES.index(name) - 1
            candidate = 0 <= index < 3
            for trial in range(len(trials["functional"])):
                writer.writerow(dict(episode_id=row["episode_id"], split=row["split"], mode=row["mode"],
                                     trigger_step=row["trigger_step"], matched=row.get("match"),
                                     injected=row["injected"], initial_perturb=row.get("initial_perturb"),
                                     failure_type=row.get("failure_type"), arm=name, trial=trial,
                                     target_frame=row.get("candidates", [None]*3)[index] if candidate else None,
                                     candidate_valid=row.get("valid", [False]*3)[index] if candidate else True,
                                     **{field: values[trial] for field, values in trials.items()}))
    if rows:
        (out / "paired_episodes.csv").write_text(buffer.getvalue())
    if nominal:
        clean = io.StringIO()
        writer = csv.DictWriter(clean, fieldnames=list(nominal[0]))
        writer.writeheader()
        writer.writerows(nominal)
        (out / "nominal_episodes.csv").write_text(clean.getvalue())


def plot_example(out, test, geometry):
    if not test or geometry is None:
        return False
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Select a descriptive example of the largest disagreement between continuation and a target.
    row = max(test, key=lambda r: np.ptp(outcomes(r, "post_carry")[mask(r)].mean(axis=1)))
    job, group = row["episode_id"].split(":")
    path = out / (job + ".npz")
    if not path.is_file():
        return False
    with np.load(path) as trace:
        books = trace["book"][:, int(group), 0]
        alive = trace["alive"][:, int(group), 0]
    trigger = row["trigger_step"]
    fig, (xy, distance) = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained")
    endpoint = np.asarray(geometry["endpoint"])
    xy.add_patch(plt.Circle(endpoint[:2], 0.10, color="grey", alpha=0.2))
    xy.scatter(*books[trigger, 0, :2], color="black", marker="x", label="Trigger")
    distance.axhline(0.10, color="grey", linestyle=":", label="Endpoint distance threshold")
    for arm in np.flatnonzero(mask(row)):
        stop = np.flatnonzero(~alive[:, arm])
        stop = int(stop[0]) if len(stop) else len(books)
        trajectory = books[trigger:stop, arm]
        line, = xy.plot(*trajectory[:, :2].T, label=ARM_NAMES[arm], lw=1.6)
        error = np.linalg.norm(trajectory - endpoint, axis=-1)
        distance.plot(np.arange(trigger, stop), error, color=line.get_color())
        hit = row["arm_results"][ARM_NAMES[arm]]["hit_step"][0]
        if trigger <= hit < stop:
            distance.scatter(hit, error[hit - trigger], color=line.get_color(), marker="o", s=18)
    xy.set(xlabel="Book x (m)", ylabel="Book y (m)", title="Book paths after the trigger", aspect="equal")
    distance.set(xlabel="Control step", ylabel="Distance to final book position (m)", title="Endpoint distance and handoff")
    xy.legend(fontsize=8)
    distance.legend(fontsize=8)
    fig.savefig(out / "trajectory_example.png", dpi=150)
    plt.close(fig)
    return True


def write_report(out, status=None):
    out = Path(out)
    manifest = json.loads((out / "manifest.json").read_text())
    stages, missing = {}, []
    for job in manifest["jobs"]:
        path = out / (job["name"] + ".json")
        if path.is_file():
            stages[job["name"]] = json.loads(path.read_text())
        else:
            missing.append(job["name"])
    status = status or ("partial" if missing else "complete")
    baseline = benchmark(stages)
    rows = [
        dict(row, episode_id=f"{stage['job']['name']}:{row['group']}", mode=stage["job"]["mode"],
             split=stage["job"]["split"])
        for stage in stages.values() if stage["job"]["kind"] == "paired" for row in stage["rows"]
    ]
    filtered = [row for row in rows if row.get("match") and row.get("all_alive") and any(row["valid"])]
    dev = [row for row in filtered if row["split"] == "dev"]
    test = [row for row in filtered if row["split"] == "test"]
    all_test = [row for row in rows if row["split"] == "test"]
    splits = {}
    for split in ("dev", "test"):
        for mode in ("natural", "impulse"):
            cell = [row for row in rows if row["split"] == split and row["mode"] == mode]
            splits[f"{split}_{mode}"] = dict(total=len(cell), injected=sum(row["injected"] for row in cell),
                                            triggered=sum(row["trigger_step"] >= 0 for row in cell),
                                            matched=sum(row.get("match", False) for row in cell),
                                            usable=sum(row["split"] == split and row["mode"] == mode for row in filtered))
    n_trigger = sum(row["trigger_step"] >= 0 for row in all_test)
    failure_types = {kind: sum(row.get("failure_type") == kind for row in test)
                     for kind in ("off_path", "lead", "lag", "slip_proxy")}
    coverage = dict(splits=splits, test_matched_fraction=len(test) / max(n_trigger, 1),
                    test_failure_types=failure_types)
    results = {key: compare(dev, test, all_test, key) for key in LABELS}
    title, reason = decide(manifest, missing, baseline, coverage, results)
    result = dict(status=status, completed=len(stages), missing=missing, decision=title, reason=reason,
                  baseline=baseline, coverage=coverage, results=results)
    atomic_json(out / "summary.json", result)
    nominal = [dict(start=stage["job"].get("start", 2), **row)
               for stage in stages.values() if stage["job"]["kind"] != "paired" for row in stage["rows"]]
    csv_artifacts(out, rows, nominal)
    lines = [
        "# Fix6 recoverability MVP", "", f"**Decision | {title}**", "", reason, "",
        f"{len(stages)}/{len(manifest['jobs'])} stages complete. Run status is **{status}**.", "",
        "The pilot uses Fix6 as a phase-conditioned recovery controller. Each candidate starts at its selected "
        "reference phase and advances it in real time. Five matched steps confirm physical handoff. A timeout "
        "returns to the original phase clock.", "",
        "## E0 · Nominal continuation", "",
        "| Start | N | v1 strict | v1 paper | Lift | Fell in clip | Functional | Carry |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, cell in baseline["nominal"].items():
        v1 = tuple(cell[k] for k in ("task_success", "paper_success", "lift_success", "fell_in_clip"))
        vals = (*v1, cell["functional"], cell["carry"])
        lines.append(f"| {name} | {cell['n']} | " + " | ".join(percent(value) for value in vals) + " |")
    for name, cell in baseline["real_anchor"].items():
        lines += ["", f"**Real post-grasp states in {name}** ({cell['n']} qualifying episodes). "
                  f"Continuation reached the functional endpoint in {percent(cell['functional'])} and the carry proxy "
                  f"in {percent(cell['carry'])}."]
    lines += ["", f"The phase bank contains {baseline['anchor_bank_size']} physically held anchors from clean development rollouts.",
              "", "## E1 · Prefix matching and trigger coverage", "",
              "| Split | Prefixes | Impulses applied | Triggered | State match | Usable pairs |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name, cell in splits.items():
        lines.append(f"| {name} | {cell['total']} | {cell['injected']} | {cell['triggered']} | {cell['matched']} | {cell['usable']} |")
    if test:
        types = ", ".join(f"{name} {count}" for name, count in failure_types.items())
        lines += ["", f"Held-out usable failures by trigger type are {types}."]
    for key, res in results.items():
        heading = "Held-book functional endpoint" if key == "post_functional" else "Carry-resumption proxy"
        lines += ["", f"## {heading}", "",
                  f"{res['dev_n']} development and {res['test_n']} held-out matched prefixes. "
                  f"Duplicate continuation label disagreement was {percent(res['control_disagreement'])}.", "",
                  "| Method | Held-out success | Natural | Controlled | End-to-end |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        for name, value in res["rates"].items():
            e2e = res["end_to_end"].get("continue_arm" if name == "continue" else name)
            by_mode = [res["rates_by_mode"][mode][name] for mode in ("natural", "impulse")]
            lines.append(f"| {name} | {percent(value)} | {percent(by_mode[0])} | {percent(by_mode[1])} | {percent(e2e)} |")
        lines += ["", "| Paired contrast | Difference | 95% CI |",
                  "| --- | ---: | ---: |"]
        for name, ci in res["contrasts"].items():
            if ci is not None:
                lines.append(f"| {name.replace('_minus_', ' − ')} | {ci['delta']*100:+.1f} pp | "
                             f"[{ci['low']*100:+.1f}, {ci['high']*100:+.1f}] pp |")
        clean = res["clean_contrasts"].get("physical")
        if clean:
            lines.append(f"| physical − continue, clean starts | {clean['delta']*100:+.1f} pp | "
                         f"[{clean['low']*100:+.1f}, {clean['high']*100:+.1f}] pp |")
        optimistic = res["optimistic_headroom"]
        if optimistic:
            lines.append(f"| same-repeat best − best fixed, optimistic | {optimistic['delta']*100:+.1f} pp | "
                         f"[{optimistic['low']*100:+.1f}, {optimistic['high']*100:+.1f}] pp |")
        lines += ["", "| Candidate | Prefixes | Post-failure success | Handoff |",
                  "| --- | ---: | ---: | ---: |"]
        for name, cell in res["candidate_rates"].items():
            lines.append(f"| {name} | {cell['n']} | {percent(cell['rate'])} | "
                         f"{percent(res['candidate_handoff'].get(name))} |")
        lines += ["", "| Estimator | Held-out Brier | NLL |", "| --- | ---: | ---: |"]
        for name, cell in res["calibration"].items():
            if cell["brier"] is not None:
                lines.append(f"| {name} | {cell['brier']:.3f} | {cell['nll']:.3f} |")
    lines += [
        "", "## Interpretation", "",
        "- The task ends holding the book. Functional success requires the book within 10 cm and 30° of the final "
        "reference, elevated and within 30 cm of a wrist for 10 consecutive control steps before a fall or floor drop. "
        "The rotation check accounts for 180° symmetry about the book’s thin axis.",
        "- Carry success requires reaching 80% of the frame-85-to-end carry distance within a 25 cm lateral corridor and "
        "holding for five steps. The paired carry label also requires at least 12 cm of actual forward progress after the trigger.",
        "- A target arm receives credit for a paired success after handoff. End-to-end rates include prefixes that never "
        "triggered, with continuation as the fallback. Those rates cover clean starts with natural failures and starts "
        "scheduled for a post-grasp impulse. The default profile also includes natural shards with initial-book perturbations.",
        "- The learned selectors were fitted on development prefixes. The empirical oracle chooses from the first half of "
        "held-out repeats and is scored on the independent second half. All paired intervals resample original prefixes.",
        "- The same-repeat maximum uses evaluation labels when choosing a target. It is an optimistic diagnostic for "
        "the available candidates and stochastic repeats.",
        "- The impulse arm rebuilds the matching physical and history tensors just before applying the same force "
        "to each replica. Drift is checked again at the trigger. The duplicate continuation captures residual "
        "variation from the simulator and contact solver.",
        "- An adverse result applies to this Fix6 checkpoint, candidate library and controller. A learned goal-conditioned "
        "PPO controller and independent PPO training seeds are outside this pilot.",
    ]
    if plot_example(out, test, baseline["geometry"]):
        lines += ["", "The example shows the first repeat of a held-out prefix selected for candidate outcome variation. "
                  "Dots on the distance plot mark physical handoffs.", "", "![Matched-prefix trajectories](trajectory_example.png)"]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
