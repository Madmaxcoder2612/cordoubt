"""Real-data check: does Cordoubt's gate and "can't tell" rule hold up on MIT-BIH?

Run from the repository root (after python tools/download_mitdb.py):
    python -m cordoubt.evaluate_real

Contains information from the MIT-BIH Arrhythmia Database
(https://physionet.org/content/mitdb/1.0.0/), which is made available under the
ODC Attribution License (https://opendatacommons.org/licenses/by/1-0/).
Full credit and citations: see NOTICE.

Design, in plain words:
* Records are split, never windows: a record (person) is entirely in train,
  calibration or test. Three rotations, so every record is tested once.
* Atrial fibrillation (AF) appears in only seven records, so AF numbers rest on
  few people. Read them with that in mind.
* Because AF is rare, results are reported per class and as a class-balanced
  average, so "always say regular" cannot look good.
* Model, gate and "can't tell" thresholds are trained or fitted on the training
  and calibration records only. The same six faults as in the synthetic study are
  then applied to the unseen test records.
* Two SENSITIVITY checks are reported separately and are not tuned results:
  a sweep of the "can't tell" level alpha on clean data, and a sweep of gate
  strictness on movement and noise. They show what a knob does; they are not
  used to pick a setting that is then reported as the main result.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .abstain import Cordoubt
from .evaluate import precompute
from .faults import FAULTS, apply_fault
from .features import extract_features_batch
from .model import RhythmModel
from .quality import QualityGate, quality_metrics
from .realdata import list_records, load_windows

RESULTS = Path(__file__).resolve().parent.parent / "results"
AF_FOLDS = [["201", "203"], ["202", "219"], ["210", "221", "222"]]
AF_RECORDS = {r for f in AF_FOLDS for r in f}
CONDITIONS = [("none", 0.0)] + [(f, s) for f in FAULTS for s in (0.5, 1.0)]
ALPHAS = (0.02, 0.05, 0.1, 0.2)
MARGINS = (0.5, 1.0, 1.5, 3.0)
MARGIN_CONDITIONS = {("none", 0.0), ("motion", 0.5), ("motion", 1.0), ("noise", 0.5)}
# Gate-margin selection (see select_margin). Candidates, and the validation faults.
# Validation uses DIFFERENT severities from the test (0.5, 1.0) and leaves out drift and
# clipping, so the test shows whether the chosen gate hurts fault types it was not tuned on.
MARGIN_GRID = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0)
VAL_CONDITIONS = [("none", 0.0)] + [(f, s) for f in ("motion", "noise", "dropout", "electrode_off") for s in (0.25, 0.75)]
MIN_CLEAN_ANSWERED = 0.80
NOTICE = (
    "Contains information from the MIT-BIH Arrhythmia Database "
    "(physionet.org/content/mitdb/1.0.0/), which is made available under the "
    "ODC Attribution License (opendatacommons.org/licenses/by/1-0/)."
)


def make_folds(records: list[str]) -> list[list[str]]:
    folds = [[r for r in f if r in records] for f in AF_FOLDS]
    others = [r for r in records if r not in AF_RECORDS]
    for i, r in enumerate(others):
        folds[i % len(folds)].append(r)
    return folds


def _take(data, recs, rng, reg_cap, with_records: bool = False):
    """Stack windows of the given records; cap regular windows per record, keep all AF.

    With with_records=True, also return the record id of every window (used for the
    record-level bootstrap in clinical_summary). The random draws are the same either way.
    """
    X, y, rid = [], [], []
    for r in recs:
        Xr, yr = data[r]
        if len(yr) == 0:
            continue
        reg = np.flatnonzero(yr == 0)
        if len(reg) > reg_cap:
            reg = rng.choice(reg, reg_cap, replace=False)
        idx = np.concatenate([reg, np.flatnonzero(yr == 1)]).astype(int)
        X.append(Xr[idx])
        y.append(yr[idx])
        rid.append(np.full(len(idx), r))
    if with_records:
        return np.concatenate(X), np.concatenate(y), np.concatenate(rid)
    return np.concatenate(X), np.concatenate(y)


CLINICAL_SETTINGS = [("main", "none", 0.0), ("validated", "none", 0.0), ("main", "motion", 1.0), ("validated", "motion", 1.0)]
N_BOOT = 2000


def clinical_rates(y, naive, answered, label) -> dict[str, float]:
    """Screening numbers in clinical terms, per 100 windows of each true class.

    AF is the condition being screened for (positive class).
    * naive_sensitivity: share of AF windows the naive model calls AF.
    * naive_specificity: share of regular windows the naive model calls regular.
    * For Cordoubt every window ends in exactly one of three outcomes, so per class
      the three shares add up to 1: AF windows are flagged as AF, sent to
      "can't tell", or missed (called regular); regular windows are cleared as
      regular, sent to "can't tell", or raised as a false alarm (called AF).
    * Sensitivity and specificity among answered windows are also given, but they
      hide the refusals, so read them together with the "can't tell" shares.
    """
    af, reg = y == 1, y == 0
    out = {
        "naive_sensitivity": float(np.mean(naive[af] == 1)),
        "naive_specificity": float(np.mean(naive[reg] == 0)),
        "af_flagged": float(np.mean(answered[af] & (label[af] == 1))),
        "af_cant_tell": float(np.mean(~answered[af])),
        "af_missed": float(np.mean(answered[af] & (label[af] == 0))),
        "regular_cleared": float(np.mean(answered[reg] & (label[reg] == 0))),
        "regular_cant_tell": float(np.mean(~answered[reg])),
        "regular_false_alarm": float(np.mean(answered[reg] & (label[reg] == 1))),
    }
    a_af, a_reg = answered & af, answered & reg
    out["sensitivity_among_answered"] = float(np.mean(label[a_af] == 1)) if a_af.any() else float("nan")
    out["specificity_among_answered"] = float(np.mean(label[a_reg] == 0)) if a_reg.any() else float("nan")
    return out


def clinical_summary(pooled, seed: int = 11, n_boot: int = N_BOOT) -> list[dict]:
    """Clinical numbers with 95% record-level bootstrap intervals.

    Windows from one record are not independent, so the interval resamples RECORDS,
    not windows: AF records and the other records are resampled separately (with
    replacement), so every bootstrap sample keeps AF in it. With AF in only seven
    records the AF intervals are wide; that width is the honest answer.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for kind, fault, sev in CLINICAL_SETTINGS:
        p = pooled.get((kind, None, fault, sev))
        if p is None:
            continue
        y = np.concatenate(p["y"])
        naive = np.concatenate(p["naive"])
        ans = np.concatenate(p["answered"])
        lab = np.concatenate(p["label"])
        rec = np.concatenate(p["rec"])
        point = clinical_rates(y, naive, ans, lab)
        recs_af = sorted({r for r in rec if r in AF_RECORDS})
        recs_other = sorted({r for r in rec if r not in AF_RECORDS})
        by_rec = {r: np.flatnonzero(rec == r) for r in set(rec)}
        boots = {k: [] for k in point}
        for _ in range(n_boot):
            pick = list(rng.choice(recs_af, len(recs_af))) + list(rng.choice(recs_other, len(recs_other)))
            idx = np.concatenate([by_rec[r] for r in pick])
            b = clinical_rates(y[idx], naive[idx], ans[idx], lab[idx])
            for k, v in b.items():
                boots[k].append(v)
        for k, v in point.items():
            arr = np.array(boots[k], dtype=float)
            arr = arr[~np.isnan(arr)]
            lo, hi = (np.percentile(arr, [2.5, 97.5]) if len(arr) else (np.nan, np.nan))
            rows.append({"setting": kind, "fault": fault, "severity": sev, "measure": k,
                         "value": v, "ci95_low": float(lo), "ci95_high": float(hi),
                         "n_af_windows": int((y == 1).sum()), "n_regular_windows": int((y == 0).sum()),
                         "n_af_records": len(recs_af), "n_other_records": len(recs_other)})
    return rows


def _summarise(p) -> dict[str, float]:
    y = np.concatenate(p["y"])
    naive = np.concatenate(p["naive"])
    ans = np.concatenate(p["answered"])
    lab = np.concatenate(p["label"])
    row: dict[str, float] = {"n_regular": int((y == 0).sum()), "n_af": int((y == 1).sum())}
    for c, name in ((0, "regular"), (1, "af")):
        m = y == c
        wrong = ans[m] & (lab[m] != y[m])
        row[f"naive_wrong_{name}"] = float(np.mean(naive[m] != y[m]))
        row[f"cordoubt_answered_{name}"] = float(np.mean(ans[m]))
        row[f"cordoubt_wrong_{name}"] = float(np.mean(wrong))
        row[f"cordoubt_error_among_answered_{name}"] = float(np.sum(wrong) / np.sum(ans[m])) if ans[m].any() else float("nan")
    for k in ("naive_wrong", "cordoubt_wrong", "cordoubt_answered"):
        row[f"{k}_balanced"] = (row[f"{k}_regular"] + row[f"{k}_af"]) / 2
    row["cordoubt_error_among_answered_balanced"] = float(
        np.nanmean([row["cordoubt_error_among_answered_regular"], row["cordoubt_error_among_answered_af"]])
    )
    return row


def select_margin(model, gates, Xca, yca, feats_ca, rng):
    """Pick the gate margin on calibration records only, never on test records.

    For every candidate margin: build Cordoubt, damage the calibration windows with the
    validation faults, and average the class-balanced wrong-answer rate over all of
    them (clean included). A candidate is allowed only if it still answers at least
    MIN_CLEAN_ANSWERED of clean windows (class-balanced), so refusing everything cannot
    win. Lowest average wrong rate wins; ties go to the looser (larger) margin.
    Returns (chosen margin, table of candidates).
    """
    pre = {}
    for fault, sev in VAL_CONDITIONS:
        Xf = Xca if fault == "none" else np.array([apply_fault(x, fault, sev, rng) for x in Xca])
        pre[(fault, sev)] = precompute(Xf)
    table = []
    for m in sorted(gates):
        s = Cordoubt(model, gates[m], alpha=0.1, class_conditional=True).calibrate(feats_ca, yca)
        wrongs, clean_ans = [], 0.0
        for cond, (metrics, feats) in pre.items():
            dec = [s.decide_from(a, b) for a, b in zip(metrics, feats)]
            ans = np.array([d.label is not None for d in dec])
            lab = np.array([d.label if d.label is not None else -1 for d in dec])
            wrongs.append(np.mean([np.mean(ans[yca == c] & (lab[yca == c] != c)) for c in (0, 1)]))
            if cond == ("none", 0.0):
                clean_ans = float(np.mean([np.mean(ans[yca == c]) for c in (0, 1)]))
        table.append({"margin": m, "val_wrong_avg": float(np.mean(wrongs)), "val_clean_answered": clean_ans})
    allowed = [t for t in table if t["val_clean_answered"] >= MIN_CLEAN_ANSWERED] or table
    best = min(allowed, key=lambda t: (round(t["val_wrong_avg"], 6), -t["margin"]))
    return best["margin"], table


def run(seed: int = 5):
    rng = np.random.default_rng(seed)
    rng_val = np.random.default_rng(seed + 99)  # separate stream: validation never touches the test draws
    selections = []
    records = list_records()
    data = {r: load_windows(r) for r in records}
    folds = make_folds(records)
    keys = set()
    pooled: dict[tuple, dict] = {}

    def add(key, y, naive, decisions):
        p = pooled.setdefault(key, {"y": [], "naive": [], "answered": [], "label": [], "rec": []})
        p["rec"].append(rte)
        p["y"].append(y)
        p["naive"].append(naive)
        p["answered"].append(np.array([d.label is not None for d in decisions]))
        p["label"].append(np.array([d.label if d.label is not None else -1 for d in decisions]))
        keys.add(key)

    for i, test_recs in enumerate(folds):
        rest = [r for j, f in enumerate(folds) if j != i for r in f]
        af_rest = sorted(r for r in rest if r in AF_RECORDS)
        reg_rest = sorted(r for r in rest if r not in AF_RECORDS)
        cal_recs = af_rest[::3] + reg_rest[::4]
        train_recs = [r for r in rest if r not in cal_recs]
        Xtr, ytr = _take(data, train_recs, rng, 120)
        Xca, yca = _take(data, cal_recs, rng, 60)
        Xte, yte, rte = _take(data, test_recs, rng, 60, with_records=True)
        assert not set(train_recs) & set(test_recs) and not set(cal_recs) & set(test_recs)
        model = RhythmModel(class_weight="balanced").fit(extract_features_batch(Xtr), ytr)
        feats_ca = extract_features_batch(Xca)
        rows_tr = [quality_metrics(x) for x in Xtr]
        gates = {m: QualityGate(margin=m).fit_metrics(rows_tr) for m in MARGIN_GRID}
        chosen, table = select_margin(model, gates, Xca, yca, feats_ca, rng_val)
        selections += [{"fold": i, "chosen": chosen == t["margin"], **t} for t in table]
        validated = Cordoubt(model, gates[chosen], alpha=0.1, class_conditional=True).calibrate(feats_ca, yca)
        main = Cordoubt(model, gates[1.5], alpha=0.1, class_conditional=True).calibrate(feats_ca, yca)
        alpha_v = {a: Cordoubt(model, gates[1.5], alpha=a, class_conditional=True).calibrate(feats_ca, yca) for a in ALPHAS}
        margin_v = {m: Cordoubt(model, gates[m], alpha=0.1, class_conditional=True).calibrate(feats_ca, yca) for m in MARGINS}
        print(
            f"fold {i}: train {len(ytr)} (AF {int(ytr.sum())}), cal {len(yca)} (AF {int(yca.sum())}), "
            f"test {len(yte)} (AF {int(yte.sum())}), AF test records {[r for r in test_recs if r in AF_RECORDS]}",
            flush=True,
        )
        for cond in CONDITIONS:
            fault, sev = cond
            Xf = Xte if fault == "none" else np.array([apply_fault(x, fault, sev, rng) for x in Xte])
            metrics, feats = precompute(Xf)
            naive = model.predict(feats)

            def decide(s):
                return [s.decide_from(m, f) for m, f in zip(metrics, feats)]

            add(("main", None, fault, sev), yte, naive, decide(main))
            add(("validated", None, fault, sev), yte, naive, decide(validated))
            if cond == ("none", 0.0):
                for a, s in alpha_v.items():
                    add(("alpha", a, fault, sev), yte, naive, decide(s))
            if cond in MARGIN_CONDITIONS:
                for m, s in margin_v.items():
                    add(("margin", m, fault, sev), yte, naive, decide(s))
    rows = []
    for (kind, param, fault, sev), p in sorted(pooled.items(), key=lambda kv: (kv[0][0], str(kv[0][1]), kv[0][2], kv[0][3])):
        rows.append({"kind": kind, "param": param if param is not None else "", "fault": fault, "severity": sev, **_summarise(p)})
    return rows, selections, clinical_summary(pooled)


def _write_csv(path: Path, rows) -> None:
    with open(path, "w", newline="") as f:
        f.write(f"# {NOTICE}\n# Parse with pandas.read_csv(path, comment='#').\n")
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


def save(rows, selections=None, out_dir: Path = RESULTS, clinical=None) -> None:
    out_dir.mkdir(exist_ok=True)
    if clinical:
        _write_csv(out_dir / "real_mitdb_clinical.csv", clinical)
    main = [r for r in rows if r["kind"] == "main"]
    validated = [r for r in rows if r["kind"] == "validated"]
    sens = [r for r in rows if r["kind"] in ("alpha", "margin")]
    _write_csv(out_dir / "real_mitdb_results.csv", main)
    _write_csv(out_dir / "real_mitdb_sensitivity.csv", sens)
    if validated:
        _write_csv(out_dir / "real_mitdb_validated.csv", validated)
    if selections:
        _write_csv(out_dir / "real_mitdb_margin_selection.csv", selections)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    clean = next(r for r in main if r["fault"] == "none")
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.6), sharey=True)
    for ax, fault in zip(axes.ravel(), FAULTS):
        sub = [clean] + [r for r in main if r["fault"] == fault]
        s = [0.0] + [r["severity"] for r in sub[1:]]
        ax.plot(s, [r["naive_wrong_balanced"] for r in sub], "o-", color="#c0392b", label="naive: wrong answers")
        ax.plot(s, [r["cordoubt_wrong_balanced"] for r in sub], "o-", color="#2c7a4b", label="Cordoubt: wrong answers")
        ax.plot(s, [r["cordoubt_answered_balanced"] for r in sub], "--", color="#555555", label="Cordoubt: answered")
        ax.set_title(fault)
        ax.set_xlabel("fault severity")
        ax.set_xticks([0.0, 0.5, 1.0])
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel("class-balanced share of windows")
    axes[1, 0].set_ylabel("class-balanced share of windows")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.03), ncol=3, fontsize=9, frameon=False)
    fig.suptitle("Real ECG (MIT-BIH): regular rhythm vs atrial fibrillation, records never seen in training")
    fig.text(0.5, 0.012, NOTICE, ha="center", fontsize=6.5)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(out_dir / "real_mitdb_fault_sweep.png", dpi=130)
    plt.close(fig)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6))
    al = sorted((r for r in sens if r["kind"] == "alpha"), key=lambda r: r["param"])
    a1.plot([r["cordoubt_answered_balanced"] for r in al], [r["cordoubt_error_among_answered_balanced"] for r in al], "o-", color="#2c7a4b", label="Cordoubt, alpha 0.02 to 0.2")
    for r in al:
        a1.annotate(f"alpha {r['param']}", (r["cordoubt_answered_balanced"], r["cordoubt_error_among_answered_balanced"]), textcoords="offset points", xytext=(5, 5), fontsize=8)
    a1.plot([1.0], [clean["naive_wrong_balanced"]], "s", color="#c0392b", label="naive (always answers)")
    a1.set_xlabel("share of windows answered (class-balanced)")
    a1.set_ylabel("error among answered (class-balanced)")
    a1.set_title("Clean real data: asking Cordoubt to be pickier")
    a1.grid(alpha=0.3)
    a1.legend(fontsize=8)
    for fault, sev, color in (("motion", 0.5, "#a23b8c"), ("motion", 1.0, "#b9770e"), ("noise", 0.5, "#1f5f8b")):
        mg = sorted((r for r in sens if r["kind"] == "margin" and r["fault"] == fault and r["severity"] == sev), key=lambda r: r["param"])
        a2.plot([r["param"] for r in mg], [r["cordoubt_answered_balanced"] for r in mg], "--", color=color)
        a2.plot([r["param"] for r in mg], [r["cordoubt_wrong_balanced"] for r in mg], "o-", color=color, label=f"{fault} {sev}: wrong (solid), answered (dashed)")
    a2.set_xlabel("gate margin (smaller = stricter)")
    a2.set_ylabel("class-balanced share of windows")
    a2.set_title("Sensitivity: gate strictness on movement and noise")
    a2.set_ylim(0, 1.02)
    a2.grid(alpha=0.3)
    a2.legend(fontsize=7)
    fig.text(0.5, 0.01, NOTICE, ha="center", fontsize=6.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out_dir / "real_mitdb_sensitivity.png", dpi=130)
    plt.close(fig)

    if validated:
        vclean = next(r for r in validated if r["fault"] == "none")
        fig, axes = plt.subplots(2, 3, figsize=(11, 6.6), sharey=True)
        for ax, fault in zip(axes.ravel(), FAULTS):
            d = [clean] + [r for r in main if r["fault"] == fault]
            v = [vclean] + [r for r in validated if r["fault"] == fault]
            s = [0.0] + [r["severity"] for r in d[1:]]
            ax.plot(s, [r["naive_wrong_balanced"] for r in d], "o-", color="#c0392b", label="naive: wrong")
            ax.plot(s, [r["cordoubt_wrong_balanced"] for r in d], "o-", color="#2c7a4b", label="Cordoubt default gate: wrong")
            ax.plot(s, [r["cordoubt_wrong_balanced"] for r in v], "o-", color="#1f5f8b", label="Cordoubt validated gate: wrong")
            ax.plot(s, [r["cordoubt_answered_balanced"] for r in d], "--", color="#2c7a4b", alpha=0.6, label="default gate: answered")
            ax.plot(s, [r["cordoubt_answered_balanced"] for r in v], "--", color="#1f5f8b", alpha=0.6, label="validated gate: answered")
            ax.set_title(fault)
            ax.set_xlabel("fault severity")
            ax.set_xticks([0.0, 0.5, 1.0])
            ax.set_ylim(0, 1.02)
            ax.grid(alpha=0.3)
        axes[0, 0].set_ylabel("class-balanced share of windows")
        axes[1, 0].set_ylabel("class-balanced share of windows")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.03), ncol=3, fontsize=8.5, frameon=False)
        fig.suptitle("Real ECG (MIT-BIH): gate margin chosen on separate records, tested on untouched records")
        fig.text(0.5, 0.012, NOTICE, ha="center", fontsize=6.5)
        fig.tight_layout(rect=(0, 0.12, 1, 1))
        fig.savefig(out_dir / "real_mitdb_validated.png", dpi=130)
        plt.close(fig)


if __name__ == "__main__":
    out, sel, clin = run()
    save(out, sel, clinical=clin)
    print("clinical numbers (95% record-level bootstrap):")
    for c in clin:
        print(f"  {c['setting']:>9s} {c['fault']:>6s} {c['severity']:.1f} {c['measure']:>27s} {c['value']:.3f} [{c['ci95_low']:.3f}, {c['ci95_high']:.3f}]")
    for fold in sorted({s["fold"] for s in sel}):
        picked = next(s for s in sel if s["fold"] == fold and s["chosen"])
        print(f"fold {fold}: validation chose margin {picked['margin']} (avg wrong {picked['val_wrong_avg']:.3f}, clean answered {picked['val_clean_answered']:.3f})")
    cols = ["kind", "param", "fault", "severity", "naive_wrong_balanced", "cordoubt_answered_balanced", "cordoubt_wrong_balanced", "cordoubt_error_among_answered_balanced"]
    print(" ".join(f"{c[:15]:>15s}" for c in cols))
    for r in [x for x in out if x["kind"] in ("main", "validated")]:
        print(" ".join(f"{r[c]:15.3f}" if isinstance(r[c], float) else f"{str(r[c]):>15s}" for c in cols))
    print(f"windows: regular {out[0]['n_regular']}, AF {out[0]['n_af']}")
