import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.environ.get("RESULTS_DIR", os.path.join(ROOT, "results"))
F = os.environ.get("FIG_DIR", os.path.join(ROOT, "figures"))
os.makedirs(F, exist_ok=True)
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
GENRES = ["blues", "classical", "country", "disco", "hiphop", "jazz", "metal", "pop", "reggae", "rock"]
macros = {}


def load(name):
    return pd.read_csv(os.path.join(R, name))


def has(name):
    return os.path.exists(os.path.join(R, name))


def num(d, metric):
    d = d[d.metric == metric].copy()
    d["value"] = d.value.astype(float)
    return d


def boot(v, n=2000, seed=0):
    v = np.asarray(v, float)
    m = np.random.default_rng(seed).choice(v, (n, len(v))).mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def ci(v, fmt="{:.2f}"):
    lo, hi = boot(v)
    return f"[{fmt.format(lo)}, {fmt.format(hi)}]"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(F, name))
    plt.close(fig)


def table(name, rows):
    open(os.path.join(F, name), "w").write("\n".join(rows))


def tempo():
    d = load("tempo_gtzan.csv")
    if has("tempo_compare.csv"):
        d = pd.concat([d, load("tempo_compare.csv")])
    t = num(d, "acc1").groupby("method").value.mean() * 100
    t2 = num(d, "acc2").groupby("method").value.mean() * 100
    oc = d[d.metric == "octave"].groupby(["method", "value"]).size().unstack(fill_value=0)
    sec = num(d, "seconds").groupby("method").value.mean() * 1000
    n = d.track.nunique()
    macros["NTempo"] = n
    rows = []
    names = (("ioi_hist", "IOI histogram"), ("autocorr", "Autocorr. (PI1)"), ("autocorr+pulse", "+ pulse trains (PI3)"),
             ("autocorr+prior", "+ octave decision (PI5)"), ("autocorr+pulse+prior", "+ pulse + octave dec."),
             ("librosa", "librosa"), ("madmom", "madmom"))
    for m, name in names:
        if m in t:
            o = oc.loc[m]
            rows.append(f"{name} & {t[m]:.1f} & {t2[m]:.1f} & {100*o.get('half',0)/n:.1f} & {100*o.get('double',0)/n:.1f} & {sec[m]:.1f} \\\\")
    table("tab_tempo.tex", rows)
    for key, m in (("AC", "autocorr"), ("Pulse", "autocorr+pulse"), ("Prior", "autocorr+prior"), ("PulsePrior", "autocorr+pulse+prior"),
                   ("IOI", "ioi_hist"), ("Librosa", "librosa"), ("Madmom", "madmom")):
        macros[f"AccOne{key}"] = f"{t.get(m, np.nan):.1f}"
        macros[f"AccTwo{key}"] = f"{t2.get(m, np.nan):.1f}"
    macros["HalfAC"] = f"{100*oc.loc['autocorr'].get('half',0)/n:.1f}"
    macros["MadmomMs"] = f"{sec.get('madmom', np.nan)/1000:.1f}"
    macros["LibrosaMs"] = f"{sec.get('librosa', np.nan):.0f}"
    a = num(d, "acc1")
    fig, ax = plt.subplots(figsize=(3.4, 1.55))
    i = np.arange(len(GENRES))
    ms = [(m, lab, c) for m, lab, c in (("autocorr", "autocorr.", "0.85"), ("autocorr+prior", "+ octave dec.", "0.5"), ("madmom", "madmom", "0.15")) if m in t]
    w = 0.8 / len(ms)
    for k, (m, lab, c) in enumerate(ms):
        g = a[a.method == m].groupby("genre").value.mean() * 100
        ax.bar(i + (k - (len(ms) - 1) / 2) * w, [g.get(x, np.nan) for x in GENRES], w, color=c, label=lab, edgecolor="k", linewidth=0.3)
    ax.set_xticks(i); ax.set_xticklabels([g[:4] for g in GENRES], rotation=45)
    ax.set_ylabel("Acc1 (%)"); ax.set_ylim(0, 125); ax.set_yticks([0, 50, 100])
    ax.legend(frameon=False, ncol=3, fontsize=6, loc="upper center")
    save(fig, "fig_tempo_genre.pdf")


def tempo_change():
    d = load("tempo_change.csv")
    a = num(d[d.method == "autocorr+prior"], "acc1")
    a2 = num(d[d.method == "autocorr+prior"], "acc2")
    fac = sorted(a.condition.unique(), key=lambda c: float(c.split("_")[1]))
    x = [float(c.split("_")[1]) for c in fac]
    fig, ax = plt.subplots(1, 2, figsize=(3.4, 1.5))
    extra = [load(n) for n in ("tempo_change_librosa.csv", "tempo_change_madmom.csv") if has(n)]
    allm = pd.concat([d] + extra)
    for m, lab, st in (("autocorr+prior", "ours", "o-"), ("librosa", "librosa", "s--"), ("madmom", "madmom", "^:")):
        am = num(allm[allm.method == m], "acc1")
        if len(am):
            mean = [am[am.condition == c].value.mean() * 100 for c in fac]
            err = np.array([boot(am[am.condition == c].value * 100) for c in fac]).T
            ax[0].errorbar(x, mean, yerr=[np.array(mean) - err[0], err[1] - np.array(mean)], fmt=st, color="k" if m == "autocorr+prior" else "0.5", ms=3, lw=0.8, capsize=1.5, label=lab)
            macros[f"Stretch{lab.capitalize()}Min"] = f"{min(mean):.0f}"; macros[f"Stretch{lab.capitalize()}Max"] = f"{max(mean):.0f}"
            pv = am.pivot_table(index="track", columns="condition", values="value")
            for fc, kk in (("stretch_0.8", "Slow"), ("stretch_1.2", "Fast")):
                diff = (pv[fc] - pv["stretch_1.0"]) * 100
                macros[f"Stretch{lab.capitalize()}{kk}Diff"] = f"{diff.mean():+.0f}"; macros[f"Stretch{lab.capitalize()}{kk}CI"] = ci(diff, "{:.0f}")
    ax[0].set_xlabel("stretch factor"); ax[0].set_ylabel("Acc1 (%)"); ax[0].set_ylim(0, 105); ax[0].legend(frameon=False, fontsize=5.5, loc="lower center")
    loc = num(d[d.method.str.startswith("local_")], "rel_err")
    wins = sorted(loc.method.unique(), key=lambda m: int(m.split("_")[1][:-1]))
    med = {w: loc[loc.method == w].value.median() * 100 for w in wins}
    ax[1].bar([w.split("_")[1] for w in wins], [med[w] for w in wins], color="0.6")
    ax[1].set_xlabel("window length"); ax[1].set_ylabel("rel. error (%)")
    save(fig, "fig_tempo_change.pdf")
    macros["AccOneStretchMin"] = f"{min(a[a.condition == c].value.mean() * 100 for c in fac):.1f}"
    macros["AccOneStretchMax"] = f"{max(a[a.condition == c].value.mean() * 100 for c in fac):.1f}"
    for w in wins:
        v = loc[loc.method == w].value * 100
        k = {"local_4s": "Four", "local_6s": "Six", "local_8s": "Eight", "local_12s": "Twelve"}[w]
        macros[f"RelErrMean{k}"] = f"{v.mean():.0f}"; macros[f"RelErrPNinety{k}"] = f"{np.percentile(v, 90):.0f}"
        macros[f"RelErrBad{k}"] = f"{100*(v > 4).mean():.0f}"
    macros["RelErrFour"] = f"{med.get('local_4s', np.nan):.1f}"
    macros["RelErrTwelve"] = f"{med.get('local_12s', np.nan):.1f}"
    sp = d[d.condition.str.startswith("splice")]
    macros["SpliceMAE"] = f"{num(sp, 'mae_bpm').value.median():.1f}"
    st = num(sp, "settle_s").value
    macros["SettleMed"] = f"{st.median():.1f}"
    macros["SettleFrac"] = f"{100*st.notna().mean():.0f}"
    macros["SettleMean"] = f"{st.mean():.1f}"; macros["SettleNever"] = int(st.isna().sum())
    macros["SpliceMAEMean"] = f"{num(sp, 'mae_bpm').value.mean():.1f}"
    macros["NChange"] = d.track.nunique()
    if has("tempo_change_detect.csv"):
        e = num(load("tempo_change_detect.csv"), "abs_err_s")
        for key, m in (("Fold", "change_folded"), ("Raw", "change_raw")):
            v = e[e.method == m].value
            macros[f"Det{key}Med"] = f"{v.median():.1f}"
            macros[f"Det{key}Two"] = f"{100*(v <= 2).mean():.0f}"
            macros[f"Det{key}Mean"] = f"{v.mean():.1f}"; macros[f"Det{key}PNinety"] = f"{np.percentile(v, 90):.1f}"


def giantsteps():
    # same table as GTZAN, for the 664 GiantSteps EDM clips
    d = load("tempo_giantsteps.csv")
    # a few v2 labels are 0 BPM (no steady tempo): leave those tracks out
    ref = num(d, "ref_bpm")
    d = d[~d.track.isin(ref[ref.value <= 0].track)]
    t = num(d, "acc1").groupby("method").value.mean() * 100
    t2 = num(d, "acc2").groupby("method").value.mean() * 100
    oc = d[d.metric == "octave"].groupby(["method", "value"]).size().unstack(fill_value=0)
    n = d.track.nunique()
    macros["NGiant"] = n
    rows = []
    for m, name in (("ioi_hist", "IOI histogram"), ("autocorr", "Autocorr."), ("autocorr+pulse", "+ pulse trains"),
                    ("autocorr+prior", "+ octave decision"), ("autocorr+pulse+prior", "+ pulse + octave dec."),
                    ("librosa", "librosa"), ("madmom", "madmom")):
        if m in t:
            o = oc.loc[m]
            rows.append(f"{name} & {t[m]:.1f} & {t2[m]:.1f} & {100*o.get('half',0)/n:.1f} & {100*o.get('double',0)/n:.1f} \\\\")
    table("tab_giantsteps.tex", rows)
    for key, m in (("AC", "autocorr"), ("Prior", "autocorr+prior"), ("PulsePrior", "autocorr+pulse+prior"), ("Librosa", "librosa"), ("Madmom", "madmom")):
        if m in t:
            macros[f"GSAccOne{key}"] = f"{t[m]:.1f}"
            macros[f"GSAccTwo{key}"] = f"{t2[m]:.1f}"
    macros["GSHalfPrior"] = f"{100*oc.loc['autocorr+prior'].get('half',0)/n:.1f}"
    macros["GSDoublePrior"] = f"{100*oc.loc['autocorr+prior'].get('double',0)/n:.1f}"
    # share of tracks where librosa picks two thirds of the true tempo (a 3:2 error Acc2 does not forgive)
    if "librosa" in t:
        lib = d[d.method == "librosa"]
        ratio = num(lib, "bpm").set_index("track").value / num(lib, "ref_bpm").set_index("track").value
        macros["GSTwoThirdLibrosa"] = f"{100*(abs(ratio - 2/3) < 0.04*2/3).mean():.1f}"


def tempo_ramp():
    # gradual tempo change: median error of the local estimators, plain and octave-folded
    d = load("tempo_ramp.csv")
    e = num(d, "rel_err").groupby("method").value.median() * 100
    ef = num(d, "rel_err_folded").groupby("method").value.median() * 100
    names = [m for m in ("local_4s", "local_6s", "local_8s", "librosa_local") if m in e]
    labels = {"local_4s": "ours 4 s", "local_6s": "ours 6 s", "local_8s": "ours 8 s", "librosa_local": "librosa"}
    fig, ax = plt.subplots(figsize=(3.4, 1.4))
    i = np.arange(len(names))
    ax.bar(i - 0.2, [e[m] for m in names], 0.4, color="0.75", edgecolor="k", linewidth=0.3, label="error")
    ax.bar(i + 0.2, [ef[m] for m in names], 0.4, color="0.3", edgecolor="k", linewidth=0.3, label="octave-folded error")
    ax.set_xticks(i); ax.set_xticklabels([labels[m] for m in names])
    ax.set_ylabel("median rel. error (%)"); ax.legend(frameon=False, fontsize=6)
    save(fig, "fig_ramp.pdf")
    for m, k in (("local_4s", "Four"), ("local_6s", "Six"), ("local_8s", "Eight"), ("librosa_local", "Lib")):
        if m in e:
            macros[f"RampErr{k}"] = f"{e[m]:.1f}"
            macros[f"RampFold{k}"] = f"{ef[m]:.1f}"
    det = num(d, "abs_err_mid_s").value
    macros["RampDetMed"] = f"{det.median():.1f}"
    macros["NRamp"] = d.track.nunique()


def splice_example():
    sys.path.insert(0, ROOT)
    from src.common import data
    from src.common.features import onset_envelope
    from src.tempo_change.stretch import splice
    from src.tempo_change.local_tempo import local_tempo
    from src.tempo_change.detect import detect_change
    t = "rock.00004" if "rock.00004" in data.split("test") else data.split("test")[-1]
    x = data.load_audio(data.audio_path(t))
    ref = data.ref_tempo(data.load_beats(t)[0])
    y, cut = splice(x, 0.85, 1.15, 15.0)
    env = onset_envelope(y)
    fig, ax = plt.subplots(figsize=(3.4, 1.75))
    for w, c in ((4.0, "0.65"), (12.0, "0.35")):
        times, bpms = local_tempo(env, w)
        ax.plot(times, bpms, "o-", ms=2, lw=0.8, color=c, label=f"{int(w)} s window")
    times, bpms = local_tempo(env, 6.0)
    ax.plot(times, bpms, "o-", ms=2, lw=1, color="k", label="6 s window")
    tt = np.linspace(0, len(y) / data.SR, 200)
    ax.plot(tt, np.where(tt < cut, ref * 0.85, ref * 1.15), ls="--", color="r", lw=0.8, label="true tempo")
    ax.axvline(detect_change(times, bpms), color="b", ls=":", lw=0.9, label="detected change")
    ax.set_xlabel(f"time (s), {t}"); ax.set_ylabel("BPM")
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=6, ncol=3, loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.8))
    fig.savefig(os.path.join(F, "fig_splice.pdf"))
    plt.close(fig)


def beats():
    dp = load("dp_gtzan.csv")
    est = num(dp[dp.condition == "est_tempo"], "F")
    tights = sorted({int(m[8:]) for m in est.method})
    best = max(tights, key=lambda k: est[est.method == f"dp_tight{k}"].value.mean())
    macros["BestTight"] = best
    fig, ax = plt.subplots(figsize=(3.4, 1.3))
    ax.plot(tights, [est[est.method == f"dp_tight{k}"].value.mean() for k in tights], "o-", color="k")
    ax.set_xscale("log"); ax.set_xlabel("tightness $\\alpha$"); ax.set_ylabel("mean F")
    save(fig, "fig_tightness.pdf")
    sources = [("DP, estimated tempo", dp[(dp.method == "dp_tight100") & (dp.condition == "est_tempo")], "0.2"),
               ("DP, oracle tempo", dp[(dp.method == "dp_tight100") & (dp.condition == "oracle_tempo")], None)]
    if has("dp_validation.csv"):
        v = load("dp_validation.csv")
        sources.append(("librosa beat\\_track", v[v.method == "librosa_beat_track"], None))
    nnm = load("nn_madmom.csv") if has("nn_madmom.csv") else None
    if nnm is not None:
        sources.append(("madmom RNN + DBN", nnm[nnm.method == "madmom_rnn_dbn"], "0.85"))
    nn = load("nn_gtzan.csv")
    sources.append(("MLP + peak picking", nn, "0.55"))
    if nnm is not None:
        sources.append(("MLP + DBN", nnm[nnm.method == "mlp_dbn"], "1.0"))
    # Mani's final-week rows: TCN with both decoders, and madmom's activation decoded with the 1D state space
    if has("tcn_gtzan.csv"):
        tcn = load("tcn_gtzan.csv")
        for lab, m in (("TCN + peak picking", "tcn_peak"), ("TCN + DBN", "tcn_dbn"), ("madmom RNN + 1D state space", "madmom_1dss")):
            sources.append((lab, tcn[tcn.method == m], None))
    rows, gen = [], {}
    for lab, fr, col in sources:
        vals = [num(fr, m).value.mean() for m in ("F", "CMLt", "AMLt")]
        rows.append(f"{lab} & " + " & ".join(f"{x:.3f}" for x in vals) + " \\\\")
        gen[lab] = (num(fr, "F").groupby("genre").value.mean(), col, vals)
    table("tab_beats.tex", rows)
    key = {"DP, estimated tempo": "DP", "DP, oracle tempo": "DPOracle", "librosa beat\\_track": "Lib", "madmom RNN + DBN": "Mad",
           "MLP + peak picking": "NN", "MLP + DBN": "NNDBN", "TCN + peak picking": "TabTCN", "TCN + DBN": "TabTCNDBN",
           "madmom RNN + 1D state space": "TabMadSS"}
    for lab, (_, _, vals) in gen.items():
        macros[f"{key[lab]}F"], macros[f"{key[lab]}CML"], macros[f"{key[lab]}AML"] = (f"{x:.2f}" for x in vals)
    macros["NBeat"] = nn.track.nunique()
    macros["NNFullSentence"] = ""
    if has("nn_gtzan_full.csv"):
        full = num(load("nn_gtzan_full.csv"), "F").value.mean()
        macros["NNFullSentence"] = f"Training on all 639 readable training and validation clips gives F = {full:.2f} with peak picking, against {num(nn, 'F').value.mean():.2f} with 160 clips, so more data helps only a little."
    plot = [(lab, g, c) for lab, (g, c, _) in gen.items() if c is not None]
    fig, ax = plt.subplots(figsize=(3.4, 1.6))
    i = np.arange(len(GENRES)); w = 0.8 / len(plot)
    for k, (lab, g, c) in enumerate(plot):
        ax.bar(i + (k - (len(plot) - 1) / 2) * w, [g.get(x, np.nan) for x in GENRES], w, label=lab.replace("\\", ""), color=c, edgecolor="k", linewidth=0.3)
    ax.set_xticks(i); ax.set_xticklabels([g[:4] for g in GENRES], rotation=45)
    ax.set_ylabel("F-measure"); ax.set_ylim(0, 1.45); ax.set_yticks([0, 0.5, 1])
    ax.legend(frameon=False, ncol=2, fontsize=6, loc="upper center")
    save(fig, "fig_genre_f.pdf")
    if has("dp_validation.csv"):
        v = load("dp_validation.csv")
        ag = num(v[(v.method == "dp_vs_librosa") & (v.condition == "same_env_same_tempo_smoothed")], "agreement_F")
        macros["AgreeMed"] = f"{ag.value.median():.2f}"
        macros["AgreeShare"] = f"{100*(ag.value >= 0.95).mean():.0f}"
        ag0 = num(v[(v.method == "dp_vs_librosa") & (v.condition == "same_env_same_tempo")], "agreement_F")
        macros["AgreeRawMed"] = f"{ag0.value.median():.2f}"
        sec = num(v, "seconds")
        macros["LibBeatTime"] = f"{(sec[sec.method == 'librosa_beat_track'].value.mean() * 2):.2f}"
    if nnm is not None:
        s = num(nnm, "sec_per_min").groupby("method").value.mean()
        macros["MadTime"] = f"{s['madmom_rnn_dbn']:.1f}"
        macros["NNDBNTime"] = f"{s['mlp_dbn']:.2f}"
    tm = dict(l.strip().split("=") for l in open(os.path.join(R, "timing.txt")) if "=" in l)
    macros["MLPTime"] = f"{float(tm['mlp_s_per_min']):.2f}"
    macros["DPTime"] = f"{float(tm['dp_s_per_min']):.2f}"


DEG = ["clean", "noise_20dB", "noise_10dB", "noise_5dB", "noise_0dB", "noise_-10dB", "white_0dB",
       "lowpass_4k", "lowpass_2k", "lowpass_1k", "mp3_128k", "mp3_64k", "mp3_32k"]
DEG_LAB = ["clean", "N20", "N10", "N5", "N0", "N-10", "W0", "LP4k", "LP2k", "LP1k", "M128", "M64", "M32"]


def degradation():
    d = num(load("degradation.csv"), "F")
    sets = [("DP (spectral flux)", d[d.method == "dp_est_tempo"], "0.2")]
    if has("degradation_percussive.csv"):
        p = num(load("degradation_percussive.csv"), "F")
        sets.append(("DP (percussive)", p[p.method == p.method.iloc[0]] if p.method.nunique() == 1 else p[p.method.str.contains("est")], "0.55"))
    if has("degradation_madmom.csv"):
        sets.append(("madmom", num(load("degradation_madmom.csv"), "F"), "0.88"))
    order = [c for c in DEG if c in set(d.condition)]
    labels = [DEG_LAB[DEG.index(c)] for c in order]
    fig, ax = plt.subplots(figsize=(3.4, 1.65))
    i = np.arange(len(order)); w = 0.8 / len(sets)
    means = {}
    for k, (lab, fr, c) in enumerate(sets):
        g = fr.groupby("condition").value.mean()
        means[lab] = g
        ax.bar(i + (k - (len(sets) - 1) / 2) * w, [g.get(x, np.nan) for x in order], w, color=c, label=lab, edgecolor="k", linewidth=0.3)
    ax.set_xticks(i); ax.set_xticklabels(labels, rotation=60, fontsize=6)
    ax.set_ylabel("F-measure"); ax.set_ylim(0, 1.3); ax.set_yticks([0, 0.5, 1])
    ax.legend(frameon=False, fontsize=6, ncol=3, loc="upper center")
    fig.tight_layout()
    rows = []
    for c, lab in zip(order, labels):
        rows.append(f"{lab} & " + " & ".join(f"{means[s].get(c, np.nan):.2f}" for s, _, _ in sets) + " \\\\")
    table("tab_degradation.tex", rows)
    for k, (lab, fr, c) in enumerate(sets):
        g = fr.pivot_table(index="track", columns="condition", values="value")
        lo_hi = np.array([boot(g[x]) for x in order]).T
        ax.errorbar(i + (k - (len(sets) - 1) / 2) * w, g[order].mean().values, yerr=[g[order].mean().values - lo_hi[0], lo_hi[1] - g[order].mean().values], fmt="none", ecolor="k", elinewidth=0.5, capsize=1)
    fig.savefig(os.path.join(F, "fig_degradation.pdf"))
    plt.close(fig)
    dp = sets[0][1].pivot_table(index="track", columns="condition", values="value")
    for c, k in (("noise_20dB", "NTwenty"), ("noise_0dB", "NZero"), ("noise_-10dB", "NMinusTen"), ("lowpass_1k", "LPOne"), ("mp3_32k", "MPThree")):
        diff = dp[c] - dp["clean"]
        macros[f"Diff{k}"] = f"{diff.mean():+.2f}".replace("-0.00", "0.00").replace("+0.00", "0.00"); macros[f"DiffCI{k}"] = ci(diff)
    if "madmom" in means:
        mm = num(load("degradation_madmom.csv"), "F").pivot_table(index="track", columns="condition", values="value")
        for c, k in (("noise_-10dB", "NMinusTen"), ("lowpass_1k", "LPOne")):
            diff = mm[c] - mm["clean"]
            macros[f"MadDiff{k}"] = f"{diff.mean():+.2f}"; macros[f"MadDiffCI{k}"] = ci(diff)
    if "DP (percussive)" in means:
        pp = sets[1][1].pivot_table(index="track", columns="condition", values="value")
        for c, k in (("clean", "Clean"), ("noise_-10dB", "NMinusTen"), ("lowpass_1k", "LPOne")):
            diff = pp[c] - dp[c]
            macros[f"PercDiff{k}"] = f"{diff.mean():+.2f}"; macros[f"PercDiffCI{k}"] = ci(diff)
    e = means["DP (spectral flux)"]
    o = d[d.method == "dp_oracle_tempo"].groupby("condition").value.mean()
    for c, k in (("clean", "Clean"), ("noise_0dB", "NoiseZero"), ("noise_-10dB", "NoiseMinusTen"), ("white_0dB", "White"),
                 ("lowpass_1k", "LPOne"), ("lowpass_4k", "LPFour"), ("mp3_32k", "MPThree")):
        if c in e:
            macros[f"Deg{k}"] = f"{e[c]:.2f}"
            macros[f"DegOr{k}"] = f"{o[c]:.2f}"
            for s, pre in (("DP (percussive)", "Perc"), ("madmom", "MadDeg")):
                if s in means:
                    macros[f"{pre}{k}"] = f"{means[s][c]:.2f}"
    macros["NDeg"] = d.track.nunique()


def downbeat():
    d = num(load("downbeat_gtzan.csv"), "F")
    m = num(load("downbeat_madmom.csv"), "F") if has("downbeat_madmom.csv") else None
    cell = lambda fr: f"{fr.value.mean():.3f}" if len(fr) else "--"
    rows = []
    a = d[d.condition == "annotated_beats"]
    b = d[d.condition == "nn_beats"]
    for lab, fr, mad in (("annotated beats", a, m[m.method == "madmom_bar"] if m is not None else []), ("MLP beats", b, [])):
        rows.append(f"{lab} & " + " & ".join(cell(fr[fr.method == k]) for k in ("first_beat", "low_onset_finder", "low_onset_finder_auto")) + " & " + (cell(mad) if len(mad) else "--") + " \\\\")
    if m is not None:
        rows.append("audio (joint) & -- & -- & -- & " + cell(m[m.method == "madmom_joint"]) + " \\\\")
    table("tab_downbeat.tex", rows)
    s = a[a.method == "low_onset_finder"]
    macros["DBOracle"] = f"{s.value.mean():.2f}"; macros["NDown"] = s.track.nunique()
    macros["DBFirst"] = f"{a[a.method == 'first_beat'].value.mean():.2f}"
    macros["DBNN"] = f"{b[b.method == 'low_onset_finder'].value.mean():.2f}"
    macros["DBNNFirst"] = f"{b[b.method == 'first_beat'].value.mean():.2f}"
    raw = load("downbeat_gtzan.csv")
    au = raw[(raw.method == "low_onset_finder_auto")]
    if len(au):
        macros["DBAuto"] = f"{num(au[au.condition == 'annotated_beats'], 'F').value.mean():.2f}"
        macros["DBAutoNN"] = f"{num(au[au.condition == 'nn_beats'], 'F').value.mean():.2f}"
        macros["DBAutoLen"] = f"{100*num(au[au.condition == 'annotated_beats'], 'bar_length_correct').value.mean():.0f}"
        macros["DBAutoLenNN"] = f"{100*num(au[au.condition == 'nn_beats'], 'bar_length_correct').value.mean():.0f}"
    macros["DBZeroShare"] = f"{100*(s.value == 0).mean():.0f}"
    if m is not None:
        macros["DBMadJoint"] = f"{m[m.method == 'madmom_joint'].value.mean():.2f}"
        macros["DBMadBar"] = f"{m[m.method == 'madmom_bar'].value.mean():.2f}"
    sets = [("first beat", a[a.method == "first_beat"], "0.85"), ("low-freq. finder", s, "0.5")]
    if m is not None:
        sets.append(("madmom bar tracker", m[m.method == "madmom_bar"], "0.15"))
    fig, ax = plt.subplots(figsize=(3.4, 1.55))
    i = np.arange(len(GENRES)); w = 0.8 / len(sets)
    for k, (lab, fr, c) in enumerate(sets):
        g = fr.groupby("genre").value.mean()
        ax.bar(i + (k - (len(sets) - 1) / 2) * w, [g.get(x, np.nan) for x in GENRES], w, color=c, label=lab, edgecolor="k", linewidth=0.3)
    ax.set_xticks(i); ax.set_xticklabels([g[:4] for g in GENRES], rotation=45)
    ax.set_ylabel("downbeat F"); ax.set_ylim(0, 1.35); ax.set_yticks([0, 0.5, 1])
    ax.legend(frameon=False, ncol=3, fontsize=6, loc="upper center")
    save(fig, "fig_downbeat_genre.pdf")


def example():
    sys.path.insert(0, ROOT)
    import pickle
    from src.common import data
    from src.tcn.model import frame_features
    from src.common.features import onset_envelope, FPS
    t = data.split("test")[0]
    x = data.load_audio(data.audio_path(t))
    ref, _ = data.load_beats(t)
    act = pickle.load(open(os.path.join(R, "mlp_beat.pkl"), "rb")).predict_proba(frame_features(x))[:, 1]
    env = onset_envelope(x)
    ts = np.arange(len(env)) / FPS
    m = (ts > 10) & (ts < 16)
    fig, ax = plt.subplots(figsize=(3.4, 1.3))
    ax.plot(ts[m], env[m] / env[m].max(), color="0.6", lw=0.7, label="onset envelope")
    ax.plot(ts[m], act[m], color="k", lw=0.9, label="MLP beat activation")
    for b in ref[(ref > 10) & (ref < 16)]:
        ax.axvline(b, color="k", ls=":", lw=0.6)
    ax.set_xlabel(f"time (s), {t}"); ax.set_ylim(0, 1.6); ax.set_yticks([0, 0.5, 1])
    ax.legend(frameon=False, fontsize=6, ncol=2, loc="upper center")
    save(fig, "fig_example.pdf")


def mean_f(name, method, condition=None, metric="F"):
    # mean score of one method in one result file, as a 2-decimal string
    d = num(load(name), metric)
    d = d[d.method == method]
    if condition is not None:
        d = d[d.condition == condition]
    return f"{d.value.mean():.2f}" if len(d) else "--"


def final_team():
    # final-week results of Nalluraj and Mani; each block is skipped until its file exists
    if has("dp_follow.csv"):
        for m, k in (("dp_fixed", "Fixed"), ("dp_follow", "Follow")):
            macros[f"DP{k}Clean"] = mean_f("dp_follow.csv", m, "clean")
            macros[f"DP{k}Ramp"] = mean_f("dp_follow.csv", m, "ramp_0.85_1.15")
    if has("dp_autotight.csv"):
        macros["DPAutoTightF"] = mean_f("dp_autotight.csv", "dp_autotight")
        macros["DPFixedTightF"] = mean_f("dp_autotight.csv", "dp_tight100")
    if has("degradation_1dss.csv"):
        for c, k in (("clean", "Clean"), ("noise_-10dB", "NMinusTen"), ("lowpass_1k", "LPOne"), ("mp3_32k", "MPThree")):
            macros[f"SSDeg{k}"] = mean_f("degradation_1dss.csv", "ss1d", c)
    if has("tcn_gtzan.csv"):
        for m, k in (("tcn_peak", "TCN"), ("tcn_dbn", "TCNDBN"), ("tcn_aug_peak", "TCNAug"), ("tcn_aug_dbn", "TCNAugDBN"), ("madmom_1dss", "MadSS")):
            macros[f"{k}F"] = mean_f("tcn_gtzan.csv", m)
            macros[f"{k}Time"] = mean_f("tcn_gtzan.csv", m, metric="sec_per_min")
    if has("downbeat_tcn.csv"):
        macros["TCNDownF"] = mean_f("downbeat_tcn.csv", "tcn_downbeat")


for fn in (tempo, giantsteps, tempo_change, tempo_ramp, splice_example, beats, degradation, downbeat, example, final_team):
    try:
        fn()
    except Exception as e:
        print("skipped", fn.__name__, repr(e))
with open(os.path.join(F, "macros.tex"), "w") as f:
    for k, v in macros.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(macros)
