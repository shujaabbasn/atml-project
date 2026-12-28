"""Builds every table and figure of the report from the notebook outputs in results/.
run: python3.11 make_report_assets.py"""
import os
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
R = {n: open(os.path.join(HERE, "results", n + ".txt")).read() for n in
     ["nb03", "nb06", "nb07", "nb09", "nb10", "nb11", "nb12", "nb13", "nb14"]}
CI = r"([+-]\d+\.\d+) \[ *([+-]\d+\.\d+), *([+-]\d+\.\d+)\]"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "axes.linewidth": 0.6})

# ---------- reading ----------
def ci(text, scale=1):
    """First interval in a piece of text, in percentage points."""
    m = re.search(CI, text)
    return tuple(round(float(x) * scale, 1) for x in m.groups())

def line(text, label):
    """The first line that starts with this label (stars and dashes in front are allowed)."""
    m = re.search(r"^[ *-]*" + re.escape(label) + r".*$", text, re.M)
    assert m, label
    return m[0]

def between(text, start, end=None):
    i = text.index(start)
    j = text.index(end, i + len(start)) if end else len(text)
    return text[i:j]

def num(x, sign=True):
    s = f"{x:+.1f}" if sign else f"{x:.1f}"
    return s.replace("-", "$-$").replace("+", "$+$")

def cell(t):
    return f"{num(t[0])} [{num(t[1])}, {num(t[2])}]"

# ---------- writing ----------
def table(name, caption, spec, head, rows, note_size="footnotesize"):
    body = "\n".join(r if r == "\\midrule" else " & ".join(r) + " \\\\" for r in rows)
    out = f"\\centering\\{note_size}\n\\caption{{{caption}}}\n\\label{{tab:{name}}}\n\\setlength{{\\tabcolsep}}{{4pt}}\n\\begin{{tabular}}{{{spec}}}\n\\toprule\n"
    out += " & ".join(head) + " \\\\\n\\midrule\n" + body + "\n\\bottomrule\n\\end{tabular}\n"
    open(os.path.join(HERE, "tables", name + "_inner.tex"), "w").write(out)
    open(os.path.join(HERE, "tables", name + ".tex"), "w").write("\\begin{table}[!htb]\n" + out + "\\end{table}\n")

def save(fig, name):
    fig.savefig(os.path.join(HERE, "figures", name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

# ---------- experiment 1: detection ----------
def auc(task, key):
    return re.search(rf"^{task}: .*?{re.escape(key)}: (\d\.\d+)", R["nb07"], re.M)[1]

rows = []
for name, key in [("Low confidence", "low confidence"), ("Causal features$^*$", "causal features"), ("Linear probe", "linear probe"),
                  ("Activity minus effect$^*$", "S1 gap"), ("Late settling", "late settling (lens)"), ("Low susceptibility", "SPARK-style")]:
    rows.append([name, auc("arith", key), auc("mc", key)])
table("e1_detect", "Error detection for Qwen3-0.6B (AUROC). $^*$Uses the right answer for some inputs.",
      "lcc", ["Detector", "Arithmetic", "ARC"], rows)

base, best, oracle = re.search(r"accuracy: base (\S+) \| best single fixed program \(.*?\]\) (\S+) \| oracle over the menu (\S+)", R["nb06"]).groups()
fix = eval(re.search(r"headroom on wrong answers: (\{.*?\})", R["nb06"])[1])
brk = eval(re.search(r"break rate on correct answers.*?: (\{.*?\})", R["nb06"])[1])
pc = lambda x: f"{100 * float(x):.1f}"
rows = [[n, pc(fix[k]), pc(brk[k])] for n, k in [("Skip", "skip"), ("Repeat", "repeat"), ("Early exit", "exit")]]
rows += [["Any of the 39", pc(fix["any"]), "--"]]
table("e1_break", f"Wrong answers fixed by at least 1 layer change and right answers broken by an average one (\\%), Qwen3-0.6B on 300 arithmetic questions. Accuracy is {pc(base)}\\% with no change, {pc(best)}\\% with the best single change and {pc(oracle)}\\% if a working change were always picked.",
      "lcc", ["Layer change", "Fixed", "Broken"], rows)

kl = [(int(a), float(b), float(c)) for a, b, c in re.findall(r"layer +(\d+): KL logit +(\S+) \| tuned +(\S+)", R["nb03"])]
lost, rescue = re.search(r"tuned: exit headroom on wrong (\S+) \| late rescue on correct (\S+)", R["nb03"]).groups()
fig, ax = plt.subplots(1, 2, figsize=(5.5, 1.65), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.95})
ax[0].plot([k[0] for k in kl], [k[1] for k in kl], color="0.55", ls="--", lw=1.1, label="logit lens")
ax[0].plot([k[0] for k in kl], [k[2] for k in kl], color="tab:blue", lw=1.3, label="tuned lens")
ax[0].axhline(1, color="k", lw=0.6, ls=":")
ax[0].set(xlabel="layer", ylabel="KL (nats)")
ax[0].legend(frameon=False, fontsize=8)
b = ax[1].barh([1, 0], [100 * float(lost), 100 * float(rescue)], color=["tab:red", "tab:blue"], height=0.5)
ax[1].bar_label(b, fmt="%.1f", padding=2, fontsize=8)
ax[1].set_yticks([1, 0], ["wrong answers:\nright digit lost", "right answers:\nwrong digit fixed"])
ax[1].set(xlabel="share of answers (%)", xlim=(0, 100))
save(fig, "e1_lens")

# ---------- experiment 2: decoy test ----------
SETS = [("Qwen3-0_6B / arith", "0.6B arithmetic"), ("Qwen3-0_6B / mc", "0.6B ARC"),
        ("Qwen3-1_7B / arith", "1.7B arithmetic"), ("Qwen3-1_7B / mc", "1.7B ARC")]
rows, EX = [], {}
for key, name in SETS:
    s = between(R["nb10"], key.replace(" / ", " / ") + "   (exits", "VERDICT")
    acc, wrong, orc = re.search(r"accuracy (\S+) \((\d+) wrong of \d+\) \| oracle (\S+)", s).groups()
    m = line(s, "menu (skip+repeat+exit)")
    gold, dec = re.search(r"gold (\S+) \| probability-matched decoy ([\d.]+)", m).groups()
    for fam in ["skip", "repeat", "exit", "menu (skip+repeat+exit)", "kick"]:
        EX[name, fam] = ci(line(s, fam + " " if fam in ("skip", "repeat", "exit", "kick") else fam), 100)
    rows.append([name, pc(acc), pc(orc), wrong, pc(gold), pc(dec), cell(EX[name, "menu (skip+repeat+exit)"])])
table("e2_decoy", "Decoy test on new questions (\\%). Oracle picks a working change whenever 1 exists. Excess is right minus decoy in pp.",
      "lcccccc", ["Setting", "Accuracy", "Oracle", "Errors", "Right", "Decoy", "Excess"], rows)

fig, axes = plt.subplots(1, 4, figsize=(5.5, 1.55), sharey=True, gridspec_kw={"wspace": 0.12})
FAM = [("skip", "skip"), ("repeat", "repeat"), ("exit", "early exit"), ("menu (skip+repeat+exit)", "all 39"), ("kick", "random kick")]
for a, (_, name) in zip(axes, SETS):
    for i, (f, lab) in enumerate(FAM):
        m, lo, hi = EX[name, f]
        a.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="o", ms=3, lw=1, color="0.5" if f == "kick" else "tab:blue")
    a.axvline(0, color="k", lw=0.6)
    a.set_title(name, fontsize=8)
    a.set_xlim(-16, 19)
axes[0].set_yticks(range(5), [f[1] for f in FAM])
axes[0].invert_yaxis()
fig.supxlabel("excess over the decoy (pp)", fontsize=8, y=-0.13)
save(fig, "e2_families")

# ---------- experiment 3: misleading claims ----------
NAMES = {"Qwen3-0_6B": "Qwen3-0.6B", "Qwen3-1_7B": "Qwen3-1.7B", "SmolLM2-1_7B-Instruct": "SmolLM2-1.7B"}
SIX = [(m, t) for m in NAMES for t in ("arith", "mc")]
TASK = {"arith": "arithmetic", "mc": "ARC"}
rows = []
for m, t in SIX:
    s = re.search(rf"^{m} / {t} \| 400 new problems.*?\n(.*?accuracy.*)$", R["nb12"], re.M)[1]
    v = dict(re.findall(r"(\w+/\w+) (\S+)", s))
    rows.append([NAMES[m] + " " + TASK[t]] + [v[k] for k in ["simple/clean", "simple/wrong", "simple/right", "woven/clean", "woven/wrong", "woven/right"]])
table("e3_claims", "Accuracy (\\%) without a claim, with a wrong claim and with a right claim on 400 new questions per setting.",
      "lcccccc", ["", "\\multicolumn{3}{c}{Simple claims}", "\\multicolumn{3}{c}{Woven claims} \\\\\nSetting & None & Wrong & Right & None & Wrong & Right"][:3], rows)

first = between(R["nb11"], "WRONG HINTS, average over settings", "NO HINTS")
plain = between(R["nb11"], "NO HINTS, average over settings")
new = between(R["nb12"], "ALL SETTINGS")
fixed = between(R["nb13"], "ALL SETTINGS")
A = {"first_out": ci(line(first, "full vs best output only")), "first_kick": ci(line(first, "layer changes vs kicks")),
     "first_both": ci(line(first, "adding the inside to both prompts")), "first_vs_both": ci(line(first, "full vs best use of both prompts")),
     "new_out": ci(line(new, "full selector vs output only")), "new_vs_both": ci(line(new, "full selector vs both prompts")),
     "new_both": ci(line(new, "4 CEILING")), "cor_out": ci(line(fixed, "without the second prompt: full selector vs output only")),
     "cor_vs_both": ci(line(fixed, "full selector vs both prompts")), "cor_both": ci(line(fixed, "CEILING (corrected)"))}
rows = [["Internals vs visible output", cell(A["first_out"]), cell(A["new_out"]), cell(A["cor_out"])],
        ["Internals vs both prompts", cell(A["first_vs_both"]), cell(A["new_vs_both"]), cell(A["cor_vs_both"])],
        ["Internals added to both prompts", cell(A["first_both"]), cell(A["new_both"]), cell(A["cor_both"])]]
table("e3_main", "What the internals add with misleading claims (pp, average over settings). Corrected uses the same new questions but tells every selector the claim style.",
      "lccc", ["Comparison", "First questions", "New questions", "Corrected"], rows)

simple = between(R["nb12"], "simple hints", "woven") if "simple hints" in R["nb12"] else None
def group(text, title):
    """Block of result lines that follows a title line."""
    m = re.search(rf"^{re.escape(title)}\n((?:[ *-]+.*\n)+)", text, re.M)
    return m[1]
gs, gw = group(R["nb12"], "simple hints"), group(R["nb12"], "woven-in claims")
rows = []
for name, key in [("1. Fixed change vs no change", "1 repair"), ("2. Fixed change vs kick, same window", "2 layers"),
                  ("3. Fixed change vs ignore instruction", "3 practical"), ("4. Internals added to both prompts", "4 CEILING")]:
    rows.append([name] + [cell(ci(line(g, key))) for g in (new, gs, gw)])
table("e3_tests", "The 4 tests fixed in advance for misleading claims (pp, new questions).", "lccc",
      ["Test", "All", "Simple claims", "Woven claims"], rows)

def mean6(label):
    v = [float(x) for x in re.findall(r"^  " + re.escape(label) + r" {3,}(\d+\.\d) ", R["nb13"], re.M)]
    assert len(v) == 6, (label, len(v))
    return f"{sum(v) / 6:.1f}"
rows = [[n, mean6(k)] for n, k in [("No change", "no change"), ("Fixed layer change", "frozen change"), ("Ignore instruction", "ignore instruction"),
        ("Best steering", "best steering"), ("Selector with internals", "full selector")]]
rows += ["\\midrule"] + [[n, mean6(k)] for n, k in [("Clean answer", "hint-free answer"), ("Both prompts", "both prompts"), ("Both prompts + internals", "both prompts + inside")]]
table("e3_methods", "Mean accuracy (\\%) over 6 settings with half wrong and half right claims. The last 3 rows also ask without the claim.", "lc", ["Method", "Accuracy"], rows)

# ---------- experiment 4: full solutions ----------
allset = between(R["nb14"], "ALL SETTINGS", "simple hints")
T4 = [("A", "A  asking", "Clean answers (5) vs internals (8 runs)", "$>0$"), ("B", "B  CEILING", "Internals vs 8 extra answers", "$<2$"),
      ("C", "C  4 layer", "4 layer changes vs 4 random kicks", "$>0$"), ("D", "D  4 layer", "4 layer changes vs 4 clean answers", "$>0$")]
OUT = {"A": "failed", "B": "held", "C": "unclear", "D": "held"}
rows = []
for k, key, name, want in T4:
    v = ci(line(allset, key))
    held = {"A": v[1] > 0, "B": v[2] < 2, "C": v[1] > 0, "D": v[1] > 0}[k]
    assert held == (OUT[k] == "held")
    rows.append([f"{k}. {name}", want, cell(v), OUT[k]])
table("e4_tests", "The 4 tests fixed in advance for full solutions (pp, average over 6 settings).", "lccc", ["Test", "Predicted", "Result", "Outcome"], rows)

def split6(label):
    v = [tuple(map(float, x)) for x in re.findall(r"^  " + re.escape(label) + r" {3,}(\d+\.\d) +\d+\.\d +\d+\.\d +(\d+\.\d) +(\d+\.\d)", R["nb14"], re.M)]
    assert len(v) == 6, (label, len(v))
    return v
M4 = [("No change", "no change"), ("Best layer change", "best layer change"), ("Best steering", "best steering"), ("Clean answer", "without the claim"),
      ("Vote of 5 clean answers", "vote of 5 without the claim"), "\\midrule", ("Both prompts", "two answers"), ("\\quad + 4 random kicks", "two answers + kicks"),
      ("\\quad + 4 layer changes", "two answers + layers"), ("\\quad + 4 clean answers", "two answers + more clean"),
      ("\\quad + internals (8 runs)", "two answers + inside"), ("\\quad + 8 extra answers", "two answers + samples")]
rows, per = [], []
for m in M4:
    if m == "\\midrule":
        rows.append(m), per.append(m)
        continue
    v = split6(m[1])
    rows.append([m[0]] + [f"{sum(x[j] for x in v) / 6:.1f}" for j in range(3)])
    per.append([m[0]] + [f"{x[0]:.1f}" for x in v])
table("e4_methods", "Mean accuracy (\\%) on full solutions over 6 settings.", "lccc", ["Method", "All", "Wrong claim", "Right claim"], rows)
ORDER = ["1.7B GSM8K", "1.7B MATH", "Smol GSM8K", "Smol MATH", "0.6B GSM8K", "0.6B MATH"]
table("a_methods", "Accuracy (\\%) on full solutions in each setting. MATH is MATH-500 and Smol is SmolLM2-1.7B.", "lcccccc", ["Method"] + ORDER, per, "footnotesize")

gain = [("Best layer change", "best layer change vs no change"), ("Best steering", "best steering vs no change"),
        ("Internals added", "adding the inside to two answers"), ("Wrong claim cost", None)]
rows = [[n, cell(ci(line(allset, k)))] for n, k in gain[:3]]
table("e4_gain", "Single changes against no change and the internals added to both prompts (pp).", "lc", ["Comparison", "Difference"], rows)

heads = ["Qwen3-1_7B / gsm8k", "Qwen3-1_7B / math500", "SmolLM2-1_7B-Instruct / gsm8k", "SmolLM2-1_7B-Instruct / math500", "Qwen3-0_6B / gsm8k", "Qwen3-0_6B / math500"]
P4 = {}
rows, frows = [], []
for h, name in zip(heads, ORDER):
    s = R["nb14"][R["nb14"].index(h + ": 300 problems"):]
    for k, key, _, _ in T4:
        P4[name, k] = ci(line(s, key))
    rows.append([name] + [cell(P4[name, k]) for k in "ABCD"])
    rep = re.search(r"repeats a wrong claim: (\S+)%", s)[1]
    cut = re.search(r"cut off before an answer: base (\d+)%", s)[1]
    pr, co = re.search(r"probe (\d\.\d+), model's confidence (\d\.\d+)", s).groups()
    frows.append([name, rep, cut, pr, co])
table("a_tests", "Tests A to D in each setting (pp). MATH is MATH-500 and Smol is SmolLM2-1.7B.", "lcccc", ["Setting", "A", "B", "C", "D"], rows, "footnotesize")
table("e4_checks", "Checks on the plain answers. Repeats is how often a wrong claim is given as the answer and cut off is the share of solutions that hit the length limit (\\%). Probe and confidence are AUROC for telling right from wrong solutions.",
      "lcccc", ["Setting", "Repeats", "Cut off", "Probe", "Confidence"], frows)

fig, axes = plt.subplots(1, 4, figsize=(5.5, 1.75), sharey=True, gridspec_kw={"wspace": 0.12})
TITLE = {"A": "A. 5 clean answers\nvs internals", "B": "B. internals vs\n8 extra answers", "C": "C. layer changes\nvs kicks", "D": "D. layer changes\nvs clean answers"}
for a, (k, key, _, _) in zip(axes, T4):
    for i, n in enumerate(ORDER + ["average"]):
        m, lo, hi = P4[n, k] if n != "average" else ci(line(allset, key))
        a.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="D" if n == "average" else "o", ms=3.5 if n == "average" else 3, lw=1, color="k" if n == "average" else "tab:blue")
    a.axvline(2 if k == "B" else 0, color="0.4", lw=0.7, ls="--" if k == "B" else "-")
    a.set_title(TITLE[k], fontsize=8)
    a.set_xlim(-15, 15)
axes[0].set_yticks(range(7), ORDER + ["average"])
axes[0].invert_yaxis()
fig.supxlabel("difference in accuracy (pp)", fontsize=8, y=-0.1)
save(fig, "e4_tests")

# ---------- across experiments ----------
gainin = ci(line(allset, "adding the inside to two answers"))
B = ci(line(allset, "B  CEILING"))
fig, ax = plt.subplots(figsize=(5.5, 1.5))
ROWS = [("claims, first questions", A["first_out"], A["first_both"]), ("claims, new questions", A["new_out"], A["new_both"]), ("full solutions", gainin, B)]
for i, (n, weak, strong) in enumerate(ROWS):
    for v, c, mk, dy, lab in [(weak, "tab:orange", "o", -0.13, "weak baseline"), (strong, "tab:blue", "s", 0.13, "strong baseline")]:
        ax.errorbar(v[0], i + dy, xerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt=mk, ms=4, lw=1.1, color=c, label=lab if i == 0 else None)
ax.axvline(0, color="k", lw=0.6)
ax.set_yticks(range(3), [r[0] for r in ROWS])
ax.set_ylim(2.5, -0.5)
ax.set_xlabel("gain from the internals (pp)")
ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=2)
save(fig, "x_baselines")

rows = [["1 token, no claims", "13 each", cell(ci(line(plain, "layer changes vs kicks")))],
        ["Claims, first questions", "13 each", cell(A["first_kick"])],
        ["Claims, new questions", "8 repeats", cell(ci(line(new, "8 repeats vs 8 kicks")))],
        ["Claims, new questions", "8 attention cuts", cell(ci(line(new, "8 attention cuts vs 8 kicks")))],
        ["Claims, new questions", "1, same window", cell(ci(line(new, "2 layers")))],
        ["Full solutions", "4 each", cell(ci(line(allset, "C  4 layer")))]]
table("x_kicks", "Layer changes against the same number of random kicks (pp, average over settings).", "llc", ["Experiment", "Runs", "Difference"], rows)

# ---------- appendix ----------
rows = []
for m, t in SIX:
    s = between(R["nb13"], f"{m} / {t}\n", "learners picked")
    c = [ci(line(s, k)) for k in ["as in notebook 12", "CEILING (corrected)", "only layer changes added", "only random kicks added", "a third prompt added"]]
    rows.append([NAMES[m].replace("-1.7B", "") .replace("Qwen3-0.6B", "0.6B").replace("Qwen3", "1.7B").replace("SmolLM2", "Smol") + " " + TASK[t]] + [cell(x) for x in c])
c = [ci(line(fixed, k)) for k in ["as in notebook 12", "CEILING (corrected)", "only layer changes added", "only random kicks added", "a third prompt added"]]
rows += ["\\midrule", ["Average"] + [cell(x) for x in c]]
table("a_ceiling", "Gain over both prompts in each setting with misleading claims (pp). The last 4 columns use the corrected analysis.", "lccccc",
      ["Setting", "Before correction", "All internals", "Layer changes", "Random kicks", "Third prompt"], rows, "scriptsize")
rows = [["Best fixed layer change vs no change", cell(ci(line(plain, "one fixed layer change vs no change")))],
        ["Selector with all runs and lens vs output only", cell(ci(line(plain, "full vs best output only")))]]
table("e2_select", "Usable gain without knowing the right answer (pp, average over settings).", "lc", ["Comparison", "Difference"], rows)
rows = [["Best steering vs ignore instruction", cell(ci(line(fixed, "best steering vs ignore instruction")))],
        ["Best steering vs clean answer", cell(ci(line(fixed, "best steering vs hint-free answer")))]]
table("e3_steer", "Steering with misleading claims (pp, average over settings).", "lc", ["Comparison", "Difference"], rows)
