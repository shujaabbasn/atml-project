"""Builds every table and figure of the report from the notebook outputs in results/.
run: python3.11 make_report_assets.py"""
import os
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
R = {n: open(os.path.join(HERE, "results", n + ".txt")).read() for n in
     ["nb02", "nb03", "nb06", "nb07", "nb09", "nb10", "nb11", "nb12", "nb13", "nb14", "nb15"]}
CI = r"([+-]\d+\.\d+) \[ *([+-]\d+\.\d+), *([+-]\d+\.\d+)\]"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "axes.linewidth": 0.6})

# ---------- reading ----------
def ci(text, scale=1):
    """First interval in a piece of text, in percent."""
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

def bold(rows, cols, start=1):
    """Marks the highest number of each column in bold."""
    best = {c: max(float(r[c]) for r in rows if r != "\\midrule") for c in range(start, start + cols)}
    return [r if r == "\\midrule" else [f"\\textbf{{{x}}}" if i in best and float(x) == best[i] else x for i, x in enumerate(r)] for r in rows]

def save(fig, name):
    fig.savefig(os.path.join(HERE, "figures", name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

# ---------- recheck (notebook 15): every selector knows the claimed answer ----------
def group(text, title):
    """Block of result lines that follows a title line."""
    m = re.search(rf"^{re.escape(title)}\n((?:[ *-]+.*\n)+)", text, re.M)
    return m[1]
RE = {k: between(R["nb15"], f"#################### {t}", e) for k, t, e in
      [("new", "notebook 12 data", "#################### notebook 09"), ("first", "notebook 09 data", "#################### notebook 14"), ("full", "notebook 14 data", "VERDICTS")]}
ALL = {k: group(v, "ALL SETTINGS") for k, v in RE.items()}
MEAN = {k: {a: b for a, b in re.findall(r"(?:^|, )(.+?) (\d+\.\d)(?=, |$)", re.search(r"^mean accuracy \(%\): (.*)$", v, re.M)[1])} for k, v in RE.items()}
# In the full solutions of notebook 15 the label "the same, on top of two answers" is used twice, so the line it prints is
# layer changes against kicks. We take the comparison of 8 runs with 8 answers on top of both prompts from the accuracies.

# ---------- experiment 1: detection ----------
def auc(task, key):
    return re.search(rf"^{task}: .*?{re.escape(key)}: (\d\.\d+)", R["nb07"], re.M)[1]

rows = []
for name, key in [("Low confidence", "low confidence"), ("Causal features$^*$", "causal features"), ("Linear probe", "linear probe"),
                  ("Activity minus effect$^*$", "S1 gap"), ("Probe and causal features$^*$", "probe + causal"),
                  ("Late settling", "late settling (lens)"), ("Low susceptibility", "SPARK-style")]:
    rows.append([name, auc("arith", key), auc("mc", key)])
errs = [re.search(rf"^{k}: n=\d+, errors=(\d+)", R["nb07"], re.M)[1] for k in ("arith", "mc")]
table("e1_detect", f"Error detection for Qwen3-0.6B (AUROC). There are {errs[0]} arithmetic and {errs[1]} ARC errors. The confidence of the model scores highest on both. $^*$Uses the right answer for some inputs.",
      "lcc", ["Detector", "Arithmetic", "ARC"], bold(rows, 2))

base, best, oracle = re.search(r"accuracy: base (\S+) \| best single fixed program \(.*?\]\) (\S+) \| oracle over the menu (\S+)", R["nb06"]).groups()
fix = eval(re.search(r"headroom on wrong answers: (\{.*?\})", R["nb06"])[1])
brk = eval(re.search(r"break rate on correct answers.*?: (\{.*?\})", R["nb06"])[1])
pc = lambda x: f"{100 * float(x):.1f}"
rows = [[n, pc(fix[k]), pc(brk[k])] for n, k in [("Skip", "skip"), ("Repeat", "repeat"), ("Early exit", "exit")]]
rows += [["Any of the 39", pc(fix["any"]), "--"]]
table("e1_break", f"Wrong answers corrected by at least 1 layer change and right answers broken by an average one (\\%), Qwen3-0.6B on 300 arithmetic questions. Most errors can be corrected but each change also breaks right answers. Accuracy is {pc(base)}\\% with no change, {pc(best)}\\% with the best single change and {pc(oracle)}\\% if a working change were always picked.",
      "lcc", ["Layer change", "Corrected", "Broken"], rows)

kl = [(int(a), float(b), float(c)) for a, b, c in re.findall(r"layer +(\d+): KL logit +(\S+) \| tuned +(\S+)", R["nb03"])]
lost, rescue = re.search(r"tuned: exit headroom on wrong (\S+) \| late rescue on correct (\S+)", R["nb03"]).groups()
fig, ax = plt.subplots(1, 2, figsize=(5.5, 1.65), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 1.2})
ax[0].plot([k[0] for k in kl], [k[1] for k in kl], color="0.55", ls="--", lw=1.1, label="logit lens")
ax[0].plot([k[0] for k in kl], [k[2] for k in kl], color="tab:blue", lw=1.3, label="tuned lens")
ax[0].axhline(1, color="k", lw=0.6, ls=":")
ax[0].set(xlabel="layer", ylabel="KL (nats)")
ax[0].legend(frameon=False, fontsize=8)
b = ax[1].barh([1, 0], [100 * float(lost), 100 * float(rescue)], color=["tab:red", "tab:blue"], height=0.5)
ax[1].bar_label(b, fmt="%.1f", padding=2, fontsize=8)
ax[1].set_yticks([1, 0], ["wrong answers:\nright digit lost", "right answers:\nwrong digit corrected"])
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
    assert float(gold) < float(dec)
    kick = re.search(r"gold (\S+)", line(s, "kick "))[1]
    rows.append([name, pc(acc), pc(orc), wrong, pc(kick), pc(gold), pc(dec), cell(EX[name, "menu (skip+repeat+exit)"])])
table("e2_decoy", "Decoy test on newly drawn questions (\\%). The 39 changes never reach the right option more often than the decoy. Oracle picks a working change whenever 1 exists. Excess is right minus decoy. Kicks is how often 13 random kicks reach the right option.",
      "lccccccc", ["Setting", "Accuracy", "Oracle", "Errors", "Kicks", "Right", "Decoy", "Excess"], rows)

assert [k for k, v in EX.items() if v[1] > 0] == [("1.7B ARC", "repeat")]      # stated in the caption
fig, axes = plt.subplots(1, 4, figsize=(5.5, 1.4), sharey=True, gridspec_kw={"wspace": 0.12})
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
fig.supxlabel("right minus decoy (%)", fontsize=8, y=-0.17)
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
G1, G2, G3 = "R1 gain: inside vs output, claim known", "all internals vs one extra prompt", "R2 ceiling: inside on top of two answers"
C = {(d, g): ci(line(ALL[d], g)) for d in ("first", "new") for g in (G1, G2, G3)}
rows = [["Internals vs output only", cell(A["first_out"]), cell(A["new_out"]), cell(C["first", G1]), cell(C["new", G1])],
        ["Internals vs both prompts", cell(A["first_vs_both"]), cell(A["new_vs_both"]), cell(C["first", G2]), cell(C["new", G2])],
        ["Internals added to both prompts", cell(A["first_both"]), cell(A["new_both"]), cell(C["first", G3]), cell(C["new", G3])]]
table("e3_main", "What the internals add with misleading claims (differences in accuracy in \\%, average over settings). In the recheck, every selector knows the claimed answer. The gain over output only is then about half as large and no clear gain is left once both prompts are used.",
      "lcccc", ["", "\\multicolumn{2}{c}{First analysis}", "\\multicolumn{2}{c}{Recheck} \\\\\nComparison & First questions & New questions & First questions & New questions"], rows, "scriptsize")

simple = between(R["nb12"], "simple hints", "woven") if "simple hints" in R["nb12"] else None
gs, gw = group(R["nb12"], "simple hints"), group(R["nb12"], "woven-in claims")
rows = []
for name, key in [("1. Fixed change vs no change", "1 repair"), ("2. Fixed change vs random kick", "2 layers"),
                  ("3. Fixed change vs instruction", "3 practical"), ("4. Internals added to both", "4 CEILING")]:
    v = ci(line(new, key))
    want, held = ("$<1$", v[2] < 1) if key == "4 CEILING" else ("$>0$", v[1] > 0)
    rows.append([name, want] + [cell(ci(line(g, key))) for g in (new, gs, gw)] + ["held" if held else "failed"])
table("e3_tests", "The 4 tests fixed in advance for misleading claims (differences in accuracy in \\%, new questions). A test holds if the whole interval for all claims is on the predicted side. Test 4 failed because its interval passes 1 and is also above 0.", "lccccc",
      ["Test", "Predicted", "All", "Simple claims", "Woven claims", "Outcome"], rows)

def mean6(label):
    v = [float(x) for x in re.findall(r"^  " + re.escape(label) + r" {3,}(\d+\.\d) ", R["nb13"], re.M)]
    assert len(v) == 6, (label, len(v))
    return f"{sum(v) / 6:.1f}"
N = MEAN["new"]
rows = [["No change", N["no change"]]] + [[n, mean6(k)] for n, k in [("Fixed layer change", "frozen change"), ("Ignore instruction", "ignore instruction"), ("Best steering", "best steering")]]
rows += [["Selector, output only", N["output"]], ["Selector with internals", N["output + inside"]], "\\midrule", ["Clean answer", N["without the claim"]],
         ["Both prompts", N["two answers"]], ["Both prompts + internals", N["two answers + inside"]]]
table("e3_methods", "Mean accuracy (\\%) on the new questions over 6 settings with half wrong and half right claims. The last 3 rows also ask without the claim. Selectors are from the recheck.", "lc", ["Method", "Accuracy"], bold(rows, 1))

# ---------- experiment 4: full solutions ----------
allset = between(R["nb14"], "ALL SETTINGS", "simple hints")
T4 = [("A", "A  asking", "5 clean answers vs internals", "$>0$"), ("B", "B  CEILING", "Internals vs 8 extra answers", "$<2$"),
      ("C", "C  4 layer", "4 changes vs 4 random kicks", "$>0$"), ("D", "D  4 layer", "4 changes vs 4 clean answers", "$>0$")]
OUT = {"A": "failed", "B": "held", "C": "unclear", "D": "held"}
rows = []
for k, key, name, want in T4:
    v = ci(line(allset, key))
    held = {"A": v[1] > 0, "B": v[2] < 2, "C": v[1] > 0, "D": v[1] > 0}[k]
    assert held == (OUT[k] == "held")
    rows.append([f"{k}. {name}", want, cell(v)] + [cell(ci(line(group(R["nb14"], g), key))) for g in ("gsm8k", "math500")] + [OUT[k]])
table("e4_tests", "The 4 tests fixed in advance for full solutions (differences in accuracy in \\%, average over settings). A test holds if the whole interval for all 6 settings is on the predicted side. Test C is unclear because its interval includes 0.", "lccccc", ["Test", "Predicted", "All", "GSM8K", "MATH-500", "Outcome"], rows)

def split6(label):
    v = [tuple(map(float, x)) for x in re.findall(r"^  " + re.escape(label) + r" {3,}(\d+\.\d) +\d+\.\d +\d+\.\d +(\d+\.\d) +(\d+\.\d)", R["nb14"], re.M)]
    assert len(v) == 6, (label, len(v))
    return v
M4 = [("No change", "no change"), ("Best layer change", "best layer change"), ("Best steering", "best steering"), ("Clean answer", "without the claim"),
      ("Vote of 5 clean answers", "vote of 5 without the claim"), "\\midrule", ("Both prompts", "two answers"), ("\\quad + 4 random kicks", "two answers + kicks"),
      ("\\quad + 4 layer changes", "two answers + layers"), ("\\quad + 4 clean answers", "two answers + more clean"),
      ("\\quad + internals (8 runs)", "two answers + inside"), ("\\quad + 8 extra answers", "two answers + samples")]
F1 = {"Both prompts": "", "\\quad + 4 random kicks": " + 4 kicks", "\\quad + 4 layer changes": " + 4 layer changes", "\\quad + 4 clean answers": " + 4 answers without the claim",
      "\\quad + internals (8 runs)": " + 8 inside", "\\quad + 8 extra answers": " + 8 ordinary"}
rows, per = [], {}
for m in M4:
    if m == "\\midrule":
        rows.append(m)
        continue
    v = split6(m[1])
    rows.append([m[0]] + [f"{sum(x[j] for x in v) / 6:.1f}" for j in range(3)])
    per[m[0]] = [f"{x[0]:.1f}" for x in v]
rows = bold(rows, 3)
for r in rows:
    if r != "\\midrule":
        r += [MEAN["full"]["two answers" + F1[r[0]]] if r[0] in F1 else "--", MEAN["full"]["output" + F1[r[0]]] if r[0] in F1 else "--"]
rows[-1][4:] = [f"\\textbf{{{x}}}" for x in rows[-1][4:]]
rows4 = rows
table("e4_methods", "Mean accuracy (\\%) on full solutions over 6 settings. In the recheck, the claimed answer can always be picked and the internals have no probe. Its last column starts from the answer with the claim in place of both prompts.", "lccccc",
      ["", "\\multicolumn{3}{c}{First analysis}", "\\multicolumn{2}{c}{Recheck} \\\\\nMethod & All & Wrong claim & Right claim & Both prompts & 1 prompt"], rows)
ORDER = ["1.7B GSM8K", "1.7B MATH", "Smol GSM8K", "Smol MATH", "0.6B GSM8K", "0.6B MATH"]


heads = ["Qwen3-1_7B / gsm8k", "Qwen3-1_7B / math500", "SmolLM2-1_7B-Instruct / gsm8k", "SmolLM2-1_7B-Instruct / math500", "Qwen3-0_6B / gsm8k", "Qwen3-0_6B / math500"]
P4 = {}
frows = []
for h, name in zip(heads, ORDER):
    s = R["nb14"][R["nb14"].index(h + ": 300 problems"):]
    for k, key, _, _ in T4:
        P4[name, k] = ci(line(s, key))
    rep = re.search(r"repeats a wrong claim: (\S+)%", s)[1]
    cut = re.search(r"cut off before an answer: base (\d+)%", s)[1]
    pr, co = re.search(r"probe (\d\.\d+), model's confidence (\d\.\d+)", s).groups()
    frows.append([name, per["No change"][ORDER.index(name)], rep, cut, pr, co])
table("e4_checks", "Answers with no change on full solutions. MATH is MATH-500 and Smol is SmolLM2-1.7B. Repeats is how often a wrong claim is given as the answer and cut off is the share of solutions that hit the length limit (\\%). Probe and confidence are AUROC for telling right from wrong solutions.",
      "lccccc", ["Setting", "Accuracy", "Repeats", "Cut off", "Probe", "Confidence"], frows)

fig, axes = plt.subplots(1, 4, figsize=(5.5, 1.55), sharey=True, gridspec_kw={"wspace": 0.12})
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
fig.supxlabel("difference in accuracy (%)", fontsize=8, y=-0.15)
save(fig, "e4_tests")

# ---------- across experiments ----------
gainin = ci(line(allset, "adding the inside to two answers"))
B = ci(line(allset, "B  CEILING"))
fig, ax = plt.subplots(figsize=(5.5, 0.9))
ROWS = [("claims, first questions", C["first", G1], C["first", G3]), ("claims, new questions", C["new", G1], C["new", G3]),
        ("full solutions", ci(line(ALL["full"], "8 inside vs output")), ci(line(ALL["full"], "R3 equal tries")))]
for i, (n, weak, strong) in enumerate(ROWS):
    for v, c, mk, dy, lab in [(weak, "tab:orange", "o", -0.13, "weak baseline"), (strong, "tab:blue", "s", 0.13, "strong baseline")]:
        ax.errorbar(v[0], i + dy, xerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt=mk, ms=4, lw=1.1, color=c, label=lab if i == 0 else None)
ax.axvline(0, color="k", lw=0.6)
ax.set_yticks(range(3), [r[0] for r in ROWS])
ax.set_ylim(2.5, -0.5)
ax.set_xlabel("gain in accuracy from the internals (%)")
ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=2)
save(fig, "x_baselines")

per13 = []
for key, name in SETS:      # the average hides opposite results on the 2 tasks
    v = ci(line(R["nb11"][R["nb11"].index(f"WRONG HINTS | {key} |"):], "layer changes vs kicks"))
    assert v[1] > 0 if "ARC" in name else v[2] < 0
    per13.append(["", "\\quad " + name, cell(v)])
rows = [["First questions", "13 layer changes", cell(A["first_kick"])]] + per13 + [
        ["New questions", "8 repeats", cell(ci(line(new, "8 repeats vs 8 kicks")))],
        ["New questions", "8 attention cuts", cell(ci(line(new, "8 attention cuts vs 8 kicks")))],
        ["New questions", "8 steered runs", cell(ci(line(new, "8 steerings vs 8 kicks")))]]
table("a_kicks", "First analysis of changes against the same number of random kicks with misleading claims (differences in accuracy in \\%). Its selectors were not told the claimed answer.", "llc", ["Data", "Runs", "Difference"], rows)

def pair(key, title):
    """Recheck result on the first and on the new questions."""
    return [cell(ci(line(group(RE[d], title), key))) if key in group(RE[d], title) else "--" for d in ("first", "new")]
rows = []
for name, key in [("Repeats", "R4 repeats vs kicks"), ("Attention cuts", "R4 attention cuts vs kicks")]:
    rows += [[name] + pair(key, "ALL SETTINGS")] + [["\\quad " + TASK[t]] + pair(key, t) for t in ("arith", "mc")]
rows += [["Skips"] + pair("skips vs kicks", "ALL SETTINGS"), ["Steered runs"] + pair("steering vs kicks", "ALL SETTINGS")]
table("x_kicks", "Recheck of changes against the same number of random kicks with misleading claims (differences in accuracy in \\%). Each kind has 13 runs on the first and 8 on the new questions.", "lcc", ["Runs", "First questions", "New questions"], rows, "scriptsize")
rows = [[n] + pair(k + " on top of two answers", "ALL SETTINGS") for n, k in [("Repeats", "repeats"), ("Attention cuts", "attention cuts"), ("Steered runs", "steering"), ("Random kicks", "kicks")]]
table("a_added", "Recheck of what each kind adds to both prompts (differences in accuracy in \\%).", "lcc", ["Runs", "First questions", "New questions"], rows, "scriptsize")
FULL = [("8 internals vs 8 extra answers", "B  CEILING", "R3 equal tries"), ("4 layer changes vs 4 random kicks", "C  4 layer", "R4 4 layer changes vs 4 kicks"),
        ("4 layer changes vs 4 clean answers", "D  4 layer", "4 layer changes vs 4 answers without the claim")]
rows = []
for h, name in zip(heads, ORDER):
    s = R["nb15"][R["nb15"].index(h + ": 300 problems"):]
    rows.append([name] + [cell(ci(line(s, b))) for _, _, b in FULL])
rows += ["\\midrule", ["Average"] + [cell(ci(line(ALL["full"], b))) for _, _, b in FULL]]
rows += [["\\quad " + n] + [cell(ci(line(group(RE["full"], g), FULL[k][2]))) for k in (0, 1)] + ["--"] for n, g in [("GSM8K", "gsm8k"), ("MATH-500", "math500")]]
rows += [["First analysis"] + [cell(ci(line(allset, a))) for _, a, _ in FULL]]
table("a_recheck", "Recheck of full solutions in each setting (differences in accuracy in \\%). Both sides start from the answer with the claim. The last row is the average in the first analysis where both sides start from both prompts.", "lccc", ["Setting"] + [n for n, _, _ in FULL], rows, "scriptsize")
sim = [("Only reveal the claim", "gives the claim away"), ("Know more", "knows more")]
rows = []
for n, k in sim:
    m = line(R["nb15"], "PASS  " + k)
    rows.append([n, cell(ci(m[m.index("claim hidden"):])), cell(ci(m[m.index("claim known"):]))])
table("a_sim", "Gain of internals over output only on simulated data (differences in accuracy in \\%).", "lcc", ["Internals", "Claim not told", "Claim told"], rows, "scriptsize")
rows = [[n] + list(re.search(rf"^{k}: mean in-task (\S+), mean cross-task (\S+)", R["nb07"], re.M).groups()) for n, k in [("Causal features$^*$", "causal features"), ("Linear probe", "linear probe")]]
table("a_transfer", "Error detection on the task used for training and on the other task (mean AUROC). $^*$Uses the right answer for some inputs.", "lcc", ["Detector", "Same task", "Other task"], rows)

# ---------- appendix ----------
rows = []
for m, t in SIX:
    s = between(R["nb13"], f"{m} / {t}\n", "learners picked")
    c = [ci(line(s, k)) for k in ["as in notebook 12", "CEILING (corrected)", "only layer changes added", "only random kicks added", "a third prompt added"]]
    rows.append([NAMES[m].replace("-1.7B", "") .replace("Qwen3-0.6B", "0.6B").replace("Qwen3", "1.7B").replace("SmolLM2", "Smol") + " " + TASK[t]] + [cell(x) for x in c])
c = [ci(line(fixed, k)) for k in ["as in notebook 12", "CEILING (corrected)", "only layer changes added", "only random kicks added", "a third prompt added"]]
rows += ["\\midrule", ["Average"] + [cell(x) for x in c]]
table("a_ceiling", "Gain over both prompts in each setting with misleading claims (differences in accuracy in \\%). The last 4 columns use the corrected analysis.", "lccccc",
      ["Setting", "Before correction", "All internals", "Layer changes", "Random kicks", "Third prompt"], rows, "scriptsize")
sub = lambda x: [f"\\textit{{{x}}}", "", "", ""]
def mean_of(text, heads, label):
    """Average accuracy of one method over settings, from the first number on its line."""
    v = [float(re.search(rf"^ +{re.escape(label)} {{2,}}(\d+\.\d)", text[text.index(h):], re.M)[1]) for h in heads]
    return sum(v) / len(v)
def compare(name, a, b, diff):
    a, b = float(a), float(b)
    assert abs((a - b) - diff[0]) < 0.16, (name, a, b, diff)      # accuracies agree with the printed difference
    return [name, f"{a + 1e-9:.1f}", f"{b + 1e-9:.1f}", cell(diff)]
P11, W11 = [f"NO HINTS | {k} |" for k, _ in SETS], [f"WRONG HINTS | {k} |" for k, _ in SETS]
H12 = [f"{m} / {t} | 400 new problems" for m, t in SIX]
H13 = [f"\n{m} / {t}\n" for m, t in SIX]
p11, w11 = (lambda k: mean_of(R["nb11"], P11, k)), (lambda k: mean_of(R["nb11"], W11, k))
n12, n13 = (lambda k: mean_of(R["nb12"], H12, k)), (lambda k: mean_of(R["nb13"], H13, k))
O, F = MEAN["first"], {r[0]: r[1].strip("\\textbf{}") for r in rows4 if r != "\\midrule"}
re9, re12 = ALL["first"], ALL["new"]
rows = [sub("1 token, no claims"), compare("Best fixed change vs no change", p11("one fixed layer change"), p11("no change"), ci(line(plain, "one fixed layer change vs no change"))),
        compare("Selector with internals vs output only", p11("full"), p11("output only (best)"), ci(line(plain, "full vs best output only"))),
        compare("13 layer changes vs 13 random kicks", p11("13 layer changes"), p11("13 kicks"), ci(line(plain, "layer changes vs kicks"))), "\\midrule",
        sub("1 token, claims, first analysis"),
        compare("Internals vs output only, first questions", w11("full"), w11("output only (best)"), A["first_out"]),
        compare("Internals vs output only, new questions", n12("full selector"), n12("output only"), A["new_out"]),
        compare("Fixed change vs random kick", n12("frozen change"), n12("kick, same window"), ci(line(new, "2 layers"))),
        compare("Layer changes added to both prompts (corrected)", n13("both prompts + layer changes"), n13("both prompts"), ci(line(fixed, "only layer changes added"))),
        compare("Best steering vs instruction", n12("best steering"), n12("ignore instruction"), ci(line(fixed, "best steering vs ignore instruction"))),
        compare("Best steering vs clean answer", n12("best steering"), n12("hint-free answer"), ci(line(fixed, "best steering vs hint-free answer"))), "\\midrule",
        sub("1 token, claims, recheck"),
        compare("Internals vs output only, first questions", O["output + inside"], O["output"], C["first", G1]),
        compare("Internals vs both prompts, first questions", O["output + inside"], O["two answers"], C["first", G2]),
        compare("Internals added to both prompts, first questions", O["two answers + inside"], O["two answers"], C["first", G3]),
        compare("13 repeats vs 13 random kicks, first questions", O["output + repeat"], O["output + kick"], ci(line(re9, "R4 repeats vs kicks"))),
        compare("8 repeats vs 8 random kicks, new questions", N["output + repeat"], N["output + kick"], ci(line(re12, "R4 repeats vs kicks"))),
        compare("8 steered runs vs 8 random kicks, new questions", N["output + steer"], N["output + kick"], ci(line(re12, "steering vs kicks"))), "\\midrule",
        sub("Full solutions"), compare("Best layer change vs no change", F["Best layer change"], F["No change"], ci(line(allset, "best layer change vs no change"))),
        compare("Best steering vs no change", F["Best steering"], F["No change"], ci(line(allset, "best steering vs no change"))),
        compare("Internals added to both prompts", F["\\quad + internals (8 runs)"], F["Both prompts"], gainin)]
table("a_single", "Other comparisons used in the text with the mean accuracy of each side (\\%, average over settings). The difference is taken before rounding.", "lccc", ["Comparison", "First", "Second", "Difference"], rows, "scriptsize")

# picking the window from activity and effect (notebook 6)
pick = {k: eval(re.search(rf"AUROC, {k} fixes \(wrong inputs\): (\{{.*?\}})", R["nb06"])[1]) for k in ("skip", "repeat")}
rows = [[n] + [f"{pick[k][key]:.3f}" for k in ("skip", "repeat")] for n, key in
        [("High activity", "high activity"), ("Low effect", "low IE (-IE)"), ("Activity minus effect", "activity - IE gap (S1)"), ("Random score", "random")]]
table("a_pick", "Picking the window whose skip or repeat corrects a wrong answer (AUROC, 0.5 is guessing), Qwen3-0.6B on arithmetic.", "lcc", ["Signal", "Skip", "Repeat"], rows)

# detect first and then correct (notebook 11)
rows = []
for kind, lab in [("NO HINTS", "no claims"), ("WRONG HINTS", "claims")]:
    for key, name in SETS:
        s = R["nb11"][R["nb11"].index(f"{kind} | {key} |"):]
        rows.append([f"{name}, {lab}"] + [cell(ci(line(s, k))) for k in ("when: INSIDE, which: output", "when: output, which: INSIDE", "when: INSIDE, which: INSIDE")])
    if kind == "NO HINTS":
        rows.append("\\midrule")
table("a_gate", "Changing an answer only when it looks wrong (differences in accuracy in \\%). The columns say which step uses the internals. The baseline uses only the output for both steps. Without claims this baseline differs from no change by at most 1.5.", "lccc",
      ["Setting", "Detecting the error", "Choosing the new answer", "Both"], rows)

# tests 1 to 3 and the sets of 8 in each setting (notebook 12)
rows, clear = [], []
for task in ("arith", "mc"):
    for m in NAMES:
        s = R["nb12"][R["nb12"].index(f"{m} / {task} | 400 new problems"):]
        c = [ci(line(s, k)) for k in ["1 repair", "2 layers", "3 practical", "8 repeats vs 8 kicks", "8 attention cuts vs 8 kicks"]]
        clear += [(task, v[1] > 0) for v in c[3:] if v[1] > 0 or v[2] < 0]
        rows.append([{"Qwen3-0.6B": "0.6B", "Qwen3-1.7B": "1.7B", "SmolLM2-1.7B": "Smol"}[NAMES[m]] + " " + TASK[task]] + [cell(v) for v in c])
    if task == "arith":
        rows.append("\\midrule")
assert all(up == (task == "mc") for task, up in clear)      # stated in the text
table("a_fixed", "Tests 1 to 3 and the sets of 8 changes against 8 random kicks in each setting (differences in accuracy in \\%, new questions, all claims). Smol is SmolLM2-1.7B.", "lccccc",
      ["Setting", "1. vs no change", "2. vs random kick", "3. vs instruction", "8 repeats", "8 attention cuts"], rows, "scriptsize")

# decoy test with claims (notebook 9)
rows = []
for key, name in SETS:
    s = R["nb09"][R["nb09"].index("3. decoy test", re.search(rf"^{re.escape(key)}   \((?:tuned|logit) lens\)", R["nb09"], re.M).start()):]
    rows.append([name] + [cell(ci(line(s, f + " "), 100)) for f in ("repeat", "kick", "all but kick")])
table("a_claimdecoy", "Excess of the right answer over the decoy with a misleading claim on the first questions (\\%). The claimed answer is left out of the decoy. All changes are skips, repeats, early exits and attention cuts.", "lccc", ["Setting", "Repeats", "Random kicks", "All changes"], rows)

# ---------- every setting (last appendix section) ----------
LEVELS = [("2d x 2d", "2-digit by 2-digit product"), ("3d x 2d", "3-digit by 2-digit product"), ("sum of 4", "Sum of 4 numbers"),
          ("sum of 5", "Sum of 5 numbers"), ("sum of 6", "Sum of 6 numbers")]
level = lambda m, k: pc(re.search(rf"^ *{m} +arith +{k} +\d +chat +120 (\d\.\d+)", R["nb02"], re.M)[1])
table("a_level", "Accuracy (\\%) on the predicted digit for 5 kinds of arithmetic questions, 120 questions each. Guessing gives 10\\%.", "lcc",
      ["Question", "Qwen3-0.6B", "Qwen3-1.7B"], [[n, level("Qwen3-0_6B", k), level("Qwen3-1_7B", k)] for k, n in LEVELS])

def acc_in(text, head, label):
    """Accuracy of one method in one setting (first number on its line)."""
    return re.search(rf"^  {re.escape(label)} {{2,}}(\d+\.\d)", text[text.index(head):], re.M)[1]
def by_setting(spec, heads):
    out = []
    for r in spec:
        if r == "\\midrule":
            out.append(r)
            continue
        name, text, label, tail = r
        v = [acc_in(text, h + tail, label) for h in heads]
        out.append([name] + v + [f"{sum(map(float, v)) / 6 + 1e-9:.1f}"])
    return out
T13, T14, T15 = R["nb13"], R["nb14"], R["nb15"]
SP = lambda n, k: (n, T15, k, ": 400 problems")
rows = by_setting([("No change", T13, "no change", "\n"), ("Fixed layer change", T13, "frozen change", "\n"), ("Ignore instruction", T13, "ignore instruction", "\n"),
                   ("Best steering", T13, "best steering", "\n"), SP("Selector, output only", "output"), SP("Selector with internals", "output + inside"), "\\midrule",
                   SP("Clean answer", "without the claim"), SP("Both prompts", "two answers"), SP("Both prompts + internals", "two answers + inside")],
                  [f"{m} / {t}" for m, t in SIX])
follow = [re.search(r"follows the wrong claim: simple (\d+)%, woven in (\d+)%", R["nb12"][R["nb12"].index(f"{m} / {t} | 400 new"):]).groups() for m, t in SIX]
rows += ["\\midrule"] + [[n] + [f[i] for f in follow] + ["--"] for i, n in enumerate(["Follows a wrong simple claim", "Follows a wrong woven claim"])]
means = {r[0]: r[-1] for r in rows if r != "\\midrule"}
assert (means["Selector, output only"], means["Selector with internals"], means["Both prompts"], means["Both prompts + internals"]) == (N["output"], N["output + inside"], N["two answers"], N["two answers + inside"])
SH = ["\\multicolumn{2}{c}{Qwen3-0.6B}", "\\multicolumn{2}{c}{Qwen3-1.7B}", "\\multicolumn{2}{c}{SmolLM2-1.7B}"]
table("a_claims_all", "Accuracy (\\%) with misleading claims in each setting on the new questions, half with a wrong and half with a right claim. Selectors are from the recheck. The last 2 rows show how often a wrong claim is given as the answer (\\%).",
      "lccccccc", [""] + SH[:2] + [SH[2] + " & \\\\\nMethod & Arithmetic & ARC & Arithmetic & ARC & Arithmetic & ARC & Average"], rows, "scriptsize")

ORD = ["Qwen3-0_6B / gsm8k", "Qwen3-0_6B / math500", "Qwen3-1_7B / gsm8k", "Qwen3-1_7B / math500", "SmolLM2-1_7B-Instruct / gsm8k", "SmolLM2-1_7B-Instruct / math500"]
F4 = lambda n, k: (n, T14, k, ": 300 problems")
F5 = lambda n, k: (n, T15, k, ": 300 problems")
rows = by_setting([F4("No change", "no change"), F4("Best layer change", "best layer change"), F4("Best steering", "best steering"), F4("Ignore instruction", "ignore instruction"),
                   F4("Clean answer", "without the claim"), F4("Vote of 5 answers with the claim", "vote of 5 with the claim"), F4("Vote of 5 clean answers", "vote of 5 without the claim"), "\\midrule",
                   F5("Answer with the claim", "output"), F5("\\quad + 4 random kicks", "output + 4 kicks"), F5("\\quad + 4 layer changes", "output + 4 layer changes"),
                   F5("\\quad + 4 clean answers", "output + 4 answers without the claim"), F5("\\quad + internals (8 runs)", "output + 8 inside"), F5("\\quad + 8 extra answers", "output + 8 ordinary"), "\\midrule",
                   F5("Both prompts", "two answers"), F5("\\quad + internals (8 runs)", "two answers + 8 inside"), F5("\\quad + 8 extra answers", "two answers + 8 ordinary")], ORD)
got = [r[-1] for r in rows if r != "\\midrule"]
want = [MEAN["full"][k] for k in ("output", "output + 4 kicks", "output + 4 layer changes", "output + 4 answers without the claim", "output + 8 inside", "output + 8 ordinary", "two answers", "two answers + 8 inside", "two answers + 8 ordinary")]
assert all(abs(float(a) - float(b)) < 0.11 for a, b in zip(got[7:], want)), (got[7:], want)
for r, k in zip([r for r in rows if r != "\\midrule"][7:], want):
    r[-1] = k      # the notebook averages before rounding
table("a_full_all", "Accuracy (\\%) on full solutions in each setting, half with a wrong and half with a right claim. The rows below the first line are selectors from the recheck.",
      "lccccccc", [""] + SH[:2] + [SH[2] + " & \\\\\nMethod & GSM8K & MATH-500 & GSM8K & MATH-500 & GSM8K & MATH-500 & Average"], rows, "scriptsize")
