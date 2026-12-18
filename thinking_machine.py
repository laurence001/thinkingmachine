# -*- coding: utf-8 -*-

# Analyses – Revisiting the myth of the thinking machine
# Google Colab script for analysing the Excel corpus.

# %% Cell 1 – Loading the data
!pip -q install statsmodels openpyxl

import glob, re, warnings
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
import statsmodels.api as sm
warnings.filterwarnings("ignore")

try:
    from google.colab import files
    FILE = list(files.upload().keys())[0]
except Exception:
    FILE = glob.glob("*.xlsx")[0]

xl = pd.ExcelFile(FILE)
df = pd.read_excel(FILE, sheet_name="FINAL" if "FINAL" in xl.sheet_names else 0)
df = df[df["Headline"].notna()].copy()
N = len(df)
print(f"{N} titres chargés depuis {FILE}")

# %% Cell 2 – Preparing the variables
df["French"] = (df["Lang"] == "French").astype(int)
df["Ag"] = (df["Agency"] == "Agency").astype(int)
df["Post"] = (df["Year"] >= 2023).astype(int)
df["Era"] = np.where(df["Post"] == 1, "2023–2025", "2018–2022")
for p in ["Optimism", "Pessimism", "Pragmatism", "Resilience"]:
    df[p] = (df["Posture"] == p).astype(int)

THEMES = ["Threat", "Use/Tool", "Human-machine", "Future", "Identity", "Job", "Trust", "Copyright", "Ethics"]
DOMAINS = ["General", "Production", "Platforms", "Disinformation", "GAI"]
LEX = ["AI", "Robot", "Automation", "Algorithm", "Other"]
MODS = ["Performing", "Substituting", "Infrastructure", "Authority", "Augmentation"]
POST = ["Optimism", "Pessimism", "Pragmatism", "Resilience"]

OUT = {}

def pct(x): return round(100 * x, 1)

def chi(a, b, data=df):
    t = pd.crosstab(data[a], data[b])
    c, p, dof, _ = chi2_contingency(t)
    v = np.sqrt(c / (t.values.sum() * (min(t.shape) - 1)))
    return round(c, 2), dof, p, round(v, 3)

def logit(y, X, data=df):
    m = sm.Logit(data[y], sm.add_constant(data[X].astype(float))).fit(disp=0)
    t = pd.DataFrame({"OR": np.exp(m.params).round(2),
                      "CI low": np.exp(m.conf_int()[0]).round(2),
                      "CI high": np.exp(m.conf_int()[1]).round(2),
                      "p": m.pvalues.round(3)})
    return m, t

# %% Cell 3 – 4.1 Corpus composition
print("\n=== Langue ==="); print(df["Lang"].value_counts(normalize=True).mul(100).round(1))
print("\n=== Continent ==="); print(df["Continent"].value_counts(normalize=True).mul(100).round(1))
print("\n=== Type de source ==="); print(df["Type"].value_counts(normalize=True).mul(100).round(1))
print("\n=== Type × langue (%) ==="); print(pd.crosstab(df["Type"], df["Lang"], normalize="columns").mul(100).round(1))
print("\n=== Année (%) ==="); print(df["Year"].value_counts(normalize=True).sort_index().mul(100).round(1))
top3 = df["Country"].value_counts(normalize=True).head(3)
print(f"\nTop 3 pays : {list(top3.index)} = {pct(top3.sum())}%")
OUT["4.1 Type x Lang"] = pd.crosstab(df["Type"], df["Lang"], margins=True)

# %% Cell 4 – 4.2 Lexical markers and mythification
lex = pd.DataFrame({"n": df[LEX].sum(),
                    "% corpus": (df[LEX].mean() * 100).round(1),
                    "% myth": [pct(df.loc[df[l] == 1, "Myth"].mean()) for l in LEX],
                    "% acting": [pct(df.loc[df[l] == 1, "Acting"].mean()) for l in LEX],
                    "% agency": [pct(df.loc[df[l] == 1, "Ag"].mean()) for l in LEX]})
print("\n=== Marqueurs lexicaux ==="); print(lex)
print("\n'Robot' par période (%) :", df.groupby("Era")["Robot"].mean().mul(100).round(1).to_dict())
OUT["4.2 Lexical"] = lex

m = df["Myth"] == 1
print(f"\nMythifiés : {m.sum()} ({pct(m.mean())}%) – EN {df.loc[m,'Lang'].eq('English').sum()}, FR {df.loc[m,'Lang'].eq('French').sum()}")
print(f"Acting : {df['Acting'].sum()} ({pct(df['Acting'].mean())}%)")
print(f"Attributed agency : {df['Ag'].sum()} ({pct(df['Ag'].mean())}%) – "
      f"EN {pct(df.loc[df.French==0,'Ag'].mean())}%, FR {pct(df.loc[df.French==1,'Ag'].mean())}%")
mm = df[m]
overlap = {"Acting + agency": int(((mm.Acting == 1) & (mm.Ag == 1)).sum()),
           "Acting seul": int(((mm.Acting == 1) & (mm.Ag == 0)).sum()),
           "Agency seule": int(((mm.Acting == 0) & (mm.Ag == 1)).sum()),
           "Métaphore / construction nominale": int(((mm.Acting == 0) & (mm.Ag == 0)).sum())}
print("Recouvrement parmi les mythifiés :", overlap)
print("Acting hors mythifiés (doit être 0) :", int(df.loc[~m, "Acting"].sum()))
OUT["4.2 Overlap"] = pd.Series(overlap, name="n").to_frame()

# Identifying verbs in headlines where AI is presented as acting.
VERBS = {
    "write": r"(\b\w*writ\w*|\bwrote|\br[ée]dig\w*|\b[ée]cri\w*|la r[ée]daction d|la plume)",
    "replace": r"\b(replac\w*|rempla\w*)\b",
    "generate": r"\b(generat\w*|g[ée]n[èée]r\w*)\b",
    "help": r"\b(help\w*|aid\w*)\b",
    "transform": r"\b(transform\w*)\b",
    "change": r"\b(chang\w*)\b",
    "say": r"\b(say\w*|said|dit|dire|r[ée]pond\w*)\b",
    "threaten": r"\b(threat(en\w*)?|menac\w*)\b",
    "warn": r"\b(warn\w*|alert\w*)\b",
}
act = df[df["Acting"] == 1]["Headline"].str.lower()
verbs = pd.Series({v: int(act.str.contains(rx, regex=True).sum()) for v, rx in VERBS.items()}).sort_values(ascending=False)
print("\n=== Verbes (titres Acting contenant la forme) ==="); print(verbs)
print("NB : vérifiez manuellement les correspondances, les expressions régulières peuvent capter des faux positifs.")
OUT["4.2 Verbs"] = verbs.to_frame("n")

# %% Cell 5 – Postures across themes, domains and modalities
th = pd.DataFrame({t: df.loc[df[t] == 1, "Posture"].value_counts(normalize=True).reindex(POST).mul(100).round(1) for t in THEMES}).T
dm = pd.DataFrame({d: df.loc[df[d] == 1, "Posture"].value_counts(normalize=True).reindex(POST).mul(100).round(1) for d in DOMAINS}).T
print("\n=== Posture par thème (%) ==="); print(th)
print("\n=== Posture par domaine (%) ==="); print(dm)
OUT["Posture x Theme"] = th; OUT["Posture x Domain"] = dm
for lang in ["English", "French"]:
    s = df[(df.Lang == lang) & m]
    t = pd.crosstab(s["Sub-myth"], s["Posture"], normalize="index").reindex(index=MODS, columns=POST).mul(100).round(1)
    t["n"] = s["Sub-myth"].value_counts().reindex(MODS)
    print(f"\n=== Posture par modalité – {lang} (%) ==="); print(t)
    OUT[f"Modality x Posture {lang[:2]}"] = t

# %% Cell 6 – 4.3 Distribution of mythification modalities
mods = mm["Sub-myth"].value_counts().reindex(MODS).to_frame("n")
mods["% mythifiés"] = (mods["n"] / len(mm) * 100).round(1)
print("\n=== Modalités ==="); print(mods)
OUT["4.3 Modalities"] = mods

# %% Cell 7 – 4.4 Chi-square tests (Table 5)
rows = [("Acting × Myth", "Acting", "Myth", df),
        ("Job × Sub-myth", "Job", "Sub-myth", df),
        ("Job × Sub-myth (mythifiés seulement)", "Job", "Sub-myth", mm),
        ("Threat × Posture", "Threat", "Posture", df),
        ("Sub-myth × Posture", "Sub-myth", "Posture", df),
        ("Posture × Myth", "Posture", "Myth", df),
        ("Era × Myth", "Era", "Myth", df),
        ("Lang × Myth", "Lang", "Myth", df),
        ("Continent × Myth", "Continent", "Myth", df),
        ("Interrogative × Myth", "Interrogative", "Myth", df)]
t5 = pd.DataFrame([(lab, *chi(a, b, d)) for lab, a, b, d in rows],
                  columns=["Association", "χ²", "df", "p", "Cramér's V"]).set_index("Association")
t5["p"] = t5["p"].apply(lambda p: "< .001" if p < .001 else f"{p:.3f}")
print("\n=== Tableau 5 ==="); print(t5)
print("Mythification interrogatives / affirmatives (%) :",
      pct(df.loc[df.Interrogative == 1, "Myth"].mean()), "/", pct(df.loc[df.Affirmative == 1, "Myth"].mean()))
OUT["Table 5"] = t5

# %% Cell 8 – Logistic regression
# Acting is excluded because of perfect separation.
# Optimism and Other are the reference categories.
X_LOGIT = ["Threat", "Future", "Job", "Ethics", "AI", "Robot", "Automation", "Algorithm",
           "Pessimism", "Pragmatism", "Resilience", "French"]
mod, tab = logit("Myth", X_LOGIT)
print(f"\n=== Logit Myth (N = {int(mod.nobs)}, pseudo-R² = {mod.prsquared:.2f}) ==="); print(tab)
OUT["Logit Myth"] = tab

# %% Cell 9 – Additional multinomial analysis
# Exploratory analysis not included in the manuscript. Optimism is the reference category.
y = pd.Categorical(df["Posture"], categories=POST).codes
Xm = sm.add_constant(df[["Acting", "French"] + THEMES].astype(float))
mn = sm.MNLogit(y, Xm).fit(disp=0)
mnt = pd.concat({POST[i + 1]: pd.DataFrame({"RRR": np.exp(mn.params[i]).round(2),
                                             "p": mn.pvalues[i].round(3)}) for i in range(3)}, axis=1)
print(f"\n=== Multinomiale (réf. Optimism), pseudo-R² = {mn.prsquared:.2f} ==="); print(mnt)
OUT["Multinomial"] = mnt

# %% Cell 10 – Comparing the periods before and after ChatGPT
def period_table(d):
    g = d.groupby("Era")
    t = pd.DataFrame({"n": g.size(), "Myth %": g["Myth"].mean().mul(100).round(1),
                      "Acting %": g["Acting"].mean().mul(100).round(1),
                      "Agency %": g["Ag"].mean().mul(100).round(1)})
    for p in POST: t[f"{p} %"] = g[p].mean().mul(100).round(1)
    return t
per = pd.concat({"All": period_table(df), "English": period_table(df[df.French == 0]),
                 "French": period_table(df[df.French == 1])})
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 20)
print("\n=== Avant / après ChatGPT ==="); print(per)
for v in ["Myth", "Acting", "Ag"]:
    c, dof, p, V = chi("Era", v)
    print(f"Era × {v}: χ² = {c}, df = {dof}, p = {p:.4f}, V = {V}")
OUT["Pre-post"] = per

# %% Cell 11 – Robustness checks
df["TypeNews"] = df["Type"].isin(["Online news", "Specialised online news"]).astype(int)
TYPES = [t for t in df["Type"].unique() if t != "Online news"]

for t in TYPES: df["T_" + t] = (df["Type"] == t).astype(int)

# Online news is the reference category for source types.
# General is excluded from the controls to avoid collinearity.
CTRL = THEMES + [d for d in DOMAINS if d != "General"] + ["T_" + t for t in TYPES]

rob = []
for y_ in ["Myth", "Ag", "Acting"]:
    _, t = logit(y_, ["Post", "French"] + CTRL)
    _, t2 = logit(y_, ["Post", "French"] + ["T_" + t for t in TYPES])
    rob.append([y_, t.loc["Post", "OR"], t.loc["Post", "p"], t.loc["French", "OR"], t.loc["French", "p"],
                t2.loc["French", "OR"], t2.loc["French", "p"]])
rob = pd.DataFrame(rob, columns=["Outcome", "Post OR (full)", "p", "French OR (full)", "p ",
                                 "French OR (type only)", "p "]).set_index("Outcome")
print("\n=== Robustesse (contrôles : thèmes, domaines, type de source) ==="); print(rob)

news = df[df["TypeNews"] == 1]
print(f"\nSources non-news : {pct(1 - df['TypeNews'].mean())}%")
print("Myth % dans les médias d'information, par période :", news.groupby("Era")["Myth"].mean().mul(100).round(1).to_dict(),
      "| V =", chi("Era", "Myth", news)[3])
print("Myth % par type de source :", df.groupby("Type")["Myth"].mean().mul(100).round(1).to_dict())
OUT["Robustness"] = rob

# %% Cell 12 – Exporting the results
with pd.ExcelWriter("results.xlsx") as w:
    for k, v in OUT.items():
        v.to_excel(w, sheet_name=re.sub(r"[\\/*?:\[\]]", "", k)[:31])
print("\nExport : results.xlsx")
try:
    files.download("results.xlsx")
except Exception:
    pass

# %% [markdown]

# %% Cell 1 – Loading the data
import os, glob
import pandas as pd

FILE = None
try:
    from google.colab import files # Google Colab
    up = files.upload()
    FILE = list(up.keys())[0]
except Exception:
    cands = glob.glob("*.xlsx")
    FILE = cands[0] if cands else None
assert FILE, "No .xlsx file found"
df = pd.read_excel(FILE, sheet_name="FINAL") if "FINAL" in pd.ExcelFile(FILE).sheet_names else pd.read_excel(FILE)
df = df[df["Headline"].notna()].copy()
print(f"{len(df)} headlines loaded from {FILE}")

# %% Cell 2 – Figure settings
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

OUT = "figures"
os.makedirs(OUT, exist_ok=True)
DPI = 300

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 12,
    "legend.fontsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#333333",
    "savefig.dpi": DPI,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.15,
})

INK = "#111111"
POSTURES = ["Pessimism", "Resilience", "Pragmatism", "Optimism"]

# Greyscale palette, from darkest to lightest, for print readability.
P_COL = {"Pessimism": "#1a1a1a", "Resilience": "#5c5c5c", "Pragmatism": "#9e9e9e", "Optimism": "#d9d9d9"}
P_TXT = {"Pessimism": "white", "Resilience": "white", "Pragmatism": "black", "Optimism": "black"}
LANGS = ["English", "French"]
MODS = ["Performing", "Substituting", "Infrastructure", "Authority", "Augmentation"]
THEMES = ["Threat", "Use/Tool", "Human-machine", "Future", "Identity", "Job", "Trust", "Copyright", "Ethics"]
DOMAINS = {"General": "General AI", "Production": "News production", "Platforms": "Platforms",
           "Disinformation": "Disinformation", "GAI": "Generative AI"}
LEX = ["AI", "Robot", "Automation", "Algorithm", "Other"]

df["Lex"] = df[LEX].idxmax(axis=1)
df["Ag"] = (df["Agency"].astype(str).str.strip() == "Agency").astype(int)

def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=DPI)
    plt.show()

def pct_label(ax, x, y, v, color, ha="center"):
    ax.text(x, y, f"{v:.0f}%", ha=ha, va="center", color=color, fontsize=10.5, fontweight="bold")

# %% Cell 3 – Figure 1: Source types by language
order = ["Online news", "Specialised online news", "Scientific/educational organisation",
         "Professional organisation", "Blog"]
labels = {"Scientific/educational organisation": "Scientific/educational org.",
          "Professional organisation": "Professional org."}
grey = ["#1a1a1a", "#4d4d4d", "#808080", "#b3b3b3", "#e0e0e0"]
tab = pd.crosstab(df["Lang"], df["Type"], normalize="index")[order] * 100
n = df["Lang"].value_counts()

fig, ax = plt.subplots(figsize=(10, 3.2))
for i, lang in enumerate(LANGS):
    left = 0
    for j, t in enumerate(order):
        v = tab.loc[lang, t]
        ax.barh(i, v, left=left, color=grey[j], edgecolor="white", height=0.6)
        if v >= 5:
            pct_label(ax, left + v / 2, i, v, "white" if j < 3 else "black")
        left += v
ax.set_yticks(range(len(LANGS)))
ax.set_yticklabels([f"{l}\n(n = {n[l]})" for l in LANGS])
ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.set_xlabel("Share of headlines (%)")
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.legend(handles=[Patch(color=grey[j], label=labels.get(t, t)) for j, t in enumerate(order)],
          ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.3))
save(fig, "Figure1_media_type_by_language")

# %% Cell 4 – Figure 2: Lexical markers, mythification and acting
rows = []
for lex in LEX:
    g = df[df["Lex"] == lex]
    gm = g[g["Myth"] == 1]
    rows.append(dict(
        lex=lex, n=len(g),
        myth=g["Myth"].mean() * 100, acting=g["Acting"].mean() * 100, agency=g["Ag"].mean() * 100,
        posture=g["Posture"].mode().iat[0],
        submyth=gm["Sub-myth"].mode().iat[0] if len(gm) else "–",
        theme=g[THEMES].sum().idxmax(),
    ))
r = pd.DataFrame(rows).sort_values("myth").reset_index(drop=True)

fig = plt.figure(figsize=(14, 5.6))
ax = fig.add_axes([0.555, 0.13, 0.42, 0.74])
cols_x = [0.01, 0.125, 0.215, 0.315, 0.44] # Text column positions in figure coordinates.
heads = ["Marker", "Dominant\nposture", "Dominant\nmodality*", "Dominant\ntheme", "Attributed\nagency"]
for x, h in zip(cols_x, heads):
    fig.text(x, 0.92, h, fontsize=12, fontweight="bold", va="center")
fig.add_artist(Line2D([0.01, 0.97], [0.885, 0.885], color=INK, lw=1.4))

ys = np.arange(len(r))
for i, row in r.iterrows():
    yf = 0.13 + 0.74 * (i + 0.5) / len(r)
    fig.text(cols_x[0], yf + 0.012, row["lex"], fontsize=13, fontweight="bold", va="center")
    fig.text(cols_x[0], yf - 0.03, f"n = {row['n']}", fontsize=10.5, color="#555555", va="center")
    fig.text(cols_x[1], yf, row["posture"], fontsize=12, style="italic", va="center")
    fig.text(cols_x[2], yf, row["submyth"], fontsize=12, va="center")
    fig.text(cols_x[3], yf, row["theme"], fontsize=12, va="center")
    fig.text(cols_x[4] + 0.025, yf, f"{row['agency']:.1f}%", fontsize=12, va="center", ha="center")
    lo, hi = sorted([row["acting"], row["myth"]])
    ax.plot([lo, hi], [i, i], color="#444444", lw=2.2, zorder=1)
    ax.scatter(row["acting"], i, s=170, facecolor="white", edgecolor=INK, lw=2, zorder=3)
    ax.scatter(row["myth"], i, s=170, color=INK, zorder=3)
    ax.text(row["acting"] - 2.5, i, f"{row['acting']:.1f}%", ha="right", va="center", fontsize=11)
    ax.text(row["myth"] + 2.5, i, f"{row['myth']:.1f}%", ha="left", va="center", fontsize=11, fontweight="bold")

ax.set_ylim(-0.5, len(r) - 0.5)
ax.set_xlim(-12, 100)
ax.set_xticks([0, 20, 40, 60, 80, 100])
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.grid(axis="x", ls=":", color="#bbbbbb")
ax.set_xlabel("Share of headlines (%)", fontsize=12, fontweight="bold")
ax.legend(handles=[
    Line2D([], [], marker="o", ls="", ms=11, color=INK, label="Myth rate"),
    Line2D([], [], marker="o", ls="", ms=11, mfc="white", mec=INK, mew=2, label="Acting rate"),
], loc="lower right", frameon=True, framealpha=1, edgecolor="#cccccc")

save(fig, "Figure2_lexical_markers")

# %% Cell 5 – Figure 3: Postures by domain and language
from matplotlib.patches import Rectangle
BLOCKS = [("Domain of reference", list(DOMAINS))]

def theme_table(d, cats):
    out = {c: d[d[c] == 1]["Posture"].value_counts(normalize=True).reindex(POSTURES).fillna(0) * 100 for c in cats}
    return pd.DataFrame(out).T

# Domains are ordered by their overall share of pessimism, across both languages.
order = []
for _, cats in BLOCKS:
    order.append(theme_table(df, cats).sort_values("Pessimism", ascending=False).index.tolist())
rows = order[0]
ypos = list(range(len(rows)))

cmap = mpl.colormaps["Greys"]
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
for k, (ax, lang) in enumerate(zip(axes, LANGS)):
    d = df[df["Lang"] == lang]
    t = theme_table(d, rows)
    for r_i, (c, y) in enumerate(zip(rows, ypos)):
        vals = t.loc[c].values
        jmax = int(np.argmax(vals))
        for j, v in enumerate(vals):
            ax.add_patch(Rectangle((j, y), 1, 1, color=cmap(min(v, 80) / 80 * 0.9), ec="white", lw=2))
            ax.text(j + 0.5, y + 0.5, f"{v:.0f}", ha="center", va="center", fontsize=12.5,
                    color="white" if v > 45 else "black", fontweight="bold" if j == jmax else "normal")
        ax.add_patch(Rectangle((jmax + 0.04, y + 0.04), 0.92, 0.92, fill=False, ec=INK, lw=2.2))
    ax.set_xlim(0, len(POSTURES))
    ax.set_ylim(ypos[-1] + 1, 0)
    ax.set_xticks(np.arange(len(POSTURES)) + 0.5)
    ax.set_xticklabels(POSTURES, fontsize=11.5)
    ax.xaxis.tick_top()
    nrow = [int((d[c] == 1).sum()) for c in rows]
    ax.set_yticks(np.array(ypos) + 0.5)
    if k == 0:
        ax.set_yticklabels([f"{DOMAINS.get(c, c)} (n = {n_})" for c, n_ in zip(rows, nrow)], fontsize=12.5)
    else:
        ax.set_yticklabels([f"n = {n_}" for n_ in nrow], fontsize=11, color="#555555")
    ax.set_title(f"{lang} (n = {len(d)})", pad=34, fontsize=15)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
fig.subplots_adjust(wspace=0.32, left=0.22)

save(fig, "Figure3_posture_by_domain_heatmap")

# %% Cell 5b – Figure 5: Before and after ChatGPT
df["Post"] = (df["Year"] >= 2023).astype(int)
MEAS = [("Myth", "Mythification"), ("Acting", "Acting representation"), ("Ag", "Attributed agency")]
panels = [("All headlines", df), ("English", df[df["Lang"] == "English"]), ("French", df[df["Lang"] == "French"])]

fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), sharex=True)
for k, (ax, (title, d)) in enumerate(zip(axes, panels)):
    pre, post = d[d["Post"] == 0], d[d["Post"] == 1]
    for i, (col, lab) in enumerate(MEAS):
        a, b = pre[col].mean() * 100, post[col].mean() * 100
        ax.annotate("", xy=(b, i), xytext=(a, i),
                    arrowprops=dict(arrowstyle="-|>", color="#444444", lw=2.2, shrinkA=9, shrinkB=9, mutation_scale=16))
        ax.scatter(a, i, s=190, facecolor="white", edgecolor=INK, lw=2, zorder=3)
        ax.scatter(b, i, s=190, color=INK, zorder=3)
        ax.text(a + 2.6, i, f"{a:.1f}%", ha="left", va="center", fontsize=11)
        ax.text(b - 2.6, i, f"{b:.1f}%", ha="right", va="center", fontsize=11, fontweight="bold")
        ax.text((a + b) / 2, i - 0.3, f"{b - a:+.1f} pts", ha="center", va="bottom", fontsize=10, color="#555555")
    ax.set_yticks(range(len(MEAS)))
    ax.set_yticklabels([lab for _, lab in MEAS] if k == 0 else [], fontsize=12.5)
    ax.set_ylim(len(MEAS) - 0.4, -0.7)
    ax.set_xlim(0, 70)
    ax.set_xticks([0, 20, 40, 60])
    ax.grid(axis="x", ls=":", color="#bbbbbb")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title(title, fontsize=14, pad=30)
    ax.text(0.5, 1.03, f"n = {len(pre)} → {len(post)}", transform=ax.transAxes, ha="center",
            va="bottom", fontsize=11, color="#555555")
    ax.set_xlabel("Share of headlines (%)")
fig.legend(handles=[
    Line2D([], [], marker="o", ls="", ms=11, mfc="white", mec=INK, mew=2, label="Before ChatGPT (2018–2022)"),
    Line2D([], [], marker="o", ls="", ms=11, color=INK, label="After ChatGPT (2023–2025)"),
], ncol=2, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.1), fontsize=12)
fig.tight_layout()
save(fig, "Figure5_pre_post_ChatGPT")

# %% Cell 6 – Figure 4: Postures by mythic modality and language
m = df[df["Myth"] == 1]
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
for ax, lang in zip(axes, LANGS):
    d = m[m["Lang"] == lang]
    t = pd.crosstab(d["Sub-myth"], d["Posture"], normalize="index").reindex(index=MODS, columns=POSTURES).fillna(0) * 100
    nmod = d["Sub-myth"].value_counts().reindex(MODS).fillna(0).astype(int)
    for i, mod in enumerate(MODS):
        left = 0
        for p in POSTURES:
            v = t.loc[mod, p]
            ax.barh(i, v, left=left, color=P_COL[p], edgecolor="white", height=0.65)
            if v >= 8:
                pct_label(ax, left + v / 2, i, v, P_TXT[p])
            left += v
    ax.set_yticks(range(len(MODS)))
    if lang == LANGS[0]:
        ax.set_yticklabels([f"{mod} (n = {nmod[mod]})" for mod in MODS])
    else:
        ax.set_yticklabels([f"n = {nmod[mod]}" for mod in MODS], fontsize=10.5, color="#555555")
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of mythified headlines (%)")
    ax.set_title(f"{lang} (n = {len(d)})", pad=10)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
fig.legend(handles=[Patch(color=P_COL[p], label=p) for p in POSTURES], ncol=4, frameon=False,
           loc="lower center", bbox_to_anchor=(0.5, -0.06))
fig.tight_layout()
save(fig, "Figure4_posture_by_modality_language")

# %% Cell 7 – Downloading the figures
import shutil
shutil.make_archive("figures_300dpi", "zip", OUT)
try:
    from google.colab import files
    files.download("figures_300dpi.zip")
except Exception:
    print("Figures saved in folder", OUT)
