#!/usr/bin/env python3
"""Generate docs/pipeline-light.svg and docs/pipeline-dark.svg for the README.

One geometry, two theme token sets. Neutrals follow GitHub's own chrome so the
diagram sits naturally on github.com; series colors are the validated palette
(blue = tabular, aqua/green = image, amber = fusion).
"""

W, H = 860, 1204

THEMES = {
    "light": dict(
        ink="#1f2328", sec="#59636e", muted="#818b98",
        border="#d1d9e0", line="#8c959f",
        card="#f6f8fa", node="#ffffff",
        chip_bg="#1f2328", chip_fg="#ffffff",
        blue="#2a78d6", green="#1baf7a", amber="#eda100",
        wash_blue="rgba(42,120,214,0.06)", wash_green="rgba(27,175,122,0.07)",
    ),
    "dark": dict(
        ink="#e6edf3", sec="#9198a1", muted="#848d97",
        border="#3d444d", line="#6e7681",
        card="#161b22", node="#212830",
        chip_bg="#e6edf3", chip_fg="#0d1117",
        blue="#3987e5", green="#199e70", amber="#c98500",
        wash_blue="rgba(57,135,229,0.10)", wash_green="rgba(25,158,112,0.13)",
    ),
}

SANS = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
MONO = "ui-monospace,SFMono-Regular,'SF Mono',Menlo,Consolas,monospace"


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class Svg:
    def __init__(self, t):
        self.t = t
        self.parts = []

    def add(self, s):
        self.parts.append(s)

    def text(self, x, y, s, size=12, fill=None, weight=None, anchor="start",
             mono=False, spacing=None):
        fill = fill or self.t["ink"]
        w = f' font-weight="{weight}"' if weight else ""
        a = f' text-anchor="{anchor}"' if anchor != "start" else ""
        fam = MONO if mono else SANS
        ls = f' letter-spacing="{spacing}"' if spacing else ""
        self.add(f'<text x="{x}" y="{y}" font-family="{esc(fam)}" font-size="{size}"'
                 f' fill="{fill}"{w}{a}{ls}>{esc(s)}</text>')

    def rect(self, x, y, w, h, fill="none", stroke=None, sw=1, rx=8, dash=None):
        s = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}"{s}{d}/>')

    def swatch(self, x, y, color):
        self.rect(x, y, 10, 10, fill=color, rx=2)

    def arrow(self, x1, y1, x2, y2):
        self.add(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}"'
                 f' stroke="{self.t["line"]}" stroke-width="1.5" marker-end="url(#arr)"/>')

    def node(self, x, y, w, h, main, sub=None, stroke=None, sw=1, fill=None,
             main_size=11.5, bold=False):
        cx = x + w / 2
        self.rect(x, y, w, h, fill=fill or self.t["node"],
                  stroke=stroke or self.t["border"], sw=sw, rx=6)
        if sub:
            self.text(cx, y + h / 2 - 3, main, size=main_size, anchor="middle",
                      weight=600 if bold else None)
            self.text(cx, y + h / 2 + 12, sub, size=10, fill=self.t["muted"],
                      anchor="middle", mono=True)
        else:
            self.text(cx, y + h / 2 + 4, main, size=main_size, anchor="middle",
                      weight=600 if bold else None)

    def render(self):
        t = self.t
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}"'
                f' viewBox="0 0 {W} {H}" role="img"'
                f' aria-label="POSAS training and inference pipeline">'
                f'<defs>'
                f'<marker id="arr" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7"'
                f' markerHeight="7" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="{t["line"]}"/></marker>'
                f'<filter id="blur" x="-40%" y="-40%" width="180%" height="180%">'
                f'<feGaussianBlur stdDeviation="5"/></filter>'
                f'</defs>')
        return head + "".join(self.parts) + "</svg>"


def build(theme_name):
    t = THEMES[theme_name]
    s = Svg(t)

    # ---------- legend ----------
    lx = 16
    for color, label in ((t["blue"], "tabular branch"), (t["green"], "image branch"),
                         (t["amber"], "fusion")):
        s.swatch(lx, 11, color)
        s.text(lx + 16, 20, label, size=11.5, fill=t["sec"])
        lx += 16 + int(len(label) * 6.6) + 26
    s.text(844, 20, "POSAS pipeline", size=11.5, fill=t["muted"], anchor="end")

    # ---------- 1 · inputs ----------
    s.rect(16, 40, 400, 120, fill=t["wash_blue"], stroke=t["border"])
    s.swatch(32, 58, t["blue"])
    s.text(48, 67, "players.csv — season stats (FBref)", size=13, weight=600)
    s.text(32, 92, "14 numeric features: Min, 90s, Gls, xG, PrgC, …", size=12, fill=t["sec"])
    s.text(32, 111, "+ Posicion (categorical)", size=12, fill=t["sec"])
    s.rect(32, 124, 236, 21, fill=t["chip_bg"], rx=4)
    s.text(150, 138.5, "Target = world-class in 2023-24", size=11, fill=t["chip_fg"],
           anchor="middle", mono=True)

    s.rect(428, 40, 416, 120, fill=t["wash_green"], stroke=t["border"])
    s.swatch(444, 58, t["green"])
    s.text(460, 67, "heat_maps/*.npy — 64×64 heatmaps", size=13, weight=600)
    s.text(444, 92, "grayscale occupancy map, one per player:", size=12, fill=t["sec"])
    s.text(444, 111, "where they occupied the pitch all season", size=12, fill=t["sec"])
    s.text(444, 138, "linked by heatmap_filename", size=10.5, fill=t["muted"], mono=True)

    # mini pitch (fixed dark tile in both themes: it depicts the data itself)
    px, py = 752, 56
    s.rect(px, py, 76, 88, fill="#1e231e", rx=5)
    s.add(f'<g stroke="rgba(255,255,255,0.18)" fill="none" stroke-width="1">'
          f'<rect x="{px+7}" y="{py+7}" width="62" height="74" rx="2"/>'
          f'<line x1="{px+7}" y1="{py+44}" x2="{px+69}" y2="{py+44}"/>'
          f'<circle cx="{px+38}" cy="{py+44}" r="9"/>'
          f'<rect x="{px+22}" y="{py+7}" width="32" height="11"/>'
          f'<rect x="{px+22}" y="{py+70}" width="32" height="11"/></g>')
    s.add(f'<g filter="url(#blur)" fill="#ffffff">'
          f'<circle cx="{px+56}" cy="{py+26}" r="9" opacity="0.55"/>'
          f'<circle cx="{px+60}" cy="{py+46}" r="7" opacity="0.4"/>'
          f'<circle cx="{px+48}" cy="{py+16}" r="6" opacity="0.5"/>'
          f'<circle cx="{px+44}" cy="{py+38}" r="7" opacity="0.25"/>'
          f'<circle cx="{px+56}" cy="{py+66}" r="5" opacity="0.2"/></g>')

    # merge arrows into CV band
    s.arrow(216, 160, 424, 196)
    s.arrow(636, 160, 440, 196)

    # ---------- 2 · repeated CV ----------
    s.rect(16, 204, 828, 64, fill=t["card"], stroke=t["border"])
    mx, my = 38, 211
    for r in range(5):
        for c in range(5):
            cell_stroke = f' stroke="{t["ink"]}" stroke-width="1.4"' if r == 0 else ""
            s.add(f'<rect x="{mx + c * 11}" y="{my + r * 10}" width="8" height="7"'
                  f' rx="1.5" fill="{t["border"]}"{cell_stroke}/>')
    s.text(106, 228, "Repeated stratified 5-fold CV — 5 seeds × 5 folds = 25 runs",
           size=13, weight=600)
    s.text(106, 249, "each player is out-of-fold once per repeat · artifacts saved from repeat 0 only",
           size=12, fill=t["sec"])
    s.text(828, 228, "src/train/cv.py", size=10.5, fill=t["muted"], anchor="end", mono=True)

    s.arrow(430, 268, 430, 298)
    s.text(444, 288, "for each fold: train 4/5 · val 1/5", size=11.5, fill=t["sec"])

    # ---------- 3 · one fold (container) ----------
    s.rect(16, 304, 828, 644, fill="none", stroke=t["line"], sw=1.2, rx=12, dash="6 5")
    s.text(36, 330, "ONE TRAINING FOLD", size=10.5, fill=t["sec"], weight=600, spacing="0.08em")
    s.text(828, 330, "src/train/fold_runner.py", size=10.5, fill=t["muted"], anchor="end", mono=True)

    # preprocessing cards
    s.rect(36, 346, 390, 146, fill=t["wash_blue"], stroke=t["border"])
    s.swatch(52, 362, t["blue"])
    s.text(68, 371, "Tabular preprocessing — fit on train only", size=12.5, weight=600)
    for i, line in enumerate([
        "• +2 ratios on raw totals (Gls/xG, PrgP/PrgC)",
        "• +9 per-90 rates added (totals kept) → 25 numeric",
        "• StandardScaler · Posicion → index (UNK = 0)",
    ]):
        s.text(52, 396 + i * 19, line, size=11.5, fill=t["sec"])
    s.text(416, 478, "src/data/tabular.py", size=10, fill=t["muted"], anchor="end", mono=True)

    s.rect(438, 346, 390, 146, fill=t["wash_green"], stroke=t["border"])
    s.swatch(454, 362, t["green"])
    s.text(470, 371, "Heatmap preprocessing — eval is deterministic", size=12.5, weight=600)
    for i, line in enumerate([
        "• μ, σ computed on the train split only",
        "• train-only: shift ±2 px · rotate ±10° · dropout",
        "• always: resize 64 · blur σ 0.5 · normalize",
    ]):
        s.text(454, 396 + i * 19, line, size=11.5, fill=t["sec"])
    s.text(818, 478, "src/data/transforms.py", size=10, fill=t["muted"], anchor="end", mono=True)

    s.arrow(231, 492, 231, 516)
    s.arrow(633, 492, 633, 516)

    # model block
    s.rect(36, 520, 792, 296, fill=t["card"], stroke=t["border"], rx=10)
    s.text(432, 542, "FusionModel — src/models/fusion.py · cnn.py · mlp.py",
           size=10.5, fill=t["muted"], anchor="middle", mono=True)

    # image stack
    s.node(76, 556, 310, 32, "heatmap  (B, 1, 64, 64)")
    s.arrow(231, 588, 231, 602)
    s.node(76, 604, 310, 32, "ResNet18 (first conv → 1 channel)")
    s.arrow(231, 636, 231, 650)
    s.node(76, 652, 310, 32, "f_img  (B, 128)", stroke=t["green"], sw=1.5, bold=True)

    # tabular stack
    s.node(478, 556, 310, 32, "25 scaled features + emb(Posicion, 8)")
    s.arrow(633, 588, 633, 602)
    s.node(478, 604, 310, 32, "MLP 33 → 128 → 64 · BN · dropout")
    s.arrow(633, 636, 633, 650)
    s.node(478, 652, 310, 32, "f_tab  (B, 128)", stroke=t["blue"], sw=1.5, bold=True)

    # merge into gate
    s.arrow(231, 684, 424, 706)
    s.arrow(633, 684, 440, 706)
    s.node(176, 710, 512, 42, "gate  g = σ( W · [ f_img ; f_tab ] )",
           sub="f = g · f_img + (1 − g) · f_tab", stroke=t["amber"], sw=1.5)
    s.arrow(432, 752, 432, 766)
    s.node(256, 768, 352, 32, "head 128 → 64 → 1 → sigmoid → p", bold=True)

    # training loop strip
    s.rect(36, 832, 792, 56, fill="none", stroke=t["border"])
    s.text(52, 852, "Training loop", size=11.5, weight=600)
    s.text(160, 852, "BCE + pos_weight (neg/pos) · AdamW 1e-3 + OneCycleLR · mixup α 0.2 (train only)",
           size=11.5, fill=t["sec"])
    s.text(160, 872, "best epoch by val ROC-AUC · early stopping after 12 stale epochs · ≤ 60 epochs",
           size=11.5, fill=t["sec"])
    s.text(818, 872, "src/train/trainer.py", size=10, fill=t["muted"], anchor="end", mono=True)

    # fold outputs
    s.rect(36, 900, 380, 34, fill="none", stroke=t["border"])
    s.text(226, 916, "OOF probabilities for the fold's val players", size=11.5,
           anchor="middle", weight=600)
    s.text(226, 929, "(best state · deterministic eval)", size=9.5, fill=t["muted"], anchor="middle")
    s.rect(428, 900, 400, 34, fill="none", stroke=t["border"])
    s.text(628, 916, "repeat-0 artifacts → models/fold_k/", size=11.5, anchor="middle", weight=600)
    s.text(628, 929, "best_model.pth · preprocessor.pkl · features.json", size=9.5,
           fill=t["muted"], anchor="middle", mono=True)

    s.arrow(430, 948, 430, 978)

    # ---------- 4 · aggregation ----------
    s.rect(16, 984, 828, 80, fill=t["card"], stroke=t["border"])
    s.text(36, 1008, "Honest OOF evaluation — mean ± std over the 5 repeats", size=13, weight=600)
    s.text(36, 1028, "ROC-AUC · PR-AUC · Brier · F1 with leave-one-fold-out threshold (never tuned where it scores)",
           size=12, fill=t["sec"])
    s.text(36, 1048, "reports/oof.csv · reports/metrics_oof.json · models/threshold_global.txt = 0.465",
           size=10.5, fill=t["muted"], mono=True)
    s.text(828, 1008, "src/eval/evaluate.py", size=10.5, fill=t["muted"], anchor="end", mono=True)

    s.arrow(430, 1064, 430, 1094)

    # ---------- 5 · inference ----------
    s.rect(16, 1100, 828, 88, fill="none", stroke=t["border"])
    s.text(36, 1124, "Inference — 5-fold ensemble", size=13, weight=600)
    s.text(36, 1146, "new CSV → per fold: serialized preprocessor + μ/σ → best_model.pth → proba",
           size=12, fill=t["sec"])
    s.text(36, 1166, "→ mean of 5 probabilities → threshold 0.465 → preds.csv", size=12, fill=t["sec"])
    s.text(828, 1124, "scripts/infer.py", size=10.5, fill=t["muted"], anchor="end", mono=True)

    return s.render()


if __name__ == "__main__":
    import os
    out_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(out_dir, exist_ok=True)
    for name in ("light", "dark"):
        path = os.path.join(out_dir, f"pipeline-{name}.svg")
        with open(path, "w", encoding="utf-8") as f:
            f.write(build(name))
        print(f"wrote {path}")
