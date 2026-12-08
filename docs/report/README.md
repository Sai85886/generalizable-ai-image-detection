# Report (Overleaf)

## Share with the team (WhatsApp)

1. Go to [overleaf.com](https://www.overleaf.com) → **New Project** → **Upload Project**.
2. Zip this folder (`main.tex`, `references.bib`, `figs/`) and upload it.
3. **Share** → invite everyone (edit access).
4. Paste the Overleaf link in WhatsApp with the owner list below.

Do **not** email/WhatsApp copies of `.tex` as the working draft.

## Section owners

| Section | Owner |
|---------|--------|
| Abstract, Intro, Conclusion, Dataset, Shortcut, Q3 | Sai Teja |
| Related Work, CLIP results | Sania |
| Method (training), ResNet, Grad-CAM | Rayirth |
| ViT results, attention figs, Limitations | Sudheer |
| Experimental setup, Q1/Q2 tables & plots | Gagan |

## Figures to drop into `figs/`

From the repo after pulling `main`:

- `results/clean_auroc.png`
- `results/robustness_auroc.png`
- `results/attention/vit_tiny_clean_seed0_test/grid_rollout.png`
- Grad-CAM grids (Rayirth), CLIP ROC (`results/clip_roc_seed0.png`)

Then uncomment the `\includegraphics{...}` lines in `main.tex`.

## Deadlines

- Results freeze: **Dec 6**
- Section drafts: **Dec 9**
- Team read-through: **Dec 12**
- Upload: **Dec 15**
