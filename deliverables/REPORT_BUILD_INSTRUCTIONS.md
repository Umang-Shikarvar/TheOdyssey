# Build Instructions for Final Report (Mac LaTeX)

## Report source
- `deliverables/ClearSky_Final_Report.tex`

## Option A: Terminal build (recommended)
From project root:

```bash
cd /home/tejas.lohia/isro/TheOdyssey/deliverables
pdflatex -interaction=nonstopmode ClearSky_Final_Report.tex
pdflatex -interaction=nonstopmode ClearSky_Final_Report.tex
```

Generated output:
- `deliverables/ClearSky_Final_Report.pdf`

## Option B: TeXShop / Overleaf
- Open `ClearSky_Final_Report.tex`.
- Use `pdfLaTeX` engine.
- Compile twice for stable references.

## Before final submission
1. Fill the placeholders in:
   - Results table
   - Classical baseline section
   - Compute profile section
2. Rebuild the PDF.
3. Verify final PDF page count is within challenge requirement (4–8 pages).

## Notes
- Current draft already includes methodology, equations, requirement traceability, and evaluation protocol.
- Baseline and final quantitative rows are intentionally left for the next update pass.
