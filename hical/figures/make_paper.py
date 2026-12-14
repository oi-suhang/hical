"""Draw the data figures of the CMPB manuscript and save them under the manuscript's file names.

Calls existing figure functions only; run it after the analyses listed in the README. SUMediPose results are taken from the
25-participant run (PAPER_SU=full is set here). The method is labelled "Ours", as in the manuscript.
  Figure_2  error of each participant, raw pipeline and ours        hical.figures.paper_figures.fig_subjects_raw_hical
  Figure_3  error over normalised trial time                        hical.figures.cohort (panel C)
  Figure_4  error over the body                                     hical.figures.body_map
  Figure_5  contribution of the components                          hical.figures.paper_figures.fig_ablation
  Figure_6  coverage of the 90% prediction intervals                hical.figures.paper_figures.fig_coverage
  Figure_S1 population term without personal calibration            hical.figures.population_term
Figure 1 (study design) is drawn in TikZ in the manuscript sources, not here.
Output: <OUT>/paper/manuscript_figures/.  Usage: python -m hical.figures.make_paper"""
import os
import shutil
from pathlib import Path

os.environ.setdefault("PAPER_SU", "full")

import hical.paths as _hp  # noqa: E402
import hical.figures.paper_figures as PF  # noqa: E402
# cohort, body_map and population_term set matplotlib rcParams when imported, which would change the tick layout of Figures 2, 3, 5
# and 6; they are imported only after those figures are drawn, in the order in which the manuscript figures were made.

DST = Path(_hp.OUT) / "paper" / "manuscript_figures"


def main():
    DST.mkdir(parents=True, exist_ok=True)
    for f in (PF.fig_subjects_raw_hical, PF.fig_ablation, PF.fig_coverage):
        f()
    import hical.figures.cohort as CO
    CO.main()
    import hical.figures.population_term as PT
    (PF.OUT / "si").mkdir(parents=True, exist_ok=True)   # population_term saves into <paper figures>/si
    PT.main()
    import hical.figures.body_map as BM
    BM.main(str(DST / "Figure_4.pdf"), str(DST / "Figure_4.png"))
    names = {PF.OUT / "fig2_subjects_rawhical.pdf": "Figure_2.pdf", CO.OUT / "fig_cohort_C.pdf": "Figure_3.pdf",
             PF.OUT / "fig4_ablation.pdf": "Figure_5.pdf", PF.OUT / "fig6_coverage.pdf": "Figure_6.pdf",
             PF.OUT / "si" / "figS4_popterm.pdf": "Figure_S1.pdf"}
    for src, name in names.items():
        if src.exists():
            shutil.copy(src, DST / name); print("copied", name)
        else:
            print("missing", src, "(run the step that produces it; see README)")


if __name__ == "__main__":
    main()
