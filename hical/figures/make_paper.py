"""Draw the data figures of the paper and copy them under the file names used by the manuscript (release helper).

Calls existing figure functions only; run it after the analyses listed in the README. SUMediPose results are taken from the
25-participant run (PAPER_SU=full is set here). Output: <OUT>/paper/manuscript_figures/ (main text) and .../si/ (supplementary).
Figs. 1 and 2 of the paper (study design, computation flowchart) are drawn in TikZ in the manuscript sources, not here.
Usage: python -m hical.figures.make_paper"""
import os
import shutil
from pathlib import Path

os.environ.setdefault("PAPER_SU", "full")

import hical.paths as _hp  # noqa: E402
import hical.figures.paper_figures as PF  # noqa: E402
import hical.figures.cohort as CO  # noqa: E402
import hical.figures.population_term as PT  # noqa: E402

DST = Path(_hp.OUT) / "paper" / "manuscript_figures"


def main():
    for f in (PF.fig_subjects_raw_hical, PF.fig_ablation, PF.fig_hierarchy, PF.fig_coverage, PF.fig_positions, PF.si_protocol, PF.si_bland_altman):
        f()
    CO.main()
    PT.main()
    vis = Path(_hp.OUT) / "exp_20261107" / "visual"
    names = {PF.OUT / "fig2_subjects_rawhical.pdf": "fig2_subjects_rawhical.pdf", vis / "fig_cohort_D.pdf": "fig_winloss.pdf",
             vis / "fig_cohort_C.pdf": "fig_time.pdf", PF.OUT / "fig4_ablation.pdf": "fig4_ablation.pdf", PF.OUT / "fig5_hierarchy.pdf": "fig5_hierarchy.pdf",
             PF.OUT / "fig6_coverage.pdf": "fig6_coverage.pdf", PF.OUT / "fig7_positions.pdf": "fig7_positions.pdf",
             vis / "fig_visual_A.pdf": "figA1_example.pdf", vis / "fig_visual_B.pdf": "figA2_curves.pdf",
             PF.OUT / "si" / "figS1_protocol.pdf": "si/figS1_protocol.pdf", PF.OUT / "si" / "figS2_bland_altman.pdf": "si/figS2_bland_altman.pdf",
             PT.S.OUT / "si" / "figS4_popterm.pdf": "si/figS4_popterm.pdf"}
    for src, name in names.items():
        out = DST / name; out.parent.mkdir(parents=True, exist_ok=True)
        if src.exists():
            shutil.copy(src, out); print("copied", name)
        else:
            print("missing", src, "(run the step that produces it; see README)")


if __name__ == "__main__":
    main()
