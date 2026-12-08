# Appendix: AI tool disclosure (Part B only)

**Tools used:** Claude (Anthropic) via claude.ai.

**What AI was used for in Part B**
- Generated the repository code (data loading, windowing, features, models, grouped cross-validation,
  calibration, false-activation analysis, ablations, plotting) and the first draft of the README.
- Interpreted the result CSVs, reviewed the code for train/test leakage, drafted the LaTeX report
  structure and wording, and fixed the README, reproduce.sh and .gitignore before submission.

**What I did myself**
- Ran the full pipeline on the real UCI dataset on Google Colab and produced every CSV and figure
  in results/.
- Created the GitHub repository and the Overleaf report from the generated material.
