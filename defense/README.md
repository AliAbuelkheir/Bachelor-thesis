# Thesis Defense

This folder has the material for the bachelor thesis defense: the diagrams on the slides, the scripts that build the result figures, and the talk itself in written form.

## What's here

| Path | Contents |
| --- | --- |
| `assets/` | Transparent PNG/SVG renders of every defense diagram, including the methodology pipeline, the RL loop, the PPO episode format, the reward definition, the chronological split, rank alignment and the baseline comparison. |
| `assets/build_*.py` | Python scripts that regenerate the result figures (rank alignment, appendix tables) straight from the model outputs in `risk/`. |
| `documents/defense_slide_guide.md` | Each slide's main idea, its bullets and the visual it uses. |
| `documents/defense_revision_roadmap.md` | The revision checklist used while preparing the defense. |
| `scripts/defense_speaker_script.md` | The full speaker script, slide by slide. |
| `scripts/export_slides.ps1` | Exports the slide deck to PNG snapshots for review. Windows only, and needs PowerPoint. |
| `qa/` | Space for expected examiner questions and answers. |

## How it works

The figures are generated, not drawn by hand. The `build_*.py` scripts read the promoted model's predictions and metrics from `risk/outputs/best_model/`, so the numbers on the slides always match the committed model.

```powershell
# from the repository root, using the risk/ environment
risk\.venv\Scripts\python.exe defense\assets\build_slide_28_rank_alignment.py
risk\.venv\Scripts\python.exe defense\assets\build_experiment_appendix_tables.py
```

The slide deck isn't committed. The diagrams and the speaker script are enough to follow the talk.

The framing matches the thesis. Risk ranking, investor suitability, universe selection and allocation are separate stages, and portfolio results are historical diagnostics, not guarantees.
