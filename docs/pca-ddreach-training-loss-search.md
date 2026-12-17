# PCA-DDReach surrogate-training loss: source search

Checked **2026-11-02**. Question: does another public version or first-party artifact specify the loss used to train PCA-DDReach's segmented surrogate networks?

**Finding:** No explicit loss specification or experiment-producing PCA training code was found in the sources checked. MSE and the 2024 baseline's quantile loss remain possible implementation choices, not verified descriptions of the PCA-DDReach experiments.

**Subsequent decision:** on November 2, the user selected the 2024 quantile-plus-width objective as an explicit assumption. The [training protocol](surrogate-training-protocol.md) records how it is adapted to independent segment models. This decision does not change the source-search finding.

## Paper versions and source files

The main agent downloaded and inspected these actual files, rather than relying on search snippets:

| Source | Direct observation |
|---|---|
| [arXiv record](https://arxiv.org/abs/2505.14935) | Submission history lists only v1, 2025-05-20. |
| [arXiv PDF](https://arxiv.org/pdf/2505.14935) | 16 pages; no explicit surrogate-loss or optimizer specification found. |
| [PMLR publication](https://proceedings.mlr.press/v288/hashemi25a.html), [final PDF](https://raw.githubusercontent.com/mlresearch/v288/main/assets/hashemi25a/hashemi25a.pdf) | 15-page final version; no explicit loss specification found. |
| [NeuS conference PDF](https://neus-2025.github.io/files/papers/paper_93.pdf) | Byte-identical to the PMLR final PDF. |
| [arXiv source package](https://arxiv.org/src/2505.14935) | All text/TeX files were inspected, including commented `Training.tex` and `Appendix.tex`. No loss/training-hyperparameter definition was recovered. An unused `\\newcommand{\\loss}{\\mathcal{L}}` macro is not a specification. |

PDF text searches included `loss`, `MSE`, `mean square`, `pinball`, `Adam`, `epoch`, `optimizer`, `gradient`, and `quantile regression`, with zero matches. This supports a bounded finding about the inspected versions; it does not establish what the authors actually used.

SHA-256 provenance reported by the main agent:

- arXiv PDF: `a25e21c20364723a05d834ce44576868d10f86bb0b8d48670aec319cac9433fb`
- PMLR/NeuS PDF: `f4a6143667a9595f569321b0e026cb0708ba865d00d56230fdc9740f6520195e`

## Alternative first-party artifacts checked independently

- **Conference presentation material:** the [NeuS program](https://neus-2025.github.io/program.html) lists PCA-DDReach in the two-minute poster presentations, with its title linking only to `files/papers/paper_93.pdf`. It supplies no separate slide, video, or paper-specific poster link for that entry. The [complete conference-site tree](https://api.github.com/repos/NeuS-2025/NeuS-2025.github.io/git/trees/86f78f8ca4d848ff77e632b8c6855cd4999d39b9?recursive=1) was inspected without truncation: no paper-93 supplementary or presentation asset was identified. `files/poster.svg` is a generic site asset, not evidence of a PCA-DDReach poster.
- **Lead-author pages:** [homepage](https://navidhashemicontrol.github.io/) and [publications](https://navidhashemicontrol.github.io/publications/) yielded no PCA-specific training artifact. The homepage links the older DDReach repository and marks its last update 2025-02-07, before the PCA paper. The talks page could not be retrieved through the web tool; it is not counted as an inspected negative result.
- **Coauthor/lab pages:** the [USC CPS-VIDA publication list](https://cps-vida.github.io/publications/) includes the 2024 statistical-reachability paper but yielded no PCA-specific supplement or training code. The [Lindemann homepage](https://sites.google.com/view/larslindemann/main-page), reached from his [USC faculty profile](https://viterbi.usc.edu/directory/faculty/Lindemann/Lars), yielded no PCA training specification in the retrieved content. This is limited to the accessible page content, not an exhaustive audit of all embedded material.
- **Author's GitHub:** a fresh repository search for `user:Navidhashemicodes` returned 16 repositories; none was named PCA-DDReach. Exact-name repository search returned zero. Global file search for `PCA-DDReach` found publisher/conference metadata and third-party paper lists; no author training script appeared among the returned results. Search results are index-limited.
- **Older DDReach:** its [complete main tree](https://api.github.com/repos/Navidhashemicodes/DDReach/git/trees/ad22edbfda50774355af2b46503791709478dce1?recursive=1) remains at the previously inspected commit. This is the 2024 baseline artifact. Its MSE and quantile-training scripts are not direct evidence of the 2025 PCA implementation. See [the prior reference notes](quadcopter-2024-reference-notes.md) for baseline code differences.

## Search boundary and planning consequence

Web searches combined the exact paper name with `loss`, `MSE`, `mean squared`, `quantile`, `code`, `github`, `slides`, `poster`, `presentation`, and `supplementary`, including targeted USC, author, conference, Google Sites, ETH control, YouTube, and Zenodo queries. No additional first-party artifact resolving the question was identified. Third-party summaries and unrelated papers' loss terms were excluded as evidence.

Search-snippet pitfall: an author listing can place PCA-DDReach beside the separate 2024 statistical-reachability entry, whose description mentions quantile loss. That nearby text must not be attributed to PCA-DDReach without checking the specific entry and its primary source.

This does **not** prove that no public artifact exists or that the paper used MSE. Until an experiment-producing script or author clarification is available, the reproduction plan should label the chosen loss as an assumption, record it in experiment configuration, and separate a faithful mathematical implementation from an exact experimental reproduction. A comparison of reasonable loss choices can measure sensitivity, but cannot establish which one produced the published figures.
