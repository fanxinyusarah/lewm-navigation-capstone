**Submission revision for coauthor review — 5 December 2026**

This revision adds the required administrative cover before the original project title page and makes the targeted changes identified in the final-report audit. It starts from main at b1bfc6b, the version synchronized to the [shared Overleaf project](https://www.overleaf.com/project/6b0fb2ce3e9845b36cff7708). The [49-page PDF preview](report-previews/Capstone_Final_Complete_2026-12-05.pdf) matches the revised sources and includes both cover pages. It supersedes the December 4 preview for this proposed revision.

The extra cover follows the [updated school template](https://www.overleaf.com/project/6b10113cb4671f7cb726f599), snapshot fa89ea4. The user's copy has identical template content. The authors supplied these details on December 5:

| Field | Printed value |
|---|---|
| Official names | 范昕钰、冯瑜轩, preserving the original project title-page author order |
| Program | CSDSE — Computer Science |
| Degree | Bachelor of Science |
| Advisor | Prof. Li Guo, advisor |
| Second reader | Second reader: not assigned |
| Date | December 2026 |

No separate preferred names were supplied, so that optional field is omitted. The school's small-print identity and Albert-format instructions remain on the administrative sheet. Chinese names use the TeX-distributed Fandol Song font; English text retains Times New Roman. Both covers have no page number, and the existing Roman-numbered front matter and Arabic-numbered report follow them. The main file remains [Capstone_Final_Complete.tex](../report/Capstone_Final_Complete.tex).

The abstract is now 164 words in six sentences, with a first sentence that explains the prediction-to-control challenge and the development-validation scope. Its five result sentences are retained. The conclusion is 192 words in two paragraphs, preserving the stopping audit, threshold pilot, stride results, uncertainty, and future-work directions. Separate input files make these sections easier to maintain.

The new configuration table distinguishes the original XYSC stopping models from the later XYT rollout/stride models. Three original XYSC configuration files were copied into a [compact evidence bundle](evidence/model-configuration-2026-12-05/README.md), with their hashes checked against the prior stopping audit and checkpoint identities. The bundle is pinned for citation at b9a79b9. XYT settings are limited to what its archived launchers and evaluation code establish. Its resolved architecture, latent dimension, training input size, and optimizer parameters remain external; values from XYSC are not substituted. The report also expands CEM at first use and explains SPL before the actual-stop result table.

Validation completed:

- Full Tectonic/XeTeX build: 49 A4 pages; English body uses 12-point Times New Roman and double spacing. Tables and figures retain the existing float spacing used by the template.
- Main-body prose is approximately 7,000 English words after excluding tables, figures, math, headings, bibliography, and the appendix. This conservative estimate exceeds the 4,000-word requirement.
- Chinese names round-trip correctly through PDF text extraction and were visually checked with the two-cover layout and configuration table. The Fandol font was also checked in a separate minimal compile.
- The abstract sentence/word limits and the two-paragraph conclusion were checked. Required report sections and front matter remain present; the report contains no source-code listing.
- All TeX inputs, labels, and citations resolve. All 24 pre-existing numerical tables are unchanged. The three archived model configuration hashes match their provenance records.
- No missing glyphs, undefined references, duplicate labels/page anchors, or overfull boxes were reported. One pre-existing underfull-line notice remains in the first bibliography entry; it causes no overlapping or clipped text.
- The final build's source files match the report directory byte for byte, and the committed PDF was copied from that build. The existing Overleaf synchronization script successfully applied the revised sources to a temporary copy of the live project.
- An independent read-only review found no blocking content issue. Git whitespace checks pass. Training and navigation were not rerun.

Review and merge this PR to publish the changes through the existing synchronization workflow. It targets the same shared Overleaf project, not either template project. The PDF under docs is a review artifact; report sources are the files published to Overleaf.
