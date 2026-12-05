### OpenAlex results

Outputs of `run_openalex.py` (OpenAlex API, accessed 2026-10-26). Works are matched on title/abstract,
restricted to Computer Science topics, 2019 to 2026 (which is a partial year).
Note: OpenAlex is updated continuously, so we expect a rerun to give different counts.

#### Sets
- **tta**: title/abstract contains "test-time adaptation", "test time adaptation", "test-time training",
  "test time training", "online test-time", or "online test time".
- **green**: contains the exact phrase "green AI" or "green artificial intelligence". 
- **combined**: the tta records whose title/abstract also match an energy-measurement phrase
  (`ENERGY_LOCAL` in the script). This is a candidate list for manual screening, not a final set.

#### Files
| File | What it is |
|---|---|
| `counts_by_year.csv` | Per-year counts for each set. `*_raw` = OpenAlex records by publication year. `*_dedup_first_year` = papers after merging duplicates, counted in the year of earliest appearance. The paper's figure uses the dedup columns. |
| `tta_records.csv`, `green_records.csv`, `combined_records.csv` | Raw pulls, one row per OpenAlex record, before deduplication: `id, doi, title, publication_year, publication_date, type`. |
| `tta_clusters.csv`, `green_clusters.csv`, `combined_clusters.csv` | Deduplicated papers, one row per paper: `cluster_id` (earliest record), `first_year`, `first_date`, `title`, `doi` (from the published version when there is one), `n_records` (records merged; >1 means a duplicate was found), `types`, `ids` (all member record IDs, `|`-separated). |
| `green_rejected_by_exact_filter.csv` | API matches for Green AI that were dropped because the exact phrase was not in the title/abstract (the API search is stemmed). |
| `tta_x_energy_overlap.csv` | The papers in `combined_clusters.csv` with the energy terms found. Our manual screening results are in Appendix A, Table 10. |
| `merge_pairs.csv` | Titles that are at least 93% similar but without identical DOIs are saved to `tta_possible_duplicates_review.csv` and `green_possible_duplicates_review.csv`. We manually reviewed the pairs in both files and added screened duplicates to `merge_pairs.csv`. In `green_possible_duplicates_review.csv`, we found one pair to be distinct and excluded it from `merge_pairs.csv`. |

No `tta_x_green_ai_overlap.csv` is included: no TTA paper matched the exact Green AI phrase.

#### Totals 
| Set | Raw records | Papers after dedup |
|---|---|---|
| tta | 2,332 | 2,147 |
| green | 870 | 826 |
| combined | 17 | 17 |

Note: The paper's figure 2 differs from this repository's final counts in two cells: TTA 2026 (957 in the figure, 956 here) and Green AI 2025 (244 in the figure, 245 here). The Green AI difference is a correction (two distinct book chapters were wrongly merged in the figure's run); we believe the TTA difference likely reflects one record being grouped differently after OpenAlex metadata updates.
