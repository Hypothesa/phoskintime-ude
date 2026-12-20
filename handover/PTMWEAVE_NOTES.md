# Data-curator notes for ptmweave

What `phoscrosstalk/data_curator.py` does, so ptmweave's connectors can match it.
No data is copied here. Per-file hashes and dates are in the local, untracked
`data_curated/MANIFEST.json` (writer: `python -m phoscrosstalk.data_manifest`;
schema: `data_curated/MANIFEST.schema.json`).

The KEA, Harmonizome, PTMcode2 and URL statements below were checked on
2026-12-20. Licence text was read through a page summariser, not compared against
raw HTML.

## 1. Sources and access

| Source | Access route | What the build steps use |
|---|---|---|
| Harmonizome | `https://maayanlab.cloud/static/hdfs/harmonizome/data/<dataset>/<file>`, `<dataset>` in `kea`, `phosphositeplus`, `phosphositeplusdisease` | **Nothing.** The `gene_*` files are downloaded, but no build step reads them |
| KEA kinase networks and kinase-substrate database | Two zips, `kinase_networks.zip` and `gsl_database.zip` | Kinase graph, kinase-substrate table |
| PTMcode2 | Manual download from `https://ptmcode.embl.de/data.cgi` | `ptm_intra.db`, `ptm_inter.db` |

Three corrections to what `docs/curated_data.md` suggests:

- **The KEA zips are not available where the curator asks for them.** The
  Harmonizome URLs for both returned HTTP 403. The KEA2 site
  (`http://www.maayanlab.net/KEA2/`) serves files of the same names
  (`gsl/gsl_database.zip`, `kinase_networks/kinase_networks.zip`) whose sizes
  match the local copies. Hashes were not compared, so the manifest records the
  origin as `unknown`. The docs call this KEA3; the evidence points to KEA2.
- **The local PTMcode2 files are reduced copies.** They are several times smaller
  than the published files, and every data row passes the curator's
  human/phosphorylation filter. The pre-filtering step is not in this repository.
  Upstream names are `PTMcode2_associations_within_proteins.txt.gz` and
  `..._between_proteins.txt.gz` under `https://ptmcode.embl.de/data/`.
- The docs' `ptmcode2_*_homosapiens.txt.gz` file names do not match those.

## 2. File formats and parsing quirks

### PTMcode2 (gzipped TSV)

- Comment lines start with `##`; one of them carries the release date.
- 14 columns. There is one blank line per file.
- The column layouts differ between the two files. The species is at index 1 in
  "within" and index 2 in "between".
  - within: `protein, species, type1, res1, r1score(4), _, type2(6), res2(7), score2(8), ...`
  - between: `protein1, protein2, species, type1, res1(4), score1(5), _, type2(7), res2(8), score2(9), ...`
- Filters applied: species `Homo sapiens`, both modification types
  `phosphorylation`. Rows with fewer than 13 fields are skipped.
- `line.strip()` before splitting would drop trailing empty fields.
- Propagated (homology-inferred) PTMs are present and are not filtered out.
- Output: SQLite `intra_pairs(protein, residue1, score1, residue2, score2)` indexed
  on `protein`; `inter_pairs(protein1, residue1, score1, protein2, residue2,
  score2)` indexed on `(protein1, protein2)`.

### KEA kinase-substrate file

- Member `kinase_substrate_phospho-site_level_pmid_resource_database.txt` inside
  `gsl_database.zip`.
- No header, CRLF line endings, 4 columns: `kinase, GENE_site, pmid, source`.
- Rows without `_` in the site field are dropped. Split on the **last** underscore.
- Kinase, gene and index key are upper-cased; the `site` column keeps its case.
- `source` takes five values: `hprd`, `kinexus`, `networkin`, `phosphoelm`,
  `phosphosite`. `networkin` entries are predictions, not curated observations;
  a connector should keep the source so users can filter.
- Outputs: `ks_psite_table.tsv` (flat) and `ks_psite_index.pkl`
  (`{SITE_UPPER: {kinases, pmids, sources}}`, values are sets).

### KEA kinase networks

- `kinase_networks.zip` holds `.tsv` and `.xlsx` pairs; only `.tsv` is read.
- Columns `source`, `target`, `weight`. Layer name is the file name minus `.tsv`
  and `kk_` (so it keeps a `_net` suffix).
- Undirected. Duplicate edges within a layer are summed.
- Unified graph edge attributes: `layers` (set), `weights` (dict per layer),
  `weight_sum`, `weight_mean`, `support`. GraphML stores `layers` as a
  comma-joined string and `weights` as JSON.

### Custom kinase CSV

`convert_custom_kinase_csv` reads `GeneID|Protein`, `Psite|Residue`,
`Kinase={K1,K2}` and writes `Site, Kinase, weight=1.0`, with `Site = GENE_Y1172`
(underscores removed from the residue).

## 3. How the model consumes these (what a connector must preserve)

Readers are in `handover/src/phoscrosstalk_hybrid/core/data_io.py`.

- `build_C_matrices_from_db` turns the two SQLite databases into the intra- and
  inter-protein site-coupling matrices `Cg`, `Cl`, then `row_normalize`.
- `build_kinase_site_from_kea` weights a (site, kinase) pair by the number of
  unique PMIDs.
- `load_kinase_site_matrix` reads an explicit `Site, Kinase, weight` TSV.
- `build_alpha_laplacian_from_unified_graph` builds the kinase Laplacian from the
  unified graph, using `weight_mean` by default.

Site identity is `GENE_<residue><position>`; matching is by upper-cased string, so
there is no accession or isoform mapping. A connector should do better, but must be
able to reproduce this label for parity.

## 4. Licences

| Source | What was read |
|---|---|
| Harmonizome (`https://maayanlab.cloud/Harmonizome/terms`) | "Free for academic, non-profit use under the CC BY NA SA 4.0 License." and "For commercial uses please contact Mount Sinai Innovation Partners for a license." |
| PTMcode2 (`https://ptmcode.embl.de/data.cgi`) | "This data is available under a Creative Commons Attribution-Noncommercial-Share Alike 3.0 License." |
| PhosphoSitePlus | **Terms not read** (the pages returned only a title). Unverified |
| KEA / KEA2 | No licence statement found: `unknown` |
| HPRD, Kinexus, NetworKIN, Phospho.ELM (inside the KEA file) | Not checked |

The repository owner treats all of this as not redistributable. ptmweave should
download at the user's side and ship no data.

## 5. Curator defects not to copy

- `targets = DEFAULT_DOWNLOADABLES; targets += [...]` mutates the module-level
  list, so later datasets also request the KEA zips.
- Non-200 responses are ignored silently; a missing zip only logs an error and the
  run exits 0.
- Downloads have no timeout; a partial file is later skipped as "already exists".
- With `decompress=True` (not reachable from the CLI) the skip check never matches,
  and decoding UTF-8 per 1024-byte chunk can split characters.

## 6. Reproducibility

Rebuilding the processed files from the local raw files (Python 3.11.12, networkx
3.6.1, pandas 2.2.3) gave byte-identical `ks_psite_table.tsv`, both SQLite
databases and the GraphML; the two pickles were content-identical (set ordering
differs). The download step was not re-run.
