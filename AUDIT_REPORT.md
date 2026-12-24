# Audit of the first dataset and the first generated structures

Audited: the MatterGen cache you built (`cifs.zip`: train 164 / val 20 / test 22 structures) and two generated
structures (`gen_33.mcif`, `gen_54.mcif`). Everything below was computed from those files; the tool that reproduces
the dataset part is `data_pipeline/05_audit_dataset.py`, the generation part `evaluation/04_analyze_generated.py`.

## 1. Verdict in one paragraph

The **labels are clean** (all 206 structures are verified altermagnets, spins are always balanced), but the dataset is **small
and narrow**: effectively ~7 prototype families, 53% of cells truncated at exactly 20 atoms, 98% of structures with only
one or two up/down pairs, and validation/test sets that share prototypes with training (so they cannot reveal
over-fitting). Training on it will not "teach the wrong physics", but it will bias generation strongly toward
*known prototypes with swapped elements*, mostly 20-atom perovskite-like cells with a single 3d spin carrier. Both samples you sent
show exactly that, with sensible chemistry.

## 2. Dataset findings

| Finding | Numbers | Consequence | Fixed by |
|---|---|---|---|
| Small | 206 structures (S1 141, S2 65) for a 44 M-parameter model | quick over-fitting; best epoch likely early | more data, lower backbone LR, best-checkpoint selection |
| Atom limit truncates | 109/206 (53%) sit at exactly 20 atoms; histogram `{4:11, 6:18, 8:14, 10:14, 12:17, 14:3, 16:10, 18:10, 20:109}` | generation draws cell sizes from this histogram, so half of all samples are 20-atom cells; larger magnetic cells are missing | `dedup.max_atoms` 20 → 32 (S2: keeps 68% instead of 39%) |
| One prototype dominates | Pnma `ABC3`: 72 (35%); P2₁/n double perovskites `ABC2D6`: 21 (10%); 53 families, **effective number of families 6.9** | the model mostly learns perovskite-like structures | family-balanced sampling (`balance.alpha`) |
| Narrow spin motifs | magnetic sites per structure `{2: 84, 4: 117, 6: 2, 8: 3}`; 204/206 have a single magnetic species | rarely produces larger magnetic motifs or two magnetic sublattices | larger cells (`max_atoms`), more sources |
| Spin carriers | Fe 41, Mn 35, Cr 30, V 24, Co 23, Ru 16, Ni 10, Ti 10 = 74% of all spins; no spin-carrying lanthanide (53 structures *contain* one) | magnets will be 3d/4d metals; no 4f altermagnets will be generated | nothing to fix; know the limit |
| Wave classes | d-wave 163 (79%), g-wave 42 (20%), i-wave **1**; test split is 100% d-wave | i-wave is essentially unreachable; d/g ratio will be copied | more data containing i-wave |
| Validation/test leakage | 16/20 val and 19/22 test structures belong to a (formula-type, space-group) family that is in train | `loss_val` is optimistic; over-fitting to prototypes is invisible | `split.group_by: family` |
| Density | 0.077 atoms/Å³ vs 0.0577 in the pretrained prior | **not a problem**: the 0.0577 is the forward-process prior of the pretrained model and must stay unchanged | nothing |
| Label quality | 206/206 verified altermagnets, 34 spin-space-group labels, no up/down imbalance | good | keep the filters |

## 3. The two generated structures

| | gen_33 | gen_54 |
|---|---|---|
| Composition | La₂VFeO₆ (20 atoms) | CsNiBr₃ (10 atoms) |
| Space group (spin ignored) / spin group | P2₁/c; d-wave | P6₃/mmc (spin lowers it to 186); g-wave |
| Novel formula | yes | yes |
| Prototype in dataset | yes (21 double perovskites) | yes (8: CsCrCl₃, CsMnI₃, CsTiBr₃ type) |
| Charge balance | La³⁺V³⁺Fe³⁺O²⁻ | Cs⁺Ni²⁺Br⁻ |
| Volume per atom / min distance | 12.2 Å³ / 1.98 Å | 31.0 Å³ / 2.57 Å (large ions, plausible) |
| Spin pattern | V and Fe each 1↑ 1↓ (two magnetic species; only 2 of 206 training structures have that) | Ni 1↑ 1↓ |

Reading: the model transfers prototypes to new chemistry and produces balanced, charge-neutral, sensibly dense cells. That is
what the data allows. Two cautions:

* "Passed the filter" means the *assigned spin pattern has altermagnetic symmetry*, nothing more. Whether that pattern is the
  energetic ground state is a DFT question. As far as I know CsNiBr₃ is a known frustrated, quasi-1D triangular-lattice
  antiferromagnet whose real order is not collinear-altermagnetic, so gen_54 is a symmetry-valid *candidate*, not a prediction.
* Two samples say nothing about rates. Run 1000+ and use `evaluation/04_analyze_generated.py`.

## 4. What changed in the pipeline because of this audit

* `dedup.max_atoms` default **20 → 32**.
* `split.group_by` default **formula_reduced → family** (anonymised formula + space group), with a size-aware assignment so a giant
  family can never become a whole split; falls back to formula grouping if there are fewer than 3 families.
* New `balance.alpha: 0.5` + `data.family_balanced_sampling: true`: training structures are drawn with weight
  `family_size ** -alpha` (35% prototype share → ~10% at alpha 0.5, ~2% at alpha 1).
* New `data_pipeline/05_audit_dataset.py` (this audit, with WARNING lines) and `evaluation/04_analyze_generated.py`
  (novelty, copies, prototype novelty, uniqueness, charge balance, generated-vs-training distributions).
* `evaluation/01_generate_mcifs.py --num-atoms-range MIN MAX` to sample cell sizes uniformly instead of from the training histogram.

## 5. Recommended settings for the re-training

These are reasoned starting points from the audit, **not benchmarked**: I could not train with the real pretrained weights.

| Setting | First run | Why |
|---|---|---|
| `dedup.max_atoms` | 32 (40 if memory allows) | removes the truncation pile-up, adds larger magnetic cells |
| `split.group_by` | `family` | honest validation/test |
| `balance.alpha` | 0.5; compare 0 and 1 | trade prototype diversity against fidelity to the data |
| `train.batch_size` | 16 | with ~200-400 structures, 32 gives only 5-12 steps per epoch |
| `train.max_epochs` | 100, select by `loss_val` | best epoch is probably early; the checkpoint callback keeps the best |
| `model.lr_backbone` | 2e-5 (then try 1e-5, 5e-5) | little data: protect the pretrained weights |
| `model.lr_spin` | 3e-4 (try 1e-4, 1e-3) | new layers need a larger rate |
| `model.lambda_comp` | 0.1 | every training sample is already balanced, so the penalty carries little information; keep it small |
| `model.lambda_spin` | 1.0 (try 3) | raise if spin labels look random at generation |
| `data.z2_spin_flip` | true | free augmentation |
| seeds | 3 (`train.seed`) | with a validation set of ~20 structures the noise is large |

Sweep order: `lr_backbone` first (biggest effect on over-fitting), then `balance.alpha`, then `lr_spin` and `lambda_spin`.

## 6. Recommended generation settings and how to judge them

* Use the best checkpoint: `--load-epoch best`. Generate at least 1000 structures per run, same `--seed` when comparing runs.
* Run twice: default histogram, and `--num-atoms-range 6 32`, to see how much of the output is just the cell-size prior.
* After `evaluation/02` run `evaluation/04_analyze_generated.py` and read these numbers (suggested targets, adjust to your goal):

| Metric | Healthy | Meaning of a bad value |
|---|---|---|
| copies of training structures | < 10% | high: memorising, reduce epochs / `lr_backbone` |
| novel formulas | > 50% | low: same |
| unique among generated | > 80% | low: collapsed sampling |
| charge-balanceable | roughly the dataset's 86% or more | low: chemically implausible output |
| top space group share | well below training's 43% (Pnma) if balancing works | high: prototype bias |
| spin carrier / wave-type shares vs training | similar | very different: spin head and structure head disagree |
| passing evaluation/02 | the headline rate | main model-selection criterion together with the rows above |

* Before spending DFT time, rank candidates by: novel formula + charge-balanced + prototype not over-represented, and run an MLIP
  or DFT energy check of the assigned spin pattern against ferromagnetic and other antiferromagnetic orderings.

## 7. Lattice exactness (added after the first audit)

* **Training data:** snapping each training structure to the exact metric of its space group needs a median angle change of 0.000°
  (95th percentile 0.000°, max 0.95°), length change max 0.59 %, atom move max 0.047 Å; no triclinic parents. The data are already exact, so
  the model does not learn lattice noise from them (`05_audit_dataset.py` prints this).
* **Generated samples:** angles within 0.1° of ideal for `gen_33` / `gen_54`; snapping moved atoms ≤ 0.03 Å. It did change the symmetry the
  tools detect for `gen_54` (space group 186 → 194, spin-group label `Cmc2_1` → `Cm'c'm`), so snapping before classification matters even for small noise.
* Tools added: `data_pipeline/symmetry_snap.py` (+ integration in `evaluation/02`), `evaluation/02b_mlip_relax.py`, `evaluation/05_novelty_check.py`.

## 8. Limits of this audit

* Only the cache was available: the source `.mcif`s, the original magnetic moments and the rejected entries were not. A check worth
  doing on your side: how many magnetic sites have |m| between 0.3 and 0.6 µB (threshold-sensitive labels):
  `python -c "import pandas as pd,numpy as np; d=pd.read_parquet('data/processed/altermagnets_master.parquet'); m=np.abs(np.concatenate([np.array(x) for x in d.magmoms_scalar])); m=m[m>0.3]; print(len(m), 'magnetic sites;', (m<0.6).mean().round(3), 'fraction below 0.6 muB')"`
* Statements about real compounds (e.g. CsNiBr₃) are from general knowledge and should be checked against the literature.
* No model was trained on this dataset by me; the recommendations in section 5 are expectations, not measurements.
