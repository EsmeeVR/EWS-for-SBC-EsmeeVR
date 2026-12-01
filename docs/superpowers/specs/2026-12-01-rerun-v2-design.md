# Rerun v2: data-error fixes, entity screen and economic attribution (seed 42 first)

Date: 01-12-2026. Owner: Esmée. Repository: thesis-ews (replication code for the IJF paper).

## 1. Intent and why

On 01-12-2026 a check on leverage and the equity ratio (which should be exact inverses but disagreed in 30% of
panel rows) uncovered a fault in `panel_impute` (`notebooks/01_micro_construction.ipynb`, cell 4): it sorts the
frame without resetting the index and assigns a `transform(...).reset_index(level=0, drop=True)` result, which
carries a RangeIndex. Assignment aligns by label, so **observed values of every imputed bank-level variable land
on other rows**. Measured on preclean vs clean (observed cells only): about 26% unchanged for all 9 imputed
baseline variables and all 20 imputed extended variables (incl. NIM and equity ratio in the extended set); 99.3%
of moved values come from the same bank in another year (a within-bank year shuffle, partly look-ahead).
Non-imputed variables (ROA, ROE, log assets; NIM and equity ratio in the baseline set) are intact. The macro
notebook uses the same pattern safely (`ensure_sorted` resets the index first). Not in AUDIT.md; present since
the repository's initial commit.

Esmée decided to rerun the full pipeline with this and the other **clear errors** fixed, to improve the quality of
the research. There is no deadline. Alongside, the rerun adds **descriptive economic analyses** of the attribution
results, answering a supervisor's earlier feedback asking for more economic substance.

## 2. Goals, non-goals, anti-goals

**Goals**
- Fix the data errors listed in section 4, each in its own commit.
- Run the full pipeline for **seed 42 only**, compare with the published final run, and decide afterwards whether
  the four other seeds, R&R, the pre-onset LOCO check, equal weights and the 2011-2012 window scripts follow.
- Add the economic analyses E1-E5 (section 5) as a repository tool, run on the new seed-42 outputs.

**Non-goals**
- No design changes: A13 (tuning), test years, labels, seeds, variable sets (`RESELECT_VARIABLES` stays False),
  evaluation rules, A18, A22, A26, A29, A30, A46 stay as they are.
- No new indicators or model inputs. E4/E5 groupings are used for analysis only, never as features.
- No paper text changes until the seed-42 comparison has been discussed.
- No performance split by country group (E4/E5 are attribution only, decided 01-12).

**Anti-goals** (would make this a failure even if it runs)
- Choosing or tuning fixes by their effect on performance. All fixes and rules are fixed in this document before
  any new result exists.
- Touching the frozen folders/branches (`thesis-ews-final`, `-s7/-s13/-s27/-s99`, `rr-seed-*`).
- Dropping entities by business-model judgement. The entity screen follows the mechanical rule in 4.4.

## 3. Constraints

- Branch `final-v2` from `final-2026-09`, in a new worktree `C:\Users\esmvr\thesis-ews-v2`. Gitignored data
  (raw ORBIS extract, engineered panels, macro inputs) is copied from `thesis-ews-final`, as for the R&R worktrees
  on 15-11.
- Run with `tools/run_pipeline.py` and the Python that has the pinned `requirements.txt` (pandas, scikit-learn
  versions checked by the runner). About 2-3 hours for one seed.
- The ORBIS licence has expired: no new downloads. Everything works from the existing raw extract.
- One commit per fix (4.1-4.4), so a claim change can be traced by rerunning fix commits in stages (RERUN.md rule 4).
- Commits and pushes only with Esmée's go-ahead.

## 4. Fixes (change the data the models see)

### 4.1 Imputation row misalignment (new; call it A59 in AUDIT.md)
Make `panel_impute` write values back to their own rows (reset the index after sorting, or assign by aligned
index). Add an assertion in NB01: after imputation every cell observed before imputation is unchanged
(tolerance 1e-9). Same assertion for the robustness set.

### 4.2 A8: forward-only filling
Replace the three stages (within-bank linear interpolation, within-bank mean, within-year median) by:
1. within-bank forward fill (last observed value of the same bank; fills internal and trailing gaps);
2. within-year cross-sectional median for anything still missing (gaps before a bank's first observation).
No value from a later year of the same bank is ever used. The variable lists that get imputed stay as published
(`PUBLISHED_BASE_IMPUTE`, `PUBLISHED_ROBUST_IMPUTE`).

*Macro (confirmed by Esmée 01-12):* `interpolate_levels` in NB02 also interpolates with later years
(AUDIT A8 lists NB02; it fills one value). It gets the same treatment, a within-country forward fill, so A8 can be
marked fixed as a whole.

### 4.3 A20: imputed ratios consistent with imputed levels
Only for ratio cells that **are imputed** (in that set's imputation list) and **missing because the data are
missing**: compute the ratio from its level components instead of imputing the ratio separately (e.g.
deposits-to-liabilities = deposits / liabilities; leverage = assets / equity; loans-to-assets = gross loans /
assets). Constraints (proposed after the builder check, confirmed by Esmée 01-12):
- **Cells rejected by a domain bound are never rebuilt.** They were removed as impossible values; rebuilding them
  would undo the agreed bounds. Most missing leverage, equity-ratio and cost-to-income cells are of this kind.
- **Rebuild only when both components are the bank's own values** (observed or forward-filled from the same
  bank). A component that would come from the cross-sectional median is not used; the ratio then keeps the 4.2
  treatment.
- **A rebuilt value must pass the same domain bounds**; otherwise the cell falls back to 4.2.
- Observed ratio cells are never changed. A variable that is not imputed in a set (e.g. the equity ratio in the
  baseline set) is out of scope there.
Expected effect: small (a few dozen cells). The builder reports per ratio how many cells were rebuilt, kept on
4.2, or left out because of a bound.

### 4.4 Entity screen (completes the open half of A2 and extends A17)
Rule (fixed 01-12-2026, before results): **keep an entity-year if the entity is a licensed credit institution in
that year or consolidates one; it must be domestic to the country it is filed under; every balance sheet is
counted once.** Double counts: keep operating banks; drop a holding or aggregate when its operating banks are in
the sample; where the parent is itself the operating bank, keep the parent and drop the subsidiary.

Implement as a versioned table `data/micro/entity_screen.csv` (bank_id, name, action, years, reason, source)
applied in NB01 section 4b. Actions:

**Drop entirely (no licence in the data years, or not domestic)**: Oikocredit (NL31020744), RMS Mezzanine
(CZ00025500), Enterprise and Innovation Foundation / KredEx (EE), Verner Investissements (FR), AS Reverta (LV),
Oosthaven B.V. (NL), Changeur France International (FR389585233; REGAFI: no banking activity, checked by Esmée),
Promsvyaz Capital (NL; holds a Russian bank), Bank of Cyprus Holdings (IE; Cypriot bank), Credit Europe Bank
Amsterdam Bucharest Branch (RO; foreign branch).

**Definition (Esmée, 01-12):** "credit institution" in the **EU sense** (CRR, and the banking directive before it):
an undertaking that takes deposits or other repayable funds from the public (bonds count) and grants credit for its
own account. National categories outside that definition (e.g. French sociétés financières before 2014) do not
qualify.

**Locindus (FR642041768): drop entirely.** It was a société financière until 2014 and a société de financement
after: a credit institution under pre-2014 French law, never under the EU definition (no repayable funds from the
public).

**CIF Développement (CIFD): keep.** Financial holding company and central body of the Crédit Immobilier de France
network; it consolidates credit institutions, including Banque Patrimoine et Immobilier (AMF filing 2014).

**The list is closed.** It is the full result of the 01-12 screen of all 497 entity names. The builder applies
exactly these actions and does not add cases. Sources per entity are in Appendix A of this document.

**Double counts, holdings/aggregates dropped**: Crédit Mutuel (combined, IFRS), Caisse Fédérale de Crédit Mutuel,
Banque Fédérative du Crédit Mutuel, Crédit Agricole SA, BPCE SA, Rabo Vastgoedgroep Holding.

**Double counts, subsidiary dropped (parent is the operating bank)**: Crédit du Nord (in Société Générale),
Banca IMI (Intesa), Credito Artigiano (Credito Valtellinese), Banco di Sardegna (BPER), Banca Popolare di Bergamo
(UBI), Nykredit Bank (Nykredit Realkredit), Realkredit Danmark (Danske Bank), Caixa - Banco de Investimento (CGD),
OTP Mortgage Bank (OTP), DB Privat- und Firmenkundenbank (Deutsche Bank), FGH Bank (Rabobank).

**Double counts by year (operating role moves)**: la Caixa (ESG58899998) / CaixaBank (ESA08663619): keep la Caixa
up to 2010 and drop CaixaBank (then Criteria CaixaCorp, a subsidiary) in 2008-2010; keep CaixaBank from 2011 and
drop la Caixa from 2011. CECA (ESG28206936) / Cecabank (ESA86436011): keep CECA up to 2011, Cecabank from 2012.
Patria Bank: drop RO11447021 in 2016 (overlap year of the merger with RO4786360).

**OP Financial Group** (confirmed by Esmée 01-12): the 14 local OP cooperative banks in the sample (2015-2017 only) are
a small part of the group, so the combined OP Group is kept and the 14 local banks are dropped.

**Not changed**: BNP Paribas Bank Polska's two entries are two banks that merged in 2015 (old BNP Paribas Bank
Polska and BGŻ, both under the current name): keep both. BBK (to 2011) and Kutxabank (from 2012), and Nordea Bank
Finland (to 2016) and Nordea Bank Abp (2017), do not overlap: keep. Rothschild & Co, Compagnie Financière Lazard
Frères (consolidating parent of Lazard Frères Banque, which is not in the sample), Bpifrance EPIC, KELER, Amundi,
Oudart, doValue (bank until 06-2019), SB Resolution (bank until 2022), CCF Holding, Degussa Bank holding: keep.
Sources per entity are recorded in the table (from the 01-12 register/filing check).

**Not in scope**: cross-border double counting (e.g. UniCredit SpA and its Austrian and German subsidiaries in
other countries) is a design question for Wouter, not a fix.

### 4.5 A21 (no change)
The equity-ratio bound stays at 1.5 (agreed March 2026). It is non-binding: no bank-year in the corrected sample
exceeds 1 (maximum 0.956). Record this in AUDIT.md.

## 5. Economic analyses (descriptive; do not change the models)

A new tool `tools/economic_attribution.py`, reading the saved per-bank-year predictions and SHAP values of a run
and writing aggregates only to `outputs/economic/`. Scope: micro and integrated configurations; baseline set at
both lags (11a, 11c) as the main case, extended set (11b, 11d) as secondary; variant `baseline_t1`; test years
2011-2012 (the paper's window); one seed now, five-seed ranges once the other seeds exist. All six models; a
model that never uses an indicator (zero SHAP everywhere) is excluded for that indicator, not counted as
monotone. Labels the results as descriptive (not pre-registered).

- **E1 Indicator directions.** Per indicator: rank and within-model share; sign of Spearman rho(value, SHAP) per
  model (counts over fits); shape (quintile profile does not reverse, fb21 tolerance 10%); share of the
  indicator's variance that lies between countries (eta squared, test years). **Capital composite**: leverage and
  equity ratio read together as rho(equity ratio, SHAP_leverage + SHAP_equity ratio); separate signs of the two
  are not reported as findings. NIM reported with its between-country share and within-region signal.
  The reportable-direction rule of NB15 cell 61 stays the rule for claims; the extra measures are descriptive.
- **E2 Per-country profiles.** For each crisis country in the test years: mean SHAP per indicator over its
  bank-years (standardised by the model's SHAP std, median over models); the three indicators pushing the risk
  score up most and the three pushing it down.
- **E3 False alarms.** Non-crisis country-years whose mean bank-level predicted probability exceeds the loss-rule
  threshold at **alpha = 0.7, 0.8 and 0.9** (0.8 is the paper's main value, Section 4.4/5.1; Esmée decides after
  seeing E3 whether the paper reports all three or 0.8 only), recomputed exactly as the paper does: the value
  minimising L_alpha on the same model's out-of-sample predictions for year t-1. Report how many models
  flag each, and the E2 profile for the flagged ones. The modelling notebooks save bank_id, year and country next
  to every stored prediction (an output-only change; the current `proba_store_final.pkl` has no identifiers).
- **E4 West vs CEE.** E1 measures computed within each group. CEE = BGR, CZE, EST, HRV, HUN, LTU, LVA, POL, ROU,
  SVN, SVK; West = the other 14 countries. Report crisis-country counts per group.
- **E5 Euro vs non-euro.** Same, by euro membership in the data year (EST from 2011, SVK from 2009, SVN from
  2007, LVA from 2014, LTU from 2015). Report the overlap with E4 and the thin groups (two non-euro crisis
  countries) explicitly.

fb23 (`Paper IJF/feedback-oct/scripts/fb23_indicator_country_check.py`) is the prototype for E1; its results on
the old run are provenance only and are not cited.

## 6. Comparison and decision after seed 42

- `tools/compare_runs.py --old final-2026-09 --label v2-seed42`.
- Read with the pre-registered rule confirmed 18-09-2026 (RERUN.md): two decimals; under 2% relative change is
  small and flagged; if everything shifts, the fixed version is the one to use; any claim change (best
  configuration, ordering, counts) is traced to the responsible fix, by logic or by rerunning fix commits in stages.
- Then Esmée decides on: the four other seeds, R&R, pre-onset LOCO, equal weights, the feedback-oct 2011-2012
  scripts (fb09-fb22), paper text, and a note to Wouter (4.3 and 4.4 touch earlier agreements; 4.1 is new).

## 7. Approaches considered

- **A (chosen): fix once, seed 42 first as a check, then the rest.** Early warning, frozen runs intact for the
  comparison.
- B: all five seeds in parallel. Rejected: each run already uses all 16 cores, so no real speed-up, and a failure
  repeats five times.
- C: seed 42 baseline only, then decide. Rejected: Esmée wants the full rerun; A's first step gives the same early
  warning.

Scope choice: **errors only** (Esmée, 01-12). A13 and other design items stay for the supervisors.

## 8. Left to the builder

- Exact code of 4.1-4.3 and where the assertions live; which ratios in 4.3 have component pairs.
- Copying gitignored data into the new worktree and checking it matches the frozen inputs (cmp).
- Updating AUDIT.md (A59 new; A8, A20 fixed; A2 entity review done; A17 extended; A21 note), RERUN-style notes
  and the data description (entity counts after the screen).
- Layout of `outputs/economic/`.

## Appendix A. Sources of the 01-12 entity check

Licence evidence gathered on 01-12-2026 from regulator publications, company filings and press (the registers
themselves, REGAFI and the EBA register, are interactive and were not queried directly unless stated).

| Entity | Evidence | Source |
|---|---|---|
| Amundi | ACPR-approved credit institution no. 19530 | https://about.amundi.com/files/nuxeo/dl/0024eaf2-3c20-4432-a49f-6b9b9ca11d87 |
| Bpifrance EPIC | consolidates Bpifrance Financement, a credit institution | https://www.banque-france.fr/system/files/2024-04/823415%20Fiche-212.pdf ; https://www.assemblee-nationale.fr/14/pdf/cr-mibpifrance/14-15/c1415027.pdf |
| Rothschild & Co | consolidates Rothschild Martin Maurel, ACPR-licensed | https://www.rothschildandco.com/fr/banque-privee/rothschild-martin-maurel/mentions-legales/ |
| Cie Financière Lazard Frères | parent of Lazard Frères Banque (licensed; Esmée) | https://www.pappers.fr/entreprise/lazard-freres-banque-334961745 |
| KELER | specialised credit institution | https://www.mnb.hu/en/payments/settlement-systems/keler-group |
| Oudart | credit institution until withdrawal 13-10-2021 | https://acpr.banque-france.fr/system/files/import/acpr/media/2021/12/01/2110_retraits_prononces_realises_octobre2021.pdf |
| doValue (doBank) | bank until ECB-approved withdrawal, 06-2019 | https://ca.marketscreener.com/quote/stock/DOBANK-SPA-36899411/news/doBank-Conclusion-of-banking-license-withdrawal-proceeding-28795443/ |
| SB Resolution (ex-Signet) | gave up its licence in 2022 | https://jauns.lv/raksts/bizness/512048-sb-resolution-reorganizesies-par-komercsabiedribu-kuras-darbiba-nav-saistita-ar-kreditiestades-pakalpojumiem |
| CCF Holding | holding of CCF, a bank | https://www.groupeccf.fr/sites/corporate/files/medias/documents/2024-02/Groupe%20CCF%20-%20Communiqu%C3%A9%20R%C3%A9sultats%202023.pdf |
| Degussa Bank Beteiligungsges. | holding of Degussa Bank | https://en.wikipedia.org/wiki/Degussa_Bank |
| Locindus | société financière before 2014, société de financement after; not an EU credit institution | https://echanges.dila.gouv.fr/OPENDATA/AMF/CNS/2016/03/FCCNS143148_20160330.pdf |
| CIF Développement | financial holding and central body; consolidates credit institutions incl. Banque Patrimoine et Immobilier | https://echanges.dila.gouv.fr/OPENDATA/AMF/313/2014/04/FC313058294_20140429.pdf |
| AS Reverta | licence surrendered 03-2012 | https://en.wikipedia.org/wiki/Reverta ; https://globenewswire.com/news-release/2012/05/14/263264/0/en/Reverta-Repays-EUR-25-2-Million-to-National-Treasury-Ahead-of-Schedule.html |
| Oikocredit | AFM approved a prospectus only; no banking licence found | https://www.oikocredit.org/en/important-legal-information |
| RMS Mezzanine | non-bank financier; no CNB licence found | https://www.pse.cz/en/detail/CS0008416251 |
| Enterprise and Innovation Foundation (KredEx) | state guarantee/lending foundation; no licence found | https://static.eurofound.europa.eu/covid19db/cases/EE-2020-13_347.html |
| Verner Investissements | holding of Exane, an investment firm | https://group.bnpparibas/communique-de-presse/partenariat-exane-bnp-paribas-domaine-l-intermediation-actions-europeennes-concretise |
| Oosthaven B.V. | no record of a bank found | https://www.liza.nl/en/29024958/oosthaven-management |
| Changeur France International | REGAFI: no banking activity (checked by Esmée, 01-12) | REGAFI (https://www.regafi.fr) |
| Promsvyaz Capital | Dutch holding of a Russian bank (not domestic) | https://www.opensanctions.org/entities/lei-5493006KM0I2FEDV7Z06 |
| Rabo Vastgoedgroep | consolidated FGH Bank; double count with Rabobank | https://www.rabobank.nl/en/about-us/organization/subsidiaries-and-affiliates |
| Double counts (4.4) | parent-subsidiary relations from group structures, to be confirmed against annual reports when writing the data description | n/a |
