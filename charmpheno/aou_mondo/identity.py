"""The mapping identity: what a released table or payload was built from.

Every released artifact records `MappingIdentity`. Downstream consumers (CHARMPheno's
caches) key on it instead of on this package's source hashes, so a refactor that does
not change any mapping does not invalidate their caches (handoff §4.2).

`GUARD_VERSION` is bumped whenever a change to a rung or a guard can change a mapping
for the same inputs. Add a line to the changelog below in the same commit.

Guard changelog
---------------
guards-v1 (2026-12-14): the guard set of CHARMPheno's `native-mondo-v6`/`-v7`, ported
    unchanged: curated xref exclusions (thrombophilia due to thrombin defect ->
    SCTID 111293003), the hierarchy-consistency test (min_unrelated = 10), and the
    multi-map guard (ancestor targets plus the shared-context fan-in test). New here:
    exclusions also apply to the source-exact rung (CHARMPheno's model had no such rung).
guards-v2 (2026-12-14): two curated exclusions added, reviewed from the hierarchy test's
    SNOMED suspects: epilepsy with generalized tonic-clonic seizures -> SCTID 352818000
    ('Epilepsy'), TWIST1-related craniosynostosis -> SCTID 57219006 ('Craniosynostosis
    syndrome'). Experiment 2026-12-14-guards-one-at-a-time.
guards-v3 (2026-12-14): the hierarchy-consistency test FLAGS instead of dropping
    (`Guards.hierarchy_mode = "flag"`; "drop" reproduces v2). Its 24 effective v2 drops
    were reviewed with the maintainer: 18 are dropped by the new curated 'Maps to'
    exclusions (`guards.EXCLUDED_MAPS_TO`, a new guard "excluded_maps_to"), 6 are kept
    (`guards.REVIEWED_KEEP_MAPS_TO`: anencephaly, macular degeneration, proteinuria,
    ITP, cleft palate, syndactyly), so 6 links return relative to v2. Hierarchy scores
    are now computed for every exact row, SNOMED rows included, and are published as
    flags on the ladder tables. ADR 2026-12-14-hierarchy-test-flags-not-drops; report
    2026-12-14-hierarchy-drop-review.
guards-v4 (2026-12-15): the subtype-capture guard is ON by default
    (`Guards.subtype_capture`, `guards.subtype_capture_rows`): a standard-exact link
    (t, s) coming only from t's SNOMED same_as is dropped when a strict Mondo ancestor
    of t has its own ICD/MeSH code mapping to s, so the general concept labels the
    general term. 27 links on CDR v9 (report 2026-12-15-subtype-capture-links;
    experiment 2026-12-15-2021-label-rules). `GUARD_SETTINGS["guards_v3_equivalent"]`
    reproduces v3. `Rungs.climb_disorders_only` stays an option, off by default (a
    near no-op on CDR v9).
guards-v5 (2026-12-15): the most-specific guard is ON by default (`Guards.most_specific`,
    `guards.nested_term_pairs`): at the two exact rungs, a code that reaches a Mondo term
    and that term's Mondo ancestor keeps only the more specific term, as the climb's tie
    reduction already did. So no code is mapped to a term together with its ancestor. On
    CDR v9 it touches 44 OHDSI standard concepts at step 2 and no source code (experiment
    2026-12-15-2149-mapping-stats, run 2). `GUARD_SETTINGS["guards_v4_equivalent"]`
    reproduces v4.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

PACKAGE_VERSION = "0.1.0"
GUARD_VERSION = "guards-v5"

# The shared basis with the clinical paper (AGENTS.md "Version pins"). Changing one is
# an ADR.
MONDO_VERSION = "2026-06-02"
HPO_VERSION = "2026-06-23"     # the last HPO release with inline SNOMEDCT_US xrefs
CDR_VERSION = "v9"


@dataclass(frozen=True)
class MappingIdentity:
    """(package version, Mondo version, HPO-source version, OMOP vocabulary version,
    guard version), plus the switches that were on, since a table built with a guard
    off is a different mapping."""
    package_version: str
    mondo_version: str
    hpo_source_version: str | None
    omop_vocabulary_version: str
    guard_version: str
    rungs: tuple[str, ...]
    guards: tuple[str, ...]

    def as_dict(self) -> dict:
        d = asdict(self)
        d["rungs"] = list(self.rungs)
        d["guards"] = list(self.guards)
        return d

    def key(self) -> str:
        """A stable one-line key, for cache keys and file headers."""
        return "|".join([
            f"aou_mondo={self.package_version}", f"mondo={self.mondo_version}",
            f"hpo={self.hpo_source_version or 'none'}",
            f"vocab={self.omop_vocabulary_version}", f"guards={self.guard_version}",
            "rungs=" + ",".join(self.rungs), "on=" + ",".join(self.guards)])
