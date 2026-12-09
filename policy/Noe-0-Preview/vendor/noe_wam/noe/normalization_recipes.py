"""Constrained normalization recipes shared by publication, fitting and loading.

Provenance:
    Internal source: archived NOE extraction (F073).
    Source SHA256: 85edc390707a8573fe1063ef842d6c68b87634381339cbf3478d8e289fcec159.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: NOE retains the source lineage with portable module and documentation updates.
    Audit record: F073 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class NormalizationRecipe:
    """Retain the source ``NormalizationRecipe`` class with documented adaptations.

    Provenance:
        Extracted from archived NOE source::NormalizationRecipe; see module provenance (F073).
    """

    name: str
    translation: str
    rotation: str
    xyz: str
    joint: str
    gripper: str = "per_source"
    quaternion: str = "identity"

    @property
    def shared(self):
        """Retain the source ``NormalizationRecipe.shared`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::NormalizationRecipe.shared; see module provenance
            (F073).
        """
        return self.xyz == "global"


SOURCE_ABSOLUTE = NormalizationRecipe(
    "source_absolute", "source_absolute", "source_absolute", "per_source", "per_source"
)
CHUNK_RELATIVE_SHARED = NormalizationRecipe(
    "chunk_relative_shared",
    "chunk_start_observed_xyz",
    "source_absolute",
    "global",
    "global",
)
RECIPES = {r.name: r for r in (SOURCE_ABSOLUTE, CHUNK_RELATIVE_SHARED)}


def resolve_recipe(manifest):
    """Validate explicit recipes; old pinned manifests retain their frame contract.

    New populations persist a complete recipe. Historical relative/head0
    populations retain local statistics, but are not selectable new recipes.
    No new recipe can combine source-absolute XYZ with global statistics.

    Provenance:
        Extracted from archived NOE source::resolve_recipe; see module provenance (F073).
    """
    frames = {row["profile"]["frame"] for row in manifest["sources"].values()}
    if not frames:
        raise ValueError("Normalization requires a nonempty population")
    if "chunk_relative_xyz" in frames and len(frames) != 1:
        raise ValueError("Chunk-relative XYZ requires a consistent population frame")
    if frames == {"chunk_relative_xyz"}:
        expected = CHUNK_RELATIVE_SHARED
    elif frames == {"absolute_source"}:
        expected = SOURCE_ABSOLUTE
    elif frames <= {"absolute_source", "relative_eef", "absolute_head0"}:
        expected = NormalizationRecipe(
            "legacy_source_local",
            "profile_frame",
            "profile_frame",
            "per_source",
            "per_source",
        )
    else:
        raise ValueError("Unsupported normalization coordinate frame")
    declared = manifest.get("normalization_recipe")
    if declared is not None and declared != asdict(expected):
        raise ValueError(
            "Normalization transform differs: recipe conflicts with population coordinate frame"
        )
    return expected


def bind_recipe(manifest, name=None):
    """Record one legal recipe on a new population without changing its frames.

    Provenance:
        Extracted from archived NOE source::bind_recipe; see module provenance (F073).
    """
    if name is not None:
        if name not in RECIPES:
            raise ValueError("Unknown normalization recipe")
        manifest["normalization_recipe"] = asdict(RECIPES[name])
    recipe = resolve_recipe(manifest)
    if recipe.name in RECIPES:
        manifest["normalization_recipe"] = asdict(recipe)
    return recipe


def validate_shared_statistics(sources):
    """Shared scales retain source-local counts and zero chunk-start state XYZ.

    Provenance:
        Extracted from archived NOE source::validate_shared_statistics; see module provenance
        (F073).
    """
    from .actions import XYZ_CHANNELS

    reference = None
    for row in sources.values():
        dimension = len(row["action"]["center"])
        channels = (*XYZ_CHANNELS, *range(16, dimension))
        parameters = tuple(
            (row[role]["center"][i], row[role]["scale"][i])
            for role in ("action", "proprio")
            for i in channels
        )
        if reference is None:
            reference = parameters
        if parameters != reference or any(
            row["proprio"]["center"][i] != 0 or row["proprio"]["scale"][i] != 1
            for i in XYZ_CHANNELS
        ):
            raise ValueError(
                "Chunk-relative XYZ requires shared scales and zero XYZ state"
            )
