"""Shared fields, colors and page groups for task definitions."""
from dataclasses import replace
from ase2sprkkr.input_parameters.definitions._sections import tau_integration

from .schema import (
    Choice,
    FieldPlacement,
    GroupSpec,
    PageSpec,
    PresentationContext,
    field,
    main_energy_mesh_field,
)

QUICK_COLOR = "#2878b8"
MODEL_COLOR = "#27836b"
CONVERGENCE_COLOR = "#6f8f32"
INITIAL_COLOR = "#7655a6"
ENERGY_COLOR = "#c27622"
OUTPUT_COLOR = "#a84e64"
GEOMETRY_COLOR = "#536f9e"
SPECIAL_COLOR = "#8a5b9f"
ADVANCED_COLOR = "#607d8b"

FILE_SOURCE_PAGE = "input_files"


def file_source_page(directory) -> PageSpec:
    """Controls for a standalone native calculation without workspace atoms."""
    return PageSpec(FILE_SOURCE_PAGE, "Input files", (
        GroupSpec("Native input", (
            field("CONTROL", "POTFIL", "Host or periodic potential (POTFIL):", "text"),
            field("CONTROL", "CLUTYPE", "Cluster type (CLUTYPE):", "text"),
            field("CONTROL", "POTFIL_CLU", "Cluster potential (POTFIL_CLU):", "text"),
            field("CONTROL", "SFNFIL", "Shape functions (SFNFIL):", "text"),
        ), note=f"Relative filenames use {directory}. For CLUPOT set CLUTYPE to embedded."),
        GroupSpec("Output names", (
            field("CONTROL", "DATASET", "Output prefix (DATASET):", "text"),
            field("CONTROL", "ADSI", "Output suffix (ADSI):", "text"),
        )),
    ), OUTPUT_COLOR)


def with_file_source_page(spec, directory):
    source = file_source_page(directory)
    paths = {item.path for group in source.groups for item in group.fields}
    pages = []
    for page in spec.pages:
        groups = []
        for group in page.groups:
            fields = tuple(item for item in group.fields if item.path not in paths)
            if fields:
                groups.append(replace(group, fields=fields))
        pages.append(replace(page, groups=tuple(groups)))
    return replace(spec, pages=(source, *pages))


VXC = field("SCF", "VXC", "Exchange-correlation:", "keyword")
MODE = field(
    "MODE", "MODE", "Relativity and spin:", "keyword",
    choices=(Choice("Fully relativistic (default)", None),),
)
NONMAG = field("CONTROL", "NONMAG", "Non-magnetic calculation:", "boolean")
FULLPOT = field("SCF", "FULLPOT", "Full potential:", "boolean")
KRMT = field("CONTROL", "KRMT", "Muffin-tin radius scheme:", "keyword", descriptions=True,
             choices=(Choice("Automatic (not specified)", None),))
USEVMATT = field(
    "SCF", "USEVMATT", "Starting guess:", "choice",
    choices=(
        Choice("Atomic charge density (recommended)", False),
        Choice("Mattheiss potential", True),
    ),
)
NITER = field("SCF", "NITER", "Maximum iterations:", "integer", minimum=1, maximum=2000, step=10)
TOL = field("SCF", "TOL", "Convergence tolerance:", "real", minimum=1e-10, maximum=1.0,
            step=1e-6, decimals=10)
ALG = field("SCF", "ALG", "Mixing algorithm:", "keyword")
MIX = field("SCF", "MIX", "Mixing factor:", "real", minimum=.001, maximum=1., step=.01, decimals=4)
ISTBRY = field("SCF", "ISTBRY", "Start history mixing after:", "integer", minimum=1, maximum=100)
ITDEPT = field("SCF", "ITDEPT", "Mixing history length:", "integer", minimum=3, maximum=40)
BZINT = field("TAU", "BZINT", "BZ integration:", "keyword")
KKRMODE = field(
    "TAU", "KKRMODE", "KKR representation:", "keyword",
    choices=(Choice("Default", None),),
)
GRID = main_energy_mesh_field("GRID", "Energy grid (contour):", "keyword", descriptions=True)


def magnetism_group() -> GroupSpec:
    return GroupSpec("Magnetism and symmetry", (
        NONMAG,
        field("CONTROL", "NOSYM", "Disable symmetry:", "boolean"),
    ), id="magnetism")


def orientation_group() -> GroupSpec:
    return GroupSpec("Magnetisation orientation", (
        field("MODE", "MDIR", "Direction vector [x, y, z]:", "literal"),
        field("MODE", "MALF", "Alpha angle:", "real", minimum=-360., maximum=360., step=1.),
        field("MODE", "MBET", "Beta angle:", "real", minimum=-360., maximum=360., step=1.),
        field("MODE", "MGAM", "Gamma angle:", "real", minimum=-360., maximum=360., step=1.),
    ), collapsed=True, id="orientation")


def beyond_dft_group() -> GroupSpec:
    return GroupSpec("Beyond DFT", (
        field("MODE", "OP", "Beyond-DFT method:", "keyword"),
        field("MODE", "LOPT", "Correlated orbitals:", "literal"),
        field("MODE", "IEREF", "Reference-energy method:", "keyword", descriptions=True),
        field("MODE", "EREF", "Reference energy:", "real", minimum=-100., maximum=100., step=.01),
        field("MODE", "UMODE", "LDA+U formulation:", "keyword"),
        field("MODE", "UEFF", "U values:", "literal"),
        field("MODE", "JEFF", "J values:", "literal"),
    ), collapsed=True, id="beyond_dft")


def relativistic_scaling_group() -> GroupSpec:
    return GroupSpec("Relativistic scaling", (
        field("MODE", "C", "Speed-of-light scale:", editor="scaling"),
        field("MODE", "SOC", "Spin-orbit scale:", editor="scaling"),
    ), collapsed=True, id="scaling")


def cpa_group() -> GroupSpec:
    return GroupSpec("CPA convergence", (
        field("CPA", "NITER", "Maximum CPA iterations:", "integer", minimum=1, maximum=2000),
        field("CPA", "TOL", "CPA tolerance:", "real", minimum=1e-10, maximum=1., step=1e-5, decimals=10),
    ), collapsed=True, note="Relevant for substitutionally disordered systems.", id="cpa")


def kpoint_fields(is_2d: bool) -> tuple[FieldPlacement, ...]:
    return (
        field("TAU", "NKTAB2D", "2D-region k-points:", "integer", minimum=1, maximum=100000, step=10),
        field("TAU", "NKTAB3D", "3D-region k-points:", "integer", minimum=1, maximum=100000, step=10),
        replace(nktab, visible_when=lambda context: tau_integration(context.parameters.TAU) == "WEYL"),
    ) if is_2d else (
        nktab,
    )


def kkr_groups(kpoints: tuple[FieldPlacement, ...]) -> tuple[GroupSpec, ...]:
    return (
        GroupSpec("KKR representation and basis", (
            KKRMODE,
            field("SITES", "NL", "Angular-momentum cutoffs:", "literal"),
            field("TAU", "CLUSTER", "Use cluster mode:", "boolean"),
            field("TAU", "MOL", "Molecular calculation:", "boolean"),
        )),
        GroupSpec("Brillouin-zone integration", (BZINT,)
                  + kpoints + (
            field("TAU", "NKMIN", "Minimum k-points:", "integer", minimum=1, maximum=1000000, step=50),
            field("TAU", "NKMAX", "Maximum k-points:", "integer", minimum=1, maximum=1000000, step=50),
            field("MODE", "LLOYD", "Use Lloyd formula:", "boolean"),
        ), id="bz_integration"),
        GroupSpec("Cluster extent and centre", (
            field("TAU", "NSHLCLU", "Cluster shells:", "integer", minimum=1, maximum=100),
            field("TAU", "CLURAD", "Cluster radius:", "real", minimum=0., maximum=100., step=.1),
            field("TAU", "IQCNTR", "Central site:", "integer", minimum=1, maximum=999999),
            field("TAU", "ITCNTR", "Central atomic type:", "integer", minimum=1, maximum=999999),
            field("TAU", "NLOUT", "Cluster angular cutoff:", "integer", minimum=1, maximum=12),
        ), id="cluster_extent", note="Shell count takes precedence over radius. Automatic KKR representation depends on the structure."),
        GroupSpec("Structure constants", (
            field("STRCONST", "ETA", "Ewald parameter:", "real", minimum=0., maximum=100., step=.01),
            field("STRCONST", "RMAX", "Real-space convergence radius:", "real",
                  minimum=0., maximum=100., step=.1),
            field("STRCONST", "GMAX", "Reciprocal-space convergence radius:", "real",
                  minimum=0., maximum=100., step=.1),
        ), collapsed=True, id="structure_constants"),
    )


def single_site_mesh_enabled(context: PresentationContext) -> bool:
    return context.parameters.uses_separate_single_site_contour()


def single_site_mesh_reason(_context: PresentationContext) -> str:
    return "Enable a separate single-site contour first."


def _energy_grid_groups(ne: FieldPlacement) -> tuple[GroupSpec, ...]:
    return (
        GroupSpec("Single-site contribution", (
            field("ENERGY", "SPLITSS", "Separate single-site contour:", "boolean"),
            field("CONTROL", "SPLITSS", "Force separate contour (CONTROL):", "boolean"),
        ), note="Also required by CONTROL.FSOHFF. Disabled single-site settings are remembered until this dialog is closed. SPRKKR sets Im(E) to zero when SPLITSS is active."),
        GroupSpec("Energy grids", (
            replace(GRID, label="Main energy grid (contour):"),
            replace(
                GRID,
                index=1,
                label="Single-site energy grid (contour):",
                enabled_when=single_site_mesh_enabled,
                disabled_reason_when=single_site_mesh_reason,
            ),
            ne,
            field("ENERGY", "NE", "Single-site energy points:", "integer",
                  index=1, minimum=1, maximum=100000,
                  enabled_when=single_site_mesh_enabled,
                  disabled_reason_when=single_site_mesh_reason),
        ), layout="paired", id="energy_grids"),
    )


def _output_page(*, include_hff: bool = True, scf: bool = False) -> PageSpec:
    hyperfine_fields = (
        field("TASK", "HFF", "Calculate hyperfine field:", "boolean"),
        field("CONTROL", "NOHFF", "Disable hyperfine-field calculation:", "boolean"),
        field("CONTROL", "FSOHFF", "Relativistic HFF decomposition:", "boolean"),
    ) if include_hff else (
        field("CONTROL", "NOHFF", "Disable hyperfine-field calculation:", "boolean"),
        field("CONTROL", "FSOHFF", "Relativistic HFF decomposition:", "boolean"),
    )
    hyperfine_fields += () if scf else (
        field("CONTROL", "SPLITSS", "Force separate single-site contour:", "boolean"),
    )
    return PageSpec("output", "Results & files" if scf else "Output & diagnostics", (
        GroupSpec("Output", (
            field("CONTROL", "PRINT", "Print level:", "integer", minimum=0, maximum=5),
        ) + (() if scf else (field("CONTROL", "NOSYM", "Disable symmetry:", "boolean"),))),
        GroupSpec("Hyperfine field", hyperfine_fields, id="hff"),
    ) + ((GroupSpec("File names", (
        field("CONTROL", "POTFIL", "Input potential file:", "text"),
    ), collapsed=True, note="Leave the potential file empty to let the calculator supply it."),) if scf else ()), OUTPUT_COLOR)

nktab = field("TAU", "NKTAB", "k-point count (NKTAB):", "integer", minimum=1, maximum=1000000, step=50)
nl = field("SITES", "NL", "Angular-momentum cutoffs (NL):", "literal")
