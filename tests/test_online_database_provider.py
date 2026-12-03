from urllib.parse import parse_qs, urlparse

import pytest

from ase2sprkkr_gui.online_databases.models import (
    PropertyFilter,
    StructureSearchQuery,
)
from ase2sprkkr_gui.online_databases.optimade import (
    CodOptimadeProvider,
    InvalidProviderRecordError,
    MaterialsCloudMc3dOptimadeProvider,
    NomadOptimadeProvider,
    OnlineDatabaseError,
)


def _summary_resource(entry_id="1000001"):
    return {
        "id": entry_id,
        "type": "structures",
        "attributes": {
            "chemical_formula_reduced": "Fe2O3",
            "nsites": 5,
            "structure_features": [],
            "_cod_commonname": "hematite",
            "_cod_sg": "R-3c",
            "_cod_sgnumber": 167,
            "_cod_method": "single crystal X-ray diffraction",
            "_cod_year": 2020,
            "_cod_status": None,
            "_cod_duplicateof": None,
            "_cod_optimal": 1000001,
            "_cod_doi": "10.1234/example",
        },
    }


def test_cod_search_and_fetch_preserve_filters_and_provenance():
    full_resource = _summary_resource()
    full_resource["attributes"].update(
        {
            "nsites": 3,
            "lattice_vectors": [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 6.0]],
            "cartesian_site_positions": [
                [0.0, 0.0, 0.0],
                [2.0, 2.0, 2.0],
                [1.0, 1.0, 1.0],
            ],
            "dimension_types": [1, 1, 1],
            "species_at_sites": ["Fe", "mixed", "vac"],
            "species": [
                {
                    "name": "Fe",
                    "chemical_symbols": ["Fe"],
                    "concentration": [1.0],
                },
                {
                    "name": "mixed",
                    "chemical_symbols": ["Fe", "Ni"],
                    "concentration": [0.6, 0.3],
                },
                {
                    "name": "vac",
                    "chemical_symbols": ["vacancy"],
                    "concentration": [1.0],
                },
            ],
            "structure_features": ["assemblies", "disorder"],
            "assemblies": [
                {
                    "sites_in_groups": [[1], [2]],
                    "group_probabilities": [0.7, 0.3],
                }
            ],
            "_cod_celltemp": 295,
            "_cod_cellpressure": 101.325,
        }
    )

    requested = []

    def transport(url):
        requested.append(url)
        if urlparse(url).path.endswith("/1000001"):
            return {"data": full_resource}
        return {
            "data": [_summary_resource()],
            "meta": {"data_returned_available": 123},
            "links": {
                "next": "/cod/optimade/v1/structures?page_offset=50",
                "prev": None,
            },
        }

    provider = CodOptimadeProvider(transport=transport)
    page = provider.search(
        StructureSearchQuery(
            text="Fe2O3",
            elements=("Fe", "O"),
            element_match="only",
            space_group=167,
            min_sites=2,
            max_sites=20,
            structure_order="ordered",
            property_filters=(PropertyFilter("year", ">=", 2020),),
        )
    )

    query = parse_qs(urlparse(requested[0]).query)
    assert query["page_limit"] == ["10"]
    filter_text = query["filter"][0]
    assert 'chemical_formula_hill="Fe2O3"' in filter_text
    assert 'elements HAS ALL "Fe", "O"' in filter_text
    assert "nelements=2" in filter_text
    assert "_cod_sgnumber=167" in filter_text
    assert "nsites<=20" not in filter_text
    assert "nsites>=2" not in filter_text
    assert "_cod_duplicateof IS UNKNOWN" in filter_text
    assert "_cod_year >= 2020" in filter_text
    assert 'NOT structure_features HAS "disorder"' not in filter_text
    assert page.total == 123
    assert page.next_url == (
        "https://www.crystallography.net/cod/optimade/v1/"
        "structures?page_offset=50"
    )
    assert page.results[0].name == "hematite"
    assert page.results[0].space_group_number == 167
    downloaded = provider.fetch(page.results[0])
    assert downloaded.atoms.get_chemical_symbols() == ["Fe", "Fe", "X"]
    assert downloaded.atoms.info["occupancy"]["0"] == {"Fe": 1.0}
    assert downloaded.atoms.info["occupancy"]["1"] == {
        "Fe": pytest.approx(0.42),
        "Ni": pytest.approx(0.21),
        "Vc": pytest.approx(0.37),
    }
    assert downloaded.atoms.info["occupancy"]["2"] == {"Vc": 1.0}
    assert downloaded.provenance.entry_id == "1000001"
    assert downloaded.provenance.license_name == "CC0-1.0"
    assert downloaded.provenance.temperature_kelvin == 295.0
    assert downloaded.atoms.info["online_database"]["doi"] == "10.1234/example"
    assert downloaded.atoms.info["online_database"]["provider_metadata"][
        "optimade_assemblies"
    ] == full_resource["attributes"]["assemblies"]
    assert any("Correlated disorder" in item for item in downloaded.warnings)
    provider.search(StructureSearchQuery(text="NaCl"))
    assert 'chemical_formula_hill="ClNa"' in parse_qs(urlparse(requested[-1]).query)["filter"][0]


def test_unknown_optimade_species_is_rejected():
    with pytest.raises(OnlineDatabaseError, match="unknown chemical species"):
        CodOptimadeProvider._occupation(
            {"chemical_symbols": ["X"], "concentration": [1.0]}
        )


def test_nomad_uses_standard_filters_and_extension_metadata():
    requested = []

    def transport(url):
        requested.append(url)
        return {
            "data": [
                {
                    "id": "-nRNXRS141f-QCPqMPOyJJzaEWTL",
                    "type": "structures",
                    "attributes": {
                        "chemical_formula_reduced": "Ac",
                        "nsites": 1,
                        "structure_features": [],
                        "_nmd_entry_name": "Actinium test",
                        "_nmd_results_material_symmetry_space_group_symbol": "Fm-3m",
                        "_nmd_results_material_symmetry_space_group_number": 225,
                        "_nmd_results_method_method_name": "DFT",
                    },
                }
            ],
            "meta": {"data_returned": 1},
            "links": {},
        }

    provider = NomadOptimadeProvider(transport=transport)
    page = provider.search(
        StructureSearchQuery(
            text="-nRNXRS141f-QCPqMPOyJJzaEWTL",
            elements=("Ac",),
            space_group=225,
            max_sites=10,
            dimensionality=3,
            structure_order="ordered",
        )
    )

    query = parse_qs(urlparse(requested[0]).query)
    filter_text = query["filter"][0]
    assert query["page_limit"] == ["50"]
    assert 'id="-nRNXRS141f-QCPqMPOyJJzaEWTL"' in filter_text
    assert 'elements HAS ALL "Ac"' in filter_text
    assert "_nmd_results_material_symmetry_space_group_number=225" in filter_text
    assert "nsites<=10" in filter_text
    assert 'NOT structure_features HAS "disorder"' in filter_text
    assert 'NOT structure_features HAS "implicit_atoms"' in filter_text
    assert "nperiodic_dimensions=3" in filter_text
    assert "_cod_" not in filter_text
    assert page.results[0].name == "Actinium test"
    assert page.results[0].space_group == "Fm-3m"
    assert page.results[0].space_group_number == 225
    assert page.results[0].method == "DFT"


def test_nomad_omits_only_records_rejected_by_provider_validation():
    requested_ranges = []

    def transport(url):
        query = parse_qs(urlparse(url).query)
        offset = int(query["page_offset"][0])
        limit = int(query["page_limit"][0])
        requested_ranges.append((offset, limit))
        if set(range(offset, offset + limit)).intersection({1, 3}):
            raise InvalidProviderRecordError("Invalid NOMAD record.")
        return {
            "data": [
                {
                    "id": f"entry-{index}",
                    "type": "structures",
                    "attributes": {
                        "chemical_formula_reduced": "CdMo",
                        "nsites": 2,
                        "structure_features": [],
                    },
                }
                for index in range(offset, offset + limit)
            ],
            "meta": {"data_returned_available": 6},
            "links": {},
        }

    page = NomadOptimadeProvider(transport=transport).search(
        StructureSearchQuery(
            elements=("Cd", "Mo"),
            element_match="all",
            page_limit=4,
        )
    )

    assert [item.entry_id for item in page.results] == [
        "entry-0",
        "entry-2",
    ]
    assert page.total == 6
    assert page.previous_url is None
    assert "page_offset=4" in page.next_url
    assert page.warnings == (
        "2 invalid NOMAD entries were omitted from this page.",
    )
    assert (0, 4) in requested_ranges
    assert (1, 1) in requested_ranges
    assert (3, 1) in requested_ranges


def test_search_query_rejects_conflicting_element_constraints():
    with pytest.raises(ValueError, match="Required and excluded"):
        StructureSearchQuery(
            elements=("Fe",),
            excluded_elements=("Fe",),
        )


@pytest.mark.parametrize(
    (
        "provider",
        "extra_attributes",
        "expected_name",
        "expected_method",
        "expected_experimental",
    ),
    (
        (
            NomadOptimadeProvider,
            {
                "_nmd_entry_name": "NOMAD iron",
                "_nmd_entry_page_url": "https://nomad.example/entry/test-1",
            },
            "NOMAD iron",
            "",
            None,
        ),
        (
            MaterialsCloudMc3dOptimadeProvider,
            {
                "_mcloud_mc3d_id": "mc3d-1",
                "_mcloud_source_db": "cod",
                "_mcloud_source_db_id": "1000001",
            },
            "mc3d-1",
            "DFT (PBE)",
            False,
        ),
    ),
)
def test_standard_provider_fetch_uses_shared_conversion_and_provenance(
    provider,
    extra_attributes,
    expected_name,
    expected_method,
    expected_experimental,
):
    resource = {
        "id": "test-1",
        "type": "structures",
        "attributes": {
            "chemical_formula_reduced": "Fe",
            "nsites": 1,
            "structure_features": [],
            "lattice_vectors": [
                [2.8, 0.0, 0.0],
                [0.0, 2.8, 0.0],
                [0.0, 0.0, 2.8],
            ],
            "cartesian_site_positions": [[0.0, 0.0, 0.0]],
            "dimension_types": [1, 1, 1],
            "species_at_sites": ["Fe"],
            "species": [
                {
                    "name": "Fe",
                    "chemical_symbols": ["Fe"],
                    "concentration": [1.0],
                }
            ],
            "assemblies": None,
            **extra_attributes,
        },
    }
    instance = provider(transport=lambda url: {"data": resource if urlparse(url).path.endswith("/test-1") else [resource]})
    summary, = instance.search(StructureSearchQuery(text="Fe")).results
    downloaded = instance.fetch(summary)
    if provider is MaterialsCloudMc3dOptimadeProvider:
        filters = instance._filters(StructureSearchQuery(
            text="mc3d-38464", dimensionality=3,
            property_filters=(PropertyFilter("cell_volume", "<=", 100.5),),
        ))
        assert '(_mcloud_mc3d_id CONTAINS "mc3d-38464")' in filters
        assert "nperiodic_dimensions=3" in filters
        assert "_mcloud_cell_volume <= 100.5" in filters
        assert 'id="3f646254-95ef-45a8-a2b4-236a6fb174a6"' in instance._filters(
            StructureSearchQuery(text="3f646254-95ef-45a8-a2b4-236a6fb174a6")
        )

    assert downloaded.atoms.get_chemical_formula() == "Fe"
    assert downloaded.summary.name == expected_name
    assert downloaded.provenance.license_name == "CC-BY-4.0"
    assert downloaded.provenance.experimental is expected_experimental
    assert downloaded.provenance.method == expected_method
    assert downloaded.atoms.info["online_database"]["provider_id"] == instance.id
