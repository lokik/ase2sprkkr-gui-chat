from io import StringIO

import pytest

from ase2sprkkr_gui.physics.structure_database import (
    StructureDatabaseError,
    parse_structure_database,
)


def test_parser_reports_malformed_record():
    malformed = StringIO(
        "\n".join(
            (
                "**********",
                "Broken cP1 Example",
                "221 PM-3M",
                "Oh^1",
                "486",
                "2",
                "a 0 0 0 1 m-3m",
            )
        )
    )

    with pytest.raises(StructureDatabaseError, match="declares 2 sites"):
        parse_structure_database(malformed)
