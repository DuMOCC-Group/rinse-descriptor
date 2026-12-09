"""Tests for CLI comparison distance metrics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from rinse_descriptor import RinseParams, descriptor, load_structure
from rinse_descriptor._cli import _compare_distance, _make_parser, main

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.mark.parametrize("form_factor", ["xray", "electron", "neutron", "unit"])
def test_form_factor_option(form_factor: str) -> None:
    args = _make_parser().parse_args(["structure.cif", "--form-factor", form_factor])

    assert args.form_factor_type == form_factor


@pytest.mark.parametrize("filename", ["ylid.cif", "TETRAZ01.res", "nacl.cif"])
def test_exclude_hydrogen_cli(filename: str, capsys: pytest.CaptureFixture[str]) -> None:
    from cctbx.array_family import flex

    path = FIXTURES_DIR / filename
    atoms = load_structure(path)
    keep = flex.bool([s.scattering_type not in {"H", "D"} for s in atoms.scatterers()])
    params = RinseParams(n_max=4, l_max=8)
    expected = descriptor(atoms.select(keep), params=params)
    default = descriptor(atoms, params=params)

    args = [str(path), "--n-max", "4", "--l-max", "8", "--output-format", "json"]
    assert main(args) == 0
    original = json.loads(capsys.readouterr().out)[0]["vector"]
    np.testing.assert_allclose(original, default)

    assert main([*args, "--exclude-hydrogen", "--compare", str(path)]) == 0
    result = json.loads(capsys.readouterr().out)[0]
    np.testing.assert_allclose(result["vector"], expected)
    assert result["distance"] == pytest.approx(0.0, abs=1e-12)
    if filename != "nacl.cif":
        assert not np.allclose(default, expected)


def test_exclude_hydrogen_removes_deuterium(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from cctbx.array_family import flex

    source = (FIXTURES_DIR / "ylid.cif").read_text()
    path = tmp_path / "deuterium.cif"
    path.write_text(source.replace("H15 0.19930", "D15 0.19930"))
    atoms = load_structure(path)
    assert any(s.scattering_type == "D" for s in atoms.scatterers())

    keep = flex.bool([s.scattering_type not in {"H", "D"} for s in atoms.scatterers()])
    expected = descriptor(atoms.select(keep), params=RinseParams(n_max=4, l_max=8))
    assert (
        main(
            [
                str(path),
                "--n-max",
                "4",
                "--l-max",
                "8",
                "--exclude-hydrogen",
                "--output-format",
                "json",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)[0]["vector"]
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("reference", [False, True])
def test_exclude_hydrogen_rejects_hkl(reference: bool, capsys: pytest.CaptureFixture[str]) -> None:
    hkl = str(FIXTURES_DIR / "nacl_exp_gener.hkl")
    cif = str(FIXTURES_DIR / "nacl.cif")
    files = [cif, "--compare", hkl] if reference else [hkl]
    assert main([*files, "--exclude-hydrogen"]) == 1
    assert "--exclude-hydrogen cannot be used with measured .hkl inputs" in capsys.readouterr().err


def test_exclude_hydrogen_rejects_empty_structure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "hydrogen.cif"
    path.write_text(
        "data_hydrogen\n"
        "_cell_length_a 5\n_cell_length_b 5\n_cell_length_c 5\n"
        "_cell_angle_alpha 90\n_cell_angle_beta 90\n_cell_angle_gamma 90\n"
        "_symmetry_space_group_name_H-M 'P 1'\n"
        "loop_\n_atom_site_label\n_atom_site_fract_x\n_atom_site_fract_y\n"
        "_atom_site_fract_z\nH1 0.1 0.2 0.3\n"
    )
    assert main([str(path), "--exclude-hydrogen"]) == 1
    assert "no atoms remain after excluding hydrogen" in capsys.readouterr().err


def test_euclidean_compare_distance() -> None:
    a = np.array([1.0, 0.0])
    b = np.array([0.0, 1.0])

    assert _compare_distance(a, b, "euclidean") == pytest.approx(np.sqrt(2.0))


def test_cosine_compare_distance() -> None:
    a = np.array([1.0, 0.0])
    orthogonal = np.array([0.0, 1.0])
    same_direction = np.array([3.0, 0.0])
    opposite_direction = np.array([-1.0, 0.0])

    assert _compare_distance(a, orthogonal, "cosine") == pytest.approx(1.0)
    assert _compare_distance(a, same_direction, "cosine") == pytest.approx(0.0)
    assert _compare_distance(a, opposite_direction, "cosine") == pytest.approx(2.0)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        (np.zeros(2), np.ones(2)),
        (np.ones(2), np.zeros(2)),
    ],
)
def test_cosine_compare_distance_rejects_zero_vectors(a: np.ndarray, b: np.ndarray) -> None:
    with pytest.raises(ValueError, match="undefined for a zero-length descriptor"):
        _compare_distance(a, b, "cosine")
