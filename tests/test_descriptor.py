"""Tests for the RINSE descriptor.

Structures tested:
  - NaCl (rocksalt)
  - Si (diamond cubic)
  - ylid
  - 1-Methylpiperazinium oxalate dihydrate

Properties verified:
  - Descriptor shape: 128 elements by default (flat 1-D), (8, 16) when flatten=False
  - Consistency: two calls with identical input return identical output
  - Non-negativity
  - Atom substitution sensitivity
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from rinse_descriptor import (
    FormFactorType,
    RinseParams,
    StructureFactorType,
    descriptor,
    descriptor_many,
    load_cif,
    load_res,
)
from rinse_descriptor._descriptor import compute_power_spectrum
from rinse_descriptor._structure_factors import ReflectionList, compute_structure_factors

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def test_string_enum_compatibility() -> None:
    assert str(FormFactorType.XRAY) == "xray"
    assert str(StructureFactorType.F2) == "F2"


@pytest.fixture(scope="module")
def nacl():
    return load_cif(FIXTURES_DIR / "nacl.cif")


@pytest.fixture(scope="module")
def silicon():
    return load_cif(FIXTURES_DIR / "si.cif")


@pytest.fixture(scope="module")
def ylid():
    return load_cif(FIXTURES_DIR / "ylid.cif")


@pytest.fixture(scope="module")
def params() -> RinseParams:
    # Use small n_max/l_max for speed in unit tests; flatten=False for shape comparisons
    return RinseParams(n_max=8, l_max=8, radial_scale=1.0, flatten=False)


# ---------------------------------------------------------------------------
# Shape tests
# ---------------------------------------------------------------------------


class TestDescriptorShape:
    def test_default_shape_nacl(self, nacl: object) -> None:
        x = descriptor(nacl)
        assert x.ndim == 1, f"Expected 1-D vector, got shape {x.shape}"
        assert x.shape[0] == RinseParams().descriptor_length

    def test_default_shape_silicon(self, silicon: object) -> None:
        x = descriptor(silicon)
        assert x.ndim == 1
        assert x.shape[0] == RinseParams().descriptor_length

    def test_default_shape_ylid(self, ylid: object) -> None:
        x = descriptor(ylid)
        assert x.ndim == 1
        assert x.shape[0] == RinseParams().descriptor_length

    def test_matrix_shape_with_flatten_false(self, nacl: object) -> None:
        params = RinseParams(flatten=False)
        x = descriptor(nacl, params=params)
        assert x.shape == params.descriptor_shape

    def test_custom_params_shape(self, nacl: object, params: RinseParams) -> None:
        # params fixture has flatten=False
        x = descriptor(nacl, params=params)
        assert x.shape == params.descriptor_shape

    def test_descriptor_many_shape(self, nacl: object, silicon: object, ylid: object) -> None:
        params = RinseParams(flatten=False)
        X = descriptor_many([nacl, silicon, ylid], params=params)
        expected_shape = (3, *params.descriptor_shape)
        assert X.shape == expected_shape, f"Expected {expected_shape}, got {X.shape}"

    def test_descriptor_many_flat_default(self, nacl: object, silicon: object) -> None:
        X = descriptor_many([nacl, silicon])
        default_len = RinseParams().descriptor_length
        assert X.shape == (2, default_len), f"Expected (2, {default_len}), got {X.shape}"

    def test_descriptor_accepts_cif_path(self) -> None:
        x = descriptor(FIXTURES_DIR / "nacl.cif")
        assert x.ndim == 1
        assert x.shape[0] == RinseParams().descriptor_length

    def test_descriptor_accepts_cif_string(self) -> None:
        x = descriptor(str(FIXTURES_DIR / "nacl.cif"))
        assert x.ndim == 1
        assert x.shape[0] == RinseParams().descriptor_length

    def test_descriptor_accepts_res_path(self) -> None:
        x = descriptor(FIXTURES_DIR / "nacl.res")
        assert x.ndim == 1
        assert x.shape[0] == RinseParams().descriptor_length

    def test_descriptor_accepts_res_string(self) -> None:
        x = descriptor(str(FIXTURES_DIR / "nacl.res"))
        assert x.ndim == 1
        assert x.shape[0] == RinseParams().descriptor_length


class TestLoaders:
    def test_load_res_has_atoms(self) -> None:
        xrs = load_res(FIXTURES_DIR / "nacl.res")
        assert xrs.scatterers().size() > 0

    def test_load_res_defaults_missing_occupancy_and_uiso(self, tmp_path: Path) -> None:
        res_path = tmp_path / "missing_defaults.res"
        res_path.write_text(
            "\n".join(
                [
                    "TITL missing atom defaults",
                    "CELL 0.71073 5 5 5 90 90 90",
                    "LATT 1",
                    "SFAC C",
                    "UNIT 3",
                    "C1 1 0.0 0.0 0.0",
                    "C2 1 0.2 0.2 0.2 0.5",
                    "C3 1 0.4 0.4 0.4 0.75 0.03",
                    "END",
                ]
            )
        )

        scatterers = load_res(res_path).scatterers()

        assert scatterers.size() == 3
        assert scatterers[0].occupancy == pytest.approx(1.0)
        assert scatterers[0].u_iso == pytest.approx(0.1)
        assert scatterers[1].occupancy == pytest.approx(0.5)
        assert scatterers[1].u_iso == pytest.approx(0.1)
        assert scatterers[2].occupancy == pytest.approx(0.75)
        assert scatterers[2].u_iso == pytest.approx(0.03)

    def test_load_res_strips_question_marks_from_atom_labels(self, tmp_path: Path) -> None:
        res_path = tmp_path / "question_mark_atom_label.res"
        res_path.write_text(
            "\n".join(
                [
                    "TITL question mark atom label",
                    "CELL 0.71073 5 5 5 90 90 90",
                    "LATT 1",
                    "SFAC C",
                    "UNIT 1",
                    "C1? 1 0.0 0.0 0.0 1.0 0.05",
                    "END",
                ]
            )
        )

        scatterers = load_res(res_path).scatterers()

        assert scatterers.size() == 1
        assert scatterers[0].label == "C1"


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------


class TestReproducibility:
    def test_same_result_twice(self, ylid: object, params: RinseParams) -> None:
        x1 = descriptor(ylid, params=params)
        x2 = descriptor(ylid, params=params)
        np.testing.assert_array_equal(x1, x2)

    def test_path_vs_xrs_same_result(self, nacl: object) -> None:
        x_xrs = descriptor(nacl)
        x_path = descriptor(FIXTURES_DIR / "nacl.cif")
        np.testing.assert_array_equal(x_xrs, x_path)


# ---------------------------------------------------------------------------
# Non-negativity (power spectrum is always ≥ 0)
# ---------------------------------------------------------------------------


class TestNonNegativity:
    @pytest.mark.parametrize("atoms_fixture", ["nacl", "silicon", "ylid"])
    def test_non_negative(self, request: pytest.FixtureRequest, atoms_fixture: str) -> None:
        atoms = request.getfixturevalue(atoms_fixture)
        x = descriptor(atoms)
        assert np.all(x >= -1e-12), f"Negative descriptor values found: min={x.min()}"


# ---------------------------------------------------------------------------
# Structure factor module smoke tests
# ---------------------------------------------------------------------------


class TestStructureFactors:
    def test_debug_reports_generated_resolution(
        self, silicon: object, capsys: pytest.CaptureFixture[str]
    ) -> None:
        refls = compute_structure_factors(
            silicon,
            sin_theta_over_lambda_max=0.5,
            debug=True,
        )

        debug_output = capsys.readouterr().err
        q_max = float(refls.q_magnitudes.max())
        assert f"q_max={q_max:.6f} Å⁻¹" in debug_output
        assert f"d_min={1.0 / q_max:.6f} Å" in debug_output

    def test_default_intensity_handling_is_none(self, ylid: object) -> None:
        assert RinseParams().monopole_normalisation is True
        # sin_theta_over_lambda_max = 0.5 * qmax_factor * q_max, q_max = radial_scale * n_max**(1/3)
        assert RinseParams().sin_theta_over_lambda_max == pytest.approx(0.18 * 16 ** (1 / 3))
        assert RinseParams().set_fixed_uiso is None

        refls_default = compute_structure_factors(
            ylid,
            sin_theta_over_lambda_max=0.6,
        )
        refls_explicit = compute_structure_factors(
            ylid,
            sin_theta_over_lambda_max=0.6,
            structure_factor_type="F2",
        )
        np.testing.assert_allclose(refls_default.intensities, refls_explicit.intensities)

    def test_reflection_count_positive(self, nacl: object) -> None:
        refls = compute_structure_factors(nacl, sin_theta_over_lambda_max=1.0)
        assert len(refls) > 0

    def test_q_magnitudes_within_cutoff(self, silicon: object) -> None:
        cutoff = 1.5
        refls = compute_structure_factors(silicon, sin_theta_over_lambda_max=cutoff)
        assert np.all(refls.q_magnitudes <= 2 * cutoff + 1e-6)

    def test_intensities_non_negative(self, ylid: object) -> None:
        refls = compute_structure_factors(ylid, structure_factor_type="F2")
        assert np.all(refls.intensities >= 0.0)

    @pytest.mark.parametrize("ff_type", ["xray", "electron", "neutron", "unit"])
    def test_form_factor_types(self, nacl: object, ff_type: str) -> None:
        refls = compute_structure_factors(
            nacl,
            sin_theta_over_lambda_max=1.0,
            form_factor_type=ff_type,
        )
        assert len(refls) > 0

    def test_unit_form_factor_is_constant_and_preserves_occupancy(self, tmp_path: Path) -> None:
        cif_path = tmp_path / "unit_form_factor.cif"
        cif_path.write_text(
            """data_unit
_symmetry_space_group_name_H-M 'P 1'
_cell_length_a 5.0
_cell_length_b 5.0
_cell_length_c 5.0
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
    _atom_site_label
    _atom_site_type_symbol
    _atom_site_fract_x
    _atom_site_fract_y
    _atom_site_fract_z
    _atom_site_occupancy
    _atom_site_U_iso_or_equiv
    C1 C 0.0 0.0 0.0 0.5 0.05
"""
        )
        xrs = load_cif(cif_path)

        unit = compute_structure_factors(
            xrs,
            sin_theta_over_lambda_max=0.5,
            form_factor_type="unit",
            set_fixed_uiso=0.0,
        )
        damped = compute_structure_factors(
            xrs,
            sin_theta_over_lambda_max=0.5,
            form_factor_type="unit",
            set_fixed_uiso=0.1,
        )

        np.testing.assert_allclose(unit.intensities, 0.25)
        assert np.all(damped.intensities < unit.intensities)

    @pytest.mark.parametrize("sf_type", ["F2", "F"])
    def test_structure_factor_types(self, silicon: object, sf_type: str) -> None:
        refls = compute_structure_factors(
            silicon,
            sin_theta_over_lambda_max=1.0,
            structure_factor_type=sf_type,
        )
        assert refls.intensities.shape == (len(refls),)


# ---------------------------------------------------------------------------
# CIF occupancy / ADP handling
# ---------------------------------------------------------------------------


class TestCifOccupancyAndAdp:
    def test_fractional_occupancy_affects_intensities(self, tmp_path: Path) -> None:
        cif_occ_1 = """data_occ1
_symmetry_space_group_name_H-M 'P 1'
_cell_length_a 5.0
_cell_length_b 5.0
_cell_length_c 5.0
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
    _atom_site_label
    _atom_site_type_symbol
    _atom_site_fract_x
    _atom_site_fract_y
    _atom_site_fract_z
    _atom_site_occupancy
    Si1 Si 0.0 0.0 0.0 1.0
"""
        cif_occ_half = cif_occ_1.replace(
            "  Si1 Si 0.0 0.0 0.0 1.0",
            "  Si1 Si 0.0 0.0 0.0 0.5",
        )

        p1 = tmp_path / "occ1.cif"
        p2 = tmp_path / "occ05.cif"
        p1.write_text(cif_occ_1)
        p2.write_text(cif_occ_half)

        xrs1 = load_cif(str(p1))
        xrs05 = load_cif(str(p2))

        r1 = compute_structure_factors(
            xrs1,
            sin_theta_over_lambda_max=0.5,
            form_factor_type="xray",
            set_fixed_uiso=0.05,
        )
        r05 = compute_structure_factors(
            xrs05,
            sin_theta_over_lambda_max=0.5,
            form_factor_type="xray",
            set_fixed_uiso=0.05,
        )

        # For a single atom at the origin, occupancy scales amplitudes linearly,
        # hence intensities scale quadratically.
        np.testing.assert_allclose(
            r05.intensities,
            0.25 * r1.intensities,
            rtol=1e-6,
            atol=1e-10,
        )

    def test_anisotropic_displacement_parsed_from_cif(self, tmp_path: Path) -> None:
        cif_aniso = """data_aniso
_symmetry_space_group_name_H-M 'P 1'
_cell_length_a 5.0
_cell_length_b 6.0
_cell_length_c 7.0
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
    _atom_site_label
    _atom_site_type_symbol
    _atom_site_fract_x
    _atom_site_fract_y
    _atom_site_fract_z
    _atom_site_occupancy
    Si1 Si 0.1 0.2 0.3 1.0
loop_
    _atom_site_aniso_label
    _atom_site_aniso_U_11
    _atom_site_aniso_U_22
    _atom_site_aniso_U_33
    _atom_site_aniso_U_12
    _atom_site_aniso_U_13
    _atom_site_aniso_U_23
    Si1 0.010 0.020 0.030 0.001 0.002 0.003
"""
        path = tmp_path / "aniso.cif"
        path.write_text(cif_aniso)

        xrs = load_cif(str(path))
        # At least one scatterer should have anisotropic displacement parameters set
        sc = xrs.scatterers()[0]
        assert sc.flags.use_u_aniso(), "Expected anisotropic ADPs to be parsed from CIF"

        # Ensure structure-factor computation succeeds with parsed ADP metadata.
        refls = compute_structure_factors(
            xrs,
            sin_theta_over_lambda_max=0.5,
            form_factor_type="xray",
        )
        assert len(refls) > 0

        refls_explicit = compute_structure_factors(
            xrs,
            sin_theta_over_lambda_max=0.5,
            form_factor_type="xray",
            set_fixed_uiso=None,
        )
        np.testing.assert_allclose(refls.intensities, refls_explicit.intensities)

        refls_fixed_u = compute_structure_factors(
            xrs,
            sin_theta_over_lambda_max=0.5,
            form_factor_type="xray",
            set_fixed_uiso=0.05,
        )
        refls_reported_u = compute_structure_factors(
            xrs,
            sin_theta_over_lambda_max=0.5,
            form_factor_type="xray",
            set_fixed_uiso=None,
        )
        assert not np.allclose(refls_fixed_u.intensities, refls_reported_u.intensities)


# ---------------------------------------------------------------------------
# Additional invariance / sensitivity tests
# ---------------------------------------------------------------------------


class TestAdditionalInvariances:
    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        a_flat = a.ravel()
        b_flat = b.ravel()
        denom = float(np.linalg.norm(a_flat) * np.linalg.norm(b_flat))
        return float(np.dot(a_flat, b_flat) / (denom + 1e-20))

    def test_reflection_permutation_invariance(self, silicon: object) -> None:
        params = RinseParams(
            n_max=8,
            l_max=8,
            radial_scale=1.0,
            flatten=False,
        )
        reflections = compute_structure_factors(
            silicon,
            sin_theta_over_lambda_max=params.sin_theta_over_lambda_max,
            form_factor_type="xray",
            structure_factor_type="F2",
        )

        rng = np.random.default_rng(123)
        perm = rng.permutation(len(reflections))
        reflections_perm = ReflectionList(
            hkl=reflections.hkl[perm],
            q_vectors=reflections.q_vectors[perm],
            q_magnitudes=reflections.q_magnitudes[perm],
            intensities=reflections.intensities[perm],
        )

        p_ref = compute_power_spectrum(reflections, params=params)
        p_perm = compute_power_spectrum(reflections_perm, params=params)
        np.testing.assert_allclose(p_ref, p_perm, rtol=1e-12, atol=1e-12)

    def test_intensity_scaling_invariant(self, ylid: object) -> None:
        params = RinseParams(
            n_max=8,
            l_max=8,
            radial_scale=1.0,
            flatten=False,
            log1p=False,
        )
        reflections = compute_structure_factors(
            ylid,
            sin_theta_over_lambda_max=params.sin_theta_over_lambda_max,
            form_factor_type="xray",
            structure_factor_type="F2",
        )

        scale = 3.0
        reflections_scaled = ReflectionList(
            hkl=reflections.hkl.copy(),
            q_vectors=reflections.q_vectors.copy(),
            q_magnitudes=reflections.q_magnitudes.copy(),
            intensities=reflections.intensities * scale,
        )

        p_ref = compute_power_spectrum(reflections, params=params)
        p_scaled = compute_power_spectrum(reflections_scaled, params=params)
        assert np.allclose(p_scaled, p_ref, rtol=1e-4, atol=1e-8)

    def test_atom_substitution_changes_descriptor(self, nacl: object, silicon: object) -> None:
        params = RinseParams(
            n_max=8,
            l_max=8,
            radial_scale=1.0,
            flatten=False,
        )
        # NaCl and Si are chemically distinct: their xray descriptors must differ.
        x_nacl = descriptor(nacl, params=params)
        x_si = descriptor(silicon, params=params)
        assert not np.allclose(x_nacl, x_si, rtol=1e-4, atol=1e-6)

    def test_setting_invariance_tetrazole(self) -> None:
        # TETRAZ01 and TETRAZ02 are the same crystal (tetrazole) described in
        # two different settings: TETRAZ01 is a ~3x super-cell of TETRAZ02. The
        # descriptor should be (nearly) invariant to this choice of setting.
        #
        # In the super-cell the systematically absent reflections appear
        # explicitly as near-zero |F|^2 rather than being omitted. Monopole
        # (l=0) normalisation divides out the per-shell resolution envelope,
        # and near-zero absences contribute nothing to that envelope, so the
        # descriptor stays comparable across settings.
        x1 = load_res(FIXTURES_DIR / "TETRAZ01.res")
        x2 = load_res(FIXTURES_DIR / "TETRAZ02.res")

        d1 = descriptor(x1)
        d2 = descriptor(x2)

        cosine = self._cosine_similarity(d1, d2)
        assert cosine > 0.99, f"setting invariance too low: cosine={cosine:.4f}"
