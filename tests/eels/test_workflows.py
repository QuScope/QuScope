"""Combined reports keep occupancy, visibility, controls and causes apart."""

import sys
from pathlib import Path

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from scipy.linalg import expm

from quscope.eels.experimental import (
    Broadening,
    DynamicsAudit,
    Provenance,
    ReuseAudit,
    ScanLog,
    SectorTrace,
    WitnessAudit,
    check_summary,
    line_bank,
    scan_outcome,
    thermal_change_report,
    visibility_report,
)
from quscope.eels.experimental import visibility as vis
from quscope.eels.experimental.residuals import ResponseResiduals

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def _records(failed=0):
    """One optical level, dark at the first momentum and bright at the second."""
    bank = vis.band_bank((0, 260), 128, [195], 24)
    h = 97.5 * np.array([[1.0, -1.0], [-1.0, 1.0]])
    rng = np.random.default_rng(724)
    trace = QuantumCircuit(2)
    trace.h(0)
    trace.cx(0, 1)
    probe = QuantumCircuit(1)
    probe.h(0)
    alternate = probe.copy()
    alternate.z(0)
    out = []
    for prep in (trace, probe, alternate):
        rows = []
        for t in bank.times:
            qc = vis.return_circuit(prep, expm(-1j * t * h), system=[0], measure=False)
            p = Statevector(qc).probabilities([prep.num_qubits])
            rows.append(rng.multinomial(32768, [*p * (1 - failed), failed]))
        out.append(np.array(rows))
    return out


def test_provenance_separates_response_kinds_and_points():
    p = Provenance(
        "nonnegative spectral measure", "1/a", "meV", "hbar/meV", support=(0, 260)
    )
    assert p.is_spectral_measure
    assert not Provenance(
        "signed local-kick response", "1/a", "eV", "fs"
    ).is_spectral_measure
    with pytest.raises(ValueError, match="response"):
        Provenance("spectrum", "1/a", "eV", "fs")
    with pytest.raises(ValueError, match="measured or inferred"):
        Provenance(
            "nonnegative spectral measure",
            "1/a",
            "eV",
            "fs",
            measured=(0, 1),
            inferred=(1,),
        )
    with pytest.raises(ValueError, match="support"):
        Provenance("nonnegative spectral measure", "1/a", "eV", "fs", support=(2, 1))


def test_hidden_band_needs_a_complete_trace_for_any_absence_claim():
    trace, probe, alternate = _records()
    args = ((0, 260), [195], 24, [probe, alternate])
    full = visibility_report(*args, trace=SectorTrace(trace, 2, complete=True))
    assert full.visibility == ("momentum hidden",)
    assert full.absence == (False,) and full.levels == ((1, 1),)
    assert full.occupancy.shape == (1, 2) and full.probes.shape == (2, 1, 2)
    assert full.heralds.tolist() == [[0, 129 * 32768]] * 3

    # The same probes alone, a dark pair of probes, and doubtful traces.
    # Hidden at one momentum and seen at another needs no trace.
    assert visibility_report(*args).visibility == ("momentum hidden",)
    dark = ((0, 260), [195], 24, [probe, probe])
    alone = visibility_report(*dark)
    assert alone.visibility == ("unresolved",) and alone.absence == (False,)
    assert alone.occupancy is None and "no absence claim" in alone.trace_note
    assert visibility_report(
        *dark, trace=SectorTrace(trace, 2, complete=True)
    ).visibility == ("occupied, probes dark",)
    for doubtful in (
        SectorTrace(trace, 2, complete=False),
        SectorTrace(trace, 2, complete=True, origin="summed loss spectrum"),
    ):
        report = visibility_report(*dark, trace=doubtful)
        assert report.occupancy is None and report.absence == (False,)
        assert report.visibility == ("unresolved",)
        assert "no absence claim" in report.trace_note

    # An empty band is claimed only from a usable trace with a tight bound.
    empty = ((0, 260), [60], 24, [probe, probe])
    assert visibility_report(*empty).absence == (False,)
    assert visibility_report(
        *empty, trace=SectorTrace(trace, 2, complete=True)
    ).absence == (True,)
    with pytest.raises(ValueError, match="origin"):
        SectorTrace(trace, 2, complete=True, origin="guess")
    kick = Provenance("signed local-kick response", "1/a", "meV", "hbar/meV")
    with pytest.raises(ValueError, match="spectral measure"):
        visibility_report(*args, provenance=kick)


def test_failed_heralds_stay_in_the_totals():
    trace, probe, alternate = _records(failed=0.25)
    report = visibility_report(
        (0, 260),
        [195],
        24,
        [probe, alternate],
        trace=SectorTrace(trace, 2, complete=True),
    )
    failed, total = report.heralds.T
    assert np.all(total == 129 * 32768)
    assert np.allclose(failed / total, 0.25, atol=0.005)
    # Lost trials lower the absolute weight instead of being renormalized away.
    assert report.probes[1, 0, 1] < 0.80


def test_resolution_marks_computational_broadening():
    e = np.linspace(0.1, 0.9, 41)
    fine = line_bank([0, 1], 100, e, 0.045, 0.075)
    coarse = line_bank([0, 1], 100, e, 0.40, 0.075)
    mu = np.cos(np.outer(fine.times, [0.37, 0.63])).mean(axis=1)
    n = 1_000_000
    p = np.rint(n * (1 + mu) / 2).astype(int)
    counts = np.c_[p, n - p, np.zeros_like(p)]
    args = ([0, 1], [0.37, 0.63], 0.08, [counts])
    same = visibility_report(*args, broadening=Broadening(fine, coarse, 4))
    assert same.resolution.decision == "resolution hidden"
    assert same.resolution.broadening == "computational"
    assert same.visibility == ("visible", "visible")
    again = visibility_report(
        *args, broadening=Broadening(fine, coarse, 4, coarse_counts=counts)
    )
    assert again.resolution.broadening == "second acquisition"
    assert again.resolution.decision == "resolution hidden"


def test_scan_log_replays_and_refuses_a_different_path(tmp_path):
    rng = np.random.default_rng(3)
    log = ScanLog(lambda block, sources: rng.normal(size=(len(sources), 4)))
    first = log(0, np.array([2, 0]))
    second = log(1, np.array([1]))
    log.save(tmp_path / "scan.npz")
    for replay in (log.replay(), ScanLog.load(tmp_path / "scan.npz")):
        np.testing.assert_array_equal(replay(0, np.array([2, 0])), first)
        assert not replay.exhausted
        np.testing.assert_array_equal(replay(1, [1]), second)
        assert replay.exhausted
        with pytest.raises(ValueError, match="more data"):
            replay(2, [0])
    with pytest.raises(ValueError, match="diverged from the recording at call 0"):
        log.replay()(0, np.array([0, 2]))
    with pytest.raises(ValueError, match="diverged"):
        log.replay()(0)


def test_checks_and_scan_outcomes_keep_three_causes_apart():
    def dynamics(outcome, selected=None):
        return DynamicsAudit(outcome, selected, (), 0.01, 0.01)

    assert check_summary(dynamics("control_failure")).status == "control failed"
    assert check_summary(dynamics("change_supported", "shift")).status == "supported"
    for outcome in (
        "change_candidate",
        "shared_error",
        "encoding_conflict",
        "inconclusive",
    ):
        assert check_summary(dynamics(outcome)).status == "unresolved"
    isolated = WitnessAudit(("shift",), ("none",), (), (), "isolated")
    assert check_summary(isolated) == check_summary(ResponseResiduals(isolated, (), ()))
    assert check_summary(isolated).selected == "shift"
    assert (
        check_summary(ResponseResiduals(isolated, (), ("shift",))).status
        == "unresolved"
    )
    with pytest.raises(ValueError):
        check_summary(object())

    passed = ReuseAudit(np.array([0.4, 0.2]), np.array([0.1, 0.1]))
    rejected = ReuseAudit(np.array([0.4, 1.7]), np.array([0.1, 1.2]))
    good, bad = dynamics("baseline_compatible"), dynamics("control_failure")
    assert scan_outcome(passed, good).cause == "unresolved"
    assert scan_outcome(rejected).cause == "unresolved"
    assert scan_outcome(rejected, good, True).cause == "shift fit rejected"
    assert scan_outcome(rejected, good, bad).cause == "hardware control failed"
    assert scan_outcome(passed, False).cause == "hardware control failed"
    out = scan_outcome(rejected, good)
    assert out.rejected and out.verdicts == ("unresolved", "beyond_shift")
    with pytest.raises(ValueError):
        scan_outcome(good)


def test_thermal_change_report_statuses():
    n = 10000
    changed = [[5000, 1000], [3000, 1000]]
    flat = [[5000, 1000], [5010, 1004]]
    base = {"window": (0.45, 4.45), "normalization": "unit weight per temperature"}
    assert thermal_change_report(flat, n, **base).status == "no resolved change"
    alone = thermal_change_report(changed, n, **base)
    assert alone.status == "change resolved, controls incomplete"
    assert alone.window == (0.45, 4.45) and alone.displacement is None
    assert (
        thermal_change_report(changed, n, same_temperature=changed, **base).status
        == "control failed"
    )
    # Histogram control: a rigid shift inside the padding, then a new line.
    rng = np.random.default_rng(443)
    warm = rng.uniform(size=18)
    angles = np.outer(np.arange(12), [0.28, 0.74])
    kinds = {
        "same_temperature": flat,
        "angles": angles,
        "margin": 3,
        "cell": 0.1,
        **base,
    }
    rigid = thermal_change_report(
        changed, n, histograms=((warm, warm), (warm, warm)), **kinds
    )
    assert rigid.status == "change resolved, displacement not excluded"
    assert rigid.displacement == pytest.approx((-0.3, 0.3)) and max(rigid.gap) < 1e-8
    line = np.r_[np.zeros(3), np.eye(12)[1], np.zeros(3)] + 1e-3
    new = thermal_change_report(
        changed, n, histograms=((warm, line), (warm, line)), **kinds
    )
    assert new.status == "change beyond a displacement in range" and max(new.gap) > 0.1
    loose = thermal_change_report(
        changed, n, histograms=((warm, line), (warm, line)), gap_radius=1.0, **kinds
    )
    assert loose.status == "change resolved, displacement not excluded"
    for bad in ({"window": (2, 1)}, {"normalization": ""}):
        with pytest.raises(ValueError):
            thermal_change_report(changed, n, **{**base, **bad})
    with pytest.raises(ValueError, match="angles"):
        thermal_change_report(
            changed, n, histograms=((warm, line), (warm, line)), **base
        )


def test_directional_and_scan_examples(monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    for name in (
        "eels_directional",
        "eels_hall_surface",
        "eels_scan_replay",
        "eels_kagome",
    ):
        sys.modules.pop(name, None)
    import eels_directional
    import eels_hall_surface
    import eels_kagome
    import eels_scan_replay

    squares, rings = eels_directional.main(["--shots", "20000"])
    plus, minus, zero = (squares[f] for f in (np.pi / 2, -np.pi / 2, 0.0))
    assert plus[0] == pytest.approx(-0.4222334611) and minus[0] == pytest.approx(
        -plus[0]
    )
    assert (plus[1].sign, minus[1].sign, zero[1].sign) == (-1, 1, 0)
    odd = [rings[f][0][0] for f in (np.pi / 2, -np.pi / 2)]
    assert odd[0] == pytest.approx(-0.126, abs=0.02) and odd[1] == pytest.approx(
        0.126, abs=0.02
    )
    assert abs(rings[np.pi / 2][1]).max() < 0.02

    signs = eels_hall_surface.main([])
    measured, direct = signs["M along +z"]
    assert np.all(measured == direct) and np.all(direct == -signs["M along -z"][1])

    outcomes, same, risk = eels_scan_replay.main([])
    assert same and risk.choose(2) == "reuse"
    assert outcomes["unchanged model", True].cause == "unresolved"
    assert outcomes["coupling changed at one check", True].cause == "shift fit rejected"
    assert (
        outcomes["coupling changed at one check", False].cause
        == "hardware control failed"
    )

    results, (expected, estimate, radius), hall = eels_kagome.main(
        ["--samples", "21", "--budget", "2000000"]
    )
    flux = eels_kagome.FLUX
    np.testing.assert_allclose(
        results[flux][0].difference, -results[-flux][0].difference, atol=1e-9
    )
    assert expected == pytest.approx(results[flux][0].difference[1, 0], abs=1e-9)
    assert abs(estimate - expected) <= radius
    assert np.all(hall[flux] == -hall[-flux])
    out = capsys.readouterr().out
    assert "Hamiltonian-generated dynamics" in out and "Optical-input prediction" in out
