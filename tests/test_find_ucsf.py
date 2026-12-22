"""tocsy_pick.find_ucsf reads only Pheasant's own output (an old 2D plane at the top of an HNCO job folder was read as the 3D; autoPilot dropped the HNCO)."""
from pheasant_nmr.autoassign import tocsy_pick as TP


def test_pheasant_output_wins_over_old_top_level_file(tmp_path):
    job = tmp_path / "21"
    (job / "PheasantNMR").mkdir(parents=True)
    (job / "HNCO-41-20percent.ucsf").write_bytes(b"old 2D plane")          # sorts before PheasantNMR/...
    (job / "PheasantNMR" / "21-3D-PheasantNMR.ucsf").write_bytes(b"3D")
    assert TP.find_ucsf(str(job)) == str(job / "PheasantNMR" / "21-3D-PheasantNMR.ucsf")


def test_top_level_file_alone_is_not_a_processed_spectrum(tmp_path):
    job = tmp_path / "38"
    job.mkdir()
    (job / "HNCACB-2D-10_percent.ucsf").write_bytes(b"old 2D plane")
    assert TP.find_ucsf(str(job)) is None
