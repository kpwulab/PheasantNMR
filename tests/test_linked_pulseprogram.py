"""the pulse program of a job of a combined project (its files are links into the data folder) is read; a link that leaves the experiment's real folder is not followed"""
import os

from pheasant_nmr import expinfo

ACQ = "##$PULPROG= <hsqct2etf3gptcwg3d>\n##$D= (0..63)\n0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 \n0.01568\n"
PP = ";d31 : length of single cpmg loop\n"


def test_links_into_the_data_folder_are_read(tmp_path):
    data, job = tmp_path / "data" / "20", tmp_path / "proj" / "A-20"
    data.mkdir(parents=True), job.mkdir(parents=True)
    (data / "acqus").write_text(ACQ)
    (data / "pulseprogram.precomp").write_text(PP)
    for n in ("acqus", "pulseprogram.precomp"):
        os.symlink(data / n, job / n)
    src, lines = expinfo.pulse_program_text(str(job))
    assert src == "pulseprogram.precomp" and "cpmg" in lines[0]


def test_a_link_elsewhere_is_not_followed(tmp_path):
    data, job, other = tmp_path / "data" / "20", tmp_path / "proj" / "A-20", tmp_path / "secret"
    data.mkdir(parents=True), job.mkdir(parents=True), other.mkdir()
    (data / "acqus").write_text(ACQ)
    (other / "pp").write_text(PP)
    os.symlink(data / "acqus", job / "acqus")
    os.symlink(other / "pp", job / "pulseprogram.precomp")
    assert expinfo.pulse_program_text(str(job)) == (None, [])
