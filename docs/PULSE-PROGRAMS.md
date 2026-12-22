# Bruker pulse programs and the experiments they stand for

How Pheasant NMR names an experiment (`pheasant_nmr/exptype.py`), what the pulse programs of this laboratory say about themselves, and where to read more.

## The rule

1. **The name the program gives itself comes first.** TopSpin keeps a copy of the pulse program in every experiment (`pulseprogram`, `lists/pp/<name>`, `pulseprogram.precomp`). Its comment block at the top reads `;<program name>`, `;avance-version (date)`, **`;<experiment>`** (for example `;(H)N(CA)NNH`, `;HCCH-TOCSY`, `;HN(CA)CO`), `;3D sequence with ...`, ... `;$CLASS=HighRes`, `;$DIM=3D`. The experiment line is the **first line after the program name** (a line that is the name of the original program, as in a copy, is skipped); it is taken as the name when it is short (at most 32 characters) and is not a sentence, a description (`phase sensitive`, `using ...`, `via double inept transfer`), the name of another program or a date; otherwise the file name decides. The later lines are never used. A relaxation or hetNOE series (T1, T2, hetNOE) keeps Pheasant NMR's name, because its header only says HSQC.
2. **No usable name: the file name.** A table of the usual Bruker program names (matched on the start of the name, the longer experiment names first: `hncannh` before `hnca`; a copy such as `.kpw` or `.2` is the same program).
3. The nucleus of the second dimension of a 2D (15N, 13C) is added from the data (`2D 15N HSQC`), the dimension is `$DIM` of the header or the acquired dimensions, and `NUS`, `plane`, `partial`, `empty` say what `ser` holds.
4. **Constant time (`ct`)**: the header of `hsqcctetgpsp` only says `HSQC`; the file-name table knows `hsqcct`, so `CT-` is put in front (`2D 13C CT-HSQC`).
5. **SOFAST and BEST versions** often carry no note in the header: a SOFAST-HMQC program has `sf` in its file name (`sfhmqcf3gpph`, `dh_sfhmqcf2`), a BEST program starts with `b_` (`b_hsqcetf3gpsi`). Pheasant NMR adds `SOFAST` or `BEST` (`2D 13C SOFAST HMQC`) unless the header says it already (`(best)-HSQC`, `SOFAST HMQC`).
6. **The nuclei that evolve (TOCSY / CONH families, 2026-11-17).** The program name does not say which nuclei carry a frequency label, so these experiments get the final name from the sampled indirect dimensions (a dimension counts when more than one point is planned and, for NUS, its `nuslist` column is not all 0). A nucleus that only starts or relays the magnetisation is in parentheses:

| Family (program) | Evolving nuclei | Name |
|---|---|---|
| HCCH-TOCSY (`hcchdigp3d`, ...) | 1H and 13C | `HCCH-TOCSY` |
| | 13C only, or two 13C | `(H)CCH-TOCSY` (also written CCH-TOCSY) |
| HCCCONH (`hccconhgp3d2`, ...) | 15N and 13C | `(H)CCCONH` (also CCCONH) |
| | 15N and 1H | `H(CC)CONH` |

   In the table below such a program shows the family name of the file-name table (`HCCH-TOCSY`, `HCCCONH`); the final name needs the data, so it can differ per job. Example, ICV68 (850 MHz): an experiment with (1H, 13C, 1H) `HCCH-TOCSY`, one with (13C only) `(H)CCH-TOCSY`, one with (15N, 13C) `(H)CCCONH`, one with (15N, 1H) `H(CC)CONH`.

## Suffixes of Bruker program names

Bruker names are the experiment followed by technical suffixes; they never decide the experiment. As far as they are known to the author (the official list is the file `Pulprog.info` of a TopSpin installation, which is not on this machine; marked * = not confirmed from a source):

| Suffix | Meaning |
|---|---|
| `gp` | pulsed field gradients |
| `wg` | WATERGATE water suppression |
| `et` | echo-antiecho (gradient coherence selection)* |
| `si` | sensitivity improved* |
| `f3`, `f2` | on the F3 / F2 channel (for example flip-back of the water)* |
| `ph`, `pp` | phase-sensitive*, presaturation* |
| `sp` | shaped pulses / selective* |
| `3d`, `4d` | dimension |
| `.2`, `.kpw`, `.mt1` ... | a copy or a version of the program made by someone |
| `b_` at the start | BEST (band-selective excitation short transient)* |
| `sf` in the name | SOFAST* |
| `wd`, `se` | not known; ignored |

## Programs found in the data of this laboratory

Read from `/path/to/lab-data` on 2026-11-02: 103 different programs (every job with an `acqus`); *header name* = the experiment line of the program as written in the experiment, *Pheasant NMR shows* = the label of the job list without the NUS / plane markers. A dash = the header has no short name, the file-name table is used.

| Pulse program | Header name | `$DIM` | Pheasant NMR shows |
|---|---|---|---|
| `3D_Caro_SFHMQC-NOESY.cf3` | - | - | 3D 13C SOFAST HMQC |
| `b_hsqcetf3gpsi` | (best)-HSQC | 2 | 2D 15N (best)-HSQC |
| `brct3dJ.abx` | - | - | brct3dJ.abx |
| `c13trosyhsqc.mt` | - | 2 | 2D 13C TROSY |
| `c_caco` | CaCO | 2 | 2D CaCO |
| `c_con_mq` | CON | 2 | 2D CON |
| `c_con_sq` | CON | 2 | 2D CON |
| `c_cosy` | CC COSY | 2 | 2D CC COSY |
| `cbcaconh.hu` | - | - | 3D CBCA(CO)NH |
| `cbcaconhgpwg3d` | CBCACONH | 3 | 3D CBCACONH |
| `clhmbcetgpl3nd.cf` | clean HMBC | 2 | 2D 13C clean HMBC |
| `cosydcgpqf` | - | 2 | 2D COSY |
| `cosydfgpph19` | phase sensitive | 2 | 2D phase sensitive |
| `cosygpmfqf` | - | 2 | 2D COSY |
| `cosygpppqf` | - | 2 | 2D COSY |
| `cosygpppqf45.cf` | - | 2 | 2D COSY |
| `cosyprst.jst` | - | - | 2D COSY |
| `deptsp135` | dept polarization transfer | 1 | 1D dept polarization transfer |
| `deptsp45` | dept polarization transfer | 1 | 1D dept polarization transfer |
| `deptsp90` | dept polarization transfer | 1 | 1D dept polarization transfer |
| `dh_sfhmqcf2` | SOFAST HMQC | 2 | 2D 13C SOFAST HMQC |
| `diffu-5m-1d-burp.ncf` | - | - | diffu-5m-1d-burp.ncf |
| `dipsi2phpr` | phase sensitive | 2 | 2D phase sensitive |
| `dipsihsqcf3gpsi3d` | TOCSY-HSQC | 3 | 3D TOCSY-HSQC |
| `ephogsygpno.2` | - | 1 | ephogsygpno.2 |
| `fhsqccxf3gpph` | fast-HSQC | 2 | 2D 15N fast-HSQC |
| `fhsqcf3gpph` | phase sensitive | 2 | 2D phase sensitive |
| `hbhaconhgpwg3d` | HBHACONH | 3 | 3D HBHACONH |
| `hccconhgp3d2` | HCCCONH | 3 | 3D HCCCONH |
| `hccconhgp3d3` | HCCCONH | 3 | 3D HCCCONH |
| `hccconhgpwg3d3` | HCCCONH | 3 | 3D HCCCONH |
| `hcchcogp3d` | HCCH-COSY | 3 | 3D HCCH-COSY |
| `hcchdigp3d` | HCCH-TOCSY | 3 | 3D HCCH-TOCSY |
| `hcchdigp3d2` | HCCH-TOCSY | 3 | 3D HCCH-TOCSY |
| `hmbcetgpl3nd` | HMBC | 2 | 2D 13C HMBC |
| `hmqcetgpsi.2` | HMQC | 2 | 2D 13C HMQC |
| `hmqcgpqf` | HMQC | 2 | 2D 13C HMQC |
| `hncacbgp3d` | HNCACB | 3 | 3D HNCACB |
| `hncacbgpwg3d` | HNCACB | 3 | 3D HNCACB |
| `hncacogpwg3d` | HN(CA)CO | 3 | 3D HN(CA)CO |
| `hncagpwg3d` | HNCA | 3 | 3D HNCA |
| `hncannhgpwg3d` | (H)N(CA)NNH | 3 | 3D (H)N(CA)NNH |
| `hncannhgpwg3d.kpw` | (H)N(CA)NNH | 3 | 3D (H)N(CA)NNH |
| `hncg_aro.hu` | - | - | hncg_aro.hu |
| `hncocagpwg3d` | HN(CO)CA | 3 | 3D HN(CO)CA |
| `hncogphb3d` | HNCO - hydrogen bond | 3 | 3D HNCO - hydrogen bond |
| `hncogphb3d2` | HNCO - hydrogen bond | 3 | 3D HNCO - hydrogen bond |
| `hncogpwg3d` | HNCO | 3 | 3D HNCO |
| `hnnhdigp3d` | (H)NNH-TOCSY | 3 | 3D (H)NNH-TOCSY |
| `hsqcctetgpsp` | HSQC | 2 | 2D 13C CT-HSQC |
| `hsqcdecfb.ber` | [15N,1H]-HSQC | - | 2D 1H [15N,1H]-HSQC |
| `hsqcetf3gpsi` | HSQC | 2 | 2D 15N HSQC |
| `hsqcetfpf3gpsi` | HSQC | 2 | 2D 15N HSQC |
| `hsqcetfpgpsi2.rgb` | HSQC | 2 | 2D 13C HSQC |
| `hsqcetfpgpsi2_sel_SIST-CP.lwa` | HSQC | 2 | 2D 13C HSQC |
| `hsqcetfpgpsi2_sel_SIST-CPv3.lwa` | HSQC | 2 | 2D 13C HSQC |
| `hsqcetgpsi` | HSQC | 2 | 2D 13C HSQC |
| `hsqcf3gpiaphsiwg` | HSQC - DSSE (IPAP) | 2 | 2D 15N HSQC - DSSE (IPAP) |
| `hsqcfpf3gpphwg` | HSQC | 2 | 2D 15N HSQC |
| `hsqcnoef3gpsi` | - | 2 | 2D 15N hetNOE |
| `hsqcnoesyhsqcnngp4d` | (N15)HSQC-NOESY-(N15)HSQC | 4 | 4D (N15)HSQC-NOESY-(N15)HSQC |
| `hsqct1etf3gpsi` | - | 2 | 2D 15N HSQC T1 |
| `hsqct1etf3gpsi3d` | - | - | 2D 15N HSQC T1 |
| `hsqct1etf3gptcwg3d` | phase sensitive | 3 | 2D phase sensitive |
| `hsqct2etf3gpsi` | - | 2 | 2D 15N HSQC T2 |
| `hsqct2etf3gpsi3d` | - | 3 | 2D 15N HSQC T2 |
| `hsqct2etf3gptcwg3d` | phase sensitive | 3 | 2D phase sensitive |
| `ledbpgppr2s` | echo and LED | 2 | DOSY, 32 gradients |
| `noesygpphpr` | phase sensitive | 2 | 2D phase sensitive |
| `noesygppr1d` | and spoil gradient | 1 | 1D and spoil gradient |
| `noesyhsqcetgp3d` | NOESY-HSQC | 3 | 3D NOESY-HSQC |
| `noesyhsqcetgpsi3d` | NOESY-HSQC | 3 | 3D NOESY-HSQC |
| `noesyhsqcf3gpsi3d` | NOESY-HSQC | 3 | 3D NOESY-HSQC |
| `noesyhsqcfpf3gpsi3d` | NOESY-HSQC | 3 | 3D NOESY-HSQC |
| `noesypr1d` | - | 1 | 1D NOESY presat |
| `pulsecal` | requires analog mode | 1 | 1D requires analog mode |
| `roesyphpr` | phase sensitive | 2 | 2D phase sensitive |
| `roesyphpr.2` | phase sensitive | 2 | 2D phase sensitive |
| `sfChmqc_noesy_sfChmqc.mt1` | BB SOFAST HMQC2 | 3 | 3D BB SOFAST HMQC2 |
| `sfhmqcf3gpph` | SOFAST HMQC | 2 | 2D 15N SOFAST HMQC |
| `sfhmqcf3gpphiasi` | SOFAST HMQC | 2 | 2D 15N SOFAST HMQC |
| `stddiffesgp.3` | - | 2 | stddiffesgp.3 |
| `stebpgp1s1d` | - | 1 | 1D DOSY |
| `t1n15.sg` | - | - | t1n15.sg |
| `t1rho_esgp2d` | - | - | t1rho_esgp2d |
| `trhncaetgp2h3d.mt1` | TROSY-HNCA | 3 | 3D TROSY-HNCA |
| `trhncocacbgp2h3d` | TROSY-HNCOCACB | 3 | 3D TROSY-HNCOCACB |
| `trosyargpphwg` | phase sensitive | 2 | 2D phase sensitive |
| `trosyetf3gpsi` | - | 2 | 2D 15N TROSY |
| `trosyf3gpph19` | phase sensitive | 2 | 2D phase sensitive |
| `trosyf3gpphsi19.2` | - | 2 | 2D 15N TROSY |
| `trt1etf3gpsitc3d.3` | - | 3 | trt1etf3gpsitc3d.3 |
| `zg` | - | 1 | 1D 1H |
| `zg.jfy` | - | 1 | 1D 1H |
| `zg30` | - | 1 | 1D 1H |
| `zgesgp` | - | 1 | 1D 1H |
| `zgfhigqn.2` | - | 1 | 1D 19F |
| `zggppr` | and spoil gradient | 1 | 1D and spoil gradient |
| `zggpw5` | - | 1 | 1D 1H |
| `zggpwg` | - | 1 | 1D 1H |
| `zgig30` | - | 1 | 1D 15N |
| `zgpg30` | - | 1 | 1D 31P |
| `zgpr` | - | 1 | 1D 1H |

## Where to read more

* NMRFAM, [Bruker pulse program library](https://nmrfam.wisc.edu/pulse-programs-bruker/).
* BMRB time-domain data come with their pulse programs, for example [HNCACB](https://bmrb.io/ftp/pub/bmrb/timedomain/bmr27271/BMRB_BCoRAF9Schmidt/HNCACB/pulseprogram) and [HNCO](https://bmrb.io/ftp/pub/bmrb/timedomain/bmr27271/BMRB_BCoRAF9Schmidt/HNCO/pulseprogram): the same header.
* Harvard, [coding and using pulse programs (hmsIST)](https://gwagner.med.harvard.edu/intranet/hmsIST/pulseprog.html).
* Moskau (2008), [Pulse programming](https://newreef.csb.vanderbilt.edu/nmr/restricted/Documents/2008_Moskau/Pulse_programming.pdf) (the naming of programs; not readable by the program that wrote this file).
* Weizmann, [Common Bruker commands and nomenclature](https://weizmann.ac.il/ChemicalResearchSupport/units/nmr/manuals/common-bruker-commands-and-nomenclature) (not read).
