# related_papers/ — Index

Each paper below was **verified against its official record**: Crossref DOI metadata (title, authors, venue, year), OpenAlex, and the arXiv API for preprints. Downloads came only from the publisher, arXiv, PubMed Central (official PMC open-data mirror), the CVF open-access site, NSF PAR, or a university repository. Nothing was taken from third-party re-uploads.
The PDFs are git-ignored (`*.pdf` in `.gitignore`) for copyright reasons; only this index is tracked.
The literature review and implementation facts are in [../docs/13_literature_review.md](../docs/13_literature_review.md).

Legend: ✅ downloaded · 🔒 paywalled (get it via the university library or IEEE Xplore) · 🛡️ open access, but the site blocks automated downloads (open the link in a browser)

## A. Foundations and classical rPPG (HR)
| # | Paper | Venue | DOI / ID | File |
|---|---|---|---|---|
| 01 | Verkruysse, Svaasand, Nelson — Remote plethysmographic imaging using ambient light | Optics Express 16(26), 2008 | 10.1364/OE.16.021434 | 🛡️ https://doi.org/10.1364/OE.16.021434 (also PMC2717852) |
| 02 | Poh, McDuff, Picard — Non-contact, automated cardiac pulse measurements using video imaging and blind source separation (ICA) | Optics Express 18(10), 2010 | 10.1364/OE.18.010762 | 🛡️ https://doi.org/10.1364/OE.18.010762 |
| 03 | Poh, McDuff, Picard — Advancements in noncontact, multiparameter physiological measurements using a webcam | IEEE TBME 58(1), 2011 | 10.1109/TBME.2010.2086456 | 🔒 |
| 04 | de Haan, Jeanne — Robust pulse rate from chrominance-based rPPG (**CHROM**) | IEEE TBME 60(10), 2013 | 10.1109/TBME.2013.2266196 | 🔒 |
| 05 | de Haan, van Leest — Improved motion robustness of remote-PPG by using the blood volume pulse signature (**PBV**) | Physiol. Meas. 35(9), 2014 | 10.1088/0967-3334/35/9/1913 | 🛡️ https://iopscience.iop.org/article/10.1088/0967-3334/35/9/1913/pdf |
| 06 | Wang, den Brinker, Stuijk, de Haan — Algorithmic principles of remote PPG (**POS**) | IEEE TBME 64(7), 2017 | 10.1109/TBME.2016.2609282 | 🛡️ author preprint: https://research.tue.nl/files/31563684/TBME_00467_2016_R1_preprint.pdf |
| 07 | Wang, Stuijk, de Haan — A novel algorithm for remote PPG: spatial subspace rotation (**2SR**) | IEEE TBME 63(9), 2016 | 10.1109/TBME.2015.2508602 | 🔒 |
| 09 | Li, Chen, Zhao, Pietikäinen — Remote heart rate measurement from face videos under realistic situations | CVPR 2014 | 10.1109/CVPR.2014.543 | ✅ |
| 10 | McDuff — Camera measurement of physiological vital signs (**survey**) | ACM Computing Surveys 55(9), 2023 | 10.1145/3558518 (arXiv 2111.11547) | ✅ |
| 46 | Rouast et al. — Remote heart rate measurement using low-cost RGB face video: a technical literature review | Frontiers of Computer Science 12, 2018 | 10.1007/s11704-016-6243-6 | 🔒 |

## B. Datasets and toolboxes
| # | Paper | Venue | DOI / ID | File |
|---|---|---|---|---|
| 08 | Bobbia et al. — Unsupervised skin tissue segmentation for remote photoplethysmography (**UBFC-rPPG** dataset) | Pattern Recognition Letters 124, 2019 | 10.1016/j.patrec.2017.10.017 | 🛡️ HAL: https://u-bourgogne.hal.science/hal-01647490 |
| 45 | Stricker, Müller, Gross — Non-contact video-based pulse rate measurement on a mobile service robot (**PURE** dataset) | IEEE RO-MAN 2014 | 10.1109/ROMAN.2014.6926392 | 🔒 |
| 26 | Tang et al. — **MMPD**: Multi-domain mobile video physiology dataset (skin tones, lighting) | IEEE EMBC 2023 | 10.1109/EMBC40787.2023.10340857 · arXiv 2302.03840 | ✅ |
| 44 | Toye — VitalVideos-Europe: face videos with PPG and **blood pressure** ground truth | arXiv 2306.11891 (**preprint, not peer-reviewed**; dataset paper) | arXiv 2306.11891 | ✅ |
| 11 | Liu et al. — **rPPG-Toolbox**: Deep remote PPG toolbox | NeurIPS 2023 (Datasets & Benchmarks) | arXiv 2210.00716 | ✅ |
| 12 | Boccignone et al. — **pyVHR**: a Python framework for remote photoplethysmography | PeerJ Computer Science 8:e929, 2022 | 10.7717/peerj-cs.929 | ✅ |
| 13 | Boccignone et al. — An open framework for remote-PPG methods and their assessment | IEEE Access 8, 2020 | 10.1109/ACCESS.2020.3040936 | 🛡️ https://ieeexplore.ieee.org/document/9272290 (open access) |

## C. Deep / lightweight rPPG (edge relevance)
| # | Paper | Venue | DOI / ID | File |
|---|---|---|---|---|
| 15 | Chen, McDuff — DeepPhys | ECCV 2018 | arXiv 1805.07888 | ✅ |
| 16 | Yu, Li, Zhao — PhysNet (spatio-temporal networks) | BMVC 2019 | arXiv 1905.02419 | ✅ |
| 14 | Liu, Fromm, Patel, McDuff — **MTTS-CAN**: on-device contactless vitals | NeurIPS 2020 | arXiv 2006.03790 | ✅ |
| 17 | Yu et al. — PhysFormer | CVPR 2022 | 10.1109/CVPR52688.2022.00415 · arXiv 2111.12082 | ✅ |
| 18 | Liu et al. — **EfficientPhys** | WACV 2023 | arXiv 2110.04447 | ✅ |
| 43 | Kartynnik et al. — Real-time facial surface geometry from monocular video on mobile GPUs (**MediaPipe Face Mesh**, 468 landmarks) | CVPR Workshops 2019 | arXiv 1907.06724 | ✅ |
| 42 | Manni et al. — Benchmarking of contactless HR measurement systems on **ARM-based embedded platforms** (incl. Raspberry Pi 4) | Sensors 23(7):3507, 2023 | 10.3390/s23073507 | ✅ |

## D. Our constraints: C1 low light, C4 low resolution, C5 low bandwidth / fps
| # | Paper | Venue | DOI / ID | File |
|---|---|---|---|---|
| 24 | Xi et al. — Image enhancement for rPPG in a **low-light** environment | IEEE FG 2020 | 10.1109/FG47880.2020.00076 · arXiv 2303.09336 | ✅ |
| 25 | Yang, Wang, Lu — Assessment of DL-based HR estimation using rPPG under **different illuminations** | IEEE Trans. Human-Machine Systems, 2022 | 10.1109/THMS.2022.3207755 · arXiv 2107.13193 | ✅ |
| 19 | McDuff, Blackford, Estepp — The impact of **video compression** on remote cardiac pulse measurement | IEEE FG 2017 | 10.1109/FG.2017.17 | ✅ (Microsoft Research copy) |
| 20 | Nowara, McDuff, Veeraraghavan — Systematic analysis of video-based pulse measurement from **compressed videos** | Biomedical Optics Express 12(1), 2021 | 10.1364/BOE.408471 | 🛡️ https://doi.org/10.1364/BOE.408471 (also PMC7899506) |
| 21 | Yu et al. — Remote HR measurement from **highly compressed** facial videos (STVEN + rPPGNet) | ICCV 2019 | 10.1109/ICCV.2019.00024 · arXiv 1907.11921 | ✅ |
| 22 | McDuff — Deep **super resolution** for recovering physiological information from videos (low resolution) | CVPR Workshops 2018 | 10.1109/CVPRW.2018.00185 | ✅ |
| 23 | Blackford, Estepp — Effects of **frame rate and image resolution** on pulse rate measured using multiple-camera iPPG | SPIE Medical Imaging 2015, Proc. 9417 | 10.1117/12.2083940 | 🔒 |
| 27 | Kim, Lee, Sohn — Assessment of **ROI selection** for facial video-based rPPG | Sensors 21(23):7923, 2021 | 10.3390/s21237923 | ✅ |

## E. Skin tone and bias (not chosen as a constraint, but relevant for the report)
| # | Paper | Venue | DOI / ID | File |
|---|---|---|---|---|
| 28 | Nowara, McDuff, Veeraraghavan — A meta-analysis of the impact of **skin type** and gender on non-contact PPG | CVPR Workshops 2020 | 10.1109/CVPRW50498.2020.00150 | ✅ |
| 29 | Dasari, Prakash, Jeni, Tucker — Evaluation of **biases** in rPPG methods (the "rPPG biases" dataset listed in Annexure 1) | npj Digital Medicine 4:91, 2021 | 10.1038/s41746-021-00462-z | ✅ |
| 48 | Chardon, Cretois, Hourseau — Skin colour typology and suntanning pathways (**ITA°** definition) | Int. J. Cosmetic Science 13(4), 1991 | 10.1111/j.1467-2494.1991.tb00561.x | 🔒 |

## F. SpO₂ from video (Round 2)
| # | Paper | Venue | DOI / ID | File |
|---|---|---|---|---|
| 30 | Kong et al. — Non-contact detection of oxygen saturation based on a visible-light imaging device using ambient light | Optics Express 21(15), 2013 | 10.1364/OE.21.017464 | 🛡️ https://doi.org/10.1364/OE.21.017464 |
| 31 | Tarassenko et al. — Non-contact video-based vital sign monitoring using ambient light and auto-regressive models | Physiol. Meas. 35(5), 2014 | 10.1088/0967-3334/35/5/807 | ✅ |
| 32 | van Gastel, Stuijk, de Haan — New principle for measuring arterial blood oxygenation, enabling motion-robust remote monitoring | Scientific Reports 6:38609, 2016 | 10.1038/srep38609 | ✅ |
| 33 | Akamatsu, Onishi, Imaoka — SpO₂ estimation from **facial video** via DC and AC components of a spatio-temporal map | **ICASSP 2023** | 10.1109/ICASSP49357.2023.10096616 · arXiv 2212.07116 | ✅ |
| 34 | Mathew et al. — Remote blood oxygen estimation from videos using neural networks | IEEE JBHI 27(8), 2023 | 10.1109/JBHI.2023.3236631 · arXiv 2107.05087 | ✅ |

## G. Blood pressure (Round 3) and validation standards
| # | Paper | Venue | DOI / ID | File |
|---|---|---|---|---|
| 35 | Mukkamala et al. — Toward ubiquitous BP monitoring via **pulse transit time**: theory and practice | IEEE TBME 62(8), 2015 | 10.1109/TBME.2015.2441951 | 🔒 (author manuscript PMC4515215, readable online) |
| 36 | Elgendi — On the analysis of fingertip photoplethysmogram signals (**PPG morphology features**) | Current Cardiology Reviews 8(1), 2012 | 10.2174/157340312801215782 | ✅ |
| 37 | Elgendi et al. — The use of photoplethysmography for assessing hypertension | npj Digital Medicine 2:60, 2019 | 10.1038/s41746-019-0136-7 | ✅ |
| 38 | Schrumpf et al. — Assessment of non-invasive BP prediction from PPG and **rPPG** signals using deep learning | Sensors 21(18):6022, 2021 (extends a CVPRW 2021 paper) | 10.3390/s21186022 | ✅ |
| 39 | Luo et al. — Smartphone-based BP measurement using transdermal optical imaging | Circulation: Cardiovascular Imaging 12(8), 2019 | 10.1161/CIRCIMAGING.119.008857 | 🔒 |
| 40 | Jeong, Finkelstein — Introducing contactless BP assessment using a high-speed video camera | J. Medical Systems 40:77, 2016 | 10.1007/s10916-016-0439-z | 🔒 |
| 41 | Stergiou et al. — A universal standard for the validation of BP measuring devices (**AAMI/ESH/ISO**) | Hypertension 71(3), 2018 | 10.1161/HYPERTENSIONAHA.117.10237 | ✅ (Oxford ORA accepted manuscript) |

## H. Statistics
| # | Paper | Venue | DOI / ID | File |
|---|---|---|---|---|
| 47 | Bland, Altman — Statistical methods for assessing agreement between two methods of clinical measurement | The Lancet 327(8476), 1986 | 10.1016/S0140-6736(86)90837-8 | 🔒 |

Numbers 01–48 are stable IDs used in [docs/13](../docs/13_literature_review.md). Gaps in the file list are the papers marked 🔒 or 🛡️.
