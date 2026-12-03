# Reference library (local PDFs, not committed)

Place authorized copies in this directory locally. `docs/references/*.pdf` is listed in `.gitignore` to avoid redistributing licensed copies. The following names refer to the documents supplied in the project chat.

| Filename / publication | Why to consult |
|---|---|
| `2027-SP-Cup-Official-Document-FaceVitals.pdf` | Official requirements, constraints, reference devices, dataset strategy, submission formats |
| `m2020.pdf` — Ruba et al., Non-Contact Pulse Rate Measurement Using Facial Videos (2020), DOI 10.1109/ICADEE51157.2020.9368944 | GREEN observations, CNN vs EVM; limitations of static-frame learning and runtime |
| `3-s2.0-B9780128245576000066-main.pdf` — Jeyakumar et al., Non-contact measurement system for COVID-19 vital signs (2022), DOI 10.1016/B978-0-12-824557-6.00006-6 | Shared frontend, face quality, landmarks, color spaces; proposed multi-vital architecture |
| `A-Study-on-Impacts-of-Ambient-Lights-and-Skin-Tone-for-Contactless-Blood-Oxygen-Measurement.pdf` — Arulselvi et al. (2023) | Red/blue AC/DC and ratio of ratios; calibration, lighting and skin-tone issues; inspect original methodology before replication |
| `altman1983.pdf` — Altman & Bland (1983), DOI 10.2307/2987937 | Bias, repeatability, agreement and validation |
| `nihms102601.pdf` — Verkruysse, Svaasand & Nelson, Remote plethysmographic imaging using ambient light, Opt. Express (2008), author manuscript | GREEN foundation |
| `dehaan2013.pdf` — de Haan & Jeanne, Robust Pulse Rate From Chrominance-Based rPPG (2013) | CHROM: Xs=3Rn−2Gn, Ys=1.5Rn+Gn−1.5Bn; Hann-windowed overlap-add |
| `wang2017.pdf` — Wang et al., Algorithmic Principles of Remote PPG (2017) | POS projection and skin reflection model |

**Not available locally** (state this when relevant; do not infer content): Poh et al. 2010 (ICA/JADE), DeepPhys, PhysNet, TS-CAN, EfficientPhys.

Starter code supplied by the organizers lives in `baselines/organizer_spo2/` (see its README); it implements the Arulselvi et al. 2023 SpO₂ method.

## Extended classical literature

- Verkruysse et al., Remote plethysmographic imaging using ambient light (2008): https://doi.org/10.1364/OE.16.021434 — GREEN foundation.
- Poh et al., Non-contact, automated cardiac pulse measurements using video imaging and blind source separation (2010): https://doi.org/10.1364/OE.18.010762 — ICA/JADE.
- de Haan & Jeanne, Robust Pulse Rate From Chrominance-Based rPPG (2013): https://doi.org/10.1109/TBME.2013.2266196 — CHROM.
- Wang et al., Algorithmic Principles of Remote PPG (2017): https://doi.org/10.1109/TBME.2016.2609282 — POS and reflection model.

## Neural candidates (review before selecting)

- DeepPhys: Video-Based Physiological Measurement Using Convolutional Attention Networks (2018).
- PhysNet: Remote Photoplethysmograph Signal Measurement from Facial Videos Using Spatio-Temporal Networks (2019).
- TS-CAN: Multi-Task Temporal Shift Attention Networks for On-Device Contactless Vitals Measurement (2020).
- EfficientPhys: Enabling Simple, Fast and Accurate Camera-Based Cardiac Measurement (2023).

Reference implementations for comparison: https://github.com/ubicomplab/rPPG-Toolbox and https://github.com/danmcduff/iphys-toolbox. Check licenses before copying code. Do not infer full-paper findings from titles. Research PDFs are kept locally and ignored by Git.
