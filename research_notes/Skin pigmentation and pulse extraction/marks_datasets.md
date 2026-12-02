# Forehead markings, skin segmentation and UBFC composition

## Can a bindi/pottu interfere with pulse extraction?

### Takeaway
The hypothesis is credible and explicitly discussed in primary rPPG research. The located evidence does not quantify the causal effect of a bindi separately from lighting, movement, or other occlusion.

### Cited Findings
- Dasari et al. (2021), an empirical study using subjects from India and Sierra Leone, explicitly describe forehead bindi markings as a possible contaminant of spatial pixel averaging. Their discussion associates facial adornments/headgear with ROI occlusion. However, their examination of nine large-error outlier videos identifies rapid motion, poor/changing lighting, and additional people; it is not a controlled bindi-removal experiment. The paper concludes that methods can generalise across these populations under sufficiently controlled environmental disturbance. See full-text Introduction, Results around Fig.3/Table5, and Discussion. [Evaluation of biases in remote photoplethysmography methods](https://www.nature.com/articles/s41746-021-00462-z?error=cookies_not_supported)
- Wang and Shan's controlled makeup study finds reduced relative pulse strength (AC/DC) and changed wavelength-dependent pulse signature with the tested makeup. This establishes that normalization need not undo an optically covering layer. It concerns the particular foundation tested, not red bindi pigment specifically. [Author university publication record and abstract](https://research.tue.nl/en/publications/impact-of-makeup-on-remote-ppg-monitoring/), [DOI](https://doi.org/10.1088/2057-1976/ab51ba)
- The full paper available through its author manuscript reports 22 adults, types I–V, and foundation applied on the forehead with cheek used as a control; the tested makeup reduced RGB AC/DC substantially. These details support the design idea of comparing exposed and covered regions, but should not be generalized to every cosmetic or a tiny mark. [Author manuscript](https://www.researchgate.net/publication/336858610_Impact_of_makeup_on_remote-PPG_monitoring)

### Inferences
- Mixing a red nonpulsatile marking with skin can change channel means and dilute the relative pulsatile component even when DC normalization is correct. Motion changing its fraction within an ROI can add temporal colour changes. This is a mechanism hypothesis for SRMC, not an established explanation of its errors.
- A small marking may occupy too little pooled area to explain the dataset-wide gap. Measure overlap/fraction first. Forehead/glabella inclusion alone does not prove the mark was sampled.
- Inspect training-only sample frames with ROI overlays without consulting HR errors. Record whether a visible marking overlaps selected pixels. A geometric template or mean colour cannot confirm pixel-level skin purity.
- If overlap is demonstrated, preregister one anatomical exclusion of the affected central forehead/glabella zone. Compare frozen V4, that one exclusion, and an equal-area control exclusion away from the mark. Use fixed geometry for everyone, retain pixel/validity accounting, and keep all signal processing/readout frozen. The equal-area control helps distinguish contamination removal from changes in averaging area; it is imperfect because anatomical sites also differ.
- A cheek/nose-only pool can be a diagnostic if the affected zone is broad, but losing forehead area and changing anatomy confounds the cause. Avoid adding many ROI variants or tuning masks against HR labels.

### Gaps
- No isolated controlled red-bindi effect size found in the sources inspected.
- Neither source establishes that markings explain SRMC's low correlation, or that removing them will improve it.
- Thickness, material, area and placement of the user's observed marks have not been measured.

## Is UBFC a lighter-skinned dataset, and how should skin be masked?

### Takeaway
UBFC's official acquisition description is clear, but its public homepage provides no participant pigmentation census. Treat demographic differences as a plausible domain difference, and measure image quality directly rather than deriving skin tone from ethnicity.

### Cited Findings
- The official UBFC-RPPG page describes Logitech C920 acquisition at30fps,640×480,uncompressed8-bit RGB, simultaneous CMS50E reference, indoor daylight/artificial lighting, eight Dataset1 videos and42shared Dataset2 videos. It does not report a skin-tone or ethnicity distribution on the page. [Official UBFC-RPPG dataset](https://sites.google.com/view/ybenezeth/ubfcrppg)
- A2025 dataset-literature audit labels UBFC predominantly White, but uses heuristic ethnicity-to-skin-tone mappings and acknowledges that ethnicity does not uniquely determine melanin. Its directly rated example is PURE rather than a calibrated UBFC pigmentation census. This audit is weaker evidence for this project's actual UBFC subset than actual supplied metadata; do not turn its category into measured pigmentation. [Demographic bias in public remote photoplethysmography datasets](https://www.nature.com/articles/s41746-025-01973-9)
- Bobbia et al.'s primary segmentation paper selects skin using pulsatility rather than solely appearance, explicitly treating skin selection as important for rPPG. This does not establish that such a method works when pulse evidence is already weak. [Unsupervised skin tissue segmentation for remote photoplethysmography](https://www.sciencedirect.com/science/article/pii/S0167865517303860)
- Scherpf et al. investigate a segmentation model combining colour and morphology to improve robustness to illumination, evaluating182individuals across age/skin tone/illumination. This supports checking segmentation robustness, not blindly adopting its model or published gains in SRMC. The accessible result was the primary paper's abstract; full PDF fetch timed out. [Skin Segmentation for Imaging Photoplethysmography Using a Specialized Deep Learning Approach](https://www.cinc.org/2021/Program/accepted/195_Preprint.pdf)

### Inferences
- Indian/Tamil identity cannot serve as a numeric pigmentation measurement. Brightness from uncalibrated smartphone video is jointly affected by illumination, exposure, white balance, camera response and skin reflectance.
- A hard brightness rule that rejects dark pixels could discard real exposed skin. A simple red-pixel rule can also remove legitimate skin or react to lighting. Before implementing colour masks, audit retained skin area across measured image brightness and recording formats using development-only examples.
- Prefer a bounded geometric-mark exclusion for the first causal check. Learned segmentation or pulsatility-based region selection would be separate, larger experiments, especially under Pi constraints and weak SRMC pulse evidence.
- A training-image audit can annotate visible occlusion and exposure without inventing demographic labels. Preserve original RGB and compare image-derived diagnostics as image diagnostics; do not call them skin-type labels.

### Gaps
- Official participant-level UBFC pigmentation metadata was not located on the homepage.
- No verified skin-type census for this project's UBFC subset or SRMC was inspected by this researcher.
- Forehead-mark and skin-tone audits need the parent agent's inspection of actual project implementation and existing decisions before deciding whether any new test is warranted.
