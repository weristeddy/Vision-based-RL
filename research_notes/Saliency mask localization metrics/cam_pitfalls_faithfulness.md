# Pitfalls of CAM-family maps for region-level localization, and how faithfulness checks complement mask-based metrics

Method note: primary papers were downloaded from arXiv and read as text (pdftotext). Formulas are transcribed from those PDFs; equation numbers are the papers' own. Numbers marked "own simulation" come from a small numpy/torch script run for these notes (described in section 1). They are not from the literature.

## 1. How does a 7x7 / 14x14 map, bilinearly upsampled, limit overlap with a thin 2-3 px outline? Are there papers that quantify resolution effects?

### Takeaway
A CAM computed at a coarse layer has one value per feature cell (32 px at 7x7, 16 px at 14x14 for a 224 px input). Bilinear upsampling only interpolates between those values, so the map cannot draw a 2-3 px line. Even an oracle coarse map, one that holds the exact fraction of outline pixels in each cell, reaches a top-K Jaccard of only about 0.05-0.12 on a 2-3 px T-outline at 7x7-16x16, against about 0.80-0.85 for the filled T (own simulation). The literature says this qualitatively: small masks "depress" localization scores, and upsampling degrades localization. I found no paper that gives a resolution-versus-line-width bound.

### Cited Findings
- **Grad-CAM, as Draelos and Carin write it.** Weights: α_m^f = (1/(D1·D2)) Σ_{d1,d2} ∂s_m/∂A^f_{d1d2} (Eq. 1). Map: Ã_m^GradCAM = Σ_f α_m^f A^f (Eq. 2), followed by "a ReLU and normalizing the attention values to the range [0, 1]". The low-dimensional explanation "is then upsampled for superimposition over the input". — [Draelos & Carin 2020, arXiv:2011.08891](https://arxiv.org/abs/2011.08891)
- **HiResCAM.** Ã_m^HiResCAM = Σ_f (∂s_m/∂A^f) ⊙ A^f (Eq. 3), "element-wise multiplying the gradient and the feature maps before summing over the feature dimension". "Grad-CAM blurs the effect of the gradients across each feature map." — [Draelos & Carin](https://arxiv.org/abs/2011.08891)
- **What "HiRes" means.** It is high-resolution only relative to Grad-CAM's per-channel averaging. Its grid is still the grid of the chosen layer: "HiResCAM can be calculated at any convolutional layer", and the result is upsampled the same way. The appendix figure pipeline is "the CAM upsampled to the dimensions of the input image". — [Draelos & Carin](https://arxiv.org/abs/2011.08891)
- **Upsampling attributions for degradations.** Rao et al. evaluate at input, middle and final layers and "upsample those maps to the dimensions of the image (448 × 448) using bilinear interpolation". On DiFull, "degradations for other layers can be attributed to the applied upsampling". For occlusion, localization drops at later layers because "the relative size (w.r.t. activation map) of the overlap regions ... increases". — [Rao, Böhle & Schiele, CVPR 2022, arXiv:2205.10435](https://arxiv.org/abs/2205.10435)
- **Small masks depress scores.** On Chest-X pneumothorax, RRA is near zero and Dual-Polarity Precision sits near its 0.5 baseline "across models and attribution methods", even with high classification performance. The authors explain: the mask "covers 1.4% of the image area" against 18.1% and 29.7% in the other datasets, which "makes the evaluation more sensitive to small localization errors and can depress RRA and DPP even when models capture coarse diagnostic cues". In the same paper, Grad-CAM is "upsampled from the final convolutional feature-map resolution". — [Cedro & Chlebus 2026, arXiv:2605.10142](https://arxiv.org/abs/2605.10142)
- **RISE masks are built the same way.** RISE samples 7x7 masks, upsamples them bilinearly to 224 ("h = w = 7 and H = W = 224 throughout"), and notes that "Bilinear upsampling does not introduce sharp edges". The same smoothness is what prevents a coarse saliency map from following a thin line. — [Petsiuk, Das & Saenko, BMVC 2018, arXiv:1806.07421](https://arxiv.org/abs/1806.07421)
- **Own simulation (not literature).**
  - Setup: a 224x224 image holds a hollow T outline (bar 80x20 px, stem 20x60 px), drawn 2, 3 or 6 px wide; for comparison, the filled T. The "oracle" coarse map is the adaptive-average-pooled mask, bilinearly upsampled (`align_corners=False`). This is the best a coarse map can do with no model error. Score: the top-K pixels, K = mask area, compared to the mask by Jaccard. Averages are over 30 random positions of the T relative to the grid.
  - Results, mean Jaccard (min-max):

    | Target | 7x7 | 14x14 | 16x16 | 28x28 |
    |---|---|---|---|---|
    | Outline, 2 px | 0.054 (0.000-0.076) | 0.077 | 0.071 | 0.173 |
    | Outline, 3 px | 0.085 | 0.115 | 0.115 | 0.349 |
    | Filled T | 0.50 | 0.80 | 0.85 | 0.93 |

  - Chance level (random top-K) was 0.0067 for the 2 px outline and 0.0095 for the 3 px outline. These match p/(2−p), where p is the mask's share of the image (see section 6).
  - On one centred, axis-aligned placement, 7x7 gave exactly 0.000 for both 2 px and 3 px outlines. The bilinear peaks fell between the outline strokes. Scores at coarse grids depend on how the target sits relative to the grid.

### Inferences
- A thin outline occupies a small fraction of every cell it crosses: about 2.5/16 ≈ 15% of a 16 px cell. The pooled value in an outline cell can therefore be lower than the value in a cell where several strokes meet, or than an adjacent cell that is mostly object. Top-K selection then picks blobs, not lines. The cap holds for any CAM-family method at that layer (Grad-CAM, HiResCAM, Grad-CAM++, Score-CAM), because the limit comes from the layer's grid, not from the weighting.
- A low Jaccard on a thin target is therefore mostly a resolution ceiling, not evidence that the model ignores the target. Report the ceiling next to the score (oracle-pooled-mask Jaccard per encoder grid), or normalize the score to it, e.g. (J − J_random) / (J_oracle − J_random).
- Grid sizes in this project at 224 px input: DINOv2 ViT-S/14 gives 16x16 patch tokens (14 px cells); R3M ResNet50 gives 7x7 at layer 4 and 14x14 at layer 3; DINOv3 ViT-S/16 at 256 px gives 16x16 (16 px cells). The 7x7 R3M map has the lowest ceiling and the highest variance from alignment.
- Two alternatives avoid the line-versus-blob mismatch: dilate the thin mask to roughly the cell size, or score the outline's region (outline plus interior) instead of the outline alone. Either should be reported as a separate "region" variant.

### Gaps
- I found no paper that derives or tabulates localization-score ceilings as a function of feature-grid stride and target line width. The numbers above are own simulation on one synthetic shape.
- The simulation does not include model-specific spread: effective receptive fields, or ViT token mixing that spreads evidence beyond a patch.

## 2. HiResCAM vs Grad-CAM properties, and application to ViTs (layer, token reshape, CLS readouts)

### Takeaway
HiResCAM has a proof of faithfulness only at the last conv layer of a CNN that ends in a single fully connected layer. Under global average pooling followed by one FC layer, CAM, Grad-CAM and HiResCAM are identical. For anything else, including MLP heads, multi-layer heads and ViTs, neither method has a guarantee. For ViTs, the patch tokens are reshaped into a grid. With a CLS readout, the last block's patch tokens get zero gradient, so a layer before the last attention is used.

### Cited Findings
- **Grad-CAM's flaw.** "As a side effect of the gradient averaging step, Grad-CAM sometimes highlights locations the model did not actually use." In practice, "Grad-CAM often expands the attention to create bigger and smoother visualizations." — [Draelos & Carin](https://arxiv.org/abs/2011.08891)
- **Guarantee and its scope.** "for an explanation with guaranteed properties, HiResCAM must be applied at the last convolutional layer of any CNN that ends in one fully connected layer". For such CNNs it "is guaranteed to highlight all locations within the image that increase the class score". — [Draelos & Carin](https://arxiv.org/abs/2011.08891)
- **Equivalence under global average pooling.** "For the CAM architecture the following methods produce identical explanations: CAM, HiResCAM applied at the last convolutional layer, and Grad-CAM applied at the last convolutional layer" (examples: ResNets, GoogLeNet, DenseNets). — [Draelos & Carin](https://arxiv.org/abs/2011.08891)
- **No guarantee elsewhere.** "For all other CNNs, including those ending in multiple fully connected layers ... HiResCAM and Grad-CAM explanations can be calculated, [but] they are not provably guaranteed to highlight only relevant locations." — [Draelos & Carin](https://arxiv.org/abs/2011.08891)
- **Relation to Gradient × Input.** "If HiResCAM were to be applied at the level of the input image, it would be equivalent to Gradient ∗ Input." — [Draelos & Carin](https://arxiv.org/abs/2011.08891)
- **Rao et al. on the same equivalence.** Input × Gradient at the final layer "has been previously proposed under the name DetGrad-CAM". Grad-CAM "performs poorly on all the other settings as a consequence of global pooling of gradients (for DiFull) and poor localization of early layer features". IxG, which does not pool gradients, "performs well on DiFull at all layers ... However, it performs poorly at the input and middle layers on GridPG due to the noisiness of gradients". — [Rao et al. 2022](https://arxiv.org/abs/2205.10435)
- **Human judgements of the two maps.** Workers judged Grad-CAM maps "typically bigger, smoother/rounder, and more focused on the object" than HiResCAM. Weakly-supervised-segmentation IoU was close between the two: overall 29.4 vs 28.9 (DenseNet-121) and 31.8 vs 29.1 (ResNet-34), Grad-CAM vs HiResCAM. Each was scored at its best threshold, searched over 0.02-0.98. — [Draelos & Carin, Table 2](https://arxiv.org/abs/2011.08891)
- **ViT reshape (pytorch-grad-cam).** ViT outputs are "batch x 197 x 192": the first token is the class token and the remaining 196 form a 14x14 grid. The `reshape_transform` drops the CLS token, reshapes to (14, 14) and moves channels first. — [jacobgil pytorch-grad-cam, Vision Transformers tutorial](https://jacobgil.github.io/pytorch-gradcam-book/vision_transformers.html)
- **Target layer with a CLS readout (pytorch-grad-cam).** Because classification uses the CLS token of the last block, the last layer's patch outputs do not affect the score: "The gradient of the output with respect to them, will be 0!" The tutorial's example target is `model.blocks[-1].norm1`, i.e. before the last attention. — [pytorch-grad-cam ViT tutorial](https://jacobgil.github.io/pytorch-gradcam-book/vision_transformers.html)
- **Same practice in other papers.** Cedro & Chlebus use "a normalization layer in the last block ... as the attribution layer and token activations are reshaped into a spatial map", via Captum LayerGradCam with bilinear upsampling. — [arXiv:2605.10142](https://arxiv.org/abs/2605.10142)
- **Chefer et al. on Grad-CAM for ViTs.** "The best way we found to apply GradCAM was to treat the last attention layer's [CLS] token as the designated feature map, without considering the [CLS] token itself." In their class-specific figure, "GradCam is the only method to generate different maps. However, its results are not convincing." — [Chefer, Gur & Wolf, CVPR 2021, arXiv:2012.09838](https://arxiv.org/abs/2012.09838)
- **Grad-CAM++ and Score-CAM.**
  - Grad-CAM++ is motivated by Grad-CAM's failure "to properly localize objects in an image if the image contains multiple occurrences of the same class". It also notes that, through the unweighted gradient average, "the localization doesn't correspond to the entire object, but bits and parts". — [Chattopadhay et al. 2018, arXiv:1710.11063](https://arxiv.org/abs/1710.11063)
  - Score-CAM weights channels by the score obtained when the input is masked with each upsampled activation. It introduces the energy-based pointing game: Proportion = Σ_{bbox} L / (Σ_{bbox} L + Σ_{outside} L). Its evaluation removes images where the object covers "more than 50% of the whole image". — [Wang et al. 2020, arXiv:1910.01279](https://arxiv.org/abs/1910.01279)

### Inferences
- **Policy readouts.** Global-pool → LayerNorm → MLP actor heads and AFA heads are not "one FC layer after the last conv". HiResCAM's guarantee therefore does not formally apply. It remains the better default, since it removes Grad-CAM's sign/position averaging, but the map should be called an approximation. A deletion check (section 3) supplies the missing faithfulness evidence.
- **CLS readouts.**
  - Taking CAM at the patch embedding gives a full token grid, but there it approximates Gradient × (patch-embedding) Input. Rao et al. find that gradient × activation at early layers is noisy for localization. Draelos & Carin note that input-level Gradient × Input fails sanity checks; HiResCAM above the input does not.
  - Taking CAM before the last block's attention (pytorch-grad-cam's choice) gives higher-level features. That map explains only how the CLS token reads the patches through one attention layer.
  - Comparisons between a CLS readout and a patch-pooled (AFA/mean) readout at different layers fall under Rao et al.'s fairness point: methods "can only be compared fairly when evaluated on the same layer".
- **Grad-CAM for a regression action.** A Grad-CAM map for a multi-dimensional regression output (one map per action dimension, averaged) will tend to be larger and smoother than HiResCAM's. It can also land on regions whose gradients cancel ("maps beside the object"), which is exactly the documented averaging failure.

### Gaps
- No paper found that proves HiResCAM-style guarantees for ViTs or for attention-pooling readouts.
- No source found that compares, for ViTs, CAM at the patch embedding vs CAM at a late block on localization metrics.

## 3. Faithfulness / perturbation metrics: deletion and insertion, pixel flipping (MoRF/LeRF, AOPC), ROAD; relation to mask scores

### Takeaway
Deletion, insertion, AOPC and ROAD measure whether removing the highly ranked pixels changes the output. That tests the model, not human-defined regions, so these metrics complement mask overlap: a map can overlap the object yet not be causal, or be causal yet sit outside the mask. Their results depend on how pixels are removed and in which order, and they are unreliable per image. Report both MoRF and LeRF, use a debiased removal (ROAD) or several removal types, and compare against a random ordering.

### Cited Findings
- **RISE deletion and insertion.** "The deletion metric measures a decrease in the probability of the predicted class as more and more important pixels are removed ... A sharp drop and thus a low area under the probability curve (as a function of the fraction of removed pixels) means a good explanation." Insertion "measures the increase in probability as more and more pixels are introduced, with higher AUC indicative of a better explanation." — [Petsiuk et al. 2018](https://arxiv.org/abs/1806.07421)
- **RISE removal choices.**
  - Insertion starts from a blurred canvas, because inserting onto a constant canvas introduces "spurious evidence which can fool the classifier".
  - Deletion sets regions "to constant values", because "a good classifier is usually able to fill in the missing details ... after blurring a tiny region".
  - Algorithm 1 sets the next N pixels to 0 and integrates h_i over i/n; Algorithm 2 does the same for insertion.
  - "Good pointing accuracy may not correlate with actual causal processes in a network."
  - Reference values on ImageNet ResNet50: Grad-CAM deletion 0.1232, insertion 0.6766; RISE 0.1076 and 0.7267.

  — [Petsiuk et al.](https://arxiv.org/abs/1806.07421)
- **Pixel flipping and AOPC.**
  - MoRF recursion: x^(0)_MoRF = x and x^(k)_MoRF = g(x^(k−1)_MoRF, r_k). Here g "replaces all pixels in a 9 × 9 neighborhood around r_k by randomly sampled (from uniform distribution) values".
  - AOPC = 1/(L+1) ⟨ Σ_{k=0}^{L} f(x^(0)_MoRF) − f(x^(k)_MoRF) ⟩_{p(x)} (Eq. 11).
  - Results are plotted "relative to the random baseline" (a random ordering of regions).
  - The authors note that perturbed images may "lie outside the data manifold".

  — [Samek et al. 2017, arXiv:1509.06321](https://arxiv.org/abs/1509.06321)
- **MoRF vs LeRF.** "We consider two removal orders: MoRF (Most Relevant First) or LeRF (Least Relevant First)". In MoRF "a sharp drop in the beginning indicates a better attribution method, while a slight drop is desirable in LeRF". — [Rong et al., ICML 2022, arXiv:2202.00449](https://arxiv.org/abs/2202.00449)
- **Rankings flip with fixed imputation.** With fixed-value imputation, "IG-SG is the worst in MoRF and the best in LeRF". The cause is "information leakage through the shape of the removed pixels as opposed to their actual values" ("Class Information Leakage"). Spearman consistency between strategies was −0.01 / 0.01 with fixed imputation and 0.61 / 0.58 with Noisy Linear Imputation. — [Rong et al.](https://arxiv.org/abs/2202.00449)
- **ROAD's imputation.**
  - x_{i,j} = w_d (4 direct neighbours) + w_i (4 diagonal neighbours), with w_d = 1/6 and w_i = 1/12. The resulting sparse linear system is solved, and "a small random noise (σ = 0.1)" is added.
  - ROAD = "removal with Noisy Linear Imputation and no retraining". Its rankings agree with retraining (ROAR) at rank correlation 0.84 (MoRF) and 0.94 (LeRF), at "only 0.7 % of the resources required for ROAR".
  - Implemented in Quantus. pytorch-grad-cam also ships ROAD metrics, per its documentation (not verified in this session).

  — [Rong et al.](https://arxiv.org/abs/2202.00449)
- **Reliability of these metrics.** "Saliency metrics can be statistically unreliable and inconsistent, indicating that comparative rankings between saliency methods generated using such metrics can be untrustworthy." Results changed between mean and random-RGB perturbation. The authors used 100 random pixel orderings as a random baseline, with Sobel edge detection as a model-free baseline. — [Tomsett et al., AAAI 2020, arXiv:1912.01451](https://arxiv.org/abs/1912.01451)
- **Faithfulness vs overlap.** "IoU should never be used to evaluate explanation correctness ... Any time a model behaves unexpectedly or exploits spurious correlations, the IoU of a truthful model explanation will be low." The converse use is endorsed: "IoU calculated based on an explanation method with guaranteed properties (e.g. CAM or HiResCAM) can be used to evaluate a particular model." — [Draelos & Carin §4.3-4.4](https://arxiv.org/abs/2011.08891)
- **Context use undermines localization metrics.** Localization evaluations "assume the model's classification decision is based solely on the object itself, and not on its context or background". — [Arras, Osman & Samek, CLEVR-XAI, arXiv:2003.07258](https://arxiv.org/abs/2003.07258)

### Inferences
- **A two-part claim.** (i) The deletion AUC of the map beats random-order deletion, so the map is causally informative. (ii) Given (i), mask overlap tells where the evidence lies. This is the logic of Draelos §4.4: overlap is interpretable only for a faithful map.
- **Regression policies.** "Class probability" becomes action change, e.g. ‖a(x) − a(x_perturbed)‖, or the drop in the selected action dimension. Choose the removal value with care: with constant-colour fill, a policy can respond to the new edges (the RISE and ROAD leakage argument). Blur or noisy linear imputation reduces this.
- **Per-region deletion.** Deleting the gripper, object or goal mask region and comparing against equal-area random regions bridges the mask and causal views. This is an inference by analogy to MoRF; no source above prescribes it for robot policies.

### Gaps
- No source found that applies deletion or ROAD to continuous-action RL policies. Adapting the "score" is a design choice the thesis must justify.
- Exact pytorch-grad-cam ROAD API details were not fetched (documentation page not read).

## 4. Known biases of mask-based localization: mask size, centre, resolution, multiple targets, sanity checks

### Takeaway
Mask-overlap scores grow with mask area: chance level is about the area fraction, and coarse maps fit large blobs. A centre-pointing baseline already scores well on pointing games. Coarse maps cannot resolve thin targets. When several regions matter (gripper, object, goal), attribution is shared among them, so a per-part score is not a "miss". Maps must also pass model-randomization sanity checks, or the overlap may reflect image structure rather than the model.

### Cited Findings
- **Centre bias in the pointing game.** "As noticed in previous work a naive baseline pointing to the center of the image already performs well". — [CLEVR-XAI, arXiv:2003.07258](https://arxiv.org/abs/2003.07258). One later paper's table lists Center at 69.6 (42.4) in a pointing-game setting. It is from a different setup, not verified as the original Excitation Backprop numbers. — [arXiv:1912.09405 (search snippet)](https://arxiv.org/pdf/1912.09405); original: [Zhang et al., Excitation Backprop, arXiv:1608.00507](https://arxiv.org/abs/1608.00507)
- **Size bias in the other direction.** Score-CAM excluded images where the object covers more than 50% of the image, because such images are "not suitable for measur[ing] the localization ability". — [Wang et al.](https://arxiv.org/abs/1910.01279)
- **Small masks.** A 1.4% mask gave near-zero RRA and near-baseline DPP. — [Cedro & Chlebus](https://arxiv.org/abs/2605.10142)
- **Thresholding sensitivity.** "Choosing a poor binarization threshold can lead to a low IoU that is not reflective of how well the explanation overlaps the object", hence a per-method best-threshold search. — [Draelos & Carin](https://arxiv.org/abs/2011.08891)
- **Several classes or regions in one image.**
  - GridPG measures "the fraction of positive attribution assigned to the respective grid cell versus the overall amount". The authors warn that, since every grid image can influence the output, a low score does not prove unfaithfulness. That motivates DiFull/DiPart, which disconnect the cells. — [Rao et al. 2022](https://arxiv.org/abs/2205.10435)
  - Grad-CAM under-localizes multiple instances. — [Grad-CAM++](https://arxiv.org/abs/1710.11063)
  - Many relevance methods "are practically class-agnostic". — [Chefer et al.](https://arxiv.org/abs/2012.09838)
- **Sanity checks.**
  - "Reliance, solely, on visual assessment can be misleading." Some saliency methods are "independent of both the model and the data generating process".
  - Gradients and GradCAM pass: "GradCAM is sensitive to model weights if the randomization is downstream of the last convolutional layer". Guided Backprop and Guided GradCAM fail.
  - Tests: cascading and independent layer randomization, and data (label) randomization. Similarity is measured with Spearman rank correlation, SSIM and HOG similarity.
  - Edge detectors "produce masks that highlight features which coincide with what appears to be relevant".

  — [Adebayo et al., NeurIPS 2018, arXiv:1810.03292](https://arxiv.org/abs/1810.03292)
- **Hyperparameters move scores a lot.** IG with a zero baseline scored "only 0.27" mass/rank accuracy, and SmoothGrad lost "at least 0.10 mass accuracy" with the original settings. Grad-CAM alone "performs generally very poorly" on CLEVR-XAI. — [Arras et al.](https://arxiv.org/abs/2003.07258)

### Inferences
- **Multi-part tasks.** In a manipulation task, the gripper, object and goal all legitimately drive the action. Use part-wise scores with a part-specific chance level, or a mass share per part that sums to ≤ 1 (CLEVR-XAI mass accuracy per part). A single "union" Jaccard hides the trade-off between parts.
- **Centre bias.** In a fixed external camera, the workspace and object are often near the image centre. A centred Gaussian map is a cheap baseline that tests whether a score exceeds a positional prior. A "mean map over the dataset" baseline tests whether per-image maps carry per-image information.
- **Sanity check for this setting.** A randomized policy head (or encoder) should change the maps. For frozen backbones, randomize the trainable head. That matches Adebayo's finding that GradCAM is sensitive only to layers downstream of the target layer.

### Gaps
- Original centre-baseline numbers from Zhang et al. were not verified (PDF table not read).
- No source found that quantifies centre bias for robot-camera images.

## 5. Recommended thresholding practice: top-k matched to mask size vs fixed fraction of max vs mass-based

### Takeaway
There are three families:
- **Rank-based**, K = |GT| (CLEVR-XAI relevance rank accuracy). Binarization-free, and Jaccard follows from it monotonically.
- **Mass-based** (CLEVR-XAI relevance mass accuracy, Score-CAM energy pointing game). Threshold-free, but sensitive to map sharpness and sign handling.
- **Fixed-fraction-of-max thresholds**. Arbitrary, and they need a threshold sweep (Draelos used the per-method best of 0.02-0.98).

Rank-based K = |GT| removes the threshold choice but makes chance level equal to the area fraction, so a random baseline is mandatory.

### Cited Findings
- **CLEVR-XAI relevance mass accuracy.** Mass Accuracy = R_within / R_total, where R_within = Σ_{p_k∈GT} R_{p_k} and R_total = Σ_{k=1}^{N} R_{p_k} (Eqs. 1-2).
- **CLEVR-XAI relevance rank accuracy.** "Let K be the size of the ground truth mask. Get the K highest relevance values. Then count how many of these values lie within the ground truth pixel locations, and divide by the size of the ground truth": Rank Accuracy = |P_topK ∩ GT| / |GT| (Eqs. 3-4).
- **Why rank and mass.** These metrics "do not require the heatmap to be binarized and to closely match the ground truth surface, as is the case ... for weak object localization".
- **Heatmap pooling.** Heatmaps are pooled over channels before scoring, and max-norm pooling "stood out as the appropriate pooling for all XAI methods for the rank accuracy".

  — [Arras, Osman & Samek 2022, Information Fusion, arXiv:2003.07258](https://arxiv.org/abs/2003.07258)
- **Energy-based pointing game.** Proportion = Σ_{bbox} L^c / (Σ_{bbox} L^c + Σ_{∉bbox} L^c). — [Score-CAM](https://arxiv.org/abs/1910.01279)
- **Threshold sweep.** Draelos & Carin used the best threshold per method, class and model, from 0.02 to 0.98, because a poor threshold gives misleading IoU. — [arXiv:2011.08891](https://arxiv.org/abs/2011.08891)
- **Percentile bins.** Rao et al.'s AggAtt bins attributions by percentiles (0-2, 2-5, 5-50, 50-95, 95-98, 98-100%). That is a rank-based visual summary. — [arXiv:2205.10435](https://arxiv.org/abs/2205.10435)
- **RRA used across CNNs and ViTs.** Cedro & Chlebus use RRA to compare CNN and ViT families. They also propose Dual-Polarity Precision, with a 0.5 baseline, for signed maps. — [arXiv:2605.10142](https://arxiv.org/abs/2605.10142)

### Inferences
- **Jaccard as a function of RRA.** With K = |GT| = m and intersection I: Jaccard = I/(2m − I) and RRA = I/m, so Jaccard = RRA/(2 − RRA). The two are monotone transforms and carry the same information. Report one, or say they are equivalent. This is derived here, not quoted.
- **Ties under top-K.** Top-K on a smooth upsampled map selects a connected blob, which is fair to the coarse map. A fixed threshold such as 0.5·max on a smooth map marks large areas, which the project notes already record as "everywhere active". Fix and report a tie-breaking rule: plateaus are common after a ReLU.
- **Mass accuracy.** It depends on the sign convention (ReLU'd vs absolute value) and on map sharpness. Its chance level is the area fraction for a uniform map. It is less sensitive than RRA to the thin-target cliff, because partial mass near the line still counts if the mask is dilated. On an undilated thin mask it suffers the same resolution ceiling.

### Gaps
- No consensus paper recommends one thresholding scheme. Recommendations are paper-specific.

## 6. Baselines and normalizations (random map, centre prior, area-fraction normalization); comparing models with different map resolutions (CNN vs ViT)

### Takeaway
Report, per image and per part:
- a random-order baseline (analytic chance level, approximately p/(2−p) for Jaccard and p for RRA, with p = |GT|/N);
- a centre or dataset-mean prior;
- for thin targets, the resolution ceiling of each encoder's grid (oracle pooled-mask score).

Compare across architectures at matched depth, or present the score as (score − chance)/(ceiling − chance). The literature (Rao et al.) only calls for same-layer comparison; the normalization is an inference.

### Cited Findings
- **Random baselines in the faithfulness literature.** Samek et al. plot AOPC "relative to the random baseline" ("random heatmaps (i.e., random ordering O)"). — [arXiv:1509.06321](https://arxiv.org/abs/1509.06321)
- **Two baselines.** Tomsett et al. use 100 random orderings plus a Sobel edge-detection baseline. — [arXiv:1912.01451](https://arxiv.org/abs/1912.01451)
- **Uniform relevance.** Arras et al. note that a perturbation evaluation "ideally encompasses two baseline perturbation schemes: one random perturbation (corresponding to uninformative relevance), and a brute force ..." scheme. — [arXiv:2003.07258](https://arxiv.org/abs/2003.07258)
- **Same-layer comparison.** "Methods can only be compared fairly when evaluated on the same layer". In their DiFull setting, apparent performance differences "effectively vanish" when compared fairly. Gaussian smoothing of IxG/IntGrad "significantly improves" localization, with kernel K = 129 / 17 / 9 at input / middle / final layer. — [Rao et al. 2022](https://arxiv.org/abs/2205.10435)
- **CNN vs ViT in practice.** Cedro & Chlebus compare ResNet, DenseNet and ViT with RRA after bilinear upsampling. They find "increasing architectural depth and parameter count does not improve explanation quality in most statistical comparisons". They do not normalize for grid size. — [arXiv:2605.10142](https://arxiv.org/abs/2605.10142)

### Inferences
- **Analytic random baseline for top-K = |GT|.** Draw K = m pixels at random from N; the intersection I is hypergeometric with E[I] = m²/N, so E[RRA] = m/N = p. E[Jaccard] ≈ E[I]/(2m − E[I]) = p/(2 − p), a ratio-of-expectations approximation that is accurate because Var(I) is small. The own simulation confirms it: 0.0063 predicted vs 0.0067 empirical for p = 1.24%; 0.0093 vs 0.0095 for p = 1.84%; 0.0180 vs 0.0179 for p = 3.54%.
- **Reporting with parts of very different size.** For parts such as the gripper (large) and the goal outline (tiny), report lift over chance, J/J_random, or chance-corrected (J − J_rand)/(1 − J_rand). With a resolution ceiling, (J − J_rand)/(J_oracle − J_rand) puts 7x7, 14x14 and 16x16 encoders on a common scale.
- **CLS vs pooled ViTs.** The CLS-readout ViT explained at the patch embedding and the pooled ViT explained at its last block differ in depth, not only resolution. Per Rao et al., such a comparison conflates method depth with model behaviour. Either add a matched-depth variant or state the confound.
- **Centre-prior baseline.** Use a fixed map equal to the dataset-average HiResCAM (or a centred Gaussian). Score it with the same top-K Jaccard. A model whose per-image maps do not beat the dataset-mean map is not localizing per image.

### Gaps
- No primary source found that prescribes a resolution-ceiling normalization or an area-fraction-corrected Jaccard for saliency. These are proposals derived here.
- I found no paper that systematically compares localization metrics across CNN 7x7 vs ViT 14x14/16x16 grids while holding the model's evidence fixed.
