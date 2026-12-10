# Localization metrics for attribution and saliency maps against ground-truth masks or boxes

Context for the reader: the thesis scores per-image Jaccard between the top-N HiResCAM pixels (N = mask pixel count) and a union mask (gripper + object + goal outline; the goal is about 700 px, the gripper several thousand px, image 224 x 224 = 50,176 px), and is considering a threshold-free, mass-based measure.

Sourcing note: formulas marked "paper" were read from the PDF text (pdftotext) of the arXiv versions. Formulas marked "Quantus code" were read from the `main` branch source on GitHub (fetched 2026-12-10). Sources reached only through search-result summaries are labelled as such.

## Pointing game and energy-based pointing game

### Takeaway
The pointing game (Zhang et al. 2016) scores a hit when the single maximum of the map falls on any annotated instance of the cued category. The ground truth is enlarged by a 15 px tolerance so that coarse CAM maps compete fairly. A "difficult" subset is used because a center-pointing baseline already scores high. The energy-based variant (Score-CAM) replaces the argmax with the share of total saliency inside the box.

### Cited Findings
- **Definition (paper).** "We extract the maximum point on the top-down attention map. A hit is counted if the maximum point lies on one of the annotated instances of the cued object category, otherwise a miss is counted." Accuracy per category = #Hits / (#Hits + #Misses), and the overall score is the mean across categories. A hit on any instance means multi-instance ground truth is effectively a union. — [Zhang et al. 2016, arXiv:1608.00507, Sec. 4.1](https://arxiv.org/abs/1608.00507)
- **What the paper claims for it.** The pointing game "does not require highlighting the full extent of an object, and it does not account for the CNN model's classification accuracy… it purely compares the spatial selectiveness," and it "only involves minimum post-processing of the attention maps." — [Zhang et al. 2016](https://arxiv.org/abs/1608.00507)
- **Tolerance.** "we expand the groundtruth region by a tolerance margin of 15 pixels, so that the attention maps produced by CAM, which are only 7 pixels in the shortest dimension, can be more fairly compared." Images were up-sampled to 256 x 256. Gradient, Deconv and LRP maps were blurred with a Gaussian of σ = 0.02 · max{W, H} "since their maps tend to be sparse and noisy at the pixel level." — [Zhang et al. 2016](https://arxiv.org/abs/1608.00507)
- **Difficult subset.** "As the pointing game is trivial for images with large dominant objects… The difficult set includes images that meet two criteria: 1) the total area of bounding boxes (or segments in COCO) of the testing category is smaller than 1/4 the size of the image and 2) there is at least one other distracter category in the image." — [Zhang et al. 2016](https://arxiv.org/abs/1608.00507)
- **Center baseline.** A baseline "that points at image center" scores 69.5 % (all) / 42.6 % (difficult) on VOC07 and 27.7 / 19.4 on COCO. The best method, c-MWP on GoogleNet, scores 85.1 / 72.3 on VOC07; CAM on GoogleNet scores 80.8 / 61.9. — [Zhang et al. 2016, Table 1](https://arxiv.org/abs/1608.00507)
- **Quantus implementation (code).** `max_attribution = a_batch == a_batch.max(axis=-1, keepdims=True)`; `hit = np.any(s_batch * max_attribution, axis=-1)`. Ties count as a hit if any tied pixel lies in the mask. There is no tolerance or dilation in the code. The optional `weighted=True` sets `hit = 1 - |mask| / |image|` for hits, which down-weights large masks. An empty mask gives NaN. — [Quantus pointing_game.py](https://raw.githubusercontent.com/understandable-machine-intelligence-lab/Quantus/main/quantus/metrics/localisation/pointing_game.py)
- **Energy-based pointing game (paper).** The paper first binarizes "the input image with the bounding box of the target category, the inside region is assigned to 1 and the outside region is assigned to 0," then multiplies this with the saliency map point-wise and sums: Proportion = Σ_{(i,j)∈bbox} L^c_(i,j) / (Σ_{(i,j)∈bbox} L^c_(i,j) + Σ_{(i,j)∉bbox} L^c_(i,j)).
  - It uses 500 random ILSVRC-val images after "removing images where object occupies more than 50% of the whole image," with only one box for the target class.
  - Results: Score-CAM 63.7 %, Grad-CAM 48.1 %, Grad-CAM++ 49.3 %, Mask 56.1 %, RISE 36.3 %, Grad 41.3 %.
  - — [Wang et al. 2020 Score-CAM, arXiv:1910.01279, Table 2](https://arxiv.org/abs/1910.01279)
- **Arras et al. on the pointing game.** "a naive baseline pointing to the center of the image already performs well on the latter type of evaluation." — [Arras, Osman, Samek, CLEVR-XAI, arXiv:2003.07258, Sec. 2](https://arxiv.org/abs/2003.07258)
- **Meta-evaluation.** "Pointing-Game… performed poorly across all model architectures, with low adverse reactivity in the rankings (IEC) where Relevance Mass Accuracy… generally demonstrated higher performance." — [Hedström et al. 2023, MetaQuantus, TMLR, Sec. 6.1.3](https://arxiv.org/abs/2302.07265)

### Inferences
- Under a uniformly random argmax, the expected pointing-game hit rate equals the area fraction of the (dilated) mask. A 15 px tolerance around a thin 700 px outline would inflate its area several-fold, so the tolerance strongly changes the chance level for thin parts.
- The energy-based pointing game is the same quantity as Arras' relevance mass accuracy (and Kohlbrenner's µ) with a box in place of a mask. Score-CAM applied it to saliency maps that are non-negative by construction; the paper does not say how negative values would be handled.

### Gaps
- I did not re-read the IJCV 2018 journal version of Zhang et al., so I cannot confirm whether the tolerance or the difficult-set definition changed there.
- I did not verify whether Score-CAM clips negatives or normalizes the map before computing Proportion.

## Threshold-based box and mask IoU (CAM, Grad-CAM, WSOL), Otsu and mean thresholds

### Takeaway
CAM (20 % of max) and Grad-CAM (15 % of max) binarize the map at a fixed fraction of its maximum, keep the largest connected component and draw a box. Choe et al. (CVPR 2020) argue that any fixed threshold is misleading and replace it with threshold-free measures: PxAP for masks and MaxBoxAcc for boxes.

### Cited Findings
- **CAM (paper).** "we first segment the regions of which the value is above 20% of the max value of the CAM. Then we take the bounding box that covers the largest connected component in the segmentation map." — [Zhou et al. 2016, arXiv:1512.04150, Sec. 3.1](https://arxiv.org/abs/1512.04150)
- **Grad-CAM (paper).** "generate Grad-CAM maps for each of the predicted classes and binarize them with a threshold of 15% of the max intensity. This results in connected segments of pixels and we draw a bounding box around the single largest segment." Maps are up-sampled "to the input image resolution using bilinear interpolation." — [Selvaraju et al., arXiv:1610.02391v4, Sec. 4.1](https://arxiv.org/abs/1610.02391)
- **Choe et al., the case against a fixed threshold.** "WSOL methods threshold the score map at τ… τ is typically treated as a fixed value… or a hyperparameter to be tuned… We argue that the former is misleading because the ideal threshold τ depends heavily on the data and model architecture." Score maps are min-max normalized per image. — [Choe et al. 2020, "Evaluating Weakly Supervised Object Localization Methods Right", arXiv:2001.07437](https://arxiv.org/abs/2001.07437)
- **PxAP (paper).** PxPrec(τ) = |{s_ij ≥ τ} ∩ {T_ij = 1}| / |{s_ij ≥ τ}|; PxRec(τ) = |{s_ij ≥ τ} ∩ {T_ij = 1}| / |{T_ij = 1}|; PxAP := Σ_l PxPrec(τ_l)(PxRec(τ_l) − PxRec(τ_{l−1})), the area under the pixel precision-recall curve. The paper contrasts this with "single-number measures like mask-wise IoU." — [Choe et al. 2020](https://arxiv.org/abs/2001.07437)
- **MaxBoxAcc (paper).** BoxAcc(τ, δ) = (1/N) Σ_n 1[IoU(box(s(X^(n)), τ), B^(n)) ≥ δ]; MaxBoxAcc(δ) := max_τ BoxAcc(τ, δ) with δ = 0.5. MaxBoxAccV2 averages over δ ∈ {0.3, 0.5, 0.7} and considers all boxes, not only the largest connected component. Their Fig. 4 example gives optimal τ* of 0.15 / 0.25 / 0.35 for CAM / HaS / ACoL: "Measuring performance at a fixed threshold τ can lead to a false sense of improvement." — [Choe et al. 2020](https://arxiv.org/abs/2001.07437)
- **Arras et al. on IoU-type metrics.** "the IoU type of metric favors a relevance distribution that fully covers the object's surface in the image, while a trained classifier might as well rely on parts of this area to make its decision." — [Arras et al., arXiv:2003.07258, Sec. 2](https://arxiv.org/abs/2003.07258)
- **Otsu and mean thresholds (search-result summaries; not read in full).**
  - Winsor-CAM binarizes saliency maps with Otsu's method before IoU, arguing that a fixed 0.5 threshold implicitly assumes sigmoid-like heatmap values. — [Winsor-CAM, arXiv:2507.10846](https://arxiv.org/pdf/2507.10846)
  - The cheXlocalize toolkit uses Otsu by default, with a tunable threshold as an option. — [rajpurkarlab/cheXlocalize](https://github.com/rajpurkarlab/cheXlocalize/)
  - The "mean" thresholds in use vary: one saliency-alignment study uses (min + max)/2 and cites earlier work using mean + 1 SD. — [Graphical Perception of Saliency-based Model Explanations, arXiv:2406.07702](https://arxiv.org/pdf/2406.07702)

### Inferences
- The thesis' "top-N pixels with N = |mask|" rule is a size-adaptive threshold. The mask size sets the threshold, not the map's maximum, so it avoids the fixed-fraction problem Choe et al. describe. It still makes the score depend on the mask's area and shape.
- PxAP is a threshold-free alternative that still scores pixel sets. Its chance level is the mask's area fraction, so per-part values remain size-dependent.

### Gaps
- I did not verify the Otsu and mean-threshold usage beyond the search summaries.
- I found no source that compares Otsu, mean and fixed-fraction thresholds head to head on CAM maps.
- I found no canonical definition of a metric named "MaskIoU" in the XAI localization literature. It appears to be an informal name for mask IoU after thresholding.

## Relevance mass accuracy and relevance rank accuracy (Arras, Osman, Samek, CLEVR-XAI)

### Takeaway
Mass accuracy is the share of total relevance inside the ground-truth mask. Rank accuracy is the share of the K = |GT| top-ranked pixels that fall inside GT. Both deliberately avoid binarizing the map and avoid requiring full coverage. Rank accuracy had lower variance because it is insensitive to a few extreme outliers. Grad-CAM scored worst of all methods on both.

### Cited Findings
- **Mass accuracy (paper, Eq. 1–2).** Mass Accuracy = R_within / R_total, where R_within = Σ_{k=1}^{|GT|} R_{p_k} s.t. p_k ∈ GT and R_total = Σ_{k=1}^{N} R_{p_k}. — [Arras et al., arXiv:2003.07258v2, Sec. 3.5](https://arxiv.org/abs/2003.07258) (published in Information Fusion, 2022)
- **Rank accuracy (paper, Eq. 3–4).** "Let K be the size of the ground truth mask. Get the K highest relevance values. Then count how many of these values lie within the ground truth pixel locations, and divide by the size of the ground truth." P_topK = {p_1, …, p_K | R_p1 > R_p2 > … > R_pK}; Rank Accuracy = |P_topK ∩ GT| / |GT|. — [Arras et al.](https://arxiv.org/abs/2003.07258)
- **Rationale (paper).** The metrics "only assume the 'major' part of the relevance should lie inside the ground truth mask, either in terms of relevance mass or in terms of relevance ranking (hence our metrics do not require the heatmap to be binarized and to closely match the ground truth surface, as is the case for example for metrics typically used for weak object localization)." Both lie in [0, 1]. — [Arras et al., Sec. 3.5](https://arxiv.org/abs/2003.07258)
- **The heatmap must be positive (paper).** The metrics require "a 2D positive-valued image with a single channel". Channels are pooled by one of ten rules: sum,pos; sum,abs; l1-norm; max-norm; l2-norm; l2-norm-sq; and ReLU-first variants. For each method and metric they report the best pooling; max-norm was best for rank accuracy for all methods. Grad-CAM's heatmap "is already 2D and positive." — [Arras et al., Sec. 3.4, 5](https://arxiv.org/abs/2003.07258)
- **Which metric is more reliable (paper).** "for the mass metric the variances are higher than for the rank metric. This is to be expected since for the rank metric only the pixels' relevance ordering matters, and if a few outliers exist in the relevance heatmap with very high values which are located outside the ground truth mask, this metric will be less affected… the rank accuracy will rather reflect the global ordering pattern… the mass accuracy will be more sensitive to reveal the local position of a few pixels with very high relevance values." — [Arras et al., Sec. 5](https://arxiv.org/abs/2003.07258)
- **Grad-CAM results (paper).**
  - "Grad-CAM and Deconvnet are by far the worst performing methods… Grad-CAM's internal computation resembles an averaged Gradient times Input in the CNN's last layer feature maps: the gradient information is diluted through the average pooling operation."
  - On GT Single Object, Grad-CAM's mass accuracy is 0.09 (median 0.05) and its rank accuracy 0.17 (median 0.01). LRP scores 0.85 / 0.72.
  - — [Arras et al., Tables 2–3](https://arxiv.org/abs/2003.07258)
- **Mask size matters (paper).** When only targets with more than 1,000 pixels are kept, Grad-CAM rises to mass 0.29 and rank 0.55, and Gradient to 0.82 / 0.55. The paper says relevance accuracy "is not a static value that only depends on the XAI method's quality, but also reflects the model's confidence… or the difficulty." — [Arras et al., Tables 2–3, Sec. 5](https://arxiv.org/abs/2003.07258)
- **Multi-object masks (paper).** Masks are built at several levels of discriminativeness:
  - CLEVR-XAI-simple: GT Single Object and GT All Objects.
  - CLEVR-XAI-complex: GT Unique ("based on the union of the output of all unique functions"), GT Unique First-non-empty, GT Union ("union of all sets of objects returned by every function"), and GT All Objects.
  - Multi-object ground truth is always a union mask scored as one set. GT All Objects serves as a "weak sanity check" of objects vs. background.
  - — [Arras et al., Sec. 3](https://arxiv.org/abs/2003.07258)
- **Quantus rank accuracy (code).** K is implicit: `s_mask` holds `s_sum` leading Trues, where `s_sum` is the mask size. `rank_accuracy = (choice_s_batch * s_mask).sum(-1) / s_mask.sum(-1)`. Ties go by `np.argsort(-a)` with no stated tie rule. An empty mask gives NaN. — [Quantus relevance_rank_accuracy.py](https://raw.githubusercontent.com/understandable-machine-intelligence-lab/Quantus/main/quantus/metrics/localisation/relevance_rank_accuracy.py)
- **Quantus mass accuracy (code).** `r_within = (a*s).sum(-1)`, `r_total = a.sum(-1)`, `mass_accuracy = r_within / r_total`. The docstring says "sum of overall positive attributions," but `evaluate_batch` does not clip negatives itself. Clipping or abs comes from the base-class `abs`/`normalise` options. — [Quantus relevance_mass_accuracy.py](https://raw.githubusercontent.com/understandable-machine-intelligence-lab/Quantus/main/quantus/metrics/localisation/relevance_mass_accuracy.py)
- **Meta-evaluation.** In MetaQuantus, "Relevance Rank Accuracy… and Top-K Intersection… showed the highest scores with narrow margins". The localisation category as a whole shows "a deficiency in terms of adversary reactivity, possibly due to their dependency on the segmentation mask". — [Hedström et al. 2023](https://arxiv.org/abs/2302.07265)

### Inferences
- **Top-N Jaccard is a monotone transform of rank accuracy.** With top-N pixels where N = |GT|, the predicted set and the mask have equal size K. Let I be their intersection. Then Jaccard = I / (2K − I) and rank accuracy r = I / K, so **Jaccard = r / (2 − r)**. The thesis' per-image Jaccard is therefore a monotone transform of Arras' relevance rank accuracy: r = 0.90 gives J = 0.82, and r = 0.5 gives J = 0.33. Rankings agree; magnitudes do not.
- **Random baselines.**
  - Rank accuracy: for a random ranking, E[r] = K/N, the mask's area fraction.
  - Mass accuracy: for a uniform map, the score equals K/N.
  - For the thesis, a 700 px goal outline has a chance level of 1.4 %, and a 5,000 px gripper about 10 %.
- **Union masks hide per-part behaviour.** With a union mask, mass and rank accuracy are dominated by the largest part. Mass on the gripper alone can produce a high union score while the goal outline gets nothing. Arras et al. never decompose union masks into per-part scores.
- **Thin masks under coarse maps.** For a smooth, bilinearly upsampled CAM (HiResCAM on a 14 x 14 or 16 x 16 grid gives cells of 14–16 px), a thin outline cannot be covered by the top-K pixels. A blob is wider than the outline's stroke, so some top pixels fall beside it. Both rank and mass accuracy are bounded well below 1 for thin parts. This is a resolution limit, not necessarily a localization failure, and it is the problem Zhang et al.'s 15 px tolerance was introduced for.

### Gaps
- Arras et al. do not report random-baseline values or per-object scores. The baselines above are derived, not cited.
- I did not check whether the published Information Fusion version changed any numbers from arXiv v2.

## Quantus and related localisation metrics: Top-K Intersection, AUC, Attribution Localisation, Focus, GridPG

### Takeaway
Most toolkit localisation metrics are variants of four ideas:
- the inside/total mass ratio: Kohlbrenner µ and µw, Arras mass accuracy, the energy pointing game, Focus, GridPG;
- top-k overlap: rank accuracy, Top-K Intersection;
- the argmax hit: the pointing game;
- threshold-free ranking: ROC AUC, PxAP.

Only Kohlbrenner's µw and Quantus' `concept_influence` and weighted pointing game explicitly correct for mask size.

### Cited Findings
- **Attribution Localisation (paper, Eq. 5).** µ = R_in / R_tot; µ_w = µ · S_tot / S_in. "R_in is the sum of positive relevance in the bounding box, R_tot the total sum of positive relevance in the image and S_in and S_tot are the size of the bounding box and the image respectively, in pixels."
  - "Since the ratio S_tot/S_in is always greater than or equal to 1 and increases for smaller objects, µw puts additional emphasis on measuring the outcome for small bounding box sizes."
  - "The inside-total relevance ratio highly depends on the size of the bounding box." They also report µ restricted to boxes covering ≤ 25 % and ≤ 50 % of the image.
  - — [Kohlbrenner et al. 2020, arXiv:1910.09840, Sec. III-C, IV-C](https://arxiv.org/abs/1910.09840)
- **Attribution Localisation (Quantus code).**
  - Clips to positive when `positive_attributions`, then computes `inside_attribution / (total_attribution + 1e-9)`. `weighted=True` multiplies by `ratio = size_bbox / size_data`, which is the inverse of the paper's S_tot/S_in. That would down-weight small masks rather than up-weight them.
  - `max_size` only warns. Scores above 1 are set to NaN.
  - `size_data = x_batch[2:].size` looks like a slicing bug: it slices the batch axis.
  - Both discrepancies are my reading of the code, not confirmed by the maintainers.
  - — [Quantus attribution_localisation.py](https://raw.githubusercontent.com/understandable-machine-intelligence-lab/Quantus/main/quantus/metrics/localisation/attribution_localisation.py)
- **Top-K Intersection (Quantus code, Theiner et al. 2022).** Takes the top k pixels (default k = 1000, stable argsort; normalised by max by default) and returns the fraction inside the mask: `tki = s_sorted[:, :k].mean(-1)`. With `concept_influence=True`, `tki *= n_features / s_sums`, i.e. divided by the mask's area fraction: an enrichment ratio. — [Quantus top_k_intersection.py](https://raw.githubusercontent.com/understandable-machine-intelligence-lab/Quantus/main/quantus/metrics/localisation/top_k_intersection.py)
- **AUC (Quantus code, after Fawcett 2006).** `fpr, tpr, _ = roc_curve(y_true=s, y_score=a); score = auc(fpr, tpr)` per image, on the flattened binary mask and attribution. It is "a ranking metric" and NaN for an empty mask. — [Quantus auc.py](https://raw.githubusercontent.com/understandable-machine-intelligence-lab/Quantus/main/quantus/metrics/localisation/auc.py)
- **Focus (paper, Eq. 1).** The input is a 2 x 2 mosaic with two images of the target class and two of other classes. F(m) = (R_c(img1) + R_c(img2)) / R_c(m), "where R_c(r) is the sum of positive relevance toward class c on the region of the mosaic r." Negative relevance is "treated as 0." It is interpreted "as a precision of the relevance". "The lower bound… is proportional to the number of pixels lying on visual evidence." — [Arias-Duart et al., arXiv:2109.15035, Sec. 3.4](https://arxiv.org/abs/2109.15035)
- **GridPG (paper, Eq. 1).** L_i = Σ_{p∈x_i} A⁺(p) / Σ_{j=1}^{n²} Σ_{p∈x_j} A⁺(p). "An 'optimal' attribution map would thus yield L_i = 1, while uniformly distributing attributions would yield L_i = 1/n²."
  - Rao et al. upsample coarse maps "using bilinear interpolation" and note that, in DiFull, degradations "for other layers can be attributed to the applied upsampling."
  - Gaussian smoothing of IxG and IntGrad "significantly improves" localization even though "smoothing leaks attributions across grid boundaries".
  - Methods should be compared at the same layer (ML-Att), since "different methods are applied at different layers, which skews any comparison."
  - — [Rao, Böhle, Schiele, CVPR 2022, arXiv:2205.10435, Sec. 3.1.1, 5](https://arxiv.org/abs/2205.10435)
- **Mask-size dependence (meta-evaluation).** "If the segmentation mask (relative to the object of interest, or the input) is large enough, high localisation scores are attainable irrespective of the 'quality' of the explanation (Kohlbrenner et al., 2020)." On cMNIST, which has smaller boxes, disruption had a larger effect. — [Hedström et al. 2023, Sec. 6.1.2](https://arxiv.org/abs/2302.07265)
- **Tomsett et al. 2020 ("Sanity checks for saliency metrics", AAAI)** apply psychometric reliability statistics (inter-rater via Krippendorff's α, internal consistency) to perturbation-based faithfulness metrics such as AOPC. They note they lack "ground-truth saliency maps." The paper does not analyse mask-based localization metrics. — [Tomsett et al., arXiv:1912.01451](https://arxiv.org/abs/1912.01451)

### Inferences
- **Size-corrected versions of the thesis' measures.** Dividing by the mask's area fraction gives an enrichment score with a chance level of 1:
  - for top-N overlap, divide rank accuracy r by K/N;
  - for mass accuracy, this gives Kohlbrenner's µw.

  Enrichment is unbounded above (maximum N/K, about 72 for a 700 px goal). This makes small parts dominate means, so report medians or log-enrichment.
- **ROC AUC as the threshold-free alternative.** Its chance level is 0.5 for any mask size, and it depends only on ranks, so it is invariant to how the CAM is scaled. It still penalizes a smooth blob next to a thin outline.
- **Per-part scoring of the mask.** Mass splits additively: the union's mass share equals the sum of the per-part mass shares, provided the parts do not overlap. Per-part mass shares (gripper / object / goal / background) therefore sum to 1 and give a decomposition that top-N Jaccard cannot give.

### Gaps
- I did not read the Quantus `Focus` implementation or the `normalise`/`abs` defaults in the base `Metric` class.
- I did not read Theiner et al. 2022 directly. The Top-K Intersection definition comes from Quantus code only.
- I found no published study of localization metrics specifically for thin or outline-shaped masks, or for HiResCAM.
- Unverified (training memory, not checked): Zhang et al. 2018 (IJCV) reportedly also introduced a difficult-set protocol for COCO; Gomez et al. and other critiques of CAM upsampling exist.
