# How RL and robot-manipulation papers quantitatively score saliency/attention against task-relevant masks

Method note: primary PDFs (arXiv) were downloaded and searched as full text with pdftotext. Line-level quotes below come from those texts. No official code repositories could be inspected (one guessed repository URL returned 404), so every threshold below is as stated in the paper unless marked otherwise.

## Which RL/robotics papers measure saliency-mask agreement quantitatively?

### Takeaway
Very few do it with a pixel mask. Among the papers checked, only two compute a number for map vs. mask on robot or control images, and neither uses a top-k Jaccard. Tsagkas et al. (AFA, 2025) report the share of attention mass inside SAMv2 masks of the arm and the objects, without thresholding, plus attention entropy. Burns et al. (2023) compute a ViT-attention Jaccard, but on PASCAL VOC and not on robot images. SGQN, SVEA/SODA, MaDi, VAI (Wang et al.), Greydanus, Theia and the earlier Tsagkas paper (arXiv 2502.03270) show masks or maps only qualitatively. Outside robotics, quantitative comparisons are against human labels or gaze: SARFA scores pieces against an expert-labelled chess dataset (ROC/AUC); Guo et al. 2021 compare Atari agents to predicted human gaze with CC and KL. Fidelity is measured separately (Huber et al.: sanity checks and insertion AUC; Atrey et al.: counterfactual interventions).

### Cited Findings
**Tsagkas et al., AFA (arXiv 2511.10762, "Attentive Feature Aggregation or: How Policies Learn to Stop Worrying about Robustness...")**: the closest precedent to the thesis setup.
- Map type: attention maps "extracted from the studied ViTs" (raw PVR attention and PVR+AFA attention), computed on "the provided expert demonstrations" — [arXiv 2511.10762](https://arxiv.org/abs/2511.10762)
- Metric 1: "average attention mass that falls within the robot arm and objects of interaction. For this, we extracted the masks using SAMv2". Reported "very strong positive correlation (ρ = 0.81) between this metric and the OOD performance". Fig. 5's x-axis is "Average Attention Mass (%)", ranging roughly 10–40 % — [arXiv 2511.10762](https://arxiv.org/abs/2511.10762)
- Metric 2: "we measure how much targetted the attention is, by computing the entropy of the attention heatmap … very strong negative correlation (ρ = −0.87) between the entropy and the OOD success rate" — [arXiv 2511.10762](https://arxiv.org/abs/2511.10762)
- No threshold: mass-in-mask is a soft measure. The mask is a single union of arm and interaction objects, with no per-part scores reported. The paper text found does not specify resolution or upsampling — [arXiv 2511.10762](https://arxiv.org/abs/2511.10762)
- The AFA paper says it "stems from a split" of the earlier work arXiv 2502.03270. The current version of that paper (retitled "The Temporal Trap: Entanglement in Pre-Trained Visual Representations…") has no saliency or mask metric in its text — [arXiv 2502.03270](https://arxiv.org/abs/2502.03270)

**Burns et al. 2023, "What makes pre-trained visual representations successful for robust manipulation?" (arXiv 2312.12444)**
- Map: "We evaluate the Jaccard index of an interpolated attention map averaged across heads in the last attention block at the [CLS] token." Applies to ViTs only; ResNets get no Jaccard score and are analysed with shape bias instead — [arXiv 2312.12444](https://arxiv.org/abs/2312.12444)
- Definition (App. A.8): "We denote this nonlinear, deterministic transform as M … we compute the Jaccard index by calculating the mIoU on the PASCAL VOC validation set … J = E_DPascal[|A∩B| / |A∪B|], where A is a shorthand for positive classification for the target class by M(ϕ(·)) and B is a shorthand for positive label for the target class. J is evaluated pixel-wise." The masks are therefore PASCAL VOC ground-truth segmentations, not robot scenes — [arXiv 2312.12444](https://arxiv.org/abs/2312.12444)
- Result: "There is a strong positive correlation between Jaccard index and OOD performance both in terms of rank correlation and the coefficient of determination" for ViTs. The fits use R² and Spearman ρ, with separate trend lines for ViTs and ResNets. The score also predicted real-world ALOHA performance (MVP vs. MoCo-v3, ViT-B) — [arXiv 2312.12444](https://arxiv.org/abs/2312.12444)
- The threshold used inside M is not stated in the text I extracted.

**SGQN, Bertoin et al. 2022 (arXiv 2209.09203)**
- No map-vs-ground-truth metric and no metric named "fidelity" (a full-text search for "fidelity" found none). Saliency serves as a training signal and for qualitative figures: "Figure 5 shows an example of the binarized attribution maps … the attributions of the agent trained with SGQN are precisely located on the important information" — [arXiv 2209.09203](https://arxiv.org/abs/2209.09203)
- Binarization (exact): "Mρ(Q,s,a)_j = 1 if attribution pixel M(Q,s,a)_j belongs to the ρ-quantile of highest values for M(Q,s,a), and 0 otherwise." Map: guided backpropagation of Q (vanilla gradient ∂Q/∂s also discussed), at input resolution — [arXiv 2209.09203](https://arxiv.org/abs/2209.09203)
- ρ = 0.95 (Walker walk/stand, Finger spin) and 0.98 (Cartpole, Ball in cup), "selected after a quick visual search". The authors justify 0.98 by noting that those tasks' "ratio of foreground/background pixels is smaller". ρ = 0.95 on those tasks performed slightly worse (Ball in cup easy: 950 ± 24 vs. 905 ± 39) — [arXiv 2209.09203](https://arxiv.org/abs/2209.09203)
- The quantile is fixed per environment, not matched to object size per image. The authors note that hard thresholding "is not strictly necessary … one could turn to a normalization of the attribution map, such as a softmax" — [arXiv 2209.09203](https://arxiv.org/abs/2209.09203)
- MaDi lists `sgqn_quantile` 0.95 or 0.98 as SGQN's baseline hyperparameter, and DeGuV describes it as "often set to 95%-98%" — [MaDi arXiv 2312.15339](https://arxiv.org/abs/2312.15339); [DeGuV arXiv 2509.04970](https://arxiv.org/abs/2509.04970)

**MaDi, Grooten et al. 2024 (arXiv 2312.15339)**: only qualitative mask figures, no IoU against ground truth. The masks "are trained without any additional segmentation labels". One figure note: "this is a preprogrammed mask based on RGB thresholds, not made by MaDi" — [arXiv 2312.15339](https://arxiv.org/abs/2312.15339)

**Wang et al., VAI ("Unsupervised visual attention and invariance for RL", arXiv 2104.02921)**: thresholds its own foreground map ("We further threshold it to obtain the foreground mask D(o_t)", with a distance threshold of 0.08). No IoU against ground truth was found in the text — [arXiv 2104.02921](https://arxiv.org/abs/2104.02921)

**Theia (arXiv 2407.20179)**: no saliency/mask agreement metric found in the text — [arXiv 2407.20179](https://arxiv.org/abs/2407.20179)

**Greydanus et al. 2018 (arXiv 1711.00138)**
- Perturbation saliency: Φ(I_t,i,j) = I_t ⊙ (1−M(i,j)) + A(I_t, σ_A=3) ⊙ M(i,j), with M a 2-D Gaussian with σ² = 25. S_π(t,i,j) = ½‖π_u(I_1:t) − π_u(I′_1:t)‖², computed on logits ("Logits, in lieu of softmax output π gave sharper saliency maps") — [arXiv 1711.00138](https://arxiv.org/abs/1711.00138)
- Resolution: "computing a saliency score for i mod k and j mod k (in other words, patches of k = 5 pixels) … For visualization, we upsampled these maps to the full resolution". Evaluation was qualitative, plus a non-expert human study. No mask metric — [arXiv 1711.00138](https://arxiv.org/abs/1711.00138)

**Puri et al. 2020, SARFA (arXiv 1912.12191)**: a ground-truth relevance benchmark, but in chess.
- "Chess saliency dataset … 100 chess puzzles … three human experts (ELO > 2200) … mark the pieces that are important … majority vote." Each method "generates a list of squares and a score … We scale the scores between 0 and 1 to generate ROC curves." Units are discrete pieces, not pixels, and there is no threshold because the ROC sweeps all of them. SARFA's AUC is 0.92, unchanged when a non-salient piece is removed (robustness check) — [arXiv 1912.12191](https://arxiv.org/abs/1912.12191)

**Guo et al. 2021, "Machine versus Human Attention in Deep RL Tasks" (arXiv 2010.15942)**
- Greydanus perturbation saliency on PPO agents, normalized to sum to one (P(i,j) = S(i,j)/Σ S). Compared with a human gaze-prediction network's map Q using CC = cov(P,Q)/(σ_P σ_Q) ("penalizes false positives and false negatives equally") and KL(P,Q) = Σ Q log(Q/(P+ε)), which is "sensitive to false negatives if we treat human attention as the ground truth". 100 images are sampled per game. Human CC/KL correlates with game score (Pearson 0.813/0.790) — [arXiv 2010.15942](https://arxiv.org/abs/2010.15942)

**Huber et al. 2022, "Benchmarking perturbation-based saliency maps for explaining Atari agents" (arXiv 2101.07312)**: fidelity, not localization. They run Adebayo cascading-randomization sanity checks, starting from the output layer, with Spearman rank correlation, SSIM and Pearson between the original and randomized maps over 1,000 states per game. They also use an insertion metric (Petsiuk et al.) with AUC, and argue for insertion over deletion for perturbation-based maps. Note: "Tomsett et al. [2020] found that the choice of perturbation has a high impact on the result of the metric" — [arXiv 2101.07312](https://arxiv.org/abs/2101.07312)

**Atrey et al. 2020, "Exploratory not explanatory" (arXiv 1912.05743)**: saliency explanations in deep RL are "often unfalsifiable and can be highly subjective". The paper proposes counterfactual interventions on game state (distortion, semantics-preserving and fat-hand interventions) to test hypotheses drawn from saliency maps. Pixel interventions "change the image in a way that is inconsistent with the" generative process — [arXiv 1912.05743](https://arxiv.org/abs/1912.05743)

**Search for robotics/sim-to-real saliency-vs-mask metrics.** A broad search found nothing that scores a manipulation policy's saliency against an object mask, in sim-to-real or otherwise. DeGuV (arXiv 2509.04970) shows task-relevant masks on a real Franka only qualitatively. "Dynamic Object Masks as Goal Representations" (arXiv 2510.06277) uses masks as inputs and reports success rate — [DeGuV](https://arxiv.org/abs/2509.04970); [arXiv 2510.06277](https://arxiv.org/abs/2510.06277)

### Inferences
- The thesis' per-image top-k Jaccard of HiResCAM against a gripper+object+goal mask, on twin sim/real images, has no direct precedent among the papers checked. The nearest precedents are AFA (soft mass in a SAMv2 mask of arm + objects, correlated with OOD success) and Burns (attention Jaccard correlated with OOD success, but on PASCAL). Reporting mass-in-mask alongside Jaccard would allow a direct comparison with AFA's ρ = 0.81.
- Thresholding conventions vary: a fixed top quantile per environment (SGQN, 95–98 %, set by eye); attention-mass fraction thresholds (DINO-style, likely the source of Burns' M); and no threshold at all (AFA mass, Guo CC/KL, SARFA ROC). Matching the top-k count to the mask size is a principled choice that removes the free ρ. Under that choice, Jaccard equals precision and recall at k (|top-k ∩ mask| / k), so a uniform random map scores about |mask|/(2N − |mask|). That chance level should be reported per image, because it depends on mask size.

### Gaps
- The binarization M inside Burns et al. is not given in the extracted text. It probably follows DINO's protocol of keeping 60 % of the attention mass on PASCAL VOC12, but this is unverified: the code was not found and that recollection was not confirmed in this session.
- Whether AFA's attention-mass figure uses per-head or averaged maps, its resolution and upsampling, and whether the robot arm and objects are scored separately: not specified in the extracted text, and the code was not checked.
- SVEA/SODA (Hansen et al.) and the DMControl Generalization Benchmark: their PDFs were not checked. From the SGQN/MaDi comparisons, these works present saliency only qualitatively, but this is unverified.
- "Spectrum Random Masking", R3M, VC-1 and PVR (Parisi et al.): not checked for mask metrics (the downloaded arXiv IDs for Spectrum Random Masking were wrong).
- The "fidelity" metric attributed to SGQN does not exist in the SGQN paper (full-text search). It may come from a follow-up or a different paper, which I could not identify.
- RL-IAC (arXiv 1804.00435) and ViSaRL (human-saliency-guided RL; Kinova arm) appeared in search results but were not read.

## Exact formula and threshold for each; how multi-part masks of very different sizes are handled

### Takeaway
No paper checked handles multi-part masks with very different part sizes explicitly. All use a single union mask (AFA: arm + objects; SARFA: the set of salient pieces) or a per-class mask (Burns/PASCAL). None reports per-part scores or size weighting. Thresholds are a per-environment quantile (SGQN), threshold-free soft measures (AFA mass and entropy, Guo CC/KL, SARFA ROC/AUC) or an unspecified binarization (Burns).

### Cited Findings
- SGQN: top-(1−ρ) quantile per image, ρ fixed per environment (0.95/0.98). The choice depends on the foreground/background ratio ("for which the ratio of foreground/background pixels is smaller"). The authors anticipate that with "more complex important objects moving across the screen, the necessary threshold for ρ could be lowered" — [arXiv 2209.09203](https://arxiv.org/abs/2209.09203)
- AFA: fraction of total attention inside the union mask (arm + interaction objects, SAMv2). Entropy of the heatmap as a separate focus measure — [arXiv 2511.10762](https://arxiv.org/abs/2511.10762)
- Burns: per-class pixel-wise IoU averaged over PASCAL VOC val (mIoU), using the last block's CLS attention averaged across heads and interpolated to image size — [arXiv 2312.12444](https://arxiv.org/abs/2312.12444)
- SARFA: per-piece scores scaled to [0,1], ROC against the majority-vote expert set (AUC 0.92) — [arXiv 1912.12191](https://arxiv.org/abs/1912.12191)
- Guo: CC and KL between sum-normalized maps — [arXiv 2010.15942](https://arxiv.org/abs/2010.15942)

### Inferences
- With a union mask of a large gripper, a medium object and a small goal marker, a top-|mask| Jaccard can be satisfied almost entirely by the gripper. Without per-part recall (|top-k ∩ part| / |part|) or per-part mass, the score cannot show whether the small goal marker is attended. No checked paper addresses this; per-part breakdowns would be a methodological addition.

### Gaps
- No source was found that weights mask parts by size or reports per-part localization in RL/robotics.

## Reported pitfalls and caveats

### Takeaway
The pitfalls the sources report: threshold sensitivity (SGQN), the effect of perturbation choice on fidelity metrics (Huber/Tomsett), coarse maps upsampled from strided computation (Greydanus k = 5), logits vs. softmax changing sharpness (Greydanus), unfalsifiability and subjectivity (Atrey), and map randomness early in training (SGQN App. G). The need for sanity checks follows from Adebayo et al., as applied to RL by Huber et al.

### Cited Findings
- Threshold sensitivity: ρ affects performance and "is worth fine-tuning"; it is chosen by visual inspection — [arXiv 2209.09203](https://arxiv.org/abs/2209.09203)
- Early-training maps: "Initial saliency maps are likely to appear random … when thresholded, these saliency maps are likely to yield pixels that are uniformly spread across the image" — [arXiv 2209.09203](https://arxiv.org/abs/2209.09203)
- Resolution: Greydanus computes saliency on a 5-pixel stride and upsamples for display. Logits gave sharper maps than softmax outputs — [arXiv 1711.00138](https://arxiv.org/abs/1711.00138)
- Perturbation choice changes fidelity metrics strongly; some saliency methods fail the parameter-randomization sanity checks — [arXiv 2101.07312](https://arxiv.org/abs/2101.07312)
- Saliency-derived explanations are "often unfalsifiable and can be highly subjective"; pixel-level interventions produce off-manifold images — [arXiv 1912.05743](https://arxiv.org/abs/1912.05743)
- CC penalizes false positives and false negatives equally, while KL penalizes only missed ground-truth regions. Guo et al. treat human gaze as a sufficient but not necessary indicator of importance — [arXiv 2010.15942](https://arxiv.org/abs/2010.15942)
- Burns concedes that a Jaccard-based predictor "would be less predictive for object-level distribution shift" and tests this with increasing numbers of distractors (it still held) — [arXiv 2312.12444](https://arxiv.org/abs/2312.12444)

### Inferences
- For HiResCAM on coarse grids (14×14 for ViT-S/14 and R3M layer 3, 7×7 for R3M layer 4), bilinear upsampling spreads mass into blobs about one grid cell wide. Top-|mask| selection then picks pixels around small parts such as the goal marker, which caps the achievable Jaccard per encoder grid size. The same argument underlies Greydanus' stride caveat and SGQN's foreground-ratio-dependent ρ. A per-encoder ceiling (for example, the Jaccard of the mask downsampled to the grid and upsampled again) would separate resolution effects from attention effects.
- Sim and real images of the same state can differ in mask size (segmentation quality), which shifts the chance level of a top-|mask| Jaccard. Reporting chance-corrected scores or mass-in-mask guards against this.

### Gaps
- No paper found evaluates attention-mask agreement on paired sim/real twin images, so no reported sim-to-real pitfalls exist to cite.
- Border artifacts in CAM-type maps for RL policies: no RL/robotics source found that reports them.
