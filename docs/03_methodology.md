# Methodology — Video Action Recognition (Sports)

This project ships **two** model tracks:

1. **Notebook fallback** — runs in **Dataiku DSS** without GPU. Per-frame HOG + temporal mean+std pooling + sklearn LR. This is what the four notebooks demonstrate.
2. **Production track** — documented here; uses SlowFast + VideoMAE + pose / object fusion.

---

## 1. EDA plan
- Class balance over the five action labels.
- Mean-frame per class — visualises the static-vs-moving signature of each class.
- Per-class frame-difference energy curve $E(t) = \|f_t - f_{t-1}\|_2$ over $t = 1, \ldots, T-1$.
- Per-class centroid trajectory (where the foreground moves over time).

## 2. Feature engineering (notebook fallback)

Each clip is a stack $f_1, \ldots, f_T \in \mathbb{R}^{H \times W \times 3}$ with $T=16$.

### 2.1 Per-frame HOG
For each frame $f_t$ compute $\phi_t = \text{HOG}(f_t)$ via skimage with $9$ orientations, $8\times8$ pixels per cell, $2\times2$ cells per block.

### 2.2 Temporal pooling
$$ \mu = \frac{1}{T} \sum_{t=1}^T \phi_t, \qquad \sigma = \sqrt{\frac{1}{T} \sum_{t=1}^T (\phi_t - \mu)^2} $$

Final feature: $\Phi_{\text{clip}} = [\mu, \sigma] \in \mathbb{R}^{2d_{\text{HOG}}}$.

### 2.3 Motion-signature features (cheap, optional)
- **Centroid trajectory length** — total Euclidean distance the foreground centroid moves across $T$ frames.
- **Dominant-direction angle** — angle of the principal eigenvector of the centroid-trajectory covariance.
- **Rotational variance** — variance of $\arctan2(y_t - \bar y, x_t - \bar x)$ over $t$, captures spinning vs translating motion.
- **Frame-difference energy** — mean of $\|f_{t+1} - f_t\|^2$ over $t$.

These four scalars are concatenated to $\Phi_{\text{clip}}$.

## 3. Classifier (notebook fallback)

Multinomial logistic regression over the five classes:

$$ p(y = k \mid \Phi) = \frac{\exp(w_k^\top \Phi + b_k)}{\sum_{j=1}^5 \exp(w_j^\top \Phi + b_j)}. $$

Trained with L2 regularization, balanced class weights, and isotonic calibration on a held-out fold.

## 4. Cross-validation
- 5-fold stratified by `action_label`.
- Held-out 20% test set, never touched until `04_eval.ipynb`.

## 5. Production track (documented, not implemented in notebooks)

### 5.1 SlowFast (Feichtenhofer et al. 2019)
Two parallel 3D-CNN pathways: a **slow** pathway (low frame-rate, high channels) captures spatial semantics, and a **fast** pathway (high frame-rate, low channels) captures temporal motion. Lateral connections fuse them.

### 5.2 VideoMAE (Tong et al. 2022)
Masked-autoencoder pre-training on raw video tubes; a vision transformer backbone is fine-tuned on the action-label classifier head. Achieves state-of-the-art on Kinetics-400.

### 5.3 Pose / object fusion
Per-frame pose keypoints $K_t \in \mathbb{R}^{17 \times 2}$ from MediaPipe Pose (or OpenPose) → temporal aggregation → keypoint-velocity features. Per-frame object-detection bbox classes from YOLO. These features are concatenated with the SlowFast / VideoMAE backbone embedding before the final classifier head.

### 5.4 Late fusion classifier
$$ p(y \mid \text{clip}) = \text{softmax}\!\left(W_{\text{back}} \cdot e_{\text{back}} + W_{\text{pose}} \cdot e_{\text{pose}} + W_{\text{obj}} \cdot e_{\text{obj}}\right) $$

with weights tuned on the validation fold.

## 6. Interpretability
- **Notebook fallback:** logistic-regression coefficient magnitudes per feature group (HOG-mean / HOG-std / motion scalars) tell you which signal carries the prediction.
- **Production:** Grad-CAM-style heatmap on the SlowFast slow pathway; pose-keypoint salience plot per frame.

## 7. References
- Feichtenhofer et al. — *SlowFast Networks for Video Recognition*, ICCV 2019.
- Tong et al. — *VideoMAE: Masked Autoencoders Are Data-Efficient Learners for Self-Supervised Video Pre-Training*, NeurIPS 2022.
- Carreira, Zisserman — *Quo Vadis, Action Recognition? A New Model and the Kinetics Dataset*, CVPR 2017.
- Dalal, Triggs — *Histograms of Oriented Gradients for Human Detection*, CVPR 2005.
- Lugaresi et al. — *MediaPipe: A Framework for Building Perception Pipelines*, 2019.
