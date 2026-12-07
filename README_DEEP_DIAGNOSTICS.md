# Mechanism follow-up (ECE 4424)

Run in the existing `capstone4424` environment, in the same directory as `run_final_experiment.py` and `run_experiment.py`:

```bash
python run_deep_diagnostics.py
python verify_deep_results.py
```

The scripts generate `deep_results/` only. The original `results/` and `final_results/` are not overwritten. The ZIP includes complete scripts and results from the assistant's CPU environment. Re-run on the student's Windows computer and use that run in submissions. No new dependencies are required.

## Design

- Same 1,437-image pool, five stratified folds (seed 1207), excluding the 360 pilot test images; these folds were already analyzed, so this is exploratory follow-up, not independent confirmation.
- Pixel intervention: choose the 12 lowest nonconstant and 12 highest training-pixel standard deviations in each fold. Apply matched perturbation magnitudes to each group; reflect signs at image boundaries. Match actual per-image squared L2 perturbation norm, including a third arm spreading the energy across all pixels. This is a controlled bounded perturbation, not Gaussian camera noise. Equal pixel-space energy does not equate semantic damage. RBF models fitted on clean fold training data.
- HOG: measure Sobel-based unsigned orientation agreement (clean-gradient-weighted squared cosine), magnitude retained at strongest clean edges (top quartile), and gradient share outside that region. These are auxiliary gradient diagnostics, not the exact internal HOG descriptor. Measure ROC AUC of orientation loss for newly incorrect predictions among initially correct examples. Fixed first test image is illustrative, not selected for failure.
- CNN: visualize four channels selected by strongest mean clean activation for the fixed first test image, using common scales. Compare representations using nearest class centroids fitted on clean training representations, cosine similarity, and actual test labels. The probe is not the trained CNN classifier; drift/centroid performance are associative, not causal evidence.
- Augmentation: clean-only, blur-only (50% clean + 50% blur), noise-only (50% clean + 50% noise), mixed (50% clean + 25% blur + 25% noise), in expectation. Identical architecture, matched seeds and batches, 25 epochs, shared corruption-selection/severity draws; all augmented arms receive equal expected total corrupted samples. Motion blur never used for training. Test clean and L3 blur/noise/motion, same images as previous final run. This matched experiment has a new augmentation schedule and is distinct from the previous final experiment.
- Mean and sample SD across five folds; not independent-replicate confidence intervals. Verification checks saved CNN predictions, fold assignments, accuracy, paired changes, matched-energy summaries and record counts. Per-image energy checks occur during the experiment.

## Main findings (assistant run, not Windows run)

- Scaled RBF: 10.09% low-SD versus 94.92% high-SD intervention, equal raw energy; all low-SD predictions agree with the intercept-only class. Mean of fold median nearest-support kernel is approximately 6.44e-210 (display floor 1e-100). Raw RBF remains 98.96% under low-SD intervention. Floored scaling gives partial, not universal, recovery.
- HOG: strong-edge magnitude retained 29.7% (blur), 80.9% (noise), 18.0% (motion). Orientation agreement 0.790/0.755/0.519; AUC for new errors 0.672/0.564/0.499. Aggregate gradient disruption is consistent with lower HOG accuracy, but orientation loss cannot reliably rank individual motion errors.
- Mixed CNN: severe blur embedding-centroid probe 86.64%, compared with clean-trained 68.00%. Clean-trained CNN embedding drift ranks motion-induced errors with AUC 0.905. Mixed augmentation does not uniformly reduce drift; e.g. motion embedding drift increases. These findings support representation-level differences, not a universal learned invariance mechanism.
- Blur-only augmentation improves blur by 18.16 pp but lowers noise by 1.81 pp. Noise-only improves noise by 5.64 pp but lowers blur by 9.60 pp. Mixed improves all three tested L3 conditions versus clean-only in this run; motion gain 7.09 pp (mean paired fold difference, SD 4.87 pp). Not evidence of broad external generalization.

## Figures

1. `01_pixel_intervention.png`: accuracy and RBF similarity after matched-energy perturbations.
2. `02_hog_example.png`: original and corrupted HOG visualizations.
3. `03_cnn_maps.png`: convolution activation maps.
4. `04_hog_diagnostics.png`: gradient orientation and error-ranking metrics.
5. `05_cross_corruption.png`: augmentation matrix.
6. `06_representation_probe.png`: clean-trained centroid probe across CNN layers.

CSV files contain fold-level and aggregate results, pixel masks, evaluation indices and image-level CNN predictions. `run_log.txt` and `verification_log.txt` record this run.

AI assistance: ChatGPT assisted with design, implementation, running experiments and interpretation. Student should reproduce and verify outputs before using them in coursework. No natural photographs or real camera recordings were tested.
