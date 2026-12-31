# Chest X-ray enhancement: denoising and 2x resolution recovery

Two small PyTorch networks trained to restore simulated low-dose, low-resolution
chest radiographs, measured against classical filters on a held-out test set.

**Status: trained and evaluated.** Six models (2 architectures x 3 seeds) were
trained and scored on the test split (scored twice; see the note on the
filter range below). Every number below comes from
`results/results.json`, written by `xrayenh/evaluate.py`.

This is a methods demonstration on simulated degradation. It is not a medical
device and has not been tested on real low-dose acquisitions.

## The task

There is no public set of the same chest imaged at two doses, so the degraded
input is simulated from each clean image (`xrayenh/degrade.py`):

1. **Detector binning**: 2x2 pixels are averaged (resolution loss).
2. **Photon noise**: a radiograph shows dense tissue as bright, so by
   Beer-Lambert a bright region receives fewer photons. Counts are drawn from a
   Poisson distribution, so dense regions come out noisier, as on a real
   under-exposed film. The dose is one number: expected photons per pixel behind air.
3. The image is interpolated back to 224x224 (bicubic).

The model receives the result and must return the clean image.

## Results

Test split, 624 images, at the nominal dose (300 photons). Mean ± SD over 3 seeds.

| Method | PSNR (dB) | SSIM |
|---|---|---|
| Degraded input | 27.45 | 0.592 |
| Gaussian filter (sigma tuned on validation) | 31.96 | 0.850 |
| Median filter (size tuned on validation) | 32.10 | 0.840 |
| DnCNN-style, 126k parameters | 33.46 ± 0.01 | 0.882 ± 0.000 |
| **Small U-Net, 471k parameters** | **34.07 ± 0.05** | **0.896 ± 0.001** |

Paired per-image gain of the seed-0 U-Net over the best classical filter
(median): **+2.00 dB** PSNR (95% bootstrap CI 1.98 to 2.03) and +0.057 SSIM
(0.056 to 0.058). It was better on all 624 test images. For the seed-0 DnCNN:
+1.36 dB (1.34 to 1.38).

![Examples](results/examples.png)

The three test images were fixed by index before any result was seen.

### Robustness to dose

Training used doses of 100 to 1000 photons. Doses of 30 and 3000 were never seen.

| Dose | Input | Gaussian | Median | DnCNN | U-Net |
|---|---|---|---|---|---|
| 30 (unseen) | 17.37 / 0.179 | 25.74 / **0.761** | 26.14 / 0.705 | 26.71 ± 0.26 / 0.674 | **28.19** ± 0.13 / 0.743 |
| 100 | 22.63 / 0.375 | 29.55 / 0.806 | 29.63 / 0.780 | 30.93 ± 0.05 / 0.830 | **31.81** ± 0.05 / **0.856** |
| 300 | 27.45 / 0.592 | 31.96 / 0.850 | 32.10 / 0.840 | 33.46 ± 0.01 / 0.882 | **34.07** ± 0.05 / **0.896** |
| 1000 | 32.27 / 0.792 | 34.41 / 0.891 | 34.61 / 0.891 | 35.43 ± 0.06 / 0.911 | **36.17** ± 0.06 / **0.925** |
| 3000 (unseen) | 35.91 / 0.898 | 36.57 / 0.922 | 36.70 / 0.922 | 36.40 ± 0.14 / 0.923 | **37.44** ± 0.07 / **0.939** |

Cells are PSNR (dB) / SSIM.

![Robustness](results/robustness.png)

## What the results do not show

- **The models smooth.** In the example figure, thin lines and tubes visible in
  the clean image are faint or gone in every output, including the U-Net's. An
  L1 loss rewards the average plausible image, so fine detail that the noise
  destroyed is not recovered. Higher PSNR here means "closer on average", not
  "more diagnostic".
- **They do not win everywhere.** At the unseen dose of 30, a plain Gaussian
  filter has higher SSIM than both networks (0.761 against 0.743 and 0.674). At
  the unseen dose of 3000, the DnCNN's PSNR falls below the median filter's
  (36.40 against 36.70). The U-Net keeps its PSNR lead at every dose.
- **The comparison favours the filters in one way and the networks in another.**
  Each filter is re-tuned for each dose, while a network is one fixed model.
  But the filters are simple; stronger classical methods (BM3D, non-local
  means) were not run.
- **The degradation is simulated.** The source images are already-processed
  8-bit pictures resized to 224x224, not raw detector data. Scatter, detector
  blur and electronic noise are ignored. Performance on real low-dose
  radiographs is unknown.
- **No reader study and no downstream task.** Nothing here tests whether a
  radiologist or a classifier does better on the restored images.
- **Seeds vary little** (SD at most 0.05 dB at the nominal dose), so the
  ranking is stable, but all runs share one dataset and one train/test split.

One change was made after the first test evaluation: the filters' candidate
range was widened (Gaussian sigma up to 6, median size up to 13), because the
first range stopped at the best value for the lowest doses. The choice is
still made on validation data only, and the change can only help the filters.
The nominal-dose results did not change. At dose 30 the median filter
still picks the largest size offered (13), so it may be slightly under-tuned there.

## Reproduce

```bash
pip install -r requirements.txt
python -m unittest discover -s tests          # 25 tests, synthetic data, no dataset needed
```

The same tests run on GitHub Actions on every push and pull request
(`.github/workflows/tests.yml`, Python 3.11, CPU only). They check the metrics,
the degradation, the models and the filters against known values on synthetic
images; they do not retrain anything or re-check the reported results.

Download `pneumoniamnist_224.npz` (214 MB) from the official MedMNIST v2 record,
https://zenodo.org/records/10519652, into `data/`. Loading checks its MD5.

```bash
for arch in unet dncnn; do for seed in 0 1 2; do
  python -m xrayenh.train --config config.toml --architecture $arch --seed $seed --out runs/${arch}_s${seed}
done; done
python -m xrayenh.evaluate --config config.toml --runs-root runs --out results
```

Each run took 31 to 48 minutes on an Apple M4 (MPS), two runs at a time.
Every experimental setting is in `config.toml`; the architecture and seed are
required command-line arguments. `train.py` never loads the test split.

## Layout

| File | Purpose |
|---|---|
| `xrayenh/degrade.py` | The simulated low-dose acquisition |
| `xrayenh/models.py` | DnCNN-style network and small U-Net; both start as the identity |
| `xrayenh/metrics.py` | PSNR and SSIM (Wang et al. 2004), one value per image |
| `xrayenh/baselines.py` | Gaussian and median filters, tuned on validation |
| `xrayenh/train.py` | One shared training loop for both architectures |
| `xrayenh/evaluate.py` | Test-set scoring, bootstrap intervals, figures |
| `tests/test_all.py` | Known-value tests: PSNR, SSIM closed form, Poisson noise level, identity start |

## Data

PneumoniaMNIST, 224x224, from MedMNIST v2 (Yang et al., *Scientific Data* 2023),
derived from the paediatric chest X-ray set of Kermany et al. (*Cell* 2018),
CC BY 4.0. Official split: 4,708 train / 524 validation / 624 test. The
diagnostic labels are not used. The data are not redistributed here.
