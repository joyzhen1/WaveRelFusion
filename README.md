# WaveRelFusion

**WaveRelFusion: Preserving Pedestrian Contrast in Infrared and Visible Image Fusion**

Pixel-wise maximum selection can brighten the road around a pedestrian and reduce the contrast that makes the pedestrian visible. WaveRelFusion uses infrared local contrast as a training reference. The network exchanges low-frequency features across modalities with cross-attention and selects high-frequency detail through wavelet-domain gates. Signed wavelet detail supervision guides the reconstruction of local structure.

![WaveRelFusion architecture and training objective](assets/framework.png)

## Installation

The reference environment uses Python 3.10 and PyTorch 2.10. Install the CPU or CUDA build of PyTorch appropriate for your system, then install the project dependencies. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

```bash
python -m pip install -r requirements.txt
```

## Inference

The repository includes three trained MSRS checkpoints in `checkpoints/`, one for each of seeds 0, 1, and 2. Inference defaults to `msrs_seed0.pth` and selects CUDA when available.

Fuse a single pair of registered images:

```bash
python infer.py --visible path/to/visible.png --infrared path/to/infrared.png --output results/demo
```

Fuse all MSRS test pairs:

```bash
python infer.py --visible data/MSRS/test/vi --infrared data/MSRS/test/ir --output results/msrs_seed0
```

For directory inputs, pair images by their filename stem, such as `00001D.png`. Each pair must have matching spatial dimensions. The script reads 8-bit images and writes PNG files named after the infrared inputs. Color output uses the fused luminance and the visible image's chrominance. Use `--grayscale` for luminance-only output, `--device cpu` to force CPU inference, and `--checkpoint` to select another trained model.

## Data

Download [MSRS](https://github.com/Linfeng-Tang/MSRS) from its official repository. Arrange the extracted files as follows, retaining the original filenames.

```text
data/MSRS/
├── train/
│   ├── ir/
│   └── vi/
└── test/
    ├── ir/
    ├── vi/
    └── Segmentation_labels/
```

Training uses 974 of the 1,083 official training pairs. The 109 held-out image IDs are in [splits/msrs_val.txt](splits/msrs_val.txt). Evaluation uses the 361 official test pairs, including 179 daytime and 182 nighttime pairs. Test masks provide the pedestrian labels for contrast evaluation.

## Training

```bash
python train.py --data-root data/MSRS --seed 0 --output runs/msrs_seed0
```

The default configuration uses 10,000 Adam steps, batches of eight aligned 256 × 256 patches, random horizontal flips, and cosine learning-rate decay from 0.001 to 0.00001. Training writes `final.pth` to the selected output directory. Use `--resume` with the same arguments to resume from the most recent 1,000-step checkpoint when available. CUDA is recommended for full training.

## Evaluation

Generate color outputs as shown above, then score them:

```bash
python evaluate.py --data-root data/MSRS --fused-dir results/msrs_seed0 --output results/msrs_seed0_scores.csv
```

Evaluation converts all saved outputs to 8-bit BT.601 luminance and reports overall, daytime, and nighttime summaries. The CSV contains per-image scores. PCR uses the 291 test pairs with eligible pedestrian pixels. WLC is summarized by the median, and the other metrics use means over valid samples.

The MSRS results below are mean ± sample standard deviation across the three provided checkpoints. The command above evaluates one checkpoint.

| VIF | Qabf | MI | SF | SCD | PCR | WLC |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.0261 ± 0.0017 | 0.6896 ± 0.0024 | 3.7894 ± 0.0199 | 11.12 ± 0.01 | 1.7407 ± 0.0025 | 0.8121 ± 0.0033 | 0.4077 ± 0.0007 |

## Acknowledgments

The gradient residual dense backbone is adapted from [SeAFusion](https://github.com/Linfeng-Tang/SeAFusion). The upstream MIT license is included in [SeAFusion license](third_party/SeAFusion-LICENSE.txt).
