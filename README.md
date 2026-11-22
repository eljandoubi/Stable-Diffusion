# Stable-Diffusion

Latent diffusion from scratch in PyTorch: a KL autoencoder trained with an L1 + LPIPS loss, a UNet with cross-attention blocks, the DDPM objective in latent space, a DDIM sampler with classifier-free guidance, EMA weights, and PSNR / LPIPS / FID evaluation. An LPIPS network reproduced against the original is included as well.

## Contents

- [What is in the repository](#what-is-in-the-repository)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [LPIPS evaluation](#lpips-evaluation-on-the-validation-sets)
- [Development](#development)

## What is in the repository

```
modules/
├── vae.py            # KL autoencoder: residual blocks, attention, latent projections
├── lpips.py          # LPIPS network, reproduced and trainable (see the LPIPS section)
├── discriminator.py  # PatchGAN (off in the short CelebA run)
├── unet.py           # UNet2DModel: Down, Mid and Up blocks, optional attention
├── transformer.py    # self- and cross-attention transformer blocks
├── diffusion.py      # LatentDiffusion, NoiseScheduler, sample_latents (DDIM + guidance)
└── config.py         # LDMConfig, read from a YAML file
helpers/              # datasets, shared command-line options, sampling and FID helpers
configs/              # celeba64*.yaml (the CelebA setting below), ldm.yaml and vae_train.yaml (Conceptual Captions)
vae_trainer.py        # train the autoencoder
ldm_trainer.py        # train the latent diffusion model (EMA, guidance dropout, scale factor)
eval_vae.py           # PSNR, LPIPS-VGG and rFID of reconstructions
ldm_sample.py         # generate images and score them with FID
inference_vae.py      # reconstruct images with a trained autoencoder
lpips_trainer.py      # train the LPIPS linear heads
tests/                # model shapes, sampler maths, an end-to-end CPU training and sampling run
```

- **Two stages.** The autoencoder maps a 64 x 64 image to a 4 x 16 x 16 latent (12 times fewer values) and the diffusion model works there. After training the autoencoder, `ldm_trainer.py` measures the standard deviation of the latents on 50 batches and stores `scale_factor.json`, so the diffusion model sees unit-variance latents.
- **Sizes.** In the CelebA configuration the autoencoder has 13.9M parameters and the diffusion UNet 32.9M.
- **Sampling.** `sample_latents` runs a strided DDIM sequence and, when a model has class conditioning, classifier-free guidance. Class and text conditioning (an extra null embedding for guidance) are implemented and unit-tested, but the CelebA setting is unconditional.
- **Weights.** Evaluation uses the EMA weights (decay 0.999) saved in `ema.safetensors`.

## Installation

```bash
git clone https://github.com/eljandoubi/Stable-Diffusion.git
cd Stable-Diffusion
uv sync --extra eval
```

## Usage

The CelebA 64 x 64 setting, in three steps. On a T4, which has no native bf16, add `--mixed_precision fp16` to both `accelerate launch` commands: the config file asks for bf16, and the `ACCELERATE_MIXED_PRECISION` variable does not override it (an autoencoder step took 1.4 s in bf16 and 0.25 s in fp16 on a T4).

```bash
# 1. autoencoder, 10000 steps at batch size 32
uv run accelerate launch --config_file accelerate_config.yaml vae_trainer.py \
  --experiment_name vae_celeba64 --wandb_run_name vae_celeba64 --no-log_wandb \
  --working_directory work_dir --training_config configs/celeba64_vae_train.yaml \
  --model_config configs/celeba64.yaml --dataset hf_images \
  --path_to_dataset nielsr/CelebA-faces --path_to_save_gens gens/vae_celeba64

# 2. latent diffusion, 15000 steps at batch size 64
uv run accelerate launch --config_file accelerate_config.yaml ldm_trainer.py \
  --experiment_name ldm_celeba64 --wandb_run_name ldm_celeba64 --no-log_wandb \
  --working_directory work_dir --training_config configs/celeba64_ldm_train.yaml \
  --model_config configs/celeba64.yaml --dataset hf_images \
  --path_to_dataset nielsr/CelebA-faces --path_to_save_gens gens/ldm_celeba64

# 3. evaluate: reconstructions, then 5000 samples with 50 DDIM steps
uv run eval_vae.py --model_config configs/celeba64.yaml \
  --vae_checkpoint work_dir/vae_celeba64/checkpoint_10000 \
  --dataset hf_images --path_to_dataset nielsr/CelebA-faces
uv run ldm_sample.py --model_config configs/celeba64.yaml \
  --vae_checkpoint work_dir/vae_celeba64/checkpoint_10000 \
  --ldm_checkpoint work_dir/ldm_celeba64/checkpoint_15000 \
  --num_images 5000 --num_steps 50 --fp16 \
  --fid_dataset hf_images --fid_path_to_dataset nielsr/CelebA-faces
```

`eval_vae.py` writes `vae_eval.json` (PSNR, LPIPS-VGG, rFID of the reconstructions) and `ldm_sample.py` writes `ldm_eval.json` (FID, sampling time) and a grid of 64 samples.

## Results

One run of the three steps above on CelebA 64 x 64 (202,599 images), on a free Colab T4 in fp16, with one seed. The budgets are small: the autoencoder saw every image 1.6 times (10,000 steps at batch size 32, 40 minutes) and the diffusion model 4.7 times (15,000 steps at batch size 64, one hour). The tests also run the whole pipeline end to end on CPU.

| Model | Parameters | Metric | Value |
|---|---:|---|---:|
| Autoencoder (4 x 16 x 16 latent) | 13.9M | PSNR | 31.19 dB |
| | | LPIPS-VGG | 0.0473 |
| | | rFID | 6.52 |
| Diffusion model (50 DDIM steps, EMA weights, no guidance) | 32.9M | FID | 22.38 |

Every metric uses 5,000 images. Generating the 5,000 samples, decoder included, took 202 s on the T4 (about 25 images per second). The raw numbers are in [results/vae_eval.json](results/vae_eval.json) and [results/ldm_eval.json](results/ldm_eval.json). The trained weights are not part of the repository.

![Originals and reconstructions](results/vae_reconstructions.png)

Top row: images. Bottom row: their reconstructions after 9,000 training steps.

![64 samples](results/samples.png)

64 samples from the EMA weights (seed 0).

How to read these numbers:

- **Training images only.** The dataset has a single split, so the autoencoder is scored on images it was trained on and the real images of the FID are training images too. None of these numbers is held out.
- **FID on 5,000 images.** With 5,000 images on each side the FID is biased upwards compared with the usual 50,000, so 22.4 cannot be compared with published values. It is meant to compare runs of this code with each other.
- **One run.** One seed, no ablation, and neither the number of DDIM steps nor the loss weights were tuned. The autoencoder is trained without the PatchGAN term (`use_patchgan: False`) and the diffusion model is unconditional, so guidance is off.

## LPIPS evaluation on the validation sets

Accuracy of the reproduced LPIPS against the original on the validation sets of each distortion type.

| Dataset        | LPIPS Reproduction | Original LPIPS |
|---------------|-------------------:|---------------:|
| CNN           | 0.826              | 0.821          |
| TRADITIONAL   | 0.769              | 0.732          |
| COLOR         | 0.623              | 0.615          |
| DEBLUR        | 0.594              | 0.594          |
| FRAMEINTERP   | 0.629              | 0.622          |
| SUPERRES      | 0.694              | 0.695          |

- The reproduced LPIPS closely matches the original implementation across all datasets.
- Differences are minor and within expected variance.
- Exact parity is observed on the **DEBLUR** dataset.

## Development

```bash
uv run ruff check . && uv run ruff format --check . && uv run pytest
```

CI runs the same three steps on every push and pull request.
