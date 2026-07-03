# Chapter 10 — Generative Models: Autoencoders, VAEs, GANs, Diffusion

Understand the major families of generative models and build autoencoders,
VAEs, and a simple GAN.

## Sections

### 1. Autoencoder — Compress & Reconstruct
- Encoder (784→256→128→latent) + decoder (latent→128→256→784, Sigmoid). FILL:
  the two `nn.Sequential`s. Trained 5 epochs with MSE
  (`ae_reconstructions.png`). THINK: why can't a plain AE sample new data?

### 3. Variational Autoencoder (VAE)
- Encodes to a distribution (μ, logvar); reparameterization trick
  `z = μ + σ·ε`. FILL: the encoder/μ/logvar heads, `reparameterize`, and the
  `vae_loss` (BCE reconstruction + KL divergence
  `−½·Σ(1 + logvar − μ² − exp(logvar))`). Samples from the prior N(0,I)
  (`vae_samples.png`).

### 5. GAN — Generator vs Discriminator
- Minimax game: G fools D, D distinguishes real/fake. FILL: `GANGenerator`
  (noise→784, Tanh) and `GANDiscriminator` (784→1, Sigmoid). Trained 5 epochs
  with the BCE GAN losses (`gan_samples.png`). Detach fake images when training
  D; use Adam with `betas=(0.5, 0.999)`.

### 7. Diffusion Models (Conceptual)
- Forward process adds Gaussian noise over T steps; reverse process (a UNet)
  learns to denoise; the net predicts the added noise ε. `forward_diffusion`
  computes `x_t = √ᾱ_t·x_0 + √(1−ᾱ_t)·noise` directly. Visualizes the noise
  schedule (`diffusion_forward.png`).

## Key takeaways
- A plain AE has no model of the latent distribution, so random `z` decodes to
  garbage — VAEs fix this by encoding a distribution + KL to N(0,I).
- The reparameterization trick makes sampling differentiable.
- GAN training is a minimax game; "mode collapse" is when G produces limited
  variety. Detach fakes when updating D.
- Diffusion models outperform GANs by modeling the distribution through a
  gradual denoising process.

## Outputs
- `ae_reconstructions.png` — original vs reconstructed
- `vae_samples.png` — samples drawn from the prior
- `gan_samples.png` — generated MNIST digits
- `diffusion_forward.png` — noise progression at t = 0,50,100,150,199