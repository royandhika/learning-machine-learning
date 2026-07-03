"""
=============================================================================
CHAPTER 10: GENERATIVE MODELS — AUTOENCODERS, VAEs, GANs, DIFFUSION
=============================================================================
GOAL: Understand the major families of generative models.
      Build autoencoders, VAEs, and a simple GAN.

GENERATIVE MODELS learn the data distribution p(x) and can sample from it.
They answer: "What does a typical cat look like?"

FOUR MAJOR FAMILIES:
    1. AUTOENCODERS: Compress -> reconstruct.  Good for denoising, anomaly detection.
    2. VAEs: Autoencoder + probabilistic latent space.  Learn p(x|z) and p(z).
    3. GANs: Generator vs Discriminator adversarial game.  Sharpest images.
    4. DIFFUSION: Gradually add noise then learn to reverse it.  SOTA image generation.

RUN: python 10_generative_models/exercises.py
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np

torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================================
# SECTION 1: AUTOENCODER — COMPRESS & RECONSTRUCT
# ============================================================================
print("=" * 60)
print("SECTION 1: Autoencoder")
print("=" * 60)
# An autoencoder learns to COMPRESS data to a lower-dimensional latent code
# and then RECONSTRUCT it.  It's trained with reconstruction loss (MSE).
#
# Encoder: image (784 dims) -> latent code z (32 dims)
# Decoder: latent code z (32 dims) -> reconstructed image (784 dims)
#
# The bottleneck forces the network to learn meaningful features.
# Applications: denoising, anomaly detection, dimensionality reduction.

class Autoencoder(nn.Module):
    """
    Simple autoencoder for MNIST (28x28 grayscale -> 784 dims).
    """
    def __init__(self, latent_dim=32):
        super().__init__()

        # ---> FILL: Define encoder and decoder ---
        # YOUR CODE HERE:
        self.encoder = nn.Sequential(
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim),
        )

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, 784),
            nn.Sigmoid(),  # output in [0,1] for normalized pixel values
        )

    def forward(self, x):
        # Flatten: (B, 1, 28, 28) -> (B, 784)
        x_flat = x.view(x.size(0), -1)
        z = self.encoder(x_flat)
        x_recon = self.decoder(z)
        # Reshape back: (B, 784) -> (B, 1, 28, 28)
        return x_recon.view(x.size(0), 1, 28, 28), z


# Test autoencoder
ae = Autoencoder(latent_dim=32)
test_img = torch.randn(4, 1, 28, 28)
recon, z = ae(test_img)
print(f"AE: input {test_img.shape} -> latent {z.shape} -> reconstruction {recon.shape}")
print(f"Compression ratio: {784 / 32:.1f}x")


# ============================================================================
# SECTION 2: TRAIN THE AUTOENCODER ON MNIST
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 2: Training Autoencoder on MNIST")
print("=" * 60)

mnist_transform = transforms.Compose([transforms.ToTensor()])
mnist_train = datasets.MNIST(root="./data", train=True, download=True, transform=mnist_transform)
mnist_test = datasets.MNIST(root="./data", train=False, download=True, transform=mnist_transform)
train_loader = DataLoader(mnist_train, batch_size=128, shuffle=True)
test_loader = DataLoader(mnist_test, batch_size=16, shuffle=True)

ae_model = Autoencoder(latent_dim=32).to(device)
optimizer_ae = optim.Adam(ae_model.parameters(), lr=0.001)
criterion_ae = nn.MSELoss()

print("Training autoencoder (5 epochs)...")
for epoch in range(5):
    ae_model.train()
    epoch_loss = 0
    for images, _ in train_loader:
        images = images.to(device)
        optimizer_ae.zero_grad()
        recon, z = ae_model(images)
        loss = criterion_ae(recon, images)
        loss.backward()
        optimizer_ae.step()
        epoch_loss += loss.item()

    print(f"  Epoch {epoch+1}: loss={epoch_loss/len(train_loader):.4f}")

# Visualize reconstructions
ae_model.eval()
test_images, _ = next(iter(test_loader))
test_images = test_images.to(device)
with torch.no_grad():
    recon_imgs, _ = ae_model(test_images)

fig, axes = plt.subplots(2, 8, figsize=(12, 3))
for i in range(8):
    axes[0, i].imshow(test_images[i, 0].cpu(), cmap="gray")
    axes[0, i].axis("off")
    axes[1, i].imshow(recon_imgs[i, 0].cpu(), cmap="gray")
    axes[1, i].axis("off")
axes[0, 0].set_ylabel("Original")
axes[1, 0].set_ylabel("Reconstructed")
plt.suptitle("Autoencoder Reconstructions")
plt.tight_layout()
plt.savefig("10_generative_models/ae_reconstructions.png", dpi=100)
print("[Saved] ae_reconstructions.png")
plt.close()


# ### THINK 01: Why can't we sample from a plain autoencoder? ###
# The encoder maps each input to a deterministic point z.
# The decoder maps from z to a reconstruction.
# But we have NO model of how z is distributed in the latent space.
# If we pick a random z, the decoder will likely produce garbage.
# This is the problem VAEs solve!


# ============================================================================
# SECTION 3: VARIATIONAL AUTOENCODER (VAE)
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 3: Variational Autoencoder (VAE)")
print("=" * 60)
# VAE KEY INSIGHT: Instead of encoding to a single point z, encode to a
# DISTRIBUTION (mean mu and log-variance logvar).  Then SAMPLE z from that
# distribution.  This forces the latent space to be smooth and continuous.
#
# VAE LOSS = Reconstruction Loss + KL Divergence
#   KL divergence: forces the learned distribution q(z|x) to be close to
#   a standard normal prior p(z) ~ N(0, I).
#   This ensures the latent space is well-behaved and we can sample from it.
#
# Reparameterization Trick: z = mu + sigma * epsilon
#   where epsilon ~ N(0, I).  This makes sampling DIFFERENTIABLE.

class VAE(nn.Module):
    """
    Variational Autoencoder for MNIST.

    Encoder outputs: mu and logvar (of the latent distribution)
    Decoder takes: sampled z and reconstructs.
    """
    def __init__(self, latent_dim=20):
        super().__init__()

        # ---> FILL: Define encoder that outputs mu AND logvar ---
        # YOUR CODE HERE:
        self.encoder = nn.Sequential(
            nn.Linear(784, 400),
            nn.ReLU(),
            nn.Linear(400, 200),
            nn.ReLU(),
        )
        # Two separate heads for mu and logvar
        self.fc_mu = nn.Linear(200, latent_dim)
        self.fc_logvar = nn.Linear(200, latent_dim)

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 200),
            nn.ReLU(),
            nn.Linear(200, 400),
            nn.ReLU(),
            nn.Linear(400, 784),
            nn.Sigmoid(),
        )

    def encode(self, x):
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        """
        Sample z from N(mu, sigma^2) using the reparameterization trick.
        z = mu + sigma * epsilon, where epsilon ~ N(0, I)
        """
        std = torch.exp(0.5 * logvar)  # std = exp(log(var)/2) = exp(logvar/2)

        # ---> FILL: Sample epsilon and compute z ---
        # YOUR CODE HERE:
        eps = torch.randn_like(std)
        z = mu + eps * std
        return z

    def forward(self, x):
        x_flat = x.view(x.size(0), -1)
        mu, logvar = self.encode(x_flat)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decoder(z).view(x.size(0), 1, 28, 28)
        return x_recon, mu, logvar


# VAE Loss function
def vae_loss(recon_x, x, mu, logvar):
    """
    VAE total loss = reconstruction loss + KL divergence.

    KL divergence between N(mu, sigma^2) and N(0, 1):
        KL = -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
    """
    # ---> FILL: Implement the VAE loss ---
    # YOUR CODE HERE:

    # Reconstruction loss (binary cross-entropy for pixels in [0,1])
    recon_x_flat = recon_x.view(recon_x.size(0), -1)
    x_flat = x.view(x.size(0), -1)
    recon_loss = F.binary_cross_entropy(recon_x_flat, x_flat, reduction="sum")

    # KL divergence
    kl_div = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

    # Total loss (normalized by batch size)
    return (recon_loss + kl_div) / x.size(0)


# Test VAE
vae = VAE(latent_dim=20).to(device)
test_img = torch.randn(4, 1, 28, 28).to(device)
recon, mu, logvar = vae(test_img)
loss = vae_loss(recon, test_img, mu, logvar)
print(f"VAE test: input {test_img.shape}, latent {mu.shape}, loss={loss.item():.4f}")


# ============================================================================
# SECTION 4: TRAIN THE VAE
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 4: Training VAE on MNIST")
print("=" * 60)

vae_model = VAE(latent_dim=20).to(device)
optimizer_vae = optim.Adam(vae_model.parameters(), lr=0.001)

print("Training VAE (10 epochs)...")
for epoch in range(10):
    vae_model.train()
    epoch_loss = 0
    for images, _ in train_loader:
        images = images.to(device)
        optimizer_vae.zero_grad()
        recon, mu, logvar = vae_model(images)
        loss = vae_loss(recon, images, mu, logvar)
        loss.backward()
        optimizer_vae.step()
        epoch_loss += loss.item()

    if epoch % 3 == 0:
        print(f"  Epoch {epoch+1:2d}: loss={epoch_loss/len(train_loader):.4f}")

# Sample from VAE (this is what makes VAEs different from plain autoencoders!)
vae_model.eval()
with torch.no_grad():
    z_sample = torch.randn(16, 20).to(device)  # sample from prior N(0, I)
    generated = vae_model.decoder(z_sample).cpu().view(16, 1, 28, 28)

fig, axes = plt.subplots(2, 8, figsize=(12, 3))
for i in range(16):
    ax = axes[i // 8, i % 8]
    ax.imshow(generated[i, 0], cmap="gray")
    ax.axis("off")
plt.suptitle("VAE: Samples from Prior N(0, I)")
plt.tight_layout()
plt.savefig("10_generative_models/vae_samples.png", dpi=100)
print("[Saved] vae_samples.png")
plt.close()


# ============================================================================
# SECTION 5: GENERATIVE ADVERSARIAL NETWORK (GAN)
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 5: GAN — Generator vs Discriminator")
print("=" * 60)
# GANs frame generation as a GAME between two networks:
#
# GENERATOR G(z):    Takes random noise z, tries to create FAKE images.
#                    Goal: Fool the discriminator.
# DISCRIMINATOR D(x): Takes an image, tries to classify REAL vs FAKE.
#                    Goal: Don't be fooled.
#
# Training is a MINIMAX game:
#   min_G max_D  E[log D(x)] + E[log(1 - D(G(z)))]
#
# At equilibrium, G(z) perfectly matches the real distribution,
# and D(x) = 0.5 everywhere (can't distinguish real from fake).

class GANGenerator(nn.Module):
    """Maps noise z (latent_dim) to a fake MNIST image."""
    def __init__(self, latent_dim=100):
        super().__init__()
        # ---> FILL: Build generator (noise -> 784-dim image) ---
        # YOUR CODE HERE:
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, 784),
            nn.Tanh(),  # output in [-1, 1] to match MNIST normalized to [-1, 1]
        )

    def forward(self, z):
        return self.net(z).view(z.size(0), 1, 28, 28)


class GANDiscriminator(nn.Module):
    """Classifies images as REAL (1) or FAKE (0)."""
    def __init__(self):
        super().__init__()
        # ---> FILL: Build discriminator (784-dim image -> scalar probability) ---
        # YOUR CODE HERE:
        self.net = nn.Sequential(
            nn.Linear(784, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x.view(x.size(0), -1))


# GAN training utilities
# NOTE: Proper GAN training is an art — it requires careful balance.
def gan_loss_discriminator(real_pred, fake_pred):
    """
    Discriminator loss (maximize log(D(real)) + log(1-D(fake))).
    Returns: Average loss.
    """
    real_loss = F.binary_cross_entropy(real_pred, torch.ones_like(real_pred))
    fake_loss = F.binary_cross_entropy(fake_pred, torch.zeros_like(fake_pred))
    return real_loss + fake_loss

def gan_loss_generator(fake_pred):
    """
    Generator loss (maximize log(D(G(z)))).
    Returns: Average loss.
    """
    return F.binary_cross_entropy(fake_pred, torch.ones_like(fake_pred))


# Test GAN
G = GANGenerator(latent_dim=100).to(device)
D = GANDiscriminator().to(device)
z_test = torch.randn(4, 100).to(device)
fake_imgs = G(z_test)
real_fake_pred = D(fake_imgs)
print(f"\nGAN test: z {z_test.shape} -> G {fake_imgs.shape} -> D {real_fake_pred.shape}")
print(f"D prediction on fake: {real_fake_pred.squeeze().tolist()}")


# ============================================================================
# SECTION 6: TRAIN A SMALL GAN (DEMONSTRATION)
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 6: Training GAN on MNIST (short demo)")
print("=" * 60)
# WARNING: GANs are notoriously tricky to train.  This is a quick demo.
# For real results, you'd need more epochs, careful hyperparameters, etc.

# Use normalized MNIST ([-1, 1] for Tanh generator output)
gan_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),  # -> [-1, 1]
])
gan_train = datasets.MNIST(root="./data", train=True, download=True, transform=gan_transform)
gan_loader = DataLoader(gan_train, batch_size=128, shuffle=True)

G = GANGenerator(latent_dim=100).to(device)
D = GANDiscriminator().to(device)

opt_G = optim.Adam(G.parameters(), lr=0.0002, betas=(0.5, 0.999))
opt_D = optim.Adam(D.parameters(), lr=0.0002, betas=(0.5, 0.999))

print("Training GAN (5 epochs — quick demo)...")
for epoch in range(5):
    for i, (real_imgs, _) in enumerate(gan_loader):
        real_imgs = real_imgs.to(device)
        batch_size = real_imgs.size(0)

        # --- Train Discriminator ---
        # Generate fake images
        z = torch.randn(batch_size, 100).to(device)
        fake_imgs = G(z).detach()  # detach: don't compute G's gradients here

        # D outputs
        real_pred = D(real_imgs)
        fake_pred = D(fake_imgs)

        d_loss = gan_loss_discriminator(real_pred, fake_pred)

        opt_D.zero_grad()
        d_loss.backward()
        opt_D.step()

        # --- Train Generator ---
        z = torch.randn(batch_size, 100).to(device)
        fake_imgs = G(z)
        fake_pred = D(fake_imgs)

        g_loss = gan_loss_generator(fake_pred)

        opt_G.zero_grad()
        g_loss.backward()
        opt_G.step()

        if i % 200 == 0:
            print(f"  Epoch {epoch+1}, Batch {i:3d}: D_loss={d_loss.item():.4f}, G_loss={g_loss.item():.4f}")

# Generate samples after training
G.eval()
with torch.no_grad():
    z_sample = torch.randn(16, 100).to(device)
    gen_imgs = G(z_sample).cpu().view(16, 1, 28, 28)
    # Denormalize: [-1,1] -> [0,1]
    gen_imgs = (gen_imgs + 1) / 2

fig, axes = plt.subplots(2, 8, figsize=(12, 3))
for i in range(16):
    ax = axes[i // 8, i % 8]
    ax.imshow(gen_imgs[i, 0], cmap="gray")
    ax.axis("off")
plt.suptitle("GAN: Generated MNIST Samples (after 5 epochs)")
plt.tight_layout()
plt.savefig("10_generative_models/gan_samples.png", dpi=100)
print("[Saved] gan_samples.png")
plt.close()


# ============================================================================
# SECTION 7: DIFFUSION MODELS — CONCEPTUAL OVERVIEW
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 7: Diffusion Models (Conceptual)")
print("=" * 60)
# Diffusion models are the current state-of-the-art in image generation
# (DALL-E 2, Stable Diffusion, Midjourney).
#
# The core idea:
#   FORWARD PROCESS (fixed): Gradually add Gaussian noise to an image
#     over T timesteps until it becomes pure noise.
#     q(x_t | x_{t-1}) = N(sqrt(1-b_t)*x_{t-1}, b_t*I)
#
#   REVERSE PROCESS (learned): Learn to denoise step by step.
#     p(x_{t-1} | x_t) = N(mu_theta(x_t, t), sigma_t^2 * I)
#     where mu_theta is predicted by a neural network (usually a UNet).
#
# The network predicts the NOISE epsilon that was added, not the image itself.
# Loss: L = E[||epsilon - epsilon_theta(x_t, t)||^2]
#
# Sampling: Start from pure noise, iteratively denoise for T steps.

# Simplified: one step of the forward diffusion process
def forward_diffusion(x_0, t, betas):
    """
    Apply the forward diffusion process: add noise to x_0 according to step t.

    One can directly compute x_t from x_0:
        x_t = sqrt(alpha_cumprod[t]) * x_0 + sqrt(1 - alpha_cumprod[t]) * noise

    Args:
        x_0: clean image (B, C, H, W)
        t: timestep (int or tensor)
        betas: noise schedule (T,)

    Returns:
        x_t: noisy image
        noise: the noise added (for training)
    """
    alphas = 1.0 - betas
    alpha_cumprod = torch.cumprod(alphas, dim=0)

    noise = torch.randn_like(x_0)
    sqrt_alpha = torch.sqrt(alpha_cumprod[t])
    sqrt_one_minus_alpha = torch.sqrt(1.0 - alpha_cumprod[t])

    # Reshape for broadcasting
    while sqrt_alpha.dim() < x_0.dim():
        sqrt_alpha = sqrt_alpha.unsqueeze(-1)
        sqrt_one_minus_alpha = sqrt_one_minus_alpha.unsqueeze(-1)

    x_t = sqrt_alpha * x_0 + sqrt_one_minus_alpha * noise
    return x_t, noise


# Visualize the forward diffusion process on one MNIST image
one_img = mnist_test[0][0].unsqueeze(0)  # (1, 1, 28, 28)
T_viz = 200
betas_viz = torch.linspace(1e-4, 0.02, T_viz)

fig, axes = plt.subplots(1, 5, figsize=(12, 3))
for ax, t in zip(axes, [0, 50, 100, 150, 199]):
    x_t, _ = forward_diffusion(one_img, t, betas_viz)
    ax.imshow(x_t.squeeze().cpu(), cmap="gray")
    ax.set_title(f"t = {t}")
    ax.axis("off")
plt.suptitle("Forward Diffusion Process (adding noise over time)")
plt.tight_layout()
plt.savefig("10_generative_models/diffusion_forward.png", dpi=100)
print("[Saved] diffusion_forward.png")
plt.close()


# ============================================================================
# CONCEPT CHECKPOINT
# ============================================================================
# 1. Why can't a plain autoencoder generate new samples?
# 2. What is the reparameterization trick and why is it necessary?
# 3. What does the KL divergence term in VAE loss accomplish?
# 4. Why is GAN training described as a "minimax game"?
# 5. What is "mode collapse" in GANs and why does it happen?
# 6. Why do diffusion models produce higher quality images than GANs?
#    (Hint: they model the distribution implicitly through a gradual process
#     rather than a single-step generator)

print("\n" + "=" * 60)
print("CHAPTER 10 COMPLETE — You understand generative model families.")
print("=" * 60)
