import torch
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from tqdm import tqdm

from vae import VAE, kl_loss, recon_loss


# --- Hyperparameters ---
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
EPOCHS = 20
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# KL weight (beta-VAE style)
KL_WEIGHT = 1e-4


# --- Dataset ---
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_dataset = torchvision.datasets.MNIST(
    root="./data",
    train=True,
    transform=transform,
    download=True
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=4,
    pin_memory=True
)


# --- Model ---
vae = VAE().to(DEVICE)

optimizer = optim.Adam(vae.parameters(), lr=LEARNING_RATE)


# --- Training Loop ---
for epoch in range(EPOCHS):

    vae.train()

    progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")

    for images, _ in progress_bar:

        images = images.to(DEVICE)

        optimizer.zero_grad()

        mu, logvar, recon_images = vae(images)

        reconstruction_loss = recon_loss(recon_images, images)

        divergence_loss = kl_loss(mu, logvar)

        loss = reconstruction_loss + KL_WEIGHT * divergence_loss

        loss.backward()

        optimizer.step()

        progress_bar.set_postfix(
            loss=f"{loss.item():.4f}",
            recon=f"{reconstruction_loss.item():.4f}",
            kl=f"{divergence_loss.item():.4f}"
        )

    # --- Sampling ---
    vae.eval()

    with torch.no_grad():

        # Sample latent vectors
        z = torch.randn(64, 2).to(DEVICE)

        generated_images = vae.decode(z)

        # Denormalize from [-1, 1] -> [0, 1]
        generated_images = (generated_images + 1) / 2.0
        generated_images = torch.clamp(generated_images, 0.0, 1.0)

        grid = torchvision.utils.make_grid(generated_images, nrow=8)

        torchvision.utils.save_image(
            grid,
            f"sample_epoch_{epoch+1}.png"
        )

print("Training Finished.")