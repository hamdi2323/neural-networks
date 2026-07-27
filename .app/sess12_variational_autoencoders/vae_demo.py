"""
=======================================================================================
Python script to demonstrate a single-image Variational Autoencoder
=======================================================================================

This program demonstrates image compression using a variational autoencoder. It's
intentionally simplified for clarity rather than performance.

SCRIPT OVERVIEW:
+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

Running this script will
1. Load the image from 'files/original.jpg'
2. Resize and convert it to a tensor.
3. Build a small VAE (encoder and decoder) from scratch in PyTorch.
4. Intentionally overfit the VAE to this (original.jpg) image
   in the training section below
5. Use the trained VAE to "compress" (encoding) and "decompress" (decoding) the image.
6. Save the reconstruction to 'files/reconstruction.png'
7. Display the reconstructed and original image side-by-side
8. Print conceptual compression statistics.

+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

Requirements:
    !pip install matplotlib numpy pillow torch tqdm
"""

# -----------------------------------------------------------------------
# 0. Import required modules
# -----------------------------------------------------------------------
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import sys
import torch
import torch.nn as nn
import torch.nn.functional as functional

from pathlib import Path
from PIL import Image
from torch import Tensor
from torch.optim import Adam
from tqdm import tqdm
from typing import Tuple

import warnings

warnings.filterwarnings("ignore")

# Try to import torchvision, but provide fallback if not available
try:
    from torchvision import transforms
    TORCHVISION_AVAILABLE = True
    print("Using torchvision for image transforms")
except ImportError:
    TORCHVISION_AVAILABLE = False
    print("torchvision not available. Using PIL-based transforms.")
    print("To install torchvision: pip install torchvision")

# -----------------------------------------------------------------------
# 1. Constants
# -----------------------------------------------------------------------
# Directory containing the input image and where the outputs will be written
FILES_DIRECTORY: Path = Path("./files")

# Path to the input image
ORIGINAL_IMAGE_PATH: Path = FILES_DIRECTORY / "original.jpg"

# Path where the reconstructed image will be saved
RECONSTRUCTED_IMAGE_PATH: Path = FILES_DIRECTORY / "reconstruction.png"

# Resize the image to a fixed square resolutions.
# A fixed size keeps the network architecture simple,
# since fully connected layers require a known, constant input value
IMAGE_SIZE: int = 128

# Number of colour channels. We work with RGB, hence 3
NUMBER_OF_CHANNELS: int = 3

# Dimensionality of the VAE's latent space (the "compressed" representation of the image) 64 is a good value
LATENT_DIMENSIONS: int = 64

# Sized of the hidden fully connected layers in the encoder and decoder
HIDDEN_LAYER_ONE_SIZE: int = 1024
HIDDEN_LAYER_TWO_SIZE: int = 256

# Training hyperparameters
NUMBER_OF_EPOCHS: int = 200
LEARNING_RATE: float = 1e-3

# Weight applied to the KL_DIVERGENCE term in the loss function
KL_DIVERGENCE_WEIGHT: float = 1.0  # Set to 1.0 for a "vanilla" VAE

# Preprocessing device on which all tensors and models will live. Prefer PU (CUDA) if available or CPU if not
DEVICE: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Fixed random seed for reproducibility from run to run
RANDOM_SEED: int = 42


# -----------------------------------------------------------------------
# 2. Utility Function
# -----------------------------------------------------------------------
def set_random_seed(seed: int) -> None:
    """
    Set the random seed for Numpy and PyTorch.
    :param seed:
        The integer seed to apply to Numpy's and Pytorch's random numbers
    :return:
        None
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def load_and_preprocess_image_pil(image_path: Path, image_size: int) -> Tensor:
    """
    Load and preprocess image using only PIL (no torchvision dependency).
    """
    if not image_path.exists():
        raise FileNotFoundError(f"Could not find input image at '{image_path}'"
                                f" Please place a JPEG named 'original.jpg' at {ORIGINAL_IMAGE_PATH}"
                                f" before running this script.")

    # Load image with PIL
    pil_image = Image.open(image_path).convert("RGB")

    # Resize using PIL
    pil_image = pil_image.resize((image_size, image_size), Image.Resampling.LANCZOS)

    # Convert to numpy array and normalize to [0, 1]
    image_array = np.array(pil_image).astype(np.float32) / 255.0

    # Convert to tensor and rearrange dimensions: (H, W, C) -> (C, H, W)
    image_tensor = torch.from_numpy(image_array).permute(2, 0, 1)

    # Add batch dimension: (1, C, H, W)
    image_tensor = image_tensor.unsqueeze(0)

    return image_tensor.to(DEVICE)


def load_and_preprocess_image(image_path: Path, image_size: int) -> Tensor:
    """Load an image from disk and convert it into a normalised tensor.

    This function demonstrates the standard "load, resize, convert to
    tensor" pipeline that precedes almost all computer vision deep
    learning models.

    Parameters
    ----------
    image_path:
        The path to the JPEG (or other Pillow-readable) image file.
    image_size:
        The width and height, in pixels, to resize the (square) image to.

    Returns
    -------
    Tensor
        A tensor of shape ``(1, channels, image_size, image_size)`` with
        pixel values scaled to the range ``[0, 1]``. The leading dimension
        of size 1 is the "batch" dimension that PyTorch models expect,
        even though we only have a single image.

    Raises
    ------
    FileNotFoundError
        If no image exists at ``image_path``.
    """
    if TORCHVISION_AVAILABLE:
        if not image_path.exists():
            raise FileNotFoundError(f"Could not find input image at '{image_path}'"
                                    f" Please place a JPEG named 'original.jpg' at {ORIGINAL_IMAGE_PATH}"
                                    f" before running this script.")

        # Pillow loads the raw image file; we force conversion to RGB in case the source image
        # is greyscale or has an alpha channel
        pil_image = Image.open(image_path).convert("RGB")

        # torchvision.transforms.Compose lets us chain several preprocessing
        # steps together. Resize changes the spatial resolution; ToTensor
        # converts the Pillow image into a PyTorch tensor and automatically
        # rescales pixel values from [0, 255] integers to [0.0, 1.0] floats,
        # which is the range our network's sigmoid output will also use.
        preprocessing_pipeline = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
            ]
        )

        # Apply the preprocessing pipeline
        image_tensor = preprocessing_pipeline(pil_image)

        # Add a batch dimension: shape becomes (1, C, H, W). PyTorch layers
        # such as nn.Linear and nn.Conv2d always expect a batch dimension,
        # even when the batch contains only one example.
        image_tensor = image_tensor.unsqueeze(0)

        return image_tensor.to(DEVICE)
    else:
        # Fallback to PIL-only implementation
        return load_and_preprocess_image_pil(image_path, image_size)


def tensor_to_numpy_image(image_tensor: Tensor) -> np.ndarray:
    """Convert a normalised image tensor back into a displayable array.

    Parameters
    ----------
    image_tensor:
        A tensor of shape ``(1, channels, height, width)`` with values in
        the range ``[0, 1]``.

    Returns
    -------
    numpy.ndarray
        An array of shape ``(height, width, channels)`` with values in
        ``[0, 1]``, suitable for display with ``matplotlib``.
    """
    # Detach from the autograd graph, move to the CPU, and drop the batch
    # dimension before rearranging the axes for matplotlib, which expects
    # channels last (H, W, C) rather than PyTorch's channels-first (C, H, W).
    image = image_tensor.detach().cpu().squeeze(0)
    image = image.permute(1, 2, 0).numpy()
    image = np.clip(image, 0.0, 1.0)
    return image


def format_output(content: str) -> None:
    """Print a neatly formatted heading describing the current stage.

    Used throughout the program to give students a clear, sequential
    narrative of what the code is doing at any given moment - this is
    intended for projection during a lecture or lab session.

    Parameters
    ----------
    content:
        A short human-readable description of the stage about to begin.
    """
    print("\n" + "=" * 70)
    print(content)
    print("=" * 70)


# -----------------------------------------------------------------------------
# 3. Encoder class
# -----------------------------------------------------------------------------
class Encoder(nn.Module):
    """The encoder half of the Variational Autoencoder.

    The encoder's job is to compress an input image into a low-dimensional
    latent representation. Unlike a standard (deterministic) autoencoder,
    a VAE's encoder does not output a single latent vector directly.
    Instead, it outputs the *parameters of a probability distribution*
    (specifically, a diagonal Gaussian) over the latent space: a mean
    vector ``mu`` and a log-variance vector ``log_var``.

    Why output a distribution rather than a single point?
    -------------------------------------------------------
    If we only learned a single latent vector per image (as a plain
    autoencoder does), the latent space could become an arbitrary,
    disconnected scattering of points with "gaps" that do not correspond
    to any realistic image. By instead forcing each image to map to a
    small *region* (a Gaussian "cloud") of latent space, and by
    encouraging nearby regions to overlap (via the KL divergence term
    explained later), the latent space becomes smooth and continuous.
    This means that points we have never explicitly trained on - for
    example, points interpolated between two training images - still
    decode into plausible-looking images.

    We predict ``log_var`` rather than ``var`` directly for numerical
    convenience: the network's raw output can be any real number,
    whereas a variance must be positive. Exponentiating ``log_var``
    guarantees a positive variance without needing extra constraints
    on the network's weights.
    """

    def __init__(self, image_size: int, number_of_channels: int, latent_dimension: int) -> None:
        """Construct the encoder network.

        Parameters
        ----------
        image_size:
            The height and width (in pixels) of the square input images.
        number_of_channels:
            The number of colour channels in the input images (3 for RGB).
        latent_dimension:
            The size of the latent vector the encoder should produce.
        """
        super().__init__()

        # We flatten the image into a sngle long vector and use fully connected
        # ("dense") layers throughout. Convolutionsal layers are usually preferred
        # for images, but fully connected network is safer
        self.input_dimension = number_of_channels * image_size * image_size

        # A stack of two hidden layers gradually reduces the dimensionality
        # from the raw pixel count down towards the latent dimension.
        # ReLU is used as our non-linearity - a standard, simple choice.
        self.shared_hidden_layers = nn.Sequential(
            nn.Linear(self.input_dimension, HIDDEN_LAYER_ONE_SIZE),
            nn.ReLU(),
            nn.Linear(HIDDEN_LAYER_ONE_SIZE, HIDDEN_LAYER_TWO_SIZE),
            nn.ReLU(),
        )

        # Two separate output "heads" branch off from the shared hidden
        # representation: one predicts the mean (mu) of the latent
        # distribution, and the other predicts the log-variance
        # (log_var). Both have the same shape: (latent_dimension,).
        self.mean_head = nn.Linear(HIDDEN_LAYER_TWO_SIZE, latent_dimension)
        self.log_variance_head = nn.Linear(HIDDEN_LAYER_TWO_SIZE, latent_dimension)

    def forward(self, image_batch: Tensor) -> Tuple[Tensor, Tensor]:
        """Run a forward pass through the encoder.

        Parameters
        ----------
        image_batch:
            A batch of images with shape
            ``(batch_size, channels, height, width)``.

        Returns
        -------
        Tuple[Tensor, Tensor]
            A tuple ``(mu, log_var)``, each of shape
            ``(batch_size, latent_dimension)``, describing the mean and
            log-variance of the approximate posterior distribution
            ``q(z | x)`` for every image in the batch.
        """
        batch_size = image_batch.shape[0]

        # Flatten each image in the batch from (C, H, W) into a single
        # long vector, ready for the fully connected layers.
        flattened_images = image_batch.view(batch_size, -1)

        hidden_representation = self.shared_hidden_layers(flattened_images)

        mean = self.mean_head(hidden_representation)
        log_variance = self.log_variance_head(hidden_representation)

        return mean, log_variance


# -----------------------------------------------------------------------------
# 4. Decoder class
# -----------------------------------------------------------------------------
class Decoder(nn.Module):
    """The decoder half of the Variational Autoencoder.

    The decoder takes a latent vector ``z`` (sampled from the
    distribution produced by the encoder) and reconstructs an image from
    it. Architecturally, it mirrors the encoder: the same layer sizes are
    used, but in reverse, gradually expanding the compact latent vector
    back up to the full number of pixels.
    """

    def __init__(
            self,
            image_size: int,
            number_of_channels: int,
            latent_dimension: int,
    ) -> None:
        """Construct the decoder network.

        Parameters
        ----------
        image_size:
            The height and width (in pixels) of the square output images.
        number_of_channels:
            The number of colour channels to reconstruct (3 for RGB).
        latent_dimension:
            The size of the latent vector this decoder accepts as input.
        """
        super().__init__()

        self.image_size = image_size
        self.number_of_channels = number_of_channels
        self.output_dimension = number_of_channels * image_size * image_size

        # The decoder is the mirror image of the encoder: it expands the latent
        # vector backup through the same hidden layer sizes, in reverse order,
        # before producing a full-size image vector
        self.network = nn.Sequential(
            nn.Linear(latent_dimension, HIDDEN_LAYER_TWO_SIZE),
            nn.ReLU(),
            nn.Linear(HIDDEN_LAYER_TWO_SIZE, HIDDEN_LAYER_ONE_SIZE),
            nn.ReLU(),
            nn.Linear(HIDDEN_LAYER_ONE_SIZE, self.output_dimension),
            nn.Sigmoid(),
        )

    def forward(self, latent_vector_batch: Tensor) -> Tensor:
        """Run a forward pass through the decoder.

        Parameters
        ----------
        latent_vector_batch:
            A batch of latent vectors with shape
            ``(batch_size, latent_dimension)``.

        Returns
        -------
        Tensor
            A batch of reconstructed images with shape
            ``(batch_size, channels, height, width)`` and pixel values in
            the range ``[0, 1]``.
        """
        batch_size = latent_vector_batch.shape[0]
        flat_reconstruction = self.network(latent_vector_batch)

        # Reshape the flat vector of pixels back into a proper image
        # tensor: (batch_size, channels, height, width)
        reconstructed_images = flat_reconstruction.view(
            batch_size, self.number_of_channels, self.image_size, self.image_size
        )

        return reconstructed_images


# -----------------------------------------------------------------------------
# 5. Variational Autoencoder
# -----------------------------------------------------------------------------
class VariationalAutoencoder(nn.Module):
    """
    A complete Variational Autoencoder combining an Encoder and Decoder.

    This class ties together the encoder, the reparameterisation trick,
    and the decoder into a single, end-to-end trainable model.
    """

    def __init__(
        self,
        image_size: int = IMAGE_SIZE,
        number_of_channels: int = NUMBER_OF_CHANNELS,
        latent_dimension: int = LATENT_DIMENSIONS,
    ) -> None:
        """
        Construct the VAE from an encoder and a decoder.

        Parameters
        ----------
        image_size:
            The height and width (in pixels) of the square images this
            VAE will operate on.
        number_of_channels:
            The number of colour channels in the images (3 for RGB).
        latent_dimension:
            The size of the compressed latent representation.
        """
        super().__init__()

        self.encoder = Encoder(image_size, number_of_channels, latent_dimension)
        self.decoder = Decoder(image_size, number_of_channels, latent_dimension)
        self.latent_dimension = latent_dimension

    def reparameterize(self, mean: Tensor, log_variance: Tensor) -> Tensor:
        """
        Sample a latent vector using the reparameterisation trick.

        The Problem
        -----------
        We need to sample ``z`` from the distribution
        ``N(mean, variance)`` so that the decoder has something to
        reconstruct from. However, "sampling" is a random, non-
        differentiable operation - we cannot backpropagate gradients
        through a random number generator directly, which would prevent
        us from training the encoder with gradient descent.

        The Trick
        ---------
        Instead of sampling ``z`` directly from ``N(mean, variance)``,
        we sample ``epsilon`` from a *fixed*, parameter-free standard
        normal distribution ``N(0, 1)``, and then compute::

            z = mean + std_deviation * epsilon

        This produces a value with exactly the same distribution as
        sampling directly from ``N(mean, variance)``, but now all the
        randomness is confined to ``epsilon``, which does not depend on
        the network's parameters. The path from ``mean`` and
        ``log_variance`` to ``z`` is now a simple, differentiable
        arithmetic expression, so gradients can flow back through
        ``mean`` and ``log_variance`` into the encoder during
        backpropagation.

        Parameters
        ----------
        mean:
            The mean of the latent distribution, shape
            ``(batch_size, latent_dimension)``.
        log_variance:
            The log-variance of the latent distribution, same shape as
            ``mean``.

        Returns
        -------
        Tensor
            A sampled latent vector ``z``, the same shape as ``mean``.
        """
        # Converting log-variance back to a standard deviation.
        # We work with log-variance for numerical stability (see the
        # Encoder docstring), and convert to a standard deviation here
        # purely for the sampling arithmetic itself.
        standard_deviation = torch.exp(0.5 * log_variance)

        # Epsilon is random 'noise' drawn from the standard normal distribution
        # it has no learnable parameters, so it's safe to sample directly without backpropagation
        epsilon = torch.randn_like(standard_deviation)

        # The reparameterisation trick
        sampled_latent_vector = epsilon * standard_deviation + mean
        return sampled_latent_vector

    def forward(self, image_batch: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Run a full forward pass: encode, sample, then decode.

        Parameters
        ----------
        image_batch:
            A batch of input images, shape
            ``(batch_size, channels, height, width)``.

        Returns
        -------
        Tuple[Tensor, Tensor, Tensor]
            A tuple ``(reconstruction, mean, log_variance)`` where
            ``reconstruction`` is the decoder's output image, and
            ``mean``/``log_variance`` describe the latent distribution
            produced by the encoder (needed later to compute the KL
            divergence term of the loss).
        """
        mean, log_variance = self.encoder(image_batch)
        latent_vector = self.reparameterize(mean, log_variance)
        reconstruction = self.decoder(latent_vector)
        return reconstruction, mean, log_variance

    def encode_to_latent_vector(self, image_batch: Tensor) -> Tensor:
        """Encode an image to its latent vector (mean only)."""
        mean, _ = self.encoder(image_batch)
        return mean


# ---------------------------------------------------------------------
# 6. Loss Function
# ---------------------------------------------------------------------
def compute_vae_loss(reconstructed_images: Tensor, original_images: Tensor,
                     mean: Tensor, log_variance: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    """
    Compute the VAE loss: reconstruction loss + KL divergence.

    Parameters
    ----------
    reconstructed_images:
        The images produced by the decoder.
    original_images:
        The original input images.
    mean:
        The mean of the latent distribution from the encoder.
    log_variance:
        The log-variance of the latent distribution from the encoder.

    Returns
    -------
    Tuple[Tensor, Tensor, Tensor]
        Total loss, reconstruction loss, and KL divergence.
    """
    # Reconstruction loss: summed squared pixel-wise error. We use 'sum'
    # reduction (rather than 'mean') so that this term is on a comparable scale
    # to the KL divergence, which is also a sum over latent dimensions.
    reconstruction_loss = functional.mse_loss(
        reconstructed_images, original_images, reduction='sum'
    )

    # KL divergence between the encoder's distribution N(mean, variance)
    # and the standard normal prior N(0,1). For two diagonal Gaussians,
    # this has a convenient closed-form expression:
    # KL = -0.5 * sum(1 + log_variance - mean^2 - exp(log_variance))
    # Intuition: this term is zero exactly when mean = 0 and variance = 1
    # (i.e. when the encoder's output matches the prior), and grows whenever
    # the encoder pushes the mean away from zero or the variance away from one
    kl_divergence = -0.5 * torch.sum(1 + log_variance - mean.pow(2) - log_variance.exp())

    total_loss = reconstruction_loss + kl_divergence
    return total_loss, reconstruction_loss, kl_divergence


# ------------------------------------------------------------------------
# 7. Training Function
# ------------------------------------------------------------------------
def train_vae_on_single_image(
        model: VariationalAutoencoder,
        image_tensor: Tensor,
        number_of_epochs: int,
        learning_rate: float,
) -> Tuple[float, float]:
    """Train the VAE by repeatedly overfitting it to a single image.

    Why train on only one image?
    -----------------------------
    Ordinarily, a VAE is trained on a large dataset (thousands or
    millions of images) so that it learns a latent space that
    generalises to unseen images. Here, however, our goal is purely
    educational: we want students to *see*, as directly as possible, how
    an image can be compressed into a small latent vector and then
    reconstructed. Training repeatedly on a single image causes the
    network to deliberately overfit to it - the model is not learning
    a general theory of "what images look like", it is learning to
    memorise and faithfully reproduce this one specific image via a
    64-dimensional bottleneck. Watching the reconstruction loss fall,
    epoch by epoch, gives a clear, visual demonstration of the
    encode-decode process without the added complexity of a full
    dataset, data loaders, batching, or validation splits.

    Parameters
    ----------
    model:
        The VAE model to train, already moved to the correct device.
    image_tensor:
        The single preprocessed image, shape ``(1, C, H, W)``.
    number_of_epochs:
        The number of times to repeat training on the single image.
    learning_rate:
        The learning rate used by the Adam optimiser.

    Returns
    -------
    Tuple[float, float]
        The final reconstruction loss and KL divergence values.
    """
    optimizer = Adam(model.parameters(), lr=learning_rate)
    model.train()
    final_reconstruction_loss = 0.0
    final_kl_divergence = 0.0

    # tqdm wraps our epoch range to give a live, visual progress bar in the terminal
    progress_bar = tqdm(range(number_of_epochs), desc="Training VAE", unit="epochs")
    for epoch in progress_bar:
        optimizer.zero_grad()

        reconstruction, mean, log_variance = model(image_tensor)

        total_loss, reconstruction_loss, kl_divergence = compute_vae_loss(
            reconstruction, image_tensor, mean, log_variance
        )

        # Backpropagation: compute gradient of the total loss with
        # respect to every trainable parameter in the encoder and decoder
        # thanks to the differentiable reparameterisation trick
        total_loss.backward()
        optimizer.step()

        final_reconstruction_loss = reconstruction_loss.item()
        final_kl_divergence = kl_divergence.item()

        # Update the progress bar with concise, live-updating numbers
        progress_bar.set_postfix(
            {
                "total_loss": f"{total_loss.item():.2f}",
                "recon_loss": f"{reconstruction_loss.item():.2f}",
                "kl_loss": f"{kl_divergence.item():.2f}",
            }
        )

    return final_reconstruction_loss, final_kl_divergence


# ------------------------------------------------------------
# 8. Visualizations
# -------------------------------------------------------------
def display_and_save_comparison(
        original_image_tensor: Tensor,
        reconstructed_image_tensor: Tensor,
        output_path: Path,
) -> None:
    """Display and save the original and reconstructed images side-by-side."""
    original_image_array = tensor_to_numpy_image(original_image_tensor)
    reconstructed_image_array = tensor_to_numpy_image(reconstructed_image_tensor)

    # Save the reconstruction to disk first, independently of the matplotlib display,
    # using Pillow so that the save file does not depend on matplotlib's figure rendering settings
    reconstructed_uint8 = (reconstructed_image_array * 255).astype(np.uint8)
    Image.fromarray(reconstructed_uint8).save(output_path)

    # Now build a simple side-by-side comparison figure
    fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(10, 5))

    axes[0].imshow(original_image_array)
    axes[0].set_title("Original Image", fontsize=14, fontweight='bold')
    axes[0].axis('off')

    axes[1].imshow(reconstructed_image_array)
    axes[1].set_title("Reconstructed Image", fontsize=14, fontweight='bold')
    axes[1].axis('off')

    fig.suptitle("VAE Image Compression - Original vs Reconstruction",
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.show()


def print_compression_statistics(
    original_image_tensor: Tensor,
    latent_dimension: int,
    final_reconstruction_loss: float,
    final_kl_divergence: float,
) -> None:
    """
    Print conceptual compression statistics for the VAE.
    """
    print("\n" + "=" * 70)
    print("COMPRESSION STATISTICS")
    print("=" * 70)

    # Calculate the number of pixels in the original image
    _, channels, height, width = original_image_tensor.shape
    original_pixels = channels * height * width

    # Compare to latent dimension
    compression_ratio = original_pixels / latent_dimension

    print(f"Original image pixels:       {original_pixels:,}")
    print(f"Latent vector dimensions:    {latent_dimension}")
    print(f"Compression ratio:           {compression_ratio:.1f}:1")
    print(f"Information reduction:       {(1 - 1/compression_ratio) * 100:.1f}%")
    print("\nLoss Metrics:")
    print(f"Final reconstruction loss:   {final_reconstruction_loss:.2f}")
    print(f"Final KL divergence:         {final_kl_divergence:.2f}")

    # Explain the trade-off
    print("\nUnderstanding the Loss Values:")
    print("- Reconstruction loss measures how well the decoder can reproduce")
    print("  the original image from the latent vector.")
    print("- KL divergence measures how much the learned latent distribution")
    print("  deviates from a standard normal distribution.")
    print("- These two terms are in tension: minimizing KL divergence makes")
    print("  the latent space smooth but may reduce reconstruction quality,")
    print("  while minimizing reconstruction loss may lead to a less smooth")
    print("  latent space that doesn't generalize well.")


# -------------------------------------------------------------
# Main Execution Function
# -------------------------------------------------------------
def main() -> None:
    """Run the complete VAE image compression demonstration.

    This function orchestrates the entire pipeline, stage by stage, with
    clear console output describing what is happening at each point. It
    is intended to be read top-to-bottom as a narrative of how a VAE
    compresses and reconstructs a single image.
    """
    # Set random seed for reproducibility
    set_random_seed(RANDOM_SEED)

    # Stage I: Load image
    format_output("Stage I: Loading the original image")
    print(f"Reading image from: {ORIGINAL_IMAGE_PATH}")

    try:
        original_image_tensor = load_and_preprocess_image(ORIGINAL_IMAGE_PATH, IMAGE_SIZE)
    except FileNotFoundError as error:
        print(f"Error: {error}")
        sys.exit(1)

    print(f"Image loaded and resized to {IMAGE_SIZE} x {IMAGE_SIZE}")
    print(f"Tensor Shape: {tuple(original_image_tensor.shape)}")
    print(f"Running on device: {DEVICE}")

    # Stage II: Building the encoder and decoder
    format_output("Stage II: Building the encoder and decoder networks")
    print(f"The encoder compresses a")
    print(f"{IMAGE_SIZE} x {IMAGE_SIZE} x {NUMBER_OF_CHANNELS} image down to ")
    print(f"a {LATENT_DIMENSIONS}-dimensional latent distribution (mean and log-variance)")
    print(f"The decoder performs the reverse operation: it expands a ")
    print(f"{LATENT_DIMENSIONS}-dimensional latent vector back into a full ")
    print(f"{IMAGE_SIZE} x {IMAGE_SIZE} x {NUMBER_OF_CHANNELS} image")

    vae_model = VariationalAutoencoder(
        image_size=IMAGE_SIZE,
        number_of_channels=NUMBER_OF_CHANNELS,
        latent_dimension=LATENT_DIMENSIONS,
    ).to(DEVICE)

    number_of_parameters = sum(
        param.numel() for param in vae_model.parameters()
    )
    print(f"\nTotal trainable parameters: {number_of_parameters:,}")

    # Stage III: Training (deliberately overfitting to one image)
    format_output("Stage III: Training the VAE on a single image")
    print("By training with only one training image, the network is intentionally")
    print("being overfitted. This is not how VAEs are used in practice, but it lets us watch,")
    print("epoch by epoch, how the network learns to encode and reconstruct one specific image")
    print("through a narrow latent bottleneck.")

    final_reconstruction_loss, final_kl_divergence = train_vae_on_single_image(
        vae_model,
        original_image_tensor,
        number_of_epochs=NUMBER_OF_EPOCHS,
        learning_rate=LEARNING_RATE,
    )

    # Stage IV: Compression and reconstruction
    format_output("Stage IV: Compressing and reconstructing the image")
    print("Using the trained VAE to encode the image into a latent vector")
    print("and then decode it back to an image.")

    vae_model.eval()
    with torch.no_grad():
        latent_vector = vae_model.encode_to_latent_vector(original_image_tensor)
        reconstructed_image, _, _ = vae_model(original_image_tensor)

    # Stage V: Save and display results
    format_output("Stage V: Saving and displaying results")
    print(f"Saving reconstructed image to: {RECONSTRUCTED_IMAGE_PATH}")

    # Display and save comparison
    display_and_save_comparison(
        original_image_tensor,
        reconstructed_image,
        RECONSTRUCTED_IMAGE_PATH,
    )

    # Stage VI: Compression statistics
    print_compression_statistics(
        original_image_tensor,
        LATENT_DIMENSIONS,
        final_reconstruction_loss,
        final_kl_divergence,
    )

    # Final summary
    print("\n" + "=" * 70)
    print("DEMO COMPLETED SUCCESSFULLY")
    print("=" * 70)
    print(f"Original image:    {ORIGINAL_IMAGE_PATH}")
    print(f"Reconstructed:     {RECONSTRUCTED_IMAGE_PATH}")
    print(f"Latent dimension:  {LATENT_DIMENSIONS}")
    print("=" * 70)


# -----------------------------------------------------------
# Run the script by invoking its main() function
# -----------------------------------------------------------
if __name__ == "__main__":
    main()