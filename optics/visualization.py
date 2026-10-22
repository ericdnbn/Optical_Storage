import matplotlib.pyplot as plt
import torch

def plot_progress(epoch, loss, delta_n_raw, image, target, num_layers, sphere):
    
    print(
        f"Epoch {epoch:4d} "
        f"Loss = {loss.item():.6f}"
    )

    fig, ax = plt.subplots(
            1,
            3,
            figsize=(15,4)
    )

    # Display only the middle layer
    #middle = num_layers // 2

    # Display the last layer
    last = num_layers - 1

    delta_n_display = (
        delta_n_raw[last]
        * sphere.object_mask[last]
    )

    ax[0].imshow(
        delta_n_display.detach(),
        cmap="twilight",
        vmin=-torch.pi,
        vmax=torch.pi
    )
    ax[0].set_title(f"Delta N Layer {last}")

    ax[1].imshow(
        image.detach(),
        cmap="gray"
    )
    ax[1].set_title("Projected Image")

    ax[2].imshow(
        target.detach(),
        cmap="gray"
    )
    ax[2].set_title("Target")

    plt.tight_layout()
    plt.show()


def plot_performance_map(distance, width, performance_map_mse, save_path=None, show=True):

    fig, ax = plt.subplots(
            1,
            2,
            figsize=(15,4)
    )

    ax[0].plot(distance, width, color="blue")
    
    ax[0].set_title(f"Distance vs. Width")
    ax[0].set_xlabel('Distance')
    ax[0].set_ylabel('Width')

    ax[1].plot(distance, performance_map_mse)
    
    ax[1].set_title("Distance vs. MSE")
    ax[1].set_xlabel('Distance')
    ax[1].set_ylabel('MSE')

    plt.tight_layout()

    if save_path is not None:
    
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

        plt.close()
    
    if show:

        plt.show()

def plot_epoch_metrics(epoch_history, save_path=None, show=True):

    """
    Plot loss metrics over the course of optimization.
    """

    epochs = [e["epoch"] for e in epoch_history]

    loss = [e["loss"] for e in epoch_history]

    mse = [e["mse"] for e in epoch_history]

    cosine = [e["cosine"] for e in epoch_history]

    fig, ax = plt.subplots(
            3,
            1,
            figsize=(15,12)
    )

    ax[0].plot(epochs, mse, color="blue")
    
    ax[0].set_title(f"Epochs vs. Mean Squared Error")
    ax[0].set_xlabel('Epochs')
    ax[0].set_ylabel('Mean Squared Error')

    ax[1].plot(epochs, cosine)
    
    ax[1].set_title("Epochs vs. Cosine")
    ax[1].set_xlabel('Epochs')
    ax[1].set_ylabel('Cosine')

    ax[2].plot(epochs, loss)
    
    ax[2].set_title("Epochs vs. Loss")
    ax[2].set_xlabel('Epochs')
    ax[2].set_ylabel('Loss')

    plt.tight_layout()

    if save_path is not None:

        plt.savefig(save_path, dpi=300, bbox_inches="tight")

        plt.close()
    
    if show:

        plt.show()




def plot_inverse_design_progress(epoch, image, target, physical_delta_n,
                                 epoch_history=None, baseline_mse=None,
                                 max_delta_n=None, save_path=None, show=True):
    """Plot detector irradiance and *physical* manufactured index modulation.

    Does not apply manufacturing transforms or compute physical metrics.
    Image and target are compared on one common W/m² scale.
    """
    import numpy as np

    def array(tensor):
        return tensor.detach().float().cpu().numpy() if isinstance(tensor, torch.Tensor) else np.asarray(tensor)

    im, tg, dn = array(image), array(target), array(physical_delta_n)
    if im.shape != tg.shape:
        raise ValueError(f"Image {im.shape} and target {tg.shape} shapes differ")
    if dn.ndim != 3:
        raise ValueError("physical_delta_n must have shape [z, y, x]")
    vmax = max(float(np.nanmax(im)), float(np.nanmax(tg)), 1e-12)
    dn_max = float(max_delta_n) if max_delta_n is not None else max(float(np.nanmax(dn)), 1e-12)
    fig, ax = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    m = ax[0, 0].imshow(tg, cmap="inferno", vmin=0, vmax=vmax)
    ax[0, 0].set_title("Target irradiance [W/m²]")
    ax[0, 1].imshow(im, cmap="inferno", vmin=0, vmax=vmax)
    ax[0, 1].set_title("Predicted irradiance [W/m²]")
    fig.colorbar(m, ax=ax[0, :2], shrink=0.75)
    err = im - tg
    bound = max(float(np.nanmax(np.abs(err))), 1e-12)
    e = ax[0, 2].imshow(err, cmap="coolwarm", vmin=-bound, vmax=bound)
    ax[0, 2].set_title("Prediction − target [W/m²]")
    fig.colorbar(e, ax=ax[0, 2], shrink=0.75)
    z, y, x = (s // 2 for s in dn.shape)
    d = ax[1, 0].imshow(dn[z], cmap="viridis", vmin=0, vmax=dn_max)
    ax[1, 0].set_title("Physical Δn: central XY")
    ax[1, 1].imshow(dn[:, y, :], cmap="viridis", vmin=0, vmax=dn_max)
    ax[1, 1].set_title("Physical Δn: central XZ")
    fig.colorbar(d, ax=ax[1, :2], shrink=0.75)
    if epoch_history:
        ax[1, 2].plot([row["epoch"] for row in epoch_history],
                      [row["mse"] for row in epoch_history], label="Training MSE")
    if baseline_mse is not None:
        ax[1, 2].axhline(float(baseline_mse), ls="--", color="gray", label="Baseline MSE")
    ax[1, 2].set_title("Physical MSE [(W/m²)²]")
    ax[1, 2].set_xlabel("Epoch")
    ax[1, 2].legend(loc="best")
    fig.suptitle(f"Epoch {epoch} | max Δn={np.nanmax(dn):.5g} | std Δn={np.nanstd(dn):.5g}")
    if save_path is not None:
        from pathlib import Path
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=140, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return fig
