import matplotlib.pyplot as plt
import torch

def plot_progress(epoch, loss, delta_n_raw, intensity, target, num_layers, sphere):
    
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
        intensity.detach(),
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

