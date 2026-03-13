import os
import torch
import numpy as np
import pandas as pd
import pywt
from torch.utils.data import Dataset


class ParkinsonGaitDataset(Dataset):
    """
    Custom PyTorch Dataset for Parkinson's 1D Signal Modalities (Gait VGRF).
    Applies Wavelet Packet Transform to isolate tremor frequencies.
    """

    def __init__(self, file_paths, labels, max_length=12000, apply_wpt=True):
        """
        Args:
            file_paths (list): List of paths to the PhysioNet gait .txt files.
            labels (list): Corresponding binary labels (0 for Healthy, 1 for PD).
            max_length (int): Fixed sequence length (12000 = 120 seconds at 100Hz).
            apply_wpt (bool): Whether to apply Wavelet Packet Transform.
        """
        self.file_paths = file_paths
        self.labels = labels
        self.max_length = max_length
        self.apply_wpt = apply_wpt

    def pad_or_truncate(self, signal):
        """Forces the sequence to be exactly 'max_length' for PyTorch batching."""
        if len(signal) > self.max_length:
            return signal[: self.max_length]
        elif len(signal) < self.max_length:
            padding = self.max_length - len(signal)
            return np.pad(signal, (0, padding), "constant", constant_values=0)
        return signal

    def extract_wavelet_channels(self, signal):
        """
        Decomposes the 1D signal using WPT.
        Returns stacked frequency nodes as 'channels' for the 1D-ConXNet.
        """
        # db4 is a standard wavelet for biomechanical signals
        wp = pywt.WaveletPacket(
            data=signal, wavelet="db4", mode="symmetric", maxlevel=3
        )

        # We select specific nodes. 'aaa' is the baseline walk, the 'd' nodes contain tremors.
        nodes = ["aaa", "aad", "ada", "add"]

        coeffs = []
        for node in nodes:
            # Pad/truncate each frequency band
            coeffs.append(self.pad_or_truncate(wp[node].data))

        # Shape becomes [4, Sequence_Length]
        return np.vstack(coeffs)

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        file_path = self.file_paths[idx]
        label = self.labels[idx]

        # Load the raw text file
        df = pd.read_csv(file_path, sep="\t", header=None)

        # Column 17 is Total Left Force, Column 18 is Total Right Force (0-indexed)
        left_force = df[17].values
        right_force = df[18].values

        if self.apply_wpt:
            # Extract 4 wavelet channels for each foot
            left_channels = self.extract_wavelet_channels(left_force)
            right_channels = self.extract_wavelet_channels(right_force)

            # Stack them: 4 Left + 4 Right = 8 Channels total
            # Final Shape: [8, max_length]
            final_signal = np.concatenate((left_channels, right_channels), axis=0)
        else:
            # Baseline without WPT: just pad the raw forces (Shape: [2, max_length])
            left_pad = self.pad_or_truncate(left_force)
            right_pad = self.pad_or_truncate(right_force)
            final_signal = np.vstack([left_pad, right_pad])

        # Convert to PyTorch float32 tensor
        tensor_signal = torch.tensor(final_signal, dtype=torch.float32)
        tensor_label = torch.tensor(label, dtype=torch.float32)

        return tensor_signal, tensor_label


if __name__ == "__main__":
    print("Gait Loader class defined successfully.")
