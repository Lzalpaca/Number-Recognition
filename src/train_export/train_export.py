import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision
import torchvision.transforms as transforms
import numpy as np
import struct
import os
import gzip

# ============================================================
# Global network structure parameters
# Modify these to change the network architecture.
# These MUST match the C++ CNN::predict logic.
# ============================================================

# Input image dimensions
IMAGE_WIDTH  = 28
IMAGE_HEIGHT = 28

# Normalization parameters (MNIST standard)
NORMALIZE_AVERAGE = 0.1307
NORMALIZE_STD     = 0.3081

# Model binary magic number: "NNC1" in little-endian
MODEL_MAGIC = 0x4E4E4331

# Batch Normalization
USE_BATCH_NORM = True
BN_EPS         = 1e-5

# Dropout (applied between FC layers during training; no-op at inference)
USE_DROPOUT   = True
DROPOUT_PROB  = 0.3

# Convolutional layers definition
# Each tuple: (in_channels, out_channels, kernel_size, stride, padding, has_pool, pool_size, pool_stride)
CONV_LAYERS = [
    # Conv1: 1->16, 3x3, pad=1 -> 28x28, pool -> 14x14
    (1,  16, 3, 1, 1, True,  2, 2),
    # Conv2: 16->32, 3x3, pad=1 -> 14x14, pool -> 7x7
    (16, 32, 3, 1, 1, True,  2, 2),
    # Conv3: 32->64, 3x3, pad=1 -> 7x7, pool -> 3x3
    (32, 64, 3, 1, 1, True,  2, 2),
]

# Fully-connected layers definition
# Each tuple: (input_dim, output_dim)
# input_dim of first FC layer is computed automatically from the last conv output
FC_LAYERS = [
    (None, 256),   # input_dim computed as: last_conv_out_ch * last_pool_w * last_pool_h
    (256,  128),
    (128,  10),
]

# Training hyperparameters
BATCH_SIZE  = 128
NUM_EPOCHS  = 20
LEARNING_RATE = 0.001
LR_SCHEDULER_FACTOR   = 0.5
LR_SCHEDULER_PATIENCE = 2


# ============================================================
# Compute FC1 input dimension from conv layer definitions
# ============================================================
def compute_fc1_input_dim():
    """Compute the flattened dimension after the last conv/pool layer."""
    w = IMAGE_WIDTH
    h = IMAGE_HEIGHT
    ch = CONV_LAYERS[0][0]  # first input channels (should be 1)

    for conv in CONV_LAYERS:
        in_ch, out_ch, k, stride, pad, has_pool, pool_size, pool_stride = conv
        # Conv output size
        w = (w + 2 * pad - k) // stride + 1
        h = (h + 2 * pad - k) // stride + 1
        if has_pool:
            w = (w - pool_size) // pool_stride + 1
            h = (h - pool_size) // pool_stride + 1
        ch = out_ch

    return ch * w * h


# Fill in the first FC layer's input_dim
_fc1_input = compute_fc1_input_dim()
FC_LAYERS[0] = (_fc1_input, FC_LAYERS[0][1])


# ----------------------------- 1. Custom Dataset for augmented MNIST-like binary files -----------------------------
class AugmentedMNIST(Dataset):
    """
    Reads MNIST-like binary format (same as IDX format) with custom magic numbers.
    Format:
      [magic: uint32 big-endian][num_images: uint32][rows: uint32][cols: uint32][pixel data: uint8...]
    Labels:
      [magic: uint32 big-endian][num_labels: uint32][label data: uint8...]
    """
    def __init__(self, images_path, labels_path, transform=None):
        self.transform = transform

        # Read images
        with open(images_path, 'rb') as f:
            magic = struct.unpack('>I', f.read(4))[0]
            num_images = struct.unpack('>I', f.read(4))[0]
            rows = struct.unpack('>I', f.read(4))[0]
            cols = struct.unpack('>I', f.read(4))[0]
            image_size = rows * cols
            print(f"  Images magic={magic}, num={num_images}, rows={rows}, cols={cols}")

            raw_data = f.read(num_images * image_size)
            self.images = np.frombuffer(raw_data, dtype=np.uint8).reshape(num_images, rows, cols).astype(np.float32) / 255.0

        # Read labels
        with open(labels_path, 'rb') as f:
            magic = struct.unpack('>I', f.read(4))[0]
            num_labels = struct.unpack('>I', f.read(4))[0]
            print(f"  Labels magic={magic}, num={num_labels}")

            raw_data = f.read(num_labels)
            self.labels = np.frombuffer(raw_data, dtype=np.uint8).astype(np.int64)

        assert len(self.images) == len(self.labels), f"Image/label count mismatch: {len(self.images)} vs {len(self.labels)}"
        print(f"  Loaded {len(self.images)} samples from augmented dataset.")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = self.images[idx]  # shape: [28, 28], float32 in [0, 1]
        label = self.labels[idx]

        # Add channel dimension: [28, 28] -> [1, 28, 28]
        img = torch.from_numpy(img).unsqueeze(0)

        if self.transform:
            img = self.transform(img)

        return img, label


# ----------------------------- 2. Dynamic CNN built from global structure parameters -----------------------------
class DynamicCNN(nn.Module):
    """
    CNN whose architecture is entirely determined by the global
    CONV_LAYERS, FC_LAYERS, USE_BATCH_NORM, and USE_DROPOUT definitions above.
    """
    def __init__(self):
        super(DynamicCNN, self).__init__()

        self.conv_blocks = nn.ModuleList()
        self.fc_layers   = nn.ModuleList()

        # Build convolutional blocks: Conv -> [BN] -> ReLU -> [Pool]
        for i, conv in enumerate(CONV_LAYERS):
            in_ch, out_ch, k, stride, pad, has_pool, pool_size, pool_stride = conv

            block = nn.Sequential()
            block.add_module(f'conv{i+1}', nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=stride, padding=pad))
            if USE_BATCH_NORM:
                block.add_module(f'bn{i+1}', nn.BatchNorm2d(out_ch, eps=BN_EPS))
            block.add_module(f'relu{i+1}', nn.ReLU())
            if has_pool:
                block.add_module(f'pool{i+1}', nn.MaxPool2d(kernel_size=pool_size, stride=pool_stride))

            self.conv_blocks.append(block)

        # Build fully-connected layers
        for i, fc in enumerate(FC_LAYERS):
            in_dim, out_dim = fc
            self.fc_layers.append(nn.Linear(in_dim, out_dim))

        # Dropout layer (shared, applied only during training)
        self.dropout = nn.Dropout(p=DROPOUT_PROB) if USE_DROPOUT else None

    def forward(self, x):
        # Convolutional blocks
        for block in self.conv_blocks:
            x = block(x)

        # Flatten
        x = x.view(x.size(0), -1)

        # FC layers (all but last with ReLU + optional Dropout)
        for i, fc in enumerate(self.fc_layers):
            x = fc(x)
            if i < len(self.fc_layers) - 1:
                x = torch.relu(x)
                if self.dropout is not None:
                    x = self.dropout(x)

        return x


# ----------------------------- 3. Export weights to binary file -----------------------------
def export_weights(model, filename="model.bin"):
    """
    Binary format (all little-endian):

    [magic: uint32] = MODEL_MAGIC
    [image_width: uint32]
    [image_height: uint32]
    [normalize_average: float32]
    [normalize_std: float32]

    [num_conv_layers: uint32]
    For each conv layer:
      [input_channels: uint32]
      [output_channels: uint32]
      [kernel_width: uint32]
      [kernel_height: uint32]
      [stride: uint32]
      [padding: uint32]
      [has_pool: uint32]
      [pool_size: uint32]
      [pool_stride: uint32]

    [num_fc_layers: uint32]
    For each fc layer:
      [input_dim: uint32]
      [output_dim: uint32]

    [has_batchnorm: uint32]       (0 or 1)
    [bn_eps: float32]             (only meaningful if has_batchnorm=1)

    Weight data:
    For each conv layer:
      weight: [out_ch * in_ch * kw * kh] float32  (C-order)
      bias:   [out_ch] float32
      if has_batchnorm:
        bn_gamma:        [out_ch] float32
        bn_beta:         [out_ch] float32
        bn_running_mean: [out_ch] float32
        bn_running_var:  [out_ch] float32
    For each fc layer:
      weight: [out_dim * in_dim] float32  (C-order)
      bias:   [out_dim] float32
    """
    def tensor_to_float32_numpy(tensor):
        return tensor.detach().cpu().numpy().astype(np.float32).ravel(order='C')

    os.makedirs(os.path.dirname(filename) or '.', exist_ok=True)

    with open(filename, 'wb') as f:
        # ---- Header ----
        f.write(struct.pack('<I', MODEL_MAGIC))
        f.write(struct.pack('<I', IMAGE_WIDTH))
        f.write(struct.pack('<I', IMAGE_HEIGHT))
        f.write(struct.pack('<f', NORMALIZE_AVERAGE))
        f.write(struct.pack('<f', NORMALIZE_STD))

        # ---- Conv layer structure ----
        f.write(struct.pack('<I', len(CONV_LAYERS)))
        for conv in CONV_LAYERS:
            in_ch, out_ch, k, stride, pad, has_pool, pool_size, pool_stride = conv
            f.write(struct.pack('<I', in_ch))
            f.write(struct.pack('<I', out_ch))
            f.write(struct.pack('<I', k))
            f.write(struct.pack('<I', k))
            f.write(struct.pack('<I', stride))
            f.write(struct.pack('<I', pad))
            f.write(struct.pack('<I', 1 if has_pool else 0))
            f.write(struct.pack('<I', pool_size if has_pool else 0))
            f.write(struct.pack('<I', pool_stride if has_pool else 0))

        # ---- FC layer structure ----
        f.write(struct.pack('<I', len(FC_LAYERS)))
        for fc in FC_LAYERS:
            in_dim, out_dim = fc
            f.write(struct.pack('<I', in_dim))
            f.write(struct.pack('<I', out_dim))

        # ---- BN flag and epsilon ----
        has_bn = 1 if USE_BATCH_NORM else 0
        f.write(struct.pack('<I', has_bn))
        f.write(struct.pack('<f', float(BN_EPS)))

        # ---- Weight data ----
        # Conv layers: weight, bias, [BN params]
        for i, block in enumerate(model.conv_blocks):
            conv_layer = block[0]   # nn.Conv2d
            data = tensor_to_float32_numpy(conv_layer.weight)
            f.write(data.tobytes())
            data = tensor_to_float32_numpy(conv_layer.bias)
            f.write(data.tobytes())

            if USE_BATCH_NORM:
                # BN layer is at index 1 in the sequential block
                bn_layer = block[1]  # nn.BatchNorm2d
                for bn_param in [bn_layer.weight, bn_layer.bias,
                                 bn_layer.running_mean, bn_layer.running_var]:
                    data = tensor_to_float32_numpy(bn_param)
                    f.write(data.tobytes())

        # FC layers: weight, bias
        for fc in model.fc_layers:
            data = tensor_to_float32_numpy(fc.weight)
            f.write(data.tobytes())
            data = tensor_to_float32_numpy(fc.bias)
            f.write(data.tobytes())

        file_size = f.tell()

    print(f"Weights exported to {filename}, total size: {file_size} bytes")

    # Print structure summary
    print(f"\nNetwork structure exported:")
    print(f"  Image: {IMAGE_WIDTH}x{IMAGE_HEIGHT}, normalize({NORMALIZE_AVERAGE}, {NORMALIZE_STD})")
    print(f"  BatchNorm: {'ON (eps=' + str(BN_EPS) + ')' if USE_BATCH_NORM else 'OFF'}")
    print(f"  Dropout:   {'ON (p=' + str(DROPOUT_PROB) + ')' if USE_DROPOUT else 'OFF'}")
    print(f"  Conv layers: {len(CONV_LAYERS)}")
    for i, conv in enumerate(CONV_LAYERS):
        in_ch, out_ch, k, stride, pad, has_pool, pool_size, pool_stride = conv
        pool_str = f" + MaxPool({pool_size}x{pool_size}, stride={pool_stride})" if has_pool else ""
        bn_str = " + BN" if USE_BATCH_NORM else ""
        print(f"    [{i}] Conv: {in_ch}->{out_ch}, k={k}x{k}, s={stride}, p={pad}{bn_str}{pool_str}")
    print(f"  FC layers: {len(FC_LAYERS)}")
    for i, fc in enumerate(FC_LAYERS):
        in_dim, out_dim = fc
        do_str = " + Dropout" if USE_DROPOUT and i < len(FC_LAYERS) - 1 else ""
        print(f"    [{i}] FC: {in_dim} -> {out_dim}{do_str}")
    print(f"  Total floats: {sum(p.numel() for p in model.parameters())}")


# ----------------------------- 4. Train model -----------------------------
def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}")

    # Print network structure
    print("\n========================================")
    print("  Network Structure")
    print("========================================")
    print(f"  Image: {IMAGE_WIDTH}x{IMAGE_HEIGHT}")
    print(f"  Normalize: mean={NORMALIZE_AVERAGE}, std={NORMALIZE_STD}")
    print(f"  BatchNorm: {'ON' if USE_BATCH_NORM else 'OFF'}")
    print(f"  Dropout:   {'ON (p=' + str(DROPOUT_PROB) + ')' if USE_DROPOUT else 'OFF'}")
    print(f"  Conv layers: {len(CONV_LAYERS)}")
    for i, conv in enumerate(CONV_LAYERS):
        in_ch, out_ch, k, stride, pad, has_pool, pool_size, pool_stride = conv
        pool_str = f" + MaxPool({pool_size}x{pool_size}, s={pool_stride})" if has_pool else ""
        print(f"    [{i}] {in_ch}->{out_ch}, k={k}, s={stride}, p={pad}{pool_str}")
    print(f"  FC layers: {len(FC_LAYERS)}")
    for i, fc in enumerate(FC_LAYERS):
        in_dim, out_dim = fc
        print(f"    [{i}] {in_dim} -> {out_dim}")
    print("========================================\n")

    # Get the script directory for relative path resolution
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.join(script_dir, '..', '..')
    bin_dir = os.path.join(project_root, 'bin')
    augmented_dir = os.path.join(project_root, 'data', 'augmented')

    # MNIST normalization parameters
    mnist_mean = (NORMALIZE_AVERAGE,)
    mnist_std = (NORMALIZE_STD,)

    # Normalize transform (applied after ToTensor which maps [0,255]->[0.0,1.0])
    normalize_transform = transforms.Normalize(mnist_mean, mnist_std)

    # Try to load combined augmented dataset first
    combined_train_images = os.path.join(augmented_dir, 'combined_train_images')
    combined_train_labels = os.path.join(augmented_dir, 'combined_train_labels')
    combined_test_images = os.path.join(augmented_dir, 'combined_test_images')
    combined_test_labels = os.path.join(augmented_dir, 'combined_test_labels')

    use_augmented = (os.path.exists(combined_train_images) and
                     os.path.exists(combined_train_labels) and
                     os.path.exists(combined_test_images) and
                     os.path.exists(combined_test_labels))

    if use_augmented:
        print("\n========================================")
        print("  Using COMBINED AUGMENTED dataset")
        print("========================================")
        print(f"  Train images: {combined_train_images}")
        print(f"  Train labels: {combined_train_labels}")
        print(f"  Test images:  {combined_test_images}")
        print(f"  Test labels:  {combined_test_labels}")
        print("========================================\n")

        train_dataset = AugmentedMNIST(combined_train_images, combined_train_labels,
                                       transform=normalize_transform)
        test_dataset = AugmentedMNIST(combined_test_images, combined_test_labels,
                                      transform=normalize_transform)
    else:
        print("\n========================================")
        print("  WARNING: Combined augmented dataset not found!")
        print("  Falling back to original MNIST dataset.")
        print("  Run the C++ program with dataset adjustment")
        print("  to generate the augmented dataset first.")
        print("========================================\n")

        transform = transforms.Compose([
            transforms.ToTensor(),
            normalize_transform
        ])

        mnist_root = os.path.join(project_root, 'data', 'MNIST')
        train_dataset = torchvision.datasets.MNIST(
            root=mnist_root, train=True, download=True, transform=transform)
        test_dataset = torchvision.datasets.MNIST(
            root=mnist_root, train=False, download=True, transform=transform)

    print(f"Training parameters: batch_size={BATCH_SIZE}, epochs={NUM_EPOCHS}, lr={LEARNING_RATE}")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = DynamicCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Learning rate scheduler: reduce LR when validation accuracy plateaus
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=LR_SCHEDULER_FACTOR, patience=LR_SCHEDULER_PATIENCE)

    best_accuracy = 0.0
    for epoch in range(NUM_EPOCHS):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)

        epoch_loss = running_loss / len(train_dataset)
        print(f"Epoch {epoch+1}/{NUM_EPOCHS}, Loss: {epoch_loss:.4f}")

        # Evaluate on test set after each epoch
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        accuracy = 100 * correct / total
        print(f"Test Accuracy: {accuracy:.2f}%")

        # Step the scheduler based on test accuracy
        scheduler.step(accuracy)

        # Track best model
        if accuracy > best_accuracy:
            best_accuracy = accuracy

    print(f"\nBest test accuracy: {best_accuracy:.2f}%")

    # Export weights to ./bin/ directory
    model_bin_path = os.path.join(bin_dir, 'model.bin')
    export_weights(model, model_bin_path)
    print(f"Training finished. Model saved to {model_bin_path}")


if __name__ == "__main__":
    train()
