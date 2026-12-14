# Number Recognition

This project is a Windows handwritten-digit recognition application. It combines a C++/CUDA convolutional neural network, a Win32 drawing interface, MNIST evaluation, dataset augmentation, and a Python/PyTorch training script that exports weights to a binary file consumed by the C++ application.

## Structure

```text
include/                 C++ headers
src/cnn/                 CNN inference, evaluation, and augmentation
src/gui/                 Win32 drawing and recording interface
src/utils/               Shared utilities
src/train_export/        PyTorch training and model export
data/MNIST/raw/          MNIST IDX files (download separately)
data/augmented/          Generated augmented datasets
data/recorded/           Hand-recorded test data
bin/                     Release executable and exported model
debug/                   Debug executable output
CMakeLists.txt           CMake configuration
```

## Requirements

- Windows 10/11
- Visual Studio 2022 with the Desktop C++ workload
- CMake 3.20 or newer
- CUDA Toolkit and a CUDA-capable GPU for GPU acceleration (optional)
- Python 3.10+ with PyTorch, torchvision, and NumPy for training

## Dataset

Download the four original IDX files from the [official MNIST dataset page](http://yann.lecun.com/exdb/mnist/), decompress them, and place them in `data/MNIST/raw/`:

```text
train-images-idx3-ubyte
train-labels-idx1-ubyte
t10k-images-idx3-ubyte
t10k-labels-idx1-ubyte
```

When no generated augmented dataset is available, the Python script can download MNIST automatically through `torchvision`. The decompressed files are still required by the C++ evaluator and augmentation stage.

## Build and run

Run these commands from the repository root:

```bat
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
bin\Release\app.exe
```

The first command configures the Visual Studio solution, the second builds Release, and the last command starts the application. For an incremental Release build:

```bat
cmake --build build --config Release
bin\Release\app.exe
```

For a Debug build:

```bat
cmake -S . -B debug -G "Visual Studio 17 2022" -A x64 -DCMAKE_BUILD_TYPE=Debug
cmake --build debug --config Debug
debug\Debug\app.exe
```

CUDA is enabled when CMake detects a CUDA compiler. To disable it:

```bat
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DUSE_CUDA=OFF
cmake --build build --config Release
bin\Release\app.exe
```

The application offers drawing/recognition, recording, MNIST testing, and dataset augmentation modes. Augmentation can create large files under `data/augmented/`.

## Training and model export

```bat
python -m pip install torch torchvision numpy
python src\train_export\train_export.py
```

The training script prefers `data/augmented/combined_*` and otherwise uses the original MNIST dataset. It writes `bin/model.bin`, which is loaded by the C++ application. The C++ and Python network definitions must remain compatible.

Generated build output, datasets, model files, and Python caches are ignored by Git. This repository currently has no license file; add an appropriate license before publishing if redistribution or contributions are intended.
