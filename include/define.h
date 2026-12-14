#pragma once

#ifndef _DEFINE_H
#define _DEFINE_H

// Image input dimensions - MUST match those exported in model.bin
static constexpr int CNN_IMAGE_WIDTH = 28;
static constexpr int CNN_IMAGE_HEIGHT = 28;

// Project root path (from executable location: bin/Release/ or bin/Debug/)
#define PROJECT_ROOT "..//..//"

// Note: All other network structure parameters (conv layers, pool layers,
// FC layers, normalization params) are now stored in model.bin and loaded
// into CNN class member variables at runtime via CNN::LoadWeights().

// ============================================================
// Image preprocessing parameters (used in CNN::PreprocessImage)
// ============================================================

// Adaptive binarization: window size for local mean computation
#define CNN_PREPROCESS_ADAPTIVE_WINDOW  7
// Adaptive binarization: threshold = local_mean - offset
#define CNN_PREPROCESS_THRESH_OFFSET    0.02f
// Target size for digit scaling (preserves aspect ratio)
#define CNN_PREPROCESS_TARGET_SIZE      20
// Margin added around digit bounding box (pixels)
#define CNN_PREPROCESS_MARGIN           1

// Stroke-width normalization via erosion/dilation
// Number of 3x3 erosion or dilation iterations to apply
#define CNN_PREPROCESS_ERODE_DILATE_ITERS  1
// Target average opacity for digit foreground pixels (MNIST-like)
#define CNN_PREPROCESS_TARGET_OPACITY      0.55f
// Threshold to separate foreground from background for opacity calc
#define CNN_PREPROCESS_FG_THRESHOLD        0.15f

// Edge-smoothing Gaussian blur (applied after erosion/dilation)
#define CNN_PREPROCESS_BLUR_SIGMA          0.6f

#endif
