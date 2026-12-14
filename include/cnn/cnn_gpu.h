#pragma once

#ifndef _CNN_GPU_H
#define _CNN_GPU_H

class CNN;

// Check whether a CUDA-capable GPU is present
bool cuda_gpu_available();

// Run the full forward pass on GPU and return the predicted digit.
// The 'cnn' object must have been loaded with LoadWeights() first.
// All weights are copied to GPU on each call (stateless).
// Returns -1 on error.
int cnn_predict_gpu(const float* input, const CNN& cnn);

#endif
