#pragma once

#include <vector>

#ifndef _CNN_H
#define _CNN_H

// Structure parameters for a convolutional layer
struct ConvLayerParams
{
	int input_channels;
	int output_channels;
	int kernel_width;
	int kernel_height;
	int stride;
	int padding;
	bool has_pool;
	int pool_size;
	int pool_stride;
};

// Structure parameters for a fully-connected layer
struct FCLayerParams
{
	int input_dim;
	int output_dim;
};

class CNN
{
	// GPU forward pass (implemented in cnn_gpu.cu)
	friend int cnn_predict_gpu(const float* input, const CNN& cnn);

public:
	CNN();
	~CNN();
	bool LoadWeights(const char* filename);
	int predict(const float* input);

	// GPU flag — set to true when a CUDA device is available
	bool use_gpu;

	// Network structure parameters (populated by LoadWeights)
	int image_width;
	int image_height;
	float normalize_average;
	float normalize_std;
	std::vector<ConvLayerParams> conv_layers;
	std::vector<FCLayerParams> fc_layers;

	// Batch Normalization (populated by LoadWeights)
	bool has_batchnorm;
	float bn_eps;

private:
	// Weight storage: one vector per layer
	std::vector<std::vector<float>> conv_weights;
	std::vector<std::vector<float>> conv_biases;
	std::vector<std::vector<float>> fc_weights;
	std::vector<std::vector<float>> fc_biases;

	// Batch Normalization parameters (one per conv layer, same sizes as conv_biases)
	std::vector<std::vector<float>> bn_gamma;
	std::vector<std::vector<float>> bn_beta;
	std::vector<std::vector<float>> bn_mean;
	std::vector<std::vector<float>> bn_var;

	void PreprocessImage(
		const float* input,
		int w,
		int h,
		float* output
	);

	void Normalize2d(
		const float* input,
		int input_size,
		float average,
		float standard_deviation,
		float* output
	);

	void Conv2d(
		const float* input,
		int input_channel,
		int input_width,
		int input_height,
		const float* weight,
		const float* bias,
		int output_channel,
		int kernel_width,
		int kernel_height,
		int stride,
		int padding,
		float* output
	);

	void BatchNorm2d(
		const float* input,
		int channels,
		int width,
		int height,
		const float* gamma,
		const float* beta,
		const float* running_mean,
		const float* running_var,
		float eps,
		float* output
	);

	void MaxPool2d(
		const float* input,
		int input_channel,
		int input_width,
		int input_height,
		int pool_size,
		int stride,
		float* output
	);

	void FullyConnected(
		const float* input,
		int input_dim,
		const float* weight,
		const float* bias,
		int output_dim,
		float* output
	);

	void Relu(float* data, int n);

	int softmaxAndArgmax(const float* logits, int n, float* probs_out);
};

#endif
