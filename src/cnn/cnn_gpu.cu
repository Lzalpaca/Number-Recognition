// ./include
#include "define.h"
#include "type.h"

// ./include/cnn
#include "CNN.h"
#include "cnn_gpu.h"

#include <cstdio>
#include <cuda_runtime.h>

// ============================================================
// CUDA error checking helper
// ============================================================
#define CUDA_CHECK(call) \
	do { \
		cudaError_t err = call; \
		if (err != cudaSuccess) { \
			printf("CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
			       cudaGetErrorString(err)); \
			return false; \
		} \
	} while (0)

// ============================================================
// GPU availability check
// ============================================================
bool cuda_gpu_available()
{
	int count = 0;
	cudaError_t err = cudaGetDeviceCount(&count);
	if (err != cudaSuccess) return false;
	return count > 0;
}

// ============================================================
// CUDA kernels
// ============================================================

// Grid-stride helper: enough thread blocks for N elements
static inline int div_up(int n, int block) { return (n + block - 1) / block; }

// -------------------------------------------------------
// 1. Normalize2d: output[i] = (input[i] - avg) / std
// -------------------------------------------------------
__global__ void normalize2d_kernel(
	const float* __restrict__ input,
	float* __restrict__ output,
	int size, 
	float avg, 
	float inv_std
)
{
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx < size) {
		output[idx] = (input[idx] - avg) * inv_std;
	}
}

// -------------------------------------------------------
// 2. Conv2d: one thread per output element
// -------------------------------------------------------
__global__ void conv2d_kernel(
	const float* __restrict__ input,
	int in_ch, int in_w, int in_h,
	const float* __restrict__ weight,
	const float* __restrict__ bias,
	int out_ch, int k_w, int k_h,
	int stride, int padding,
	int out_w, int out_h,
	float* __restrict__ output)
{
	int total = out_ch * out_w * out_h;
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= total) return;

	int oc  = idx / (out_w * out_h);
	int rem = idx % (out_w * out_h);
	int ow  = rem / out_h;
	int oh  = rem % out_h;

	float sum = bias[oc];

	int w_base = oc * in_ch * k_h * k_w;
	for (int ic = 0; ic < in_ch; ic++) {
		int w_ic = w_base + ic * k_h * k_w;
		int in_ic = ic * in_h * in_w;
		for (int kw = 0; kw < k_w; kw++) {
			int iw_pos = ow * stride + kw - padding;
			if (iw_pos < 0 || iw_pos >= in_w) continue;
			for (int kh = 0; kh < k_h; kh++) {
				int ih_pos = oh * stride + kh - padding;
				if (ih_pos < 0 || ih_pos >= in_h) continue;
				sum += weight[w_ic + kh * k_w + kw] *
				       input[in_ic + ih_pos * in_w + iw_pos];
			}
		}
	}
	output[idx] = sum;
}

// -------------------------------------------------------
// 3. BatchNorm2d: output = input * scale[c] + shift[c]
//    scale and shift are pre-computed
// -------------------------------------------------------
__global__ void batchnorm2d_kernel(
	const float* __restrict__ input,
	float* __restrict__ output,
	int channels, int spatial_size,
	const float* __restrict__ scale,
	const float* __restrict__ shift)
{
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	int total = channels * spatial_size;
	if (idx >= total) return;

	int c = idx / spatial_size;
	output[idx] = input[idx] * scale[c] + shift[c];
}

// -------------------------------------------------------
// 4. MaxPool2d: one thread per output element
// -------------------------------------------------------
__global__ void maxpool2d_kernel(
	const float* __restrict__ input,
	int channels, int in_w, int in_h,
	int pool_size, int stride,
	int out_w, int out_h,
	float* __restrict__ output)
{
	int total = channels * out_w * out_h;
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= total) return;

	int c   = idx / (out_w * out_h);
	int rem = idx % (out_w * out_h);
	int ow  = rem / out_h;
	int oh  = rem % out_h;

	float max_val = -1e10f;
	int in_base  = c * in_h * in_w;
	for (int kw = 0; kw < pool_size; kw++) {
		int iw = ow * stride + kw;
		for (int kh = 0; kh < pool_size; kh++) {
			int ih = oh * stride + kh;
			float val = input[in_base + ih * in_w + iw];
			if (val > max_val) max_val = val;
		}
	}
	output[idx] = max_val;
}

// -------------------------------------------------------
// 5. FullyConnected: one thread per output element
// -------------------------------------------------------
__global__ void fullyconnected_kernel(
	const float* __restrict__ input,
	int in_dim,
	const float* __restrict__ weight,
	const float* __restrict__ bias,
	int out_dim,
	float* __restrict__ output)
{
	int od = blockIdx.x * blockDim.x + threadIdx.x;
	if (od >= out_dim) return;

	float sum = bias[od];
	int w_off = od * in_dim;
	for (int id = 0; id < in_dim; id++) {
		sum += weight[w_off + id] * input[id];
	}
	output[od] = sum;
}

// -------------------------------------------------------
// 6. ReLU: in-place, element-wise max(x, 0)
// -------------------------------------------------------
__global__ void relu_kernel(float* data, int n)
{
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx < n) {
		data[idx] = fmaxf(data[idx], 0.0f);
	}
}

// ============================================================
// GPU forward-pass orchestrator
// ============================================================
int cnn_predict_gpu(const float* input, const CNN& cnn)
{
	// Validate
	if (cnn.conv_layers.empty() || cnn.fc_layers.empty()) {
		printf("Error: Model not loaded.\n");
		return -1;
	}

	int num_conv = (int)cnn.conv_layers.size();
	int num_fc   = (int)cnn.fc_layers.size();

	int img_w = cnn.image_width;
	int img_h = cnn.image_height;
	int img_size = img_w * img_h;

	// Choose a block size
	const int BLOCK = 256;

	// -------------------------------------------------------
	// Upload all weights to GPU
	// -------------------------------------------------------
	// Conv weights & biases
	float** d_conv_w = new float*[num_conv];
	float** d_conv_b = new float*[num_conv];
	for (int i = 0; i < num_conv; i++) {
		size_t wb = cnn.conv_weights[i].size() * sizeof(float);
		size_t bb = cnn.conv_biases[i].size() * sizeof(float);
		cudaMalloc(&d_conv_w[i], wb);
		cudaMalloc(&d_conv_b[i], bb);
		cudaMemcpy(d_conv_w[i], cnn.conv_weights[i].data(), wb, cudaMemcpyHostToDevice);
		cudaMemcpy(d_conv_b[i], cnn.conv_biases[i].data(), bb,  cudaMemcpyHostToDevice);
	}

	// BN params (if present)
	float** d_bn_gamma = nullptr;
	float** d_bn_beta  = nullptr;
	float** d_bn_scale = nullptr;  // pre-computed scale = gamma / sqrt(var+eps)
	float** d_bn_shift = nullptr;  // pre-computed shift = beta - mean * scale

	if (cnn.has_batchnorm) {
		d_bn_gamma = new float*[num_conv];
		d_bn_beta  = new float*[num_conv];
		d_bn_scale = new float*[num_conv];
		d_bn_shift = new float*[num_conv];
		for (int i = 0; i < num_conv; i++) {
			int ch = cnn.conv_layers[i].output_channels;
			size_t cb = ch * sizeof(float);
			cudaMalloc(&d_bn_gamma[i], cb);
			cudaMalloc(&d_bn_beta[i],  cb);
			cudaMalloc(&d_bn_scale[i], cb);
			cudaMalloc(&d_bn_shift[i], cb);
			cudaMemcpy(d_bn_gamma[i], cnn.bn_gamma[i].data(), cb, cudaMemcpyHostToDevice);
			cudaMemcpy(d_bn_beta[i],  cnn.bn_beta[i].data(),  cb, cudaMemcpyHostToDevice);

			// Pre-compute scale and shift on host
			float* h_scale = new float[ch];
			float* h_shift = new float[ch];
			for (int c = 0; c < ch; c++) {
				float inv_std = 1.0f / sqrtf(cnn.bn_var[i][c] + cnn.bn_eps);
				h_scale[c] = cnn.bn_gamma[i][c] * inv_std;
				h_shift[c] = cnn.bn_beta[i][c] - cnn.bn_mean[i][c] * h_scale[c];
			}
			cudaMemcpy(d_bn_scale[i], h_scale, cb, cudaMemcpyHostToDevice);
			cudaMemcpy(d_bn_shift[i], h_shift, cb, cudaMemcpyHostToDevice);
			delete[] h_scale;
			delete[] h_shift;
		}
	}

	// FC weights & biases
	float** d_fc_w = new float*[num_fc];
	float** d_fc_b = new float*[num_fc];
	for (int i = 0; i < num_fc; i++) {
		size_t wb = cnn.fc_weights[i].size() * sizeof(float);
		size_t bb = cnn.fc_biases[i].size() * sizeof(float);
		cudaMalloc(&d_fc_w[i], wb);
		cudaMalloc(&d_fc_b[i], bb);
		cudaMemcpy(d_fc_w[i], cnn.fc_weights[i].data(), wb, cudaMemcpyHostToDevice);
		cudaMemcpy(d_fc_b[i], cnn.fc_biases[i].data(),  bb, cudaMemcpyHostToDevice);
	}

	// -------------------------------------------------------
	// Allocate GPU working buffers (ping-pong)
	// -------------------------------------------------------
	float *d_buf_a = nullptr, *d_buf_b = nullptr;
	size_t max_spatial = 0;
	for (int i = 0; i < num_conv; i++) {
		const ConvLayerParams& cp = cnn.conv_layers[i];
		size_t s = (size_t)cp.output_channels * img_w * img_h;
		if (s > max_spatial) max_spatial = s;
	}
	// Also account for FC output
	for (int i = 0; i < num_fc; i++) {
		if ((size_t)cnn.fc_layers[i].output_dim > max_spatial)
			max_spatial = (size_t)cnn.fc_layers[i].output_dim;
	}

	cudaMalloc(&d_buf_a, max_spatial * sizeof(float));
	cudaMalloc(&d_buf_b, max_spatial * sizeof(float));

	// -------------------------------------------------------
	// Step 0: Copy input → d_buf_a, then Normalize
	// -------------------------------------------------------
	cudaMemcpy(d_buf_a, input, img_size * sizeof(float), cudaMemcpyHostToDevice);

	float inv_std = 1.0f / cnn.normalize_std;
	normalize2d_kernel<<<div_up(img_size, BLOCK), BLOCK>>>(
		d_buf_a, d_buf_a, img_size,
		cnn.normalize_average, inv_std);
	cudaDeviceSynchronize();

	// -------------------------------------------------------
	// Conv + BN + ReLU + Pool loop
	// -------------------------------------------------------
	int cur_ch = cnn.conv_layers[0].input_channels;
	int cur_w  = img_w;
	int cur_h  = img_h;

	for (int i = 0; i < num_conv; i++) {
		const ConvLayerParams& cp = cnn.conv_layers[i];

		int conv_w = (cur_w + 2 * cp.padding - cp.kernel_width)  / cp.stride + 1;
		int conv_h = (cur_h + 2 * cp.padding - cp.kernel_height) / cp.stride + 1;
		int conv_sz = cp.output_channels * conv_w * conv_h;

		conv2d_kernel<<<div_up(conv_sz, BLOCK), BLOCK>>>(
			d_buf_a, cur_ch, cur_w, cur_h,
			d_conv_w[i], d_conv_b[i],
			cp.output_channels,
			cp.kernel_width, cp.kernel_height,
			cp.stride, cp.padding,
			conv_w, conv_h,
			d_buf_b);
		cudaDeviceSynchronize();

		// BatchNorm (in-place on d_buf_b)
		if (cnn.has_batchnorm) {
			batchnorm2d_kernel<<<div_up(conv_sz, BLOCK), BLOCK>>>(
				d_buf_b, d_buf_b,
				cp.output_channels, conv_w * conv_h,
				d_bn_scale[i], d_bn_shift[i]);
			cudaDeviceSynchronize();
		}

		// ReLU (in-place on d_buf_b)
		relu_kernel<<<div_up(conv_sz, BLOCK), BLOCK>>>(d_buf_b, conv_sz);
		cudaDeviceSynchronize();

		// Pool
		if (cp.has_pool) {
			int pool_w = (conv_w - cp.pool_size) / cp.pool_stride + 1;
			int pool_h = (conv_h - cp.pool_size) / cp.pool_stride + 1;
			int pool_sz = cp.output_channels * pool_w * pool_h;

			maxpool2d_kernel<<<div_up(pool_sz, BLOCK), BLOCK>>>(
				d_buf_b,
				cp.output_channels, conv_w, conv_h,
				cp.pool_size, cp.pool_stride,
				pool_w, pool_h,
				d_buf_a);
			cudaDeviceSynchronize();

			cur_ch = cp.output_channels;
			cur_w  = pool_w;
			cur_h  = pool_h;
		} else {
			// Swap buffers: d_buf_a ← d_buf_b
			float* tmp = d_buf_a;
			d_buf_a = d_buf_b;
			d_buf_b = tmp;
			cur_ch = cp.output_channels;
			cur_w  = conv_w;
			cur_h  = conv_h;
		}
	}

	// Now d_buf_a holds the final feature map (flattened in C-order)

	// FC layers
	for (int i = 0; i < num_fc; i++) {
		const FCLayerParams& fp = cnn.fc_layers[i];

		fullyconnected_kernel<<<div_up(fp.output_dim, BLOCK), BLOCK>>>(
			(i == 0) ? d_buf_a : d_buf_b,  // input
			fp.input_dim,
			d_fc_w[i], d_fc_b[i],
			fp.output_dim,
			(i < num_fc - 1) ? d_buf_b : d_buf_a);  // output (last goes to d_buf_a)
		cudaDeviceSynchronize();

		// ReLU all but last
		if (i < num_fc - 1) {
			int fc_sz = fp.output_dim;
			relu_kernel<<<div_up(fc_sz, BLOCK), BLOCK>>>(d_buf_b, fc_sz);
			cudaDeviceSynchronize();
		}
	}

	// Last FC output (logits) is in d_buf_a
	int num_classes = cnn.fc_layers.back().output_dim;

	// -------------------------------------------------------
	// Copy logits back to host and compute argmax
	// -------------------------------------------------------
	float* h_logits = new float[num_classes];
	cudaMemcpy(h_logits, d_buf_a, num_classes * sizeof(float), cudaMemcpyDeviceToHost);

	// Softmax + argmax on host
	float max_logit = h_logits[0];
	for (int i = 1; i < num_classes; i++) {
		if (h_logits[i] > max_logit) max_logit = h_logits[i];
	}
	float sum_exp = 0.0f;
	for (int i = 0; i < num_classes; i++) {
		h_logits[i] = expf(h_logits[i] - max_logit);
		sum_exp += h_logits[i];
	}
	int argmax = 0;
	float max_prob = 0.0f;
	for (int i = 0; i < num_classes; i++) {
		float prob = h_logits[i] / sum_exp;
		if (prob > max_prob) { max_prob = prob; argmax = i; }
	}

	delete[] h_logits;

	// -------------------------------------------------------
	// Cleanup
	// -------------------------------------------------------
	cudaFree(d_buf_a);
	cudaFree(d_buf_b);

	for (int i = 0; i < num_conv; i++) {
		cudaFree(d_conv_w[i]);
		cudaFree(d_conv_b[i]);
	}
	delete[] d_conv_w;
	delete[] d_conv_b;

	if (cnn.has_batchnorm) {
		for (int i = 0; i < num_conv; i++) {
			cudaFree(d_bn_gamma[i]);
			cudaFree(d_bn_beta[i]);
			cudaFree(d_bn_scale[i]);
			cudaFree(d_bn_shift[i]);
		}
		delete[] d_bn_gamma;
		delete[] d_bn_beta;
		delete[] d_bn_scale;
		delete[] d_bn_shift;
	}

	for (int i = 0; i < num_fc; i++) {
		cudaFree(d_fc_w[i]);
		cudaFree(d_fc_b[i]);
	}
	delete[] d_fc_w;
	delete[] d_fc_b;

	return argmax;
}
