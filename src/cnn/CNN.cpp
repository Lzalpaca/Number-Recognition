// ./include
#include "define.h"
#include "type.h"

// ./include/cnn
#include "CNN.h"
#ifdef USE_CUDA
#include "cnn_gpu.h"
#endif

// ./include/utils
#include "utils.h"

#include <fstream>
#include <vector>
#include <cstdio>
#include <cmath>

CNN::CNN()
	: use_gpu(false)
	, image_width(0)
	, image_height(0)
	, normalize_average(0.0f)
	, normalize_std(0.0f)
	, has_batchnorm(false)
	, bn_eps(0.0f)
{
#ifdef USE_CUDA
	use_gpu = cuda_gpu_available();
	if (use_gpu) {
		printf("CUDA GPU detected — using GPU acceleration.\n");
	} else {
		printf("No CUDA GPU found — using CPU path.\n");
	}
#endif
}

CNN::~CNN() {}

bool CNN::LoadWeights(const char* filename)
{
	std::fstream file(filename, std::ios::in | std::ios::binary);
	if (!file.is_open())
	{
		printf("Fail to open file %s\n", filename);
		return false;
	}
	printf("Succeed to open file %s\n", filename);

	auto read_vector = [&file](std::vector<float>& vec, size_t count) {
		vec.resize(count);
		file.read(reinterpret_cast<char*>(vec.data()), count * sizeof(float));
		return !file.fail();
	};

	uint32 magic = 0;
	file.read(reinterpret_cast<char*>(&magic), sizeof(magic));
	if (file.fail()) return false;
	if (magic != 0x4E4E4331)
	{
		printf("Invalid magic number: 0x%08X, expected 0x4E4E4331\n", magic);
		return false;
	}
	printf("Magic number verified: 0x%08X\n", magic);

	file.read(reinterpret_cast<char*>(&image_width), sizeof(image_width));
	file.read(reinterpret_cast<char*>(&image_height), sizeof(image_height));
	file.read(reinterpret_cast<char*>(&normalize_average), sizeof(normalize_average));
	file.read(reinterpret_cast<char*>(&normalize_std), sizeof(normalize_std));
	if (file.fail()) return false;
	printf("Image: %dx%d, normalize(%.4f, %.4f)\n",
		image_width, image_height, normalize_average, normalize_std);

	uint32 num_conv = 0;
	file.read(reinterpret_cast<char*>(&num_conv), sizeof(num_conv));
	if (file.fail()) return false;
	conv_layers.resize(num_conv);
	conv_weights.resize(num_conv);
	conv_biases.resize(num_conv);
	printf("Conv layers: %u\n", num_conv);

	for (uint32 i = 0; i < num_conv; i++)
	{
		ConvLayerParams& cp = conv_layers[i];
		uint32 val;

		file.read(reinterpret_cast<char*>(&val), sizeof(val)); 
		cp.input_channels = (int)val;
		file.read(reinterpret_cast<char*>(&val), sizeof(val)); 
		cp.output_channels = (int)val;
		file.read(reinterpret_cast<char*>(&val), sizeof(val)); 
		cp.kernel_width = (int)val;
		file.read(reinterpret_cast<char*>(&val), sizeof(val)); 
		cp.kernel_height = (int)val;
		file.read(reinterpret_cast<char*>(&val), sizeof(val)); 
		cp.stride = (int)val;
		file.read(reinterpret_cast<char*>(&val), sizeof(val)); 
		cp.padding = (int)val;
		file.read(reinterpret_cast<char*>(&val), sizeof(val)); 
		cp.has_pool = (val != 0);
		file.read(reinterpret_cast<char*>(&val), sizeof(val)); 
		cp.pool_size = (int)val;
		file.read(reinterpret_cast<char*>(&val), sizeof(val)); 
		cp.pool_stride = (int)val;
		if (file.fail()) return false;

		printf("  [%u] Conv: %d->%d, k=%dx%d, s=%d, p=%d%s\n",
			i, cp.input_channels, cp.output_channels,
			cp.kernel_width, cp.kernel_height, cp.stride, cp.padding,
			cp.has_pool ? " + Pool" : "");
		if (cp.has_pool)
		{
			printf("       Pool: size=%d, stride=%d\n", cp.pool_size, cp.pool_stride);
		}
	}

	uint32 num_fc = 0;
	file.read(reinterpret_cast<char*>(&num_fc), sizeof(num_fc));
	if (file.fail()) return false;
	fc_layers.resize(num_fc);
	fc_weights.resize(num_fc);
	fc_biases.resize(num_fc);
	printf("FC layers: %u\n", num_fc);

	for (uint32 i = 0; i < num_fc; i++)
	{
		FCLayerParams& fp = fc_layers[i];
		uint32 val;

		file.read(reinterpret_cast<char*>(&val), sizeof(val)); 
		fp.input_dim = (int)val;
		file.read(reinterpret_cast<char*>(&val), sizeof(val)); 
		fp.output_dim = (int)val;
		if (file.fail()) return false;

		printf("  [%u] FC: %d -> %d\n", i, fp.input_dim, fp.output_dim);
	}

	// Read BatchNorm flag and epsilon
	uint32 bn_flag = 0;
	file.read(reinterpret_cast<char*>(&bn_flag), sizeof(bn_flag));
	if (file.fail()) return false;
	has_batchnorm = (bn_flag != 0);

	if (has_batchnorm)
	{
		file.read(reinterpret_cast<char*>(&bn_eps), sizeof(bn_eps));
		if (file.fail()) return false;
		printf("BatchNorm: ON (eps=%.6f)\n", bn_eps);

		bn_gamma.resize(num_conv);
		bn_beta.resize(num_conv);
		bn_mean.resize(num_conv);
		bn_var.resize(num_conv);
	}
	else
	{
		printf("BatchNorm: OFF\n");
	}

	for (uint32 i = 0; i < num_conv; i++)
	{
		const ConvLayerParams& cp = conv_layers[i];
		size_t w_size = (size_t)cp.output_channels * cp.input_channels * cp.kernel_width * cp.kernel_height;
		size_t b_size = (size_t)cp.output_channels;

		if (!read_vector(conv_weights[i], w_size))
		{
			printf("Fail to read conv%u weight\n", i);
			return false;
		}
		if (!read_vector(conv_biases[i], b_size))
		{
			printf("Fail to read conv%u bias\n", i);
			return false;
		}

		// Read BN parameters if present
		if (has_batchnorm)
		{
			if (!read_vector(bn_gamma[i], b_size))
			{
				printf("Fail to read bn%u gamma\n", i);
				return false;
			}
			if (!read_vector(bn_beta[i], b_size))
			{
				printf("Fail to read bn%u beta\n", i);
				return false;
			}
			if (!read_vector(bn_mean[i], b_size))
			{
				printf("Fail to read bn%u running_mean\n", i);
				return false;
			}
			if (!read_vector(bn_var[i], b_size))
			{
				printf("Fail to read bn%u running_var\n", i);
				return false;
			}
		}
	}

	for (uint32 i = 0; i < num_fc; i++)
	{
		const FCLayerParams& fp = fc_layers[i];
		size_t w_size = (size_t)fp.output_dim * fp.input_dim;
		size_t b_size = (size_t)fp.output_dim;

		if (!read_vector(fc_weights[i], w_size))
		{
			printf("Fail to read fc%u weight\n", i);
			return false;
		}
		if (!read_vector(fc_biases[i], b_size))
		{
			printf("Fail to read fc%u bias\n", i);
			return false;
		}
	}

	file.close();
	printf("Model loaded successfully.\n");

	return true;
}

int CNN::predict(const float* input)
{
	if (conv_layers.empty() || fc_layers.empty())
	{
		printf("Error: Model not loaded. Call LoadWeights first.\n");
		return -1;
	}

	int input_size = image_width * image_height;

	// Preprocess: adaptive binarization → bounding box → crop → scale → center
	std::vector<float> preprocessed(input_size);
	PreprocessImage(input, image_width, image_height, preprocessed.data());

	// GPU path
#ifdef USE_CUDA
	if (use_gpu) {
		return cnn_predict_gpu(preprocessed.data(), *this);
	}
#endif

	// CPU path
	std::vector<float> buf_a(input_size);
	Normalize2d(preprocessed.data(), input_size, normalize_average, normalize_std, buf_a.data());

	std::vector<float> buf_b;
	int cur_ch = conv_layers[0].input_channels;
	int cur_w = image_width;
	int cur_h = image_height;

	for (int i = 0; i < (int)conv_layers.size(); i++)
	{
		const ConvLayerParams& cp = conv_layers[i];

		int conv_w = (cur_w + 2 * cp.padding - cp.kernel_width) / cp.stride + 1;
		int conv_h = (cur_h + 2 * cp.padding - cp.kernel_height) / cp.stride + 1;
		int conv_size = cp.output_channels * conv_w * conv_h;

		buf_b.resize(conv_size);
		Conv2d(
			buf_a.data(),
			cur_ch,
			cur_w,
			cur_h,
			conv_weights[i].data(),
			conv_biases[i].data(),
			cp.output_channels,
			cp.kernel_width,
			cp.kernel_height,
			cp.stride,
			cp.padding,
			buf_b.data()
		);

		// Apply BatchNorm if present (before ReLU)
		if (has_batchnorm)
		{
			BatchNorm2d(
				buf_b.data(),
				cp.output_channels, conv_w, conv_h,
				bn_gamma[i].data(), bn_beta[i].data(),
				bn_mean[i].data(), bn_var[i].data(),
				bn_eps,
				buf_b.data()
			);
		}

		Relu(buf_b.data(), conv_size);

		if (cp.has_pool)
		{
			int pool_w = (conv_w - cp.pool_size) / cp.pool_stride + 1;
			int pool_h = (conv_h - cp.pool_size) / cp.pool_stride + 1;
			int pool_size_total = cp.output_channels * pool_w * pool_h;

			buf_a.resize(pool_size_total);
			MaxPool2d(
				buf_b.data(),
				cp.output_channels, 
				conv_w, conv_h,
				cp.pool_size, 
				cp.pool_stride,
				buf_a.data()
			);

			cur_ch = cp.output_channels;
			cur_w = pool_w;
			cur_h = pool_h;
		}
		else
		{
			buf_a.swap(buf_b);
			cur_ch = cp.output_channels;
			cur_w = conv_w;
			cur_h = conv_h;
		}
	}

	// ---- 3. Fully-connected layers ----
	// buf_a holds the final feature map; its data is already
	// in [C][H][W] C-order layout, which is exactly the flattened
	// 1-D array the FC layer expects.
	std::vector<float> fc_in;
	fc_in.swap(buf_a);

	std::vector<float> fc_out;

	for (int i = 0; i < (int)fc_layers.size(); i++)
	{
		const FCLayerParams& fp = fc_layers[i];

		fc_out.resize(fp.output_dim);
		FullyConnected(
			fc_in.data(), 
			fp.input_dim,
			fc_weights[i].data(), 
			fc_biases[i].data(),
			fp.output_dim, 
			fc_out.data()
		);

		if (i < (int)fc_layers.size() - 1)
		{
			Relu(fc_out.data(), fp.output_dim);
			fc_in.swap(fc_out);
		}
	}

	// fc_out now holds the logits
	return softmaxAndArgmax(fc_out.data(), fc_layers.back().output_dim, nullptr);
}

void CNN::PreprocessImage(const float* input, int w, int h, float* output)
{
	int totalPixels = w * h;
	int halfWin = CNN_PREPROCESS_ADAPTIVE_WINDOW / 2;

	std::vector<float> binary(totalPixels);
	for (int y = 0; y < h; y++)
	{
		for (int x = 0; x < w; x++)
		{
			float sum = 0.0f;
			int count = 0;
			for (int dy = -halfWin; dy <= halfWin; dy++)
			{
				int ny = y + dy;
				if (ny < 0 || ny >= h) continue;
				for (int dx = -halfWin; dx <= halfWin; dx++)
				{
					int nx = x + dx;
					if (nx < 0 || nx >= w) continue;
					sum += input[ny * w + nx];
					count++;
				}
			}
			float mean = sum / (float)count;
			binary[y * w + x] = (input[y * w + x] > mean - CNN_PREPROCESS_THRESH_OFFSET) ? 1.0f : 0.0f;
		}
	}

	int minX = w, minY = h, maxX = -1, maxY = -1;
	for (int y = 0; y < h; y++)
	{
		for (int x = 0; x < w; x++)
		{
			if (binary[y * w + x] > 0.5f)
			{
				if (x < minX) minX = x;
				if (x > maxX) maxX = x;
				if (y < minY) minY = y;
				if (y > maxY) maxY = y;
			}
		}
	}

	if (maxX < 0)
	{
		for (int i = 0; i < totalPixels; i++) output[i] = input[i];
		return;
	}

	int margin = CNN_PREPROCESS_MARGIN;
	minX = (minX - margin >= 0) ? minX - margin : 0;
	minY = (minY - margin >= 0) ? minY - margin : 0;
	maxX = (maxX + margin < w) ? maxX + margin : w - 1;
	maxY = (maxY + margin < h) ? maxY + margin : h - 1;

	int digitW = maxX - minX + 1;
	int digitH = maxY - minY + 1;

	int targetSize = CNN_PREPROCESS_TARGET_SIZE;
	float scale = (digitW > digitH)
		? (float)targetSize / (float)digitW
		: (float)targetSize / (float)digitH;
	int scaledW = (int)(digitW * scale);
	int scaledH = (int)(digitH * scale);
	if (scaledW < 1) scaledW = 1;
	if (scaledH < 1) scaledH = 1;

	std::vector<float> scaled(scaledW * scaledH);
	for (int y = 0; y < scaledH; y++)
	{
		for (int x = 0; x < scaledW; x++)
		{
			float srcX = (float)x / scale + (float)minX;
			float srcY = (float)y / scale + (float)minY;

			int sx0 = (int)srcX;
			int sy0 = (int)srcY;
			int sx1 = sx0 + 1;
			int sy1 = sy0 + 1;
			if (sx1 >= w) sx1 = w - 1;
			if (sy1 >= h) sy1 = h - 1;

			float dx = srcX - (float)sx0;
			float dy = srcY - (float)sy0;

			float v00 = input[sy0 * w + sx0];
			float v10 = input[sy0 * w + sx1];
			float v01 = input[sy1 * w + sx0];
			float v11 = input[sy1 * w + sx1];

			float v0 = v00 * (1.0f - dx) + v10 * dx;
			float v1 = v01 * (1.0f - dx) + v11 * dx;

			scaled[y * scaledW + x] = v0 * (1.0f - dy) + v1 * dy;
		}
	}

	int offsetX = (w - scaledW) / 2;
	int offsetY = (h - scaledH) / 2;
	for (int i = 0; i < totalPixels; i++) output[i] = 0.0f;
	for (int y = 0; y < scaledH; y++)
	{
		for (int x = 0; x < scaledW; x++)
		{
			int outIdx = (offsetY + y) * w + (offsetX + x);
			output[outIdx] = scaled[y * scaledW + x];
		}
	}

	//// ---- Step 6: Stroke-width normalization via erosion/dilation ----
	//// Compute average opacity of digit foreground pixels
	//scaled.resize(totalPixels, 0);
	//float fgSum = 0.0f;
	//int fgCount = 0;
	//for (int i = 0; i < totalPixels; i++)
	//{
	//	if (output[i] > CNN_PREPROCESS_FG_THRESHOLD)
	//	{
	//		fgSum += output[i];
	//		fgCount++;
	//	}
	//}

	//if (fgCount > 0)
	//{
	//	float fgAvg = fgSum / (float)fgCount;
	//	int iters = CNN_PREPROCESS_ERODE_DILATE_ITERS;

	//	if (fgAvg > CNN_PREPROCESS_TARGET_OPACITY)
	//	{
	//		// Digit strokes are too bright/thick → erode (take min in 3x3)
	//		for (int iter = 0; iter < iters; iter++)
	//		{
	//			for (int i = 0; i < totalPixels; i++) scaled[i] = output[i];
	//			for (int y = 0; y < h; y++)
	//			{
	//				for (int x = 0; x < w; x++)
	//				{
	//					float minVal = 1.0f;
	//					for (int dy = -1; dy <= 1; dy++)
	//					{
	//						int ny = y + dy;
	//						if (ny < 0 || ny >= h) continue;
	//						for (int dx = -1; dx <= 1; dx++)
	//						{
	//							int nx = x + dx;
	//							if (nx < 0 || nx >= w) continue;
	//							float v = scaled[ny * w + nx];
	//							if (v < minVal) minVal = v;
	//						}
	//					}
	//					output[y * w + x] = minVal;
	//				}
	//			}
	//		}
	//	}
	//	else
	//	{
	//		// Digit strokes are too dim/thin → dilate (take max in 3x3)
	//		for (int iter = 0; iter < iters; iter++)
	//		{
	//			for (int i = 0; i < totalPixels; i++) scaled[i] = output[i];
	//			for (int y = 0; y < h; y++)
	//			{
	//				for (int x = 0; x < w; x++)
	//				{
	//					float maxVal = 0.0f;
	//					for (int dy = -1; dy <= 1; dy++)
	//					{
	//						int ny = y + dy;
	//						if (ny < 0 || ny >= h) continue;
	//						for (int dx = -1; dx <= 1; dx++)
	//						{
	//							int nx = x + dx;
	//							if (nx < 0 || nx >= w) continue;
	//							float v = scaled[ny * w + nx];
	//							if (v > maxVal) maxVal = v;
	//						}
	//					}
	//					output[y * w + x] = maxVal;
	//				}
	//			}
	//		}
	//	}
	//}

	// ---- Step 7: Light Gaussian blur to smooth drawing edges ----
	{
		float sigma = CNN_PREPROCESS_BLUR_SIGMA;
		int kHalf = (int)(sigma * 2.0f);
		if (kHalf < 1) kHalf = 1;
		int kSize = 2 * kHalf + 1;

		std::vector<float> kernel(kSize);
		float kSum = 0.0f;
		for (int i = 0; i < kSize; i++)
		{
			float val = expf(-((float)((i - kHalf) * (i - kHalf))) / (2.0f * sigma * sigma));
			kernel[i] = val;
			kSum += val;
		}
		for (int i = 0; i < kSize; i++) kernel[i] /= kSum;

		std::vector<float> temp(totalPixels);
		// Horizontal pass
		for (int y = 0; y < h; y++)
		{
			for (int x = 0; x < w; x++)
			{
				float val = 0.0f;
				for (int k = -kHalf; k <= kHalf; k++)
				{
					int sx = x + k;
					if (sx < 0) sx = 0;
					if (sx >= w) sx = w - 1;
					val += output[y * w + sx] * kernel[k + kHalf];
				}
				temp[y * w + x] = val;
			}
		}
		// Vertical pass
		for (int y = 0; y < h; y++)
		{
			for (int x = 0; x < w; x++)
			{
				float val = 0.0f;
				for (int k = -kHalf; k <= kHalf; k++)
				{
					int sy = y + k;
					if (sy < 0) sy = 0;
					if (sy >= h) sy = h - 1;
					val += temp[sy * w + x] * kernel[k + kHalf];
				}
				output[y * w + x] = val;
			}
		}
	}
}

void CNN::Normalize2d(
	const float* input,
	int input_size,
	float average,
	float standard_deviation,
	float* output
)
{
	for (int i = 0; i < input_size; i++)
	{
		output[i] = (input[i] - average) / standard_deviation;
	}
}

void CNN::Conv2d(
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
)
{
	int output_width = (input_width + 2 * padding - kernel_width) / stride + 1;
	int output_height = (input_height + 2 * padding - kernel_height) / stride + 1;

	for (int oc = 0; oc < output_channel; oc++)
	{
		for (int ow = 0; ow < output_width; ow++)
		{
			for (int oh = 0; oh < output_height; oh++)
			{
				float sum = bias[oc];

				for (int ic = 0; ic < input_channel; ic++)
				{
					for (int kw = 0; kw < kernel_width; kw++)
					{
						int iw = ow * stride + kw - padding;
						if (iw < 0 || iw >= input_width) continue;

						for (int kh = 0; kh < kernel_height; kh++)
						{
							int ih = oh * stride + kh - padding;
							if (ih < 0 || ih >= input_height) continue;

							int weight_idx = ((oc * input_channel + ic) * kernel_height + kh) * kernel_width + kw;
							int input_idx = (ic * input_height + ih) * input_width + iw;

							sum += weight[weight_idx] * input[input_idx];
						}
					}
				}

				int output_idx = (oc * output_height + oh) * output_width + ow;
				output[output_idx] = sum;
			}
		}
	}
}

void CNN::BatchNorm2d(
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
)
{
	int spatial_size = width * height;

	for (int c = 0; c < channels; c++)
	{
		float inv_std = 1.0f / sqrtf(running_var[c] + eps);
		float scale = gamma[c] * inv_std;
		float shift = beta[c] - running_mean[c] * scale;

		int offset = c * spatial_size;
		for (int i = 0; i < spatial_size; i++)
		{
			output[offset + i] = input[offset + i] * scale + shift;
		}
	}
}

void CNN::MaxPool2d(
	const float* input,
	int input_channel,
	int input_width,
	int input_height,
	int pool_size,
	int stride,
	float* output
)
{
	int output_width = (input_width - pool_size) / stride + 1;
	int output_height = (input_height - pool_size) / stride + 1;

	for (int c = 0; c < input_channel; c++)
	{
		for (int ow = 0; ow < output_width; ow++)
		{
			for (int oh = 0; oh < output_height; oh++)
			{
				float max = -1e10f;

				for (int kw = 0; kw < pool_size; kw++)
				{
					int iw = ow * stride + kw;

					for (int kh = 0; kh < pool_size; kh++)
					{
						int ih = oh * stride + kh;
						int input_idx = (c * input_height + ih) * input_width + iw;
						max = std::max(max, input[input_idx]);
					}
				}

				int output_idx = (c * output_height + oh) * output_width + ow;
				output[output_idx] = max;
			}
		}
	}
}

void CNN::FullyConnected(
	const float* input,
	int input_dim,
	const float* weight,
	const float* bias,
	int output_dim,
	float* output
)
{
	for (int od = 0; od < output_dim; od++)
	{
		float sum = bias[od];

		for (int id = 0; id < input_dim; id++)
		{
			sum += weight[od * input_dim + id] * input[id];
		}

		output[od] = sum;
	}
}

void CNN::Relu(float* data, int n)
{
	for (int i = 0; i < n; i++)
	{
		data[i] = std::max(data[i], 0.0f);
	}
}

int CNN::softmaxAndArgmax(const float* logits, int n, float* probs_out)
{
	// Find max value for numerical stability
	float max_logit = logits[0];
	for (int i = 1; i < n; ++i) max_logit = std::max(max_logit, logits[i]);

	float sum_exp = 0.0f;
	std::vector<float> exp_vals(n);
	for (int i = 0; i < n; ++i)
	{
		exp_vals[i] = std::exp(logits[i] - max_logit);
		sum_exp += exp_vals[i];
	}

	int argmax = 0;
	float max_prob = 0.0f;
	for (int i = 0; i < n; ++i)
	{
		float prob = exp_vals[i] / sum_exp;
		if (probs_out) probs_out[i] = prob;
		if (prob > max_prob)
		{
			max_prob = prob;
			argmax = i;
		}
	}
	return argmax;
}
