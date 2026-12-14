// ./include
#include "define.h"
#include "type.h"

// ./include/cnn
#include "DataSetAdjuster.h"

// ./include/utils
#include "utils.h"

#include <fstream>
#include <vector>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <cstring>
#ifdef _MSC_VER
#include <direct.h>
#define makedir(path) _mkdir(path)
#else
#include <sys/stat.h>
#define makedir(path) mkdir(path, 0777)
#endif

// ============================================================
// Static helper functions
// ============================================================

#ifndef M_PI
#define M_PI 3.14159265358979323846f
#endif

// Generate random integer in [minVal, maxVal]
static int RandInt(int minVal, int maxVal)
{
	return minVal + rand() % (maxVal - minVal + 1);
}

// Generate random float in [minVal, maxVal]
static float RandFloat(float minVal, float maxVal)
{
	float t = (float)rand() / (float)RAND_MAX;
	return minVal + t * (maxVal - minVal);
}

// Box-Muller: generate Gaussian random number with mean 0 and stddev sigma
static float RandGaussian(float sigma)
{
	float u1 = (float)rand() / (float)RAND_MAX;
	if (u1 < 1e-10f) u1 = 1e-10f;
	float u2 = (float)rand() / (float)RAND_MAX;
	float z = sqrtf(-2.0f * logf(u1)) * cosf(2.0f * M_PI * u2);
	return z * sigma;
}

// Bilinear interpolation for float image [h][w] layout
static float BilinearInterpolate(const float* src, int w, int h, float x, float y)
{
	if (x < 0.0f) x = 0.0f;
	if (x > (float)(w - 1)) x = (float)(w - 1);
	if (y < 0.0f) y = 0.0f;
	if (y > (float)(h - 1)) y = (float)(h - 1);

	int x0 = (int)x;
	int y0 = (int)y;
	int x1 = x0 + 1;
	int y1 = y0 + 1;

	if (x1 >= w) x1 = w - 1;
	if (y1 >= h) y1 = h - 1;

	float dx = x - (float)x0;
	float dy = y - (float)y0;

	float v00 = src[y0 * w + x0];
	float v10 = src[y0 * w + x1];
	float v01 = src[y1 * w + x0];
	float v11 = src[y1 * w + x1];

	float v0 = v00 * (1.0f - dx) + v10 * dx;
	float v1 = v01 * (1.0f - dx) + v11 * dx;

	return v0 * (1.0f - dy) + v1 * dy;
}

// ============================================================
// DataSetAdjuster implementation
// ============================================================

DataSetAdjuster::DataSetAdjuster()
	: trainNumImages(0), trainRows(0), trainCols(0),
	  testNumImages(0), testRows(0), testCols(0)
{
	srand((unsigned int)time(NULL));
}

DataSetAdjuster::~DataSetAdjuster() {}

// ============================================================
// Main entry point
// ============================================================

bool DataSetAdjuster::adjust()
{
	printf("\n");
	printf("=================================================\n");
	printf("      Dataset Adjustment & Augmentation\n");
	printf("=================================================\n\n");

	// Ensure output directory exists
	makedir(PROJECT_ROOT "data//augmented");

	// Step 1: Load original MNIST data
	printf("[Step 1] Loading original MNIST dataset...\n");

	if (!ReadMNISTImages(AUG_TRAIN_IMAGES_PATH, trainImages, trainNumImages, trainRows, trainCols))
	{
		printf("FAIL: Cannot read training images from %s\n", AUG_TRAIN_IMAGES_PATH);
		return false;
	}
	printf("  Training images: %d (%dx%d)\n", trainNumImages, trainRows, trainCols);

	if (!ReadMNISTLabels(AUG_TRAIN_LABELS_PATH, trainLabels, trainNumImages))
	{
		printf("FAIL: Cannot read training labels.\n");
		return false;
	}
	printf("  Training labels: %d\n", trainNumImages);

	if (!ReadMNISTImages(AUG_TEST_IMAGES_PATH, testImages, testNumImages, testRows, testCols))
	{
		printf("FAIL: Cannot read test images.\n");
		return false;
	}
	printf("  Test images: %d (%dx%d)\n", testNumImages, testRows, testCols);

	if (!ReadMNISTLabels(AUG_TEST_LABELS_PATH, testLabels, testNumImages))
	{
		printf("FAIL: Cannot read test labels.\n");
		return false;
	}
	printf("  Test labels: %d\n", testNumImages);

	// Initialize combined datasets with original data
	combinedTrainImages = trainImages;
	combinedTrainLabels = trainLabels;
	combinedTestImages = testImages;
	combinedTestLabels = testLabels;

	printf("\n[Step 2] Generating augmented datasets...\n\n");

	// Step 2: Generate each augmentation type (all use uniform GenerateAugmentationType)
	struct AugConfig
	{
		int index;
		const char* name;
		const char* trainImagesFile;
		const char* trainLabelsFile;
		const char* testImagesFile;
		const char* testLabelsFile;
		unsigned int imageMagic;
		unsigned int labelMagic;
		void (DataSetAdjuster::*augFunc)(const float*, float*, int, int);
	};

	AugConfig configs[] = {
		{ 1,  "Translation",           PROJECT_ROOT "data//augmented//translate_train_images",  PROJECT_ROOT "data//augmented//translate_train_labels",
		                                PROJECT_ROOT "data//augmented//translate_test_images",   PROJECT_ROOT "data//augmented//translate_test_labels",
		                                (unsigned int)AUG_MAGIC_TRANSLATE_IMAGES,       (unsigned int)AUG_MAGIC_TRANSLATE_LABELS,
		                                &DataSetAdjuster::ApplyTranslation },
		{ 2,  "Scale",                 PROJECT_ROOT "data//augmented//scale_train_images",      PROJECT_ROOT "data//augmented//scale_train_labels",
		                                PROJECT_ROOT "data//augmented//scale_test_images",       PROJECT_ROOT "data//augmented//scale_test_labels",
		                                (unsigned int)AUG_MAGIC_SCALE_IMAGES,           (unsigned int)AUG_MAGIC_SCALE_LABELS,
		                                &DataSetAdjuster::ApplyScale },
		{ 3,  "Rotation",              PROJECT_ROOT "data//augmented//rotate_train_images",     PROJECT_ROOT "data//augmented//rotate_train_labels",
		                                PROJECT_ROOT "data//augmented//rotate_test_images",      PROJECT_ROOT "data//augmented//rotate_test_labels",
		                                (unsigned int)AUG_MAGIC_ROTATE_IMAGES,          (unsigned int)AUG_MAGIC_ROTATE_LABELS,
		                                &DataSetAdjuster::ApplyRotation },
		{ 4,  "Elastic distortion",    PROJECT_ROOT "data//augmented//distort_train_images",    PROJECT_ROOT "data//augmented//distort_train_labels",
		                                PROJECT_ROOT "data//augmented//distort_test_images",     PROJECT_ROOT "data//augmented//distort_test_labels",
		                                (unsigned int)AUG_MAGIC_DISTORT_IMAGES,         (unsigned int)AUG_MAGIC_DISTORT_LABELS,
		                                &DataSetAdjuster::ApplyDistortion },
		{ 5,  "Erosion",               PROJECT_ROOT "data//augmented//erode_train_images",      PROJECT_ROOT "data//augmented//erode_train_labels",
		                                PROJECT_ROOT "data//augmented//erode_test_images",       PROJECT_ROOT "data//augmented//erode_test_labels",
		                                (unsigned int)AUG_MAGIC_ERODE_IMAGES,           (unsigned int)AUG_MAGIC_ERODE_LABELS,
		                                &DataSetAdjuster::ApplyErosion },
		{ 6,  "Dilation",              PROJECT_ROOT "data//augmented//dilate_train_images",     PROJECT_ROOT "data//augmented//dilate_train_labels",
		                                PROJECT_ROOT "data//augmented//dilate_test_images",      PROJECT_ROOT "data//augmented//dilate_test_labels",
		                                (unsigned int)AUG_MAGIC_DILATE_IMAGES,          (unsigned int)AUG_MAGIC_DILATE_LABELS,
		                                &DataSetAdjuster::ApplyDilation },
		{ 7,  "Salt-and-pepper noise", PROJECT_ROOT "data//augmented//spnoise_train_images",    PROJECT_ROOT "data//augmented//spnoise_train_labels",
		                                PROJECT_ROOT "data//augmented//spnoise_test_images",     PROJECT_ROOT "data//augmented//spnoise_test_labels",
		                                (unsigned int)AUG_MAGIC_SPNOISE_IMAGES,         (unsigned int)AUG_MAGIC_SPNOISE_LABELS,
		                                &DataSetAdjuster::ApplySaltPepper },
		{ 8,  "Gaussian noise",        PROJECT_ROOT "data//augmented//gauss_train_images",      PROJECT_ROOT "data//augmented//gauss_train_labels",
		                                PROJECT_ROOT "data//augmented//gauss_test_images",       PROJECT_ROOT "data//augmented//gauss_test_labels",
		                                (unsigned int)AUG_MAGIC_GAUSS_IMAGES,           (unsigned int)AUG_MAGIC_GAUSS_LABELS,
		                                &DataSetAdjuster::ApplyGaussianNoise },
		{ 9,  "Horizontal scale",      PROJECT_ROOT "data//augmented//hscale_train_images",     PROJECT_ROOT "data//augmented//hscale_train_labels",
		                                PROJECT_ROOT "data//augmented//hscale_test_images",      PROJECT_ROOT "data//augmented//hscale_test_labels",
		                                (unsigned int)AUG_MAGIC_HSCALE_IMAGES,          (unsigned int)AUG_MAGIC_HSCALE_LABELS,
		                                &DataSetAdjuster::ApplyHorizontalScale },
		{ 10, "Vertical scale",        PROJECT_ROOT "data//augmented//vscale_train_images",     PROJECT_ROOT "data//augmented//vscale_train_labels",
		                                PROJECT_ROOT "data//augmented//vscale_test_images",      PROJECT_ROOT "data//augmented//vscale_test_labels",
		                                (unsigned int)AUG_MAGIC_VSCALE_IMAGES,          (unsigned int)AUG_MAGIC_VSCALE_LABELS,
		                                &DataSetAdjuster::ApplyVerticalScale },
		{ 11, "Local heavy erosion",   PROJECT_ROOT "data//augmented//local_erode_train_images", PROJECT_ROOT "data//augmented//local_erode_train_labels",
		                                PROJECT_ROOT "data//augmented//local_erode_test_images",  PROJECT_ROOT "data//augmented//local_erode_test_labels",
		                                (unsigned int)AUG_MAGIC_LOCAL_ERODE_IMAGES,      (unsigned int)AUG_MAGIC_LOCAL_ERODE_LABELS,
		                                &DataSetAdjuster::ApplyLocalHeavyErode },
		{ 12, "Mixed transforms",       PROJECT_ROOT "data//augmented//mix_train_images",        PROJECT_ROOT "data//augmented//mix_train_labels",
		                                PROJECT_ROOT "data//augmented//mix_test_images",         PROJECT_ROOT "data//augmented//mix_test_labels",
		                                (unsigned int)AUG_MAGIC_MIX_IMAGES,             (unsigned int)AUG_MAGIC_MIX_LABELS,
		                                &DataSetAdjuster::ApplyMixTransformation },
		{ 13, "Gaussian blur",          PROJECT_ROOT "data//augmented//gaussblur_train_images",  PROJECT_ROOT "data//augmented//gaussblur_train_labels",
		                                PROJECT_ROOT "data//augmented//gaussblur_test_images",   PROJECT_ROOT "data//augmented//gaussblur_test_labels",
		                                (unsigned int)AUG_MAGIC_GAUSS_BLUR_IMAGES,      (unsigned int)AUG_MAGIC_GAUSS_BLUR_LABELS,
		                                &DataSetAdjuster::ApplyGaussianBlur },
	};

	int numConfigs = sizeof(configs) / sizeof(configs[0]);
	for (int i = 0; i < numConfigs; i++)
	{
		printf("  [%d/%d] %s...\n", configs[i].index, numConfigs, configs[i].name);

		int trainSamples = configs[i].augFunc == &DataSetAdjuster::ApplyMixTransformation
			? AUG_SAMPLES_PER_LABEL_MIX : AUG_SAMPLES_PER_LABEL_TRAIN;
		int testSamples = AUG_SAMPLES_PER_LABEL_TEST;

		if (!GenerateAugmentationType(
			configs[i].trainImagesFile, configs[i].trainLabelsFile,
			configs[i].testImagesFile, configs[i].testLabelsFile,
			configs[i].imageMagic, configs[i].labelMagic,
			configs[i].imageMagic, configs[i].labelMagic,
			configs[i].augFunc,
			trainSamples, testSamples))
		{
			printf("FAIL: %s augmentation failed.\n", configs[i].name);
			return false;
		}
		printf("    OK\n");
	}

	// Step 3: Generate combined dataset
	printf("\n[Step 3] Generating combined dataset...\n");
	if (!GenerateCombinedDataset())
	{
		printf("FAIL: Combined dataset generation failed.\n");
		return false;
	}
	printf("    OK\n");

	printf("\n");
	printf("  Combined training set: %d images\n", (int)combinedTrainImages.size());
	printf("  Combined test set:     %d images\n", (int)combinedTestImages.size());
	printf("\n=================================================\n");
	printf("      Dataset adjustment completed!\n");
	printf("=================================================\n\n");

	return true;
}

// ============================================================
// MNIST file I/O
// ============================================================

bool DataSetAdjuster::ReadMNISTImages(const char* filepath, std::vector<std::vector<float>>& images, int& num_images, int& rows, int& cols)
{
	std::fstream file(filepath, std::ios::in | std::ios::binary);
	if (!file.is_open()) return false;

	uint32 magic = 0;
	uint32 n = 0;
	uint32 r = 0;
	uint32 c = 0;

	file.read(reinterpret_cast<char*>(&magic), 4);
	file.read(reinterpret_cast<char*>(&n), 4);
	file.read(reinterpret_cast<char*>(&r), 4);
	file.read(reinterpret_cast<char*>(&c), 4);

	magic = SWAP32(magic);
	n = SWAP32(n);
	r = SWAP32(r);
	c = SWAP32(c);

	if (magic != 2051) return false;
	num_images = (int)n;
	rows = (int)r;
	cols = (int)c;

	uint32 image_size = r * c;
	images.resize(n, std::vector<float>(image_size));
	std::vector<uint8> buffer(image_size);
	for (int i = 0; i < (int)n; i++)
	{
		file.read(reinterpret_cast<char*>(buffer.data()), image_size);
		for (uint32 j = 0; j < image_size; j++)
		{
			images[i][j] = static_cast<float>(buffer[j]) / 255.0f;
		}
	}

	file.close();
	return true;
}

bool DataSetAdjuster::ReadMNISTLabels(const char* filepath, std::vector<int>& labels, int& num_labels)
{
	std::fstream file(filepath, std::ios::in | std::ios::binary);
	if (!file.is_open()) return false;

	uint32 magic = 0;
	uint32 n = 0;

	file.read(reinterpret_cast<char*>(&magic), 4);
	file.read(reinterpret_cast<char*>(&n), 4);

	magic = SWAP32(magic);
	n = SWAP32(n);

	if (magic != 2049) return false;
	num_labels = (int)n;

	labels.resize(n, 0);
	std::vector<uint8> buffer(n);
	file.read(reinterpret_cast<char*>(buffer.data()), n);
	for (uint32 i = 0; i < n; i++)
	{
		labels[i] = static_cast<int>(buffer[i]);
	}

	file.close();
	return true;
}

bool DataSetAdjuster::WriteAugmentedImages(const char* filepath, const std::vector<std::vector<float>>& images, int rows, int cols, unsigned int magic)
{
	std::fstream file(filepath, std::ios::out | std::ios::binary);
	if (!file.is_open()) return false;

	uint32 magicOut = SWAP32((uint32)magic);
	uint32 numOut = SWAP32((uint32)images.size());
	uint32 rowsOut = SWAP32((uint32)rows);
	uint32 colsOut = SWAP32((uint32)cols);

	file.write(reinterpret_cast<const char*>(&magicOut), 4);
	file.write(reinterpret_cast<const char*>(&numOut), 4);
	file.write(reinterpret_cast<const char*>(&rowsOut), 4);
	file.write(reinterpret_cast<const char*>(&colsOut), 4);

	uint32 imageSize = rows * cols;
	for (size_t i = 0; i < images.size(); i++)
	{
		std::vector<uint8> buffer(imageSize);
		for (uint32 j = 0; j < imageSize; j++)
		{
			float val = images[i][j] * 255.0f;
			if (val < 0.0f) val = 0.0f;
			if (val > 255.0f) val = 255.0f;
			buffer[j] = static_cast<uint8>(val);
		}
		file.write(reinterpret_cast<const char*>(buffer.data()), imageSize);
	}

	file.close();
	return true;
}

bool DataSetAdjuster::WriteAugmentedLabels(const char* filepath, const std::vector<int>& labels, unsigned int magic)
{
	std::fstream file(filepath, std::ios::out | std::ios::binary);
	if (!file.is_open()) return false;

	uint32 magicOut = SWAP32((uint32)magic);
	uint32 numOut = SWAP32((uint32)labels.size());

	file.write(reinterpret_cast<const char*>(&magicOut), 4);
	file.write(reinterpret_cast<const char*>(&numOut), 4);

	std::vector<uint8> buffer(labels.size());
	for (size_t i = 0; i < labels.size(); i++)
	{
		buffer[i] = static_cast<uint8>(labels[i]);
	}
	file.write(reinterpret_cast<const char*>(buffer.data()), labels.size());

	file.close();
	return true;
}

// ============================================================
// Random sample selection
// ============================================================

std::vector<int> DataSetAdjuster::SelectRandomSamples(const std::vector<int>& labels, int numLabels, int samplesPerLabel)
{
	std::vector<std::vector<int>> labelIndices(numLabels);
	for (size_t i = 0; i < labels.size(); i++)
	{
		int label = labels[i];
		if (label >= 0 && label < numLabels)
		{
			labelIndices[label].push_back((int)i);
		}
	}

	std::vector<int> selected;
	for (int lbl = 0; lbl < numLabels; lbl++)
	{
		std::vector<int>& pool = labelIndices[lbl];
		int poolSize = (int)pool.size();
		int toSelect = samplesPerLabel;
		if (toSelect > poolSize) toSelect = poolSize;

		for (int i = 0; i < toSelect; i++)
		{
			int j = i + rand() % (poolSize - i);
			int temp = pool[i];
			pool[i] = pool[j];
			pool[j] = temp;
			selected.push_back(pool[i]);
		}
	}

	return selected;
}

// ============================================================
// ApplyTransformation dispatcher (Task 2)
// ============================================================

void (DataSetAdjuster::*DataSetAdjuster::ApplyTransformation(int type))(const float*, float*, int, int)
{
	switch (type)
	{
		case AUG_TYPE_TRANSLATE:    return &DataSetAdjuster::ApplyTranslation;
		case AUG_TYPE_SCALE:        return &DataSetAdjuster::ApplyScale;
		case AUG_TYPE_ROTATE:       return &DataSetAdjuster::ApplyRotation;
		case AUG_TYPE_DISTORT:      return &DataSetAdjuster::ApplyDistortion;
		case AUG_TYPE_ERODE:        return &DataSetAdjuster::ApplyErosion;
		case AUG_TYPE_DILATE:       return &DataSetAdjuster::ApplyDilation;
		case AUG_TYPE_SPNOISE:      return &DataSetAdjuster::ApplySaltPepper;
		case AUG_TYPE_GAUSS:        return &DataSetAdjuster::ApplyGaussianNoise;
		case AUG_TYPE_HSCALE:       return &DataSetAdjuster::ApplyHorizontalScale;
		case AUG_TYPE_VSCALE:       return &DataSetAdjuster::ApplyVerticalScale;
		case AUG_TYPE_LOCAL_ERODE:  return &DataSetAdjuster::ApplyLocalHeavyErode;
		case AUG_TYPE_MIX:          return &DataSetAdjuster::ApplyMixTransformation;
		case AUG_TYPE_GAUSS_BLUR:   return &DataSetAdjuster::ApplyGaussianBlur;
		default:                    return nullptr;
	}
}

void DataSetAdjuster::ApplyTranslation(const float* src, float* dst, int w, int h)
{
	int dx = RandInt(-AUG_TRANSLATE_MAX_DX, AUG_TRANSLATE_MAX_DX);
	int dy = RandInt(-AUG_TRANSLATE_MAX_DY, AUG_TRANSLATE_MAX_DY);

	for (int y = 0; y < h; y++)
	{
		for (int x = 0; x < w; x++)
		{
			float srcX = (float)x - (float)dx;
			float srcY = (float)y - (float)dy;
			dst[y * w + x] = BilinearInterpolate(src, w, h, srcX, srcY);
		}
	}
}

void DataSetAdjuster::ApplyScale(const float* src, float* dst, int w, int h)
{
	float scale = RandFloat(AUG_SCALE_MIN, AUG_SCALE_MAX);
	float cx = (float)(w - 1) * 0.5f;
	float cy = (float)(h - 1) * 0.5f;

	for (int y = 0; y < h; y++)
	{
		for (int x = 0; x < w; x++)
		{
			float srcX = ((float)x - cx) / scale + cx;
			float srcY = ((float)y - cy) / scale + cy;
			dst[y * w + x] = BilinearInterpolate(src, w, h, srcX, srcY);
		}
	}
}

void DataSetAdjuster::ApplyRotation(const float* src, float* dst, int w, int h)
{
	float angleDeg = RandFloat(-AUG_ROTATE_MAX_DEG, AUG_ROTATE_MAX_DEG);
	float cx = (float)(w - 1) * 0.5f;
	float cy = (float)(h - 1) * 0.5f;
	float angleRad = angleDeg * M_PI / 180.0f;
	float cosA = cosf(angleRad);
	float sinA = sinf(angleRad);

	for (int y = 0; y < h; y++)
	{
		for (int x = 0; x < w; x++)
		{
			float dx = (float)x - cx;
			float dy = (float)y - cy;
			float srcX =  dx * cosA + dy * sinA + cx;
			float srcY = -dx * sinA + dy * cosA + cy;
			dst[y * w + x] = BilinearInterpolate(src, w, h, srcX, srcY);
		}
	}
}

void DataSetAdjuster::ApplyDistortion(const float* src, float* dst, int w, int h)
{
	std::vector<float> dxField(w * h);
	std::vector<float> dyField(w * h);
	for (int i = 0; i < w * h; i++)
	{
		dxField[i] = RandGaussian(1.0f);
		dyField[i] = RandGaussian(1.0f);
	}

	int kernelSize = (int)(AUG_DISTORT_SIGMA * 3.0f);
	if (kernelSize < 1) kernelSize = 1;
	if (kernelSize > 10) kernelSize = 10;
	int kHalf = kernelSize;

	std::vector<float> gaussKernel(2 * kHalf + 1);
	float sigma = AUG_DISTORT_SIGMA;
	float sum = 0.0f;
	for (int i = -kHalf; i <= kHalf; i++)
	{
		gaussKernel[i + kHalf] = expf(-((float)(i * i)) / (2.0f * sigma * sigma));
		sum += gaussKernel[i + kHalf];
	}
	for (int i = 0; i < 2 * kHalf + 1; i++)
	{
		gaussKernel[i] /= sum;
	}

	std::vector<float> dxTemp(w * h);
	std::vector<float> dyTemp(w * h);

	for (int y = 0; y < h; y++)
	{
		for (int x = 0; x < w; x++)
		{
			float valX = 0.0f;
			float valY = 0.0f;
			for (int k = -kHalf; k <= kHalf; k++)
			{
				int sx = x + k;
				if (sx < 0) sx = 0;
				if (sx >= w) sx = w - 1;
				float weight = gaussKernel[k + kHalf];
				valX += dxField[y * w + sx] * weight;
				valY += dyField[y * w + sx] * weight;
			}
			dxTemp[y * w + x] = valX;
			dyTemp[y * w + x] = valY;
		}
	}

	for (int x = 0; x < w; x++)
	{
		for (int y = 0; y < h; y++)
		{
			float valX = 0.0f;
			float valY = 0.0f;
			for (int k = -kHalf; k <= kHalf; k++)
			{
				int sy = y + k;
				if (sy < 0) sy = 0;
				if (sy >= h) sy = h - 1;
				float weight = gaussKernel[k + kHalf];
				valX += dxTemp[sy * w + x] * weight;
				valY += dyTemp[sy * w + x] * weight;
			}
			dxField[y * w + x] = valX * AUG_DISTORT_STRENGTH;
			dyField[y * w + x] = valY * AUG_DISTORT_STRENGTH;
		}
	}

	for (int y = 0; y < h; y++)
	{
		for (int x = 0; x < w; x++)
		{
			float srcX = (float)x + dxField[y * w + x];
			float srcY = (float)y + dyField[y * w + x];
			dst[y * w + x] = BilinearInterpolate(src, w, h, srcX, srcY);
		}
	}
}

void DataSetAdjuster::ApplyErosion(const float* src, float* dst, int w, int h)
{
	for (int y = 0; y < h; y++)
	{
		for (int x = 0; x < w; x++)
		{
			float minVal = 1.0f;
			for (int dy = -1; dy <= 1; dy++)
			{
				int ny = y + dy;
				if (ny < 0 || ny >= h) continue;
				for (int dx = -1; dx <= 1; dx++)
				{
					int nx = x + dx;
					if (nx < 0 || nx >= w) continue;
					float val = src[ny * w + nx];
					if (val < minVal) minVal = val;
				}
			}
			dst[y * w + x] = minVal;
		}
	}
}

void DataSetAdjuster::ApplyDilation(const float* src, float* dst, int w, int h)
{
	for (int y = 0; y < h; y++)
	{
		for (int x = 0; x < w; x++)
		{
			float maxVal = 0.0f;
			for (int dy = -1; dy <= 1; dy++)
			{
				int ny = y + dy;
				if (ny < 0 || ny >= h) continue;
				for (int dx = -1; dx <= 1; dx++)
				{
					int nx = x + dx;
					if (nx < 0 || nx >= w) continue;
					float val = src[ny * w + nx];
					if (val > maxVal) maxVal = val;
				}
			}
			dst[y * w + x] = maxVal;
		}
	}
}

void DataSetAdjuster::ApplySaltPepper(const float* src, float* dst, int w, int h)
{
	int totalPixels = w * h;
	for (int i = 0; i < totalPixels; i++)
	{
		float r = (float)rand() / (float)RAND_MAX;
		if (r < AUG_SPNOISE_DENSITY * 0.5f)
		{
			dst[i] = 1.0f;
		}
		else if (r < AUG_SPNOISE_DENSITY)
		{
			dst[i] = 0.0f;
		}
		else
		{
			dst[i] = src[i];
		}
	}
}

void DataSetAdjuster::ApplyGaussianNoise(const float* src, float* dst, int w, int h)
{
	int totalPixels = w * h;
	for (int i = 0; i < totalPixels; i++)
	{
		float noise = RandGaussian(AUG_GAUSS_SIGMA);
		float val = src[i] + noise;
		if (val < 0.0f) val = 0.0f;
		if (val > 1.0f) val = 1.0f;
		dst[i] = val;
	}
}

void DataSetAdjuster::ApplyHorizontalScale(const float* src, float* dst, int w, int h)
{
	float scaleX = RandFloat(AUG_HSCALE_MIN, AUG_HSCALE_MAX);
	float cx = (float)(w - 1) * 0.5f;

	for (int y = 0; y < h; y++)
	{
		for (int x = 0; x < w; x++)
		{
			float srcX = ((float)x - cx) / scaleX + cx;
			float srcY = (float)y;
			dst[y * w + x] = BilinearInterpolate(src, w, h, srcX, srcY);
		}
	}
}

void DataSetAdjuster::ApplyVerticalScale(const float* src, float* dst, int w, int h)
{
	float scaleY = RandFloat(AUG_VSCALE_MIN, AUG_VSCALE_MAX);
	float cy = (float)(h - 1) * 0.5f;

	for (int y = 0; y < h; y++)
	{
		for (int x = 0; x < w; x++)
		{
			float srcX = (float)x;
			float srcY = ((float)y - cy) / scaleY + cy;
			dst[y * w + x] = BilinearInterpolate(src, w, h, srcX, srcY);
		}
	}
}

void DataSetAdjuster::ApplyLocalHeavyErode(const float* src, float* dst, int w, int h)
{
	int winSize = AUG_LOCAL_ERODE_WINDOW_SIZE;

	// Compute global average opacity
	float globalSum = 0.0f;
	int totalPixels = w * h;
	for (int i = 0; i < totalPixels; i++)
	{
		globalSum += src[i];
	}
	float globalAvg = globalSum / (float)totalPixels;

	float lowThreshold = globalAvg * AUG_LOCAL_ERODE_LOW_RATIO;
	float highThreshold = AUG_LOCAL_ERODE_HIGH_RATIO;

	// Collect qualifying window positions (top-left corners)
	std::vector<int> validWx;
	std::vector<int> validWy;
	int halfWin = winSize / 2;

	for (int wy = halfWin; wy < h - halfWin; wy++)
	{
		for (int wx = halfWin; wx < w - halfWin; wx++)
		{
			// Compute local average within window
			float localSum = 0.0f;
			int localCount = 0;
			for (int dy = -halfWin; dy <= halfWin; dy++)
			{
				for (int dx = -halfWin; dx <= halfWin; dx++)
				{
					localSum += src[(wy + dy) * w + (wx + dx)];
					localCount++;
				}
			}
			float localAvg = localSum / (float)localCount;

			if (localAvg > lowThreshold && localAvg < highThreshold)
			{
				validWx.push_back(wx);
				validWy.push_back(wy);
			}
		}
	}

	// If no qualifying windows, copy unchanged
	if (validWx.empty())
	{
		for (int i = 0; i < totalPixels; i++)
		{
			dst[i] = src[i];
		}
		return;
	}

	// Randomly select one qualifying window
	int selIdx = rand() % (int)validWx.size();
	int selWx = validWx[selIdx];
	int selWy = validWy[selIdx];

	// Copy src to dst
	for (int i = 0; i < totalPixels; i++)
	{
		dst[i] = src[i];
	}

	// Apply heavy erosion within the selected window
	// Repeated 3x3 erosion iterations
	int iterations = AUG_LOCAL_ERODE_ITERATIONS;
	int xStart = selWx - halfWin;
	int xEnd = selWx + halfWin;
	int yStart = selWy - halfWin;
	int yEnd = selWy + halfWin;

	// Working buffer for iterative erosion within window
	std::vector<float> workBuf(totalPixels);
	for (int i = 0; i < totalPixels; i++) workBuf[i] = dst[i];

	for (int iter = 0; iter < iterations; iter++)
	{
		for (int y = yStart; y <= yEnd; y++)
		{
			for (int x = xStart; x <= xEnd; x++)
			{
				float minVal = 1.0f;
				for (int dy = -1; dy <= 1; dy++)
				{
					int ny = y + dy;
					if (ny < yStart || ny > yEnd) { minVal = 0.0f; break; }
					for (int dx = -1; dx <= 1; dx++)
					{
						int nx = x + dx;
						if (nx < xStart || nx > xEnd) { minVal = 0.0f; break; }
						float val = workBuf[ny * w + nx];
						if (val < minVal) minVal = val;
					}
					if (minVal == 0.0f) break;
				}
				dst[y * w + x] = minVal;
			}
		}
		// Copy dst back to workBuf for next iteration
		for (int y = yStart; y <= yEnd; y++)
		{
			for (int x = xStart; x <= xEnd; x++)
			{
				workBuf[y * w + x] = dst[y * w + x];
			}
		}
	}
}

void DataSetAdjuster::ApplyMixTransformation(const float* src, float* dst, int w, int h)
{
	int totalPixels = w * h;
	int numTransforms = RandInt(AUG_MIX_MIN_TRANSFORMS, AUG_MIX_MAX_TRANSFORMS);

	std::vector<float> buf_a(totalPixels);
	std::vector<float> buf_b(totalPixels);

	for (int i = 0; i < totalPixels; i++) buf_a[i] = src[i];

	for (int t = 0; t < numTransforms; t++)
	{
		int type = rand() % (AUG_TYPE_COUNT - 2); // exclude MIX and GAUSS_BLUR

		void (DataSetAdjuster::*func)(const float*, float*, int, int) = ApplyTransformation(type);
		if (func)
		{
			(this->*func)(buf_a.data(), buf_b.data(), w, h);
			buf_a.swap(buf_b);
		}
	}

	for (int i = 0; i < totalPixels; i++) dst[i] = buf_a[i];
}

void DataSetAdjuster::ApplyGaussianBlur(const float* src, float* dst, int w, int h)
{
	// Build Gaussian kernel
	float sigma = AUG_GAUSS_BLUR_SIGMA;
	int kHalf = (int)(sigma * 3.0f);
	if (kHalf < 1) kHalf = 1;
	if (kHalf > 5) kHalf = 5;  // cap kernel size for performance
	int kSize = 2 * kHalf + 1;

	std::vector<float> kernel(kSize);
	float sum = 0.0f;
	for (int i = 0; i < kSize; i++)
	{
		float x = (float)(i - kHalf);
		kernel[i] = expf(-(x * x) / (2.0f * sigma * sigma));
		sum += kernel[i];
	}
	for (int i = 0; i < kSize; i++) kernel[i] /= sum;

	int totalPixels = w * h;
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
				val += src[y * w + sx] * kernel[k + kHalf];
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
			dst[y * w + x] = val;
		}
	}
}

// ============================================================
// Generic augmentation type generator
// ============================================================

bool DataSetAdjuster::GenerateAugmentationType(
	const char* trainImagesPath, const char* trainLabelsPath,
	const char* testImagesPath, const char* testLabelsPath,
	unsigned int trainImageMagic, unsigned int trainLabelMagic,
	unsigned int testImageMagic, unsigned int testLabelMagic,
	void (DataSetAdjuster::*augFunc)(const float*, float*, int, int),
	int samplesPerLabelTrain,
	int samplesPerLabelTest)
{
	int imageSize = trainRows * trainCols;

	// --- Training set ---
	std::vector<int> trainIndices = SelectRandomSamples(trainLabels, 10, samplesPerLabelTrain);
	int numTrainAug = (int)trainIndices.size();

	std::vector<std::vector<float>> augTrainImages(numTrainAug, std::vector<float>(imageSize));
	std::vector<int> augTrainLabels(numTrainAug);

	for (int i = 0; i < numTrainAug; i++)
	{
		int idx = trainIndices[i];
		(this->*augFunc)(trainImages[idx].data(), augTrainImages[i].data(), trainCols, trainRows);
		augTrainLabels[i] = trainLabels[idx];
	}

	if (!WriteAugmentedImages(trainImagesPath, augTrainImages, trainRows, trainCols, trainImageMagic))
		return false;
	if (!WriteAugmentedLabels(trainLabelsPath, augTrainLabels, trainLabelMagic))
		return false;

	for (int i = 0; i < numTrainAug; i++)
	{
		combinedTrainImages.push_back(augTrainImages[i]);
		combinedTrainLabels.push_back(augTrainLabels[i]);
	}

	// --- Test set ---
	std::vector<int> testIndices = SelectRandomSamples(testLabels, 10, samplesPerLabelTest);
	int numTestAug = (int)testIndices.size();

	std::vector<std::vector<float>> augTestImages(numTestAug, std::vector<float>(imageSize));
	std::vector<int> augTestLabels(numTestAug);

	for (int i = 0; i < numTestAug; i++)
	{
		int idx = testIndices[i];
		(this->*augFunc)(testImages[idx].data(), augTestImages[i].data(), testCols, testRows);
		augTestLabels[i] = testLabels[idx];
	}

	if (!WriteAugmentedImages(testImagesPath, augTestImages, testRows, testCols, testImageMagic))
		return false;
	if (!WriteAugmentedLabels(testLabelsPath, augTestLabels, testLabelMagic))
		return false;

	for (int i = 0; i < numTestAug; i++)
	{
		combinedTestImages.push_back(augTestImages[i]);
		combinedTestLabels.push_back(augTestLabels[i]);
	}

	return true;
}

bool DataSetAdjuster::GenerateCombinedDataset()
{
	if (!WriteAugmentedImages(PROJECT_ROOT "data//augmented//combined_train_images", combinedTrainImages, trainRows, trainCols, AUG_MAGIC_COMBINED_IMAGES))
		return false;
	if (!WriteAugmentedLabels(PROJECT_ROOT "data//augmented//combined_train_labels", combinedTrainLabels, AUG_MAGIC_COMBINED_LABELS))
		return false;

	if (!WriteAugmentedImages(PROJECT_ROOT "data//augmented//combined_test_images", combinedTestImages, testRows, testCols, AUG_MAGIC_COMBINED_IMAGES))
		return false;
	if (!WriteAugmentedLabels(PROJECT_ROOT "data//augmented//combined_test_labels", combinedTestLabels, AUG_MAGIC_COMBINED_LABELS))
		return false;

	return true;
}

// ============================================================
// Write recorded dataset (Task 6)
// ============================================================

bool DataSetAdjuster::WriteRecordedDataset(
	const std::vector<std::vector<float>>& images,
	const std::vector<int>& labels,
	int rows, int cols,
	const char* imagesPath,
	const char* labelsPath,
	unsigned int imageMagic,
	unsigned int labelMagic)
{
	// Ensure output directory exists
	makedir(PROJECT_ROOT "data//recorded");

	std::fstream imgFile(imagesPath, std::ios::out | std::ios::binary);
	if (!imgFile.is_open()) return false;

	uint32 magicOut = SWAP32((uint32)imageMagic);
	uint32 numOut = SWAP32((uint32)images.size());
	uint32 rowsOut = SWAP32((uint32)rows);
	uint32 colsOut = SWAP32((uint32)cols);

	imgFile.write(reinterpret_cast<const char*>(&magicOut), 4);
	imgFile.write(reinterpret_cast<const char*>(&numOut), 4);
	imgFile.write(reinterpret_cast<const char*>(&rowsOut), 4);
	imgFile.write(reinterpret_cast<const char*>(&colsOut), 4);

	uint32 imageSize = rows * cols;
	for (size_t i = 0; i < images.size(); i++)
	{
		std::vector<uint8> buffer(imageSize);
		for (uint32 j = 0; j < imageSize; j++)
		{
			float val = images[i][j] * 255.0f;
			if (val < 0.0f) val = 0.0f;
			if (val > 255.0f) val = 255.0f;
			buffer[j] = static_cast<uint8>(val);
		}
		imgFile.write(reinterpret_cast<const char*>(buffer.data()), imageSize);
	}
	imgFile.close();

	std::fstream lblFile(labelsPath, std::ios::out | std::ios::binary);
	if (!lblFile.is_open()) return false;

	uint32 lblMagicOut = SWAP32((uint32)labelMagic);
	uint32 lblNumOut = SWAP32((uint32)labels.size());

	lblFile.write(reinterpret_cast<const char*>(&lblMagicOut), 4);
	lblFile.write(reinterpret_cast<const char*>(&lblNumOut), 4);

	std::vector<uint8> buffer(labels.size());
	for (size_t i = 0; i < labels.size(); i++)
	{
		buffer[i] = static_cast<uint8>(labels[i]);
	}
	lblFile.write(reinterpret_cast<const char*>(buffer.data()), labels.size());
	lblFile.close();

	return true;
}
