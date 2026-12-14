#pragma once

#include <vector>

#ifndef _DATASETADJUSTER_H
#define _DATASETADJUSTER_H

// ============================================================
// Magic numbers for augmented datasets
// Image magic = label magic + 2
// ============================================================

// Translation
static constexpr int AUG_MAGIC_TRANSLATE_IMAGES = 2101;
static constexpr int AUG_MAGIC_TRANSLATE_LABELS = 2099;

// Scale
static constexpr int AUG_MAGIC_SCALE_IMAGES = 2151;
static constexpr int AUG_MAGIC_SCALE_LABELS = 2149;

// Rotation
static constexpr int AUG_MAGIC_ROTATE_IMAGES = 2201;
static constexpr int AUG_MAGIC_ROTATE_LABELS = 2199;

// Elastic distortion
static constexpr int AUG_MAGIC_DISTORT_IMAGES = 2251;
static constexpr int AUG_MAGIC_DISTORT_LABELS = 2249;

// Erosion
static constexpr int AUG_MAGIC_ERODE_IMAGES = 2301;
static constexpr int AUG_MAGIC_ERODE_LABELS = 2299;

// Dilation
static constexpr int AUG_MAGIC_DILATE_IMAGES = 2351;
static constexpr int AUG_MAGIC_DILATE_LABELS = 2349;

// Salt-and-pepper noise
static constexpr int AUG_MAGIC_SPNOISE_IMAGES = 2401;
static constexpr int AUG_MAGIC_SPNOISE_LABELS = 2399;

// Gaussian noise
static constexpr int AUG_MAGIC_GAUSS_IMAGES = 2451;
static constexpr int AUG_MAGIC_GAUSS_LABELS = 2449;

// Combined dataset
static constexpr int AUG_MAGIC_COMBINED_IMAGES = 2501;
static constexpr int AUG_MAGIC_COMBINED_LABELS = 2499;

// Horizontal scale
static constexpr int AUG_MAGIC_HSCALE_IMAGES = 2551;
static constexpr int AUG_MAGIC_HSCALE_LABELS = 2549;

// Vertical scale
static constexpr int AUG_MAGIC_VSCALE_IMAGES = 2601;
static constexpr int AUG_MAGIC_VSCALE_LABELS = 2599;

// Local heavy erosion
static constexpr int AUG_MAGIC_LOCAL_ERODE_IMAGES = 2651;
static constexpr int AUG_MAGIC_LOCAL_ERODE_LABELS = 2649;

// Mixed random transformations
static constexpr int AUG_MAGIC_MIX_IMAGES = 2751;
static constexpr int AUG_MAGIC_MIX_LABELS = 2749;

// Gaussian blur
static constexpr int AUG_MAGIC_GAUSS_BLUR_IMAGES = 2801;
static constexpr int AUG_MAGIC_GAUSS_BLUR_LABELS = 2799;

// Hand-recorded test set
static constexpr int AUG_MAGIC_RECORDED_IMAGES = 2701;
static constexpr int AUG_MAGIC_RECORDED_LABELS = 2699;

// ============================================================
// Augmentation type numbering macros (for ApplyTransformation dispatcher)
// ============================================================
#define AUG_TYPE_TRANSLATE      0
#define AUG_TYPE_SCALE          1
#define AUG_TYPE_ROTATE         2
#define AUG_TYPE_DISTORT        3
#define AUG_TYPE_ERODE          4
#define AUG_TYPE_DILATE         5
#define AUG_TYPE_SPNOISE        6
#define AUG_TYPE_GAUSS          7
#define AUG_TYPE_HSCALE         8
#define AUG_TYPE_VSCALE         9
#define AUG_TYPE_LOCAL_ERODE    10
#define AUG_TYPE_MIX            11
#define AUG_TYPE_GAUSS_BLUR     12
#define AUG_TYPE_COUNT          13

// ============================================================
// Augmentation parameters (adjustable via macros)
// ============================================================

// Translation: max pixel shift in x/y direction
#define AUG_TRANSLATE_MAX_DX        4
#define AUG_TRANSLATE_MAX_DY        4

// Scale: min and max scale factor (1.0 = original size)
#define AUG_SCALE_MIN               0.8f
#define AUG_SCALE_MAX               1.2f

// Rotation: max degrees (positive = clockwise)
#define AUG_ROTATE_MAX_DEG          20.0f

// Elastic distortion: strength (pixel displacement) and sigma (smoothing)
#define AUG_DISTORT_STRENGTH        2.0f
#define AUG_DISTORT_SIGMA           4.0f

// Salt-and-pepper noise: density (fraction of pixels affected)
#define AUG_SPNOISE_DENSITY         0.02f

// Gaussian noise: standard deviation
#define AUG_GAUSS_SIGMA             0.05f

// Horizontal scale: min and max scale factor
#define AUG_HSCALE_MIN              0.7f
#define AUG_HSCALE_MAX              1.3f

// Vertical scale: min and max scale factor
#define AUG_VSCALE_MIN              0.7f
#define AUG_VSCALE_MAX              1.3f

// Local heavy erosion: window size, opacity thresholds, iteration count
#define AUG_LOCAL_ERODE_WINDOW_SIZE 7
#define AUG_LOCAL_ERODE_LOW_RATIO   0.3f
#define AUG_LOCAL_ERODE_HIGH_RATIO  0.6f
#define AUG_LOCAL_ERODE_ITERATIONS  4

// ============================================================
// Sample counts per label for each augmentation type
// Note: augmentation improves robustness (28.4% vs 19.0% on recorded test).
// These values keep MNIST originals at ~50% of combined dataset for
// a good balance between clean signal and augmented variation.
// ============================================================
#define AUG_SAMPLES_PER_LABEL_TRAIN 300
#define AUG_SAMPLES_PER_LABEL_TEST  50
#define AUG_SAMPLES_PER_LABEL_MIX   600

// ============================================================
// Mixed random transformation parameters
// ============================================================
#define AUG_MIX_MIN_TRANSFORMS      2
#define AUG_MIX_MAX_TRANSFORMS      4

// ============================================================
// Gaussian blur parameters
// ============================================================
#define AUG_GAUSS_BLUR_SIGMA        0.8f

// ============================================================
// File path definitions
// ============================================================
#define AUG_OUTPUT_DIR              PROJECT_ROOT "data//augmented"
#define AUG_TRAIN_IMAGES_PATH       PROJECT_ROOT "data//MNIST//raw//train-images-idx3-ubyte"
#define AUG_TRAIN_LABELS_PATH       PROJECT_ROOT "data//MNIST//raw//train-labels-idx1-ubyte"
#define AUG_TEST_IMAGES_PATH        PROJECT_ROOT "data//MNIST//raw//t10k-images-idx3-ubyte"
#define AUG_TEST_LABELS_PATH        PROJECT_ROOT "data//MNIST//raw//t10k-labels-idx1-ubyte"

// Recorded test set paths
#define AUG_RECORDED_OUTPUT_DIR     PROJECT_ROOT "data//recorded"
#define AUG_RECORDED_IMAGES_PATH    PROJECT_ROOT "data//recorded//recorded_images"
#define AUG_RECORDED_LABELS_PATH    PROJECT_ROOT "data//recorded//recorded_labels"

class DataSetAdjuster
{
public:
	DataSetAdjuster();
	~DataSetAdjuster();

	bool adjust();

	static bool WriteRecordedDataset(
		const std::vector<std::vector<float>>& images,
		const std::vector<int>& labels,
		int rows, 
		int cols,
		const char* imagesPath,
		const char* labelsPath,
		unsigned int imageMagic,
		unsigned int labelMagic
	);

	void (DataSetAdjuster::*ApplyTransformation(int type))(const float*, float*, int, int);

private:
	std::vector<std::vector<float>> trainImages;
	std::vector<int> trainLabels;
	int trainNumImages;
	int trainRows;
	int trainCols;

	std::vector<std::vector<float>> testImages;
	std::vector<int> testLabels;
	int testNumImages;
	int testRows;
	int testCols;

	std::vector<std::vector<float>> combinedTrainImages;
	std::vector<int> combinedTrainLabels;
	std::vector<std::vector<float>> combinedTestImages;
	std::vector<int> combinedTestLabels;

	bool ReadMNISTImages(const char* filepath, std::vector<std::vector<float>>& images, int& num_images, int& rows, int& cols);
	bool ReadMNISTLabels(const char* filepath, std::vector<int>& labels, int& num_labels);
	bool WriteAugmentedImages(const char* filepath, const std::vector<std::vector<float>>& images, int rows, int cols, unsigned int magic);
	bool WriteAugmentedLabels(const char* filepath, const std::vector<int>& labels, unsigned int magic);

	std::vector<int> SelectRandomSamples(const std::vector<int>& labels, int numLabels, int samplesPerLabel);

	void ApplyTranslation(const float* src, float* dst, int w, int h);
	void ApplyScale(const float* src, float* dst, int w, int h);
	void ApplyRotation(const float* src, float* dst, int w, int h);
	void ApplyDistortion(const float* src, float* dst, int w, int h);
	void ApplyErosion(const float* src, float* dst, int w, int h);
	void ApplyDilation(const float* src, float* dst, int w, int h);
	void ApplySaltPepper(const float* src, float* dst, int w, int h);
	void ApplyGaussianNoise(const float* src, float* dst, int w, int h);
	void ApplyHorizontalScale(const float* src, float* dst, int w, int h);
	void ApplyVerticalScale(const float* src, float* dst, int w, int h);
	void ApplyLocalHeavyErode(const float* src, float* dst, int w, int h);
	void ApplyMixTransformation(const float* src, float* dst, int w, int h);
	void ApplyGaussianBlur(const float* src, float* dst, int w, int h);

	bool GenerateAugmentationType(
		const char* trainImagesPath,
		const char* trainLabelsPath,
		const char* testImagesPath,
		const char* testLabelsPath,
		unsigned int trainImageMagic,
		unsigned int trainLabelMagic,
		unsigned int testImageMagic,
		unsigned int testLabelMagic,
		void (DataSetAdjuster::*augFunc)(const float*, float*, int, int),
		int samplesPerLabelTrain,
		int samplesPerLabelTest
	);

	bool GenerateCombinedDataset();
};

#endif
