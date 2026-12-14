#pragma once

#include <vector>

#include "CNN.h"
#include "DataSetAdjuster.h"

#ifndef _TEST_H
#define _TEST_H

static constexpr int MAXPATHNAMELENGTH = 100;
static constexpr char DATAPATH[] = PROJECT_ROOT "data//MNIST//raw";
static constexpr char AUGDATAPATH[] = PROJECT_ROOT "data//augmented";
static constexpr int MNIST_IMAGES_MAGIC = 2051;
static constexpr int MNIST_LABELS_MAGIC = 2049;

class Test
{
public:
	Test();
	~Test();

	// testMode: 0=skip, 1=MNIST only, 2=all datasets, 3=recorded test set
	bool test(int testMode);

private:
	CNN cnn;
	std::vector<std::vector<float>> MNISTTrainImages;
	std::vector<int> MNISTTrainLabels;
	std::vector<std::vector<float>> MNISTTestImages;
	std::vector<int> MNISTTestLabels;

	// Storage for augmented/special datasets
	std::vector<std::vector<float>> SpecialImages;
	std::vector<int> SpecialLabels;

	bool ReadMNISTImages(const char* filepath, std::vector<std::vector<float>>& images, int& num_images, int& rows, int cols);
	bool ReadMNISTLabels(const char* filepath, std::vector<int>& labels, int& num_labels);

	// Read augmented dataset images with expected magic number validation
	bool ReadSpecialImages(const char* filepath, std::vector<std::vector<float>>& images,
		int& num_images, int& rows, int& cols, unsigned int expectedMagic);

	// Read augmented dataset labels with expected magic number validation
	bool ReadSpecialLabels(const char* filepath, std::vector<int>& labels,
		int& num_labels, unsigned int expectedMagic);

	// Test a specific dataset and print results
	void TestDataset(const std::vector<std::vector<float>>& images,
		const std::vector<int>& labels, int numImages, const char* datasetName);

	// Test MNIST dataset (original train + test)
	bool TestMNIST();

	// Test all augmented datasets
	bool TestAllDatasets();

	// Test recorded (hand-drawn) test set
	bool TestRecorded();
};

#endif
