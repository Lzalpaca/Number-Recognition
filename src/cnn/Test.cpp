// ./include
#include "define.h"
#include "type.h"

// ./include/cnn
#include "CNN.h"
#include "Test.h"
#include "DataSetAdjuster.h"

// ./include/utils
#include "utils.h"

#include <fstream>
#include <vector>
#include <cstdio>
#include <cmath>
#include <cstring>

Test::Test() {}

Test::~Test() {}

bool Test::test(int testMode)
{
	if (testMode == 0)
	{
		printf("Test skipped.\n");
		return true;
	}

	char modelfilepath[] = PROJECT_ROOT "bin//model.bin";
	if (!this->cnn.LoadWeights(modelfilepath))
	{
		printf("FAIL: Cannot load model weights from %s\n", modelfilepath);
		return false;
	}

	if (testMode == 1)
	{
		return TestMNIST();
	}
	else if (testMode == 2)
	{
		return TestAllDatasets();
	}
	else if (testMode == 3)
	{
		return TestRecorded();
	}
	else
	{
		printf("Unknown test mode: %d\n", testMode);
		return false;
	}
}

bool Test::TestMNIST()
{
	char MNISTTrainImagesPath[MAXPATHNAMELENGTH];
	strcpy(MNISTTrainImagesPath, DATAPATH);
	strcat(MNISTTrainImagesPath, "//train-images-idx3-ubyte");

	char MNISTTrainLabelsPath[MAXPATHNAMELENGTH];
	strcpy(MNISTTrainLabelsPath, DATAPATH);
	strcat(MNISTTrainLabelsPath, "//train-labels-idx1-ubyte");

	char MNISTTestImagesPath[MAXPATHNAMELENGTH];
	strcpy(MNISTTestImagesPath, DATAPATH);
	strcat(MNISTTestImagesPath, "//t10k-images-idx3-ubyte");

	char MNISTTestLabelsPath[MAXPATHNAMELENGTH];
	strcpy(MNISTTestLabelsPath, DATAPATH);
	strcat(MNISTTestLabelsPath, "//t10k-labels-idx1-ubyte");

	int MNISTTrainImages_num, MNISTTrainImages_rows, MNISTTrainImages_cols;
	if (!ReadMNISTImages(MNISTTrainImagesPath, this->MNISTTrainImages, MNISTTrainImages_num, MNISTTrainImages_rows, MNISTTrainImages_cols)) return false;

	int MNISTTrainLabels_num;
	if (!ReadMNISTLabels(MNISTTrainLabelsPath, this->MNISTTrainLabels, MNISTTrainLabels_num)) return false;

	int MNISTTestImages_num, MNISTTestImages_rows, MNISTTestImages_cols;
	if (!ReadMNISTImages(MNISTTestImagesPath, this->MNISTTestImages, MNISTTestImages_num, MNISTTestImages_rows, MNISTTestImages_cols)) return false;

	int MNISTTestLabels_num;
	if (!ReadMNISTLabels(MNISTTestLabelsPath, this->MNISTTestLabels, MNISTTestLabels_num)) return false;

	printf("===============MNIST Train Results===============\n");
	TestDataset(MNISTTrainImages, MNISTTrainLabels, MNISTTrainImages_num, "MNIST Train");

	printf("=================MNIST Test Results==============\n");
	TestDataset(MNISTTestImages, MNISTTestLabels, MNISTTestImages_num, "MNIST Test");

	return true;
}

bool Test::TestAllDatasets()
{
	// Test original MNIST
	printf("\n");
	printf("##################################################\n");
	printf("     Testing Original MNIST Dataset\n");
	printf("##################################################\n");
	if (!TestMNIST()) return false;

	// Define all augmented dataset types
	struct AugDatasetInfo
	{
		const char* name;
		const char* trainImagesFile;
		const char* trainLabelsFile;
		const char* testImagesFile;
		const char* testLabelsFile;
		unsigned int imageMagic;
		unsigned int labelMagic;
	};

	AugDatasetInfo datasets[] = {
		{
			"Translation",
			"//translate_train_images", "//translate_train_labels",
			"//translate_test_images", "//translate_test_labels",
			AUG_MAGIC_TRANSLATE_IMAGES, AUG_MAGIC_TRANSLATE_LABELS
		},
		{
			"Scale",
			"//scale_train_images", "//scale_train_labels",
			"//scale_test_images", "//scale_test_labels",
			AUG_MAGIC_SCALE_IMAGES, AUG_MAGIC_SCALE_LABELS
		},
		{
			"Rotation",
			"//rotate_train_images", "//rotate_train_labels",
			"//rotate_test_images", "//rotate_test_labels",
			AUG_MAGIC_ROTATE_IMAGES, AUG_MAGIC_ROTATE_LABELS
		},
		{
			"Elastic Distortion",
			"//distort_train_images", "//distort_train_labels",
			"//distort_test_images", "//distort_test_labels",
			AUG_MAGIC_DISTORT_IMAGES, AUG_MAGIC_DISTORT_LABELS
		},
		{
			"Erosion",
			"//erode_train_images", "//erode_train_labels",
			"//erode_test_images", "//erode_test_labels",
			AUG_MAGIC_ERODE_IMAGES, AUG_MAGIC_ERODE_LABELS
		},
		{
			"Dilation",
			"//dilate_train_images", "//dilate_train_labels",
			"//dilate_test_images", "//dilate_test_labels",
			AUG_MAGIC_DILATE_IMAGES, AUG_MAGIC_DILATE_LABELS
		},
		{
			"Salt-and-Pepper Noise",
			"//spnoise_train_images", "//spnoise_train_labels",
			"//spnoise_test_images", "//spnoise_test_labels",
			AUG_MAGIC_SPNOISE_IMAGES, AUG_MAGIC_SPNOISE_LABELS
		},
		{
			"Gaussian Noise",
			"//gauss_train_images", "//gauss_train_labels",
			"//gauss_test_images", "//gauss_test_labels",
			AUG_MAGIC_GAUSS_IMAGES, AUG_MAGIC_GAUSS_LABELS
		},
	};

	int numDatasets = sizeof(datasets) / sizeof(datasets[0]);

	for (int d = 0; d < numDatasets; d++)
	{
		printf("\n");
		printf("##################################################\n");
		printf("     Testing Dataset: %s\n", datasets[d].name);
		printf("##################################################\n");

		// Training set
		char trainImagesPath[MAXPATHNAMELENGTH];
		strcpy(trainImagesPath, AUGDATAPATH);
		strcat(trainImagesPath, datasets[d].trainImagesFile);

		char trainLabelsPath[MAXPATHNAMELENGTH];
		strcpy(trainLabelsPath, AUGDATAPATH);
		strcat(trainLabelsPath, datasets[d].trainLabelsFile);

		int trainNum, trainRows, trainCols;
		if (ReadSpecialImages(trainImagesPath, SpecialImages, trainNum, trainRows, trainCols, datasets[d].imageMagic))
		{
			int trainLabelNum;
			if (ReadSpecialLabels(trainLabelsPath, SpecialLabels, trainLabelNum, datasets[d].labelMagic))
			{
				printf("------- %s Train Results -------\n", datasets[d].name);
				TestDataset(SpecialImages, SpecialLabels, trainNum, datasets[d].name);
			}
			else
			{
				printf("  [SKIP] Cannot read %s training labels (file may not exist)\n", datasets[d].name);
			}
		}
		else
		{
			printf("  [SKIP] Cannot read %s training images (file may not exist)\n", datasets[d].name);
		}

		// Test set
		char testImagesPath[MAXPATHNAMELENGTH];
		strcpy(testImagesPath, AUGDATAPATH);
		strcat(testImagesPath, datasets[d].testImagesFile);

		char testLabelsPath[MAXPATHNAMELENGTH];
		strcpy(testLabelsPath, AUGDATAPATH);
		strcat(testLabelsPath, datasets[d].testLabelsFile);

		int testNum, testRows, testCols;
		if (ReadSpecialImages(testImagesPath, SpecialImages, testNum, testRows, testCols, datasets[d].imageMagic))
		{
			int testLabelNum;
			if (ReadSpecialLabels(testLabelsPath, SpecialLabels, testLabelNum, datasets[d].labelMagic))
			{
				printf("------- %s Test Results -------\n", datasets[d].name);
				TestDataset(SpecialImages, SpecialLabels, testNum, datasets[d].name);
			}
			else
			{
				printf("  [SKIP] Cannot read %s test labels (file may not exist)\n", datasets[d].name);
			}
		}
		else
		{
			printf("  [SKIP] Cannot read %s test images (file may not exist)\n", datasets[d].name);
		}
	}

	// Test combined dataset
	printf("\n");
	printf("##################################################\n");
	printf("     Testing Combined Dataset\n");
	printf("##################################################\n");

	char combinedTrainImagesPath[MAXPATHNAMELENGTH];
	strcpy(combinedTrainImagesPath, AUGDATAPATH);
	strcat(combinedTrainImagesPath, "//combined_train_images");

	char combinedTrainLabelsPath[MAXPATHNAMELENGTH];
	strcpy(combinedTrainLabelsPath, AUGDATAPATH);
	strcat(combinedTrainLabelsPath, "//combined_train_labels");

	int combinedTrainNum, combinedTrainRows, combinedTrainCols;
	if (ReadSpecialImages(combinedTrainImagesPath, SpecialImages, combinedTrainNum, combinedTrainRows, combinedTrainCols, AUG_MAGIC_COMBINED_IMAGES))
	{
		int combinedTrainLabelNum;
		if (ReadSpecialLabels(combinedTrainLabelsPath, SpecialLabels, combinedTrainLabelNum, AUG_MAGIC_COMBINED_LABELS))
		{
			printf("------- Combined Train Results -------\n");
			TestDataset(SpecialImages, SpecialLabels, combinedTrainNum, "Combined Train");
		}
		else
		{
			printf("  [SKIP] Cannot read combined training labels (file may not exist)\n");
		}
	}
	else
	{
		printf("  [SKIP] Cannot read combined training images (file may not exist)\n");
	}

	char combinedTestImagesPath[MAXPATHNAMELENGTH];
	strcpy(combinedTestImagesPath, AUGDATAPATH);
	strcat(combinedTestImagesPath, "//combined_test_images");

	char combinedTestLabelsPath[MAXPATHNAMELENGTH];
	strcpy(combinedTestLabelsPath, AUGDATAPATH);
	strcat(combinedTestLabelsPath, "//combined_test_labels");

	int combinedTestNum, combinedTestRows, combinedTestCols;
	if (ReadSpecialImages(combinedTestImagesPath, SpecialImages, combinedTestNum, combinedTestRows, combinedTestCols, AUG_MAGIC_COMBINED_IMAGES))
	{
		int combinedTestLabelNum;
		if (ReadSpecialLabels(combinedTestLabelsPath, SpecialLabels, combinedTestLabelNum, AUG_MAGIC_COMBINED_LABELS))
		{
			printf("------- Combined Test Results -------\n");
			TestDataset(SpecialImages, SpecialLabels, combinedTestNum, "Combined Test");
		}
		else
		{
			printf("  [SKIP] Cannot read combined test labels (file may not exist)\n");
		}
	}
	else
	{
		printf("  [SKIP] Cannot read combined test images (file may not exist)\n");
	}

	return true;
}

bool Test::TestRecorded()
{
	printf("\n");
	printf("##################################################\n");
	printf("     Testing Hand-Recorded Test Set\n");
	printf("##################################################\n");

	char recordedImagesPath[MAXPATHNAMELENGTH];
	strcpy(recordedImagesPath, AUG_RECORDED_IMAGES_PATH);

	char recordedLabelsPath[MAXPATHNAMELENGTH];
	strcpy(recordedLabelsPath, AUG_RECORDED_LABELS_PATH);

	int recordedNum, recordedRows, recordedCols;
	if (!ReadSpecialImages(recordedImagesPath, SpecialImages, recordedNum, recordedRows, recordedCols, AUG_MAGIC_RECORDED_IMAGES))
	{
		printf("  [SKIP] Cannot read recorded images from %s\n", recordedImagesPath);
		printf("  (Record a test set first using record mode.)\n");
		return false;
	}

	int recordedLabelNum;
	if (!ReadSpecialLabels(recordedLabelsPath, SpecialLabels, recordedLabelNum, AUG_MAGIC_RECORDED_LABELS))
	{
		printf("  [SKIP] Cannot read recorded labels from %s\n", recordedLabelsPath);
		return false;
	}

	printf("------- Recorded Test Set Results -------\n");
	printf("Total recorded images: %d\n", recordedNum);

	// Per-label distribution
	int labelCounts[10] = { 0 };
	for (int i = 0; i < recordedNum; i++)
	{
		int lbl = SpecialLabels[i];
		if (lbl >= 0 && lbl < 10) labelCounts[lbl]++;
	}
	printf("Label distribution:\n");
	for (int d = 0; d < 10; d++)
	{
		printf("  digit %d: %d images\n", d, labelCounts[d]);
	}

	TestDataset(SpecialImages, SpecialLabels, recordedNum, "Hand-Recorded Test Set");

	return true;
}

void Test::TestDataset(const std::vector<std::vector<float>>& images, const std::vector<int>& labels, int numImages, const char* datasetName)
{
	std::vector<int> resultCount(10, 0);

	int predictCount = 0;
	int correctCount = 0;
	std::vector<int> digitCount(10);
	std::vector<int> digitCorrectCount(10);
	for (int i = 0; i < numImages; i++)
	{
		int predict = cnn.predict(images[i].data());
		if (predict == -1) continue;
		predictCount++;
		digitCount[labels[i]]++;
		if (predict == labels[i])
		{
			correctCount++;
			digitCorrectCount[labels[i]]++;
		}
		resultCount[predict]++;
	}

	float accuracy = predictCount > 0 ? (float)correctCount / predictCount * 100 : 0.0f;
	printf("Dataset: %s\n", datasetName);
	printf("Accuracy: %.4f%% (%d/%d)\n", accuracy, correctCount, predictCount);
	printf("Predict distribution:\n");
	for (int i = 0; i < 10; i++)
	{
		printf(
			"  digit %d: %d (%.2f%%),  accuracy:%.2f%% (%d/%d)\n", 
			i, 
			resultCount[i],
			predictCount > 0 ? 100.0f * resultCount[i] / predictCount : 0.0f,
			100.0f * digitCorrectCount[i] / digitCount[i],
			digitCorrectCount[i],
			digitCount[i]
		);
	}
	printf("=================================================\n");
}

bool Test::ReadMNISTImages(const char* filepath, std::vector<std::vector<float>>& images, int& num_images, int& rows, int cols)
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

	if (magic != MNIST_IMAGES_MAGIC) return false;
	num_images = n;
	rows = r;
	cols = c;

	uint32 image_size = r * c;
	images.resize(n, std::vector<float>(image_size));
	std::vector<uint8> buffer(image_size);
	for (int i = 0; i < num_images; i++)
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

bool Test::ReadMNISTLabels(const char* filepath, std::vector<int>& labels, int& num_labels)
{
	std::fstream file(filepath, std::ios::in | std::ios::binary);
	if (!file.is_open()) return false;

	uint32 magic = 0;
	uint32 n = 0;

	file.read(reinterpret_cast<char*>(&magic), 4);
	file.read(reinterpret_cast<char*>(&n), 4);

	magic = SWAP32(magic);
	n = SWAP32(n);

	if (magic != MNIST_LABELS_MAGIC) return false;
	num_labels = n;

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

bool Test::ReadSpecialImages(const char* filepath, std::vector<std::vector<float>>& images,
	int& num_images, int& rows, int& cols, unsigned int expectedMagic)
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

	if (magic != expectedMagic)
	{
		printf("Magic mismatch: expected %u, got %u\n", expectedMagic, magic);
		return false;
	}

	num_images = n;
	rows = r;
	cols = c;

	uint32 image_size = r * c;
	images.resize(n, std::vector<float>(image_size));
	std::vector<uint8> buffer(image_size);
	for (int i = 0; i < num_images; i++)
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

bool Test::ReadSpecialLabels(const char* filepath, std::vector<int>& labels,
	int& num_labels, unsigned int expectedMagic)
{
	std::fstream file(filepath, std::ios::in | std::ios::binary);
	if (!file.is_open()) return false;

	uint32 magic = 0;
	uint32 n = 0;

	file.read(reinterpret_cast<char*>(&magic), 4);
	file.read(reinterpret_cast<char*>(&n), 4);

	magic = SWAP32(magic);
	n = SWAP32(n);

	if (magic != expectedMagic)
	{
		printf("Magic mismatch: expected %u, got %u\n", expectedMagic, magic);
		return false;
	}

	num_labels = n;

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
