// ./include
#include "define.h"
#include "type.h"

// ./include/cnn
#include "CNN.h"
#include "Test.h"
#include "DataSetAdjuster.h"

// ./include/gui
#include "Win32Window.h"

// ./include/utils
#include "utils.h"

#include <vector>
#include <cstdio>
#include <iostream>
#include <cmath>

int main()
{
	HINSTANCE hInstance = GetModuleHandle(NULL);

	if (!hInstance)
	{
		return -1;
	}

	// ==================================================
	// Phase 0: Mode Selection
	// ==================================================
	int windowMode = 0;
	std::cout << "=================================================" << std::endl;
	std::cout << "      Handwritten Digit Recognition" << std::endl;
	std::cout << "=================================================" << std::endl;
	std::cout << "Select mode:" << std::endl;
	std::cout << "  (0) Skip : do not show any windows" << std::endl;
	std::cout << "  (1) Recognize : draw digits and get predictions" << std::endl;
	std::cout << "  (2) Record : draw digits and save as test set" << std::endl;
	std::cout << "Enter choice (0/1/2): ";
	std::cin >> windowMode;

	if (windowMode != 0 && windowMode != 1 && windowMode != 2)
	{
		printf("Invalid choice. Exiting.\n");
		return -1;
	}

	// ==================================================
	// Phase 1: GUI Window
	// ==================================================
	printf("\nStarting GUI window...\n");
	if (windowMode == 1)
	{
		printf("(Draw a digit and click 'Recognise' to test,\n");
		printf(" or close the window to proceed to testing.)\n\n");
	}
	else
	{
		printf("(Draw a digit and click 'Confirm' to record label,\n");
		printf(" or close the window to view summary and save.)\n\n");
	}

	Win32Window app(hInstance, windowMode);
	app.run();

	printf("\nGUI window closed.\n\n");

	// ==================================================
	// Phase 2: Model Testing
	// ==================================================
	int testMode = 0;
	std::cout << "=================================================" << std::endl;
	std::cout << "      Model Testing" << std::endl;
	std::cout << "=================================================" << std::endl;
	std::cout << "Select test type:" << std::endl;
	std::cout << "  (0) Skip testing" << std::endl;
	std::cout << "  (1) MNIST original dataset only" << std::endl;
	std::cout << "  (2) All datasets (MNIST + augmented)" << std::endl;
	std::cout << "  (3) Recorded test set only" << std::endl;
	std::cout << "Enter choice (0/1/2/3): ";
	std::cin >> testMode;

	if (testMode >= 1 && testMode <= 3)
	{
		printf("\nReady to run tests.\n");
		Test test;
		if (!test.test(testMode))
		{
			printf("Fail to complete tests.\n");
		}
	}
	else
	{
		printf("Testing skipped.\n");
	}

	// ==================================================
	// Phase 3: Dataset Adjustment
	// ==================================================
	char adjustChoice;
	std::cout << "\n=================================================" << std::endl;
	std::cout << "      Dataset Adjustment" << std::endl;
	std::cout << "=================================================" << std::endl;
	std::cout << "Run dataset adjustment to generate augmented datasets?" << std::endl;
	std::cout << "(This will create augmented images from MNIST data.)" << std::endl;
	std::cout << "Enter choice (y/n): ";
	std::cin >> adjustChoice;

	if (adjustChoice == 'y' || adjustChoice == 'Y')
	{
		DataSetAdjuster adjuster;
		if (!adjuster.adjust())
		{
			printf("Dataset adjustment failed.\n");
		}
	}
	else
	{
		printf("Dataset adjustment skipped.\n");
	}

	printf("\n=================================================\n");
	printf("      Program finished.\n");
	printf("=================================================\n");

	return 0;
}
