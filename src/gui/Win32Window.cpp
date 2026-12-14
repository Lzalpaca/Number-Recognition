// ./include
#include "define.h"
#include "type.h"

// ./include/cnn
#include "CNN.h"
#include "DataSetAdjuster.h"

// ./include/gui
#include "DrawingAreaData.h"
#include "Win32Window.h"

// ./include/utils
#include "utils.h"

#include <cstdio>
#include <iostream>

#include <windows.h>

std::vector<std::vector<float>> Win32Window::sRecordedImages;
std::vector<int> Win32Window::sRecordedLabels;

const char Win32Window::lpszMainWindowClass[] = "MainWindowClass";
const char Win32Window::lpszDrawingAreaClass[] = "DrawingAreaClass";
const char Win32Window::lpszLabelPopupClass[] = "LabelPopupClass";

Win32Window::Win32Window(HINSTANCE hinstance, int runmode): hInstance(hinstance), runMode(runmode) {}

Win32Window::~Win32Window() {}

void Win32Window::ClearRecordedData()
{
	sRecordedImages.clear();
	sRecordedLabels.clear();
}

void Win32Window::GetRecordedData(std::vector<std::vector<float>>& outImages, std::vector<int>& outLabels)
{
	outImages = sRecordedImages;
	outLabels = sRecordedLabels;
}

void Win32Window::run()
{
	if (runMode == 0) return;
	
	WNDCLASS wcMainWindow = {};

	wcMainWindow.style = CS_HREDRAW | CS_VREDRAW;
	wcMainWindow.lpfnWndProc = Win32Window::MainWindowProc;
	wcMainWindow.cbClsExtra = 0;
	wcMainWindow.hInstance = hInstance;
	wcMainWindow.hIcon = LoadIcon(nullptr, IDI_APPLICATION);
	wcMainWindow.hCursor = LoadCursor(nullptr, IDC_ARROW);
	wcMainWindow.hbrBackground = (HBRUSH)GetStockObject(WHITE_BRUSH);
	wcMainWindow.lpszClassName = Win32Window::lpszMainWindowClass;

	RegisterClass(&wcMainWindow);

	WNDCLASS wcDrawingArea = {};

	wcDrawingArea.style = CS_HREDRAW | CS_VREDRAW;
	wcDrawingArea.lpfnWndProc = Win32Window::DrawingAreaProc;
	wcDrawingArea.cbClsExtra = 0;
	wcDrawingArea.hInstance = hInstance;
	wcDrawingArea.hCursor = LoadCursor(nullptr, IDC_CROSS);
	wcDrawingArea.hbrBackground = (HBRUSH)GetStockObject(GRAY_BRUSH);
	wcDrawingArea.lpszClassName = Win32Window::lpszDrawingAreaClass;

	RegisterClass(&wcDrawingArea);

	WNDCLASS wcLabelPopup = {};

	wcLabelPopup.style = CS_HREDRAW | CS_VREDRAW;
	wcLabelPopup.lpfnWndProc = Win32Window::LabelPopupProc;
	wcLabelPopup.cbClsExtra = 0;
	wcLabelPopup.hInstance = hInstance;
	wcLabelPopup.hCursor = LoadCursor(nullptr, IDC_ARROW);
	wcLabelPopup.hbrBackground = (HBRUSH)GetStockObject(WHITE_BRUSH);
	wcLabelPopup.lpszClassName = Win32Window::lpszLabelPopupClass;

	RegisterClass(&wcLabelPopup);

	if (runMode == 2)
	{
		ClearRecordedData();
	}

	const char* windowTitle = (runMode == 2) ? "Record Test Set" : "Main Window";

	hMainWindow = CreateWindowEx(
		0,
		Win32Window::lpszMainWindowClass,
		windowTitle,
		WS_OVERLAPPEDWINDOW,
		CW_USEDEFAULT,
		CW_USEDEFAULT,
		600,
		600,
		nullptr,
		nullptr,
		hInstance,
		this
	);

	if (hMainWindow == 0)
	{
		printf("fail to create main window.\n");
		exit(0);
	}

	ShowWindow(hMainWindow, SW_SHOWNORMAL);

	MSG msg = { };
	while (GetMessage(&msg, NULL, 0, 0) > 0)
	{
		TranslateMessage(&msg);
		DispatchMessage(&msg);
	}

	if (runMode == 2)
	{
		int total = (int)sRecordedImages.size();
		int originalCount = 0;
		if (total > 0)
		{
			originalCount = (total + 9) / 10;
		}

		printf("\n=================================================\n");
		printf("      Recording Session Summary\n");
		printf("=================================================\n");
		printf("  Total images recorded: %d\n", total);
		printf("  (Approx %d original + %d augmented)\n", originalCount, total - originalCount);
		printf("\n  Per-label distribution:\n");

		if (total > 0)
		{
			int labelCounts[10] = { 0 };
			for (size_t i = 0; i < sRecordedLabels.size(); i++)
			{
				int lbl = sRecordedLabels[i];
				if (lbl >= 0 && lbl < 10) labelCounts[lbl]++;
			}
			for (int d = 0; d < 10; d++)
			{
				printf("    digit %d: %d (%.1f%%)\n", d, labelCounts[d],
					100.0f * labelCounts[d] / (float)total);
			}
		}
		else
		{
			printf("    (no images recorded)\n");
		}

		printf("=================================================\n");

		char saveChoice;
		std::cout << "\nSave recorded test set to file? (y/n): ";
		std::cin >> saveChoice;

		if ((saveChoice == 'y' || saveChoice == 'Y') && !sRecordedImages.empty())
		{
			if (DataSetAdjuster::WriteRecordedDataset(
				sRecordedImages, 
				sRecordedLabels,
				CNN_IMAGE_WIDTH, 
				CNN_IMAGE_HEIGHT,
				AUG_RECORDED_IMAGES_PATH,
				AUG_RECORDED_LABELS_PATH,
				AUG_MAGIC_RECORDED_IMAGES,
				AUG_MAGIC_RECORDED_LABELS
			))
			{
				printf("Recorded test set saved to %s and %s\n",
					AUG_RECORDED_IMAGES_PATH, AUG_RECORDED_LABELS_PATH);
			}
			else
			{
				printf("FAIL: Could not save recorded test set.\n");
			}
		}
		else
		{
			printf("Recorded data not saved.\n");
		}
	}
}

LRESULT CALLBACK Win32Window::MainWindowProc(HWND hwnd, UINT uMsg, WPARAM wParam, LPARAM lParam)
{
	Win32Window* pThis = reinterpret_cast<Win32Window*>(GetWindowLongPtr(hwnd, GWLP_USERDATA));

	if (uMsg == WM_NCCREATE)
	{
		CREATESTRUCT* pCreate = reinterpret_cast<CREATESTRUCT*>(lParam);
		pThis = reinterpret_cast<Win32Window*>(pCreate->lpCreateParams);
		SetWindowLongPtr(hwnd, GWLP_USERDATA, (LONG_PTR)pThis);

		if (pThis)
		{
			pThis->hMainWindow = hwnd;
		}
	}

	if (!pThis)
	{
		return DefWindowProc(hwnd, uMsg, wParam, lParam);
	}

	switch (uMsg)
	{
		case WM_CLOSE:
		{
			if (MessageBox(hwnd, "Quit or not?", "App", MB_OKCANCEL) == IDOK)
			{
				DestroyWindow(hwnd);
			}

			return 0;
		}

		case WM_DESTROY:
		{
			PostQuitMessage(0);
			return 0;
		}

		case WM_CREATE:
		{
			RECT rect;
			GetClientRect(hwnd, &rect);

			int MainWindowWidth = rect.right - rect.left;
			int MainWindowHeight = rect.bottom - rect.top;

			int DrawingAreaWidth = MainWindowWidth / 3;
			int DrawingAreaHeight = MainWindowHeight / 3;

			pThis->hDrawingArea = CreateWindow(
				pThis->lpszDrawingAreaClass,
				"Drawing Area",
				WS_CHILD | WS_VISIBLE,
				rect.left + MainWindowWidth / 12,
				rect.top + MainWindowHeight / 3,
				DrawingAreaWidth,
				DrawingAreaHeight,
				hwnd,
				nullptr,
				pThis->hInstance,
				nullptr
			);

			if (pThis->hDrawingArea == 0)
			{
				printf("fail to create drawing area.\n");
			}

			SetWindowPos(
				pThis->hDrawingArea,
				nullptr,
				rect.left + MainWindowWidth / 12,
				rect.top + MainWindowHeight / 3,
				DrawingAreaWidth,
				DrawingAreaHeight,
				SWP_NOZORDER
			);

			pThis->hClearButton = CreateWindow(
				"Button",
				"Clear",
				WS_CHILD | WS_VISIBLE | BS_PUSHBUTTON,
				rect.left + MainWindowWidth / 5 * 3,
				rect.top + MainWindowHeight / 4,
				100,
				30,
				hwnd,
				(HMENU)1,
				pThis->hInstance,
				nullptr
			);

			if (pThis->runMode == 2)
			{
				pThis->hConfirmButton = CreateWindow(
					"Button",
					"Confirm",
					WS_CHILD | WS_VISIBLE | BS_PUSHBUTTON,
					rect.left + MainWindowWidth / 5 * 3,
					rect.top + MainWindowHeight / 2,
					100,
					30,
					hwnd,
					(HMENU)3,
					pThis->hInstance,
					nullptr
				);
			}
			else
			{
				pThis->hRecogniseButton = CreateWindow(
					"Button",
					"Recognise",
					WS_CHILD | WS_VISIBLE | BS_PUSHBUTTON,
					rect.left + MainWindowWidth / 5 * 3,
					rect.top + MainWindowHeight / 2,
					100,
					30,
					hwnd,
					(HMENU)2,
					pThis->hInstance,
					nullptr
				);
			}

			return 0;
		}

		case WM_GETMINMAXINFO:
		{
			MINMAXINFO* pMinMax = reinterpret_cast<MINMAXINFO*>(lParam);
			pMinMax->ptMinTrackSize.x = 400;
			pMinMax->ptMinTrackSize.y = 300;
			return 0;
		}

		case WM_SIZE:
		{
			if (!pThis->hDrawingArea) break;

			RECT rect;
			GetClientRect(hwnd, &rect);

			int MainWindowWidth = rect.right - rect.left;
			int MainWindowHeight = rect.bottom - rect.top;

			int DrawingAreaWidth = MainWindowWidth / 3;
			int DrawingAreaHeight = MainWindowHeight / 3;

			SetWindowPos(
				pThis->hDrawingArea,
				nullptr,
				rect.left + MainWindowWidth / 12,
				rect.top + MainWindowHeight / 3,
				DrawingAreaWidth,
				DrawingAreaHeight,
				SWP_NOZORDER
			);

			SetWindowPos(
				pThis->hClearButton,
				nullptr,
				rect.left + MainWindowWidth / 5 * 3,
				rect.top + MainWindowHeight / 4,
				100,
				30,
				SWP_NOZORDER
			);

			if (pThis->runMode == 2 && pThis->hConfirmButton)
			{
				SetWindowPos(
					pThis->hConfirmButton,
					nullptr,
					rect.left + MainWindowWidth / 5 * 3,
					rect.top + MainWindowHeight / 2,
					100,
					30,
					SWP_NOZORDER
				);
			}
			else if (pThis->hRecogniseButton)
			{
				SetWindowPos(
					pThis->hRecogniseButton,
					nullptr,
					rect.left + MainWindowWidth / 5 * 3,
					rect.top + MainWindowHeight / 2,
					100,
					30,
					SWP_NOZORDER
				);
			}

			break;
		}

		case WM_PAINT:
		{
			PAINTSTRUCT ps;
			HDC hdc = BeginPaint(hwnd, &ps);

			FillRect(hdc, &ps.rcPaint, (HBRUSH)GetStockObject(WHITE_BRUSH));

			EndPaint(hwnd, &ps);
		}

		case WM_COMMAND:
		{
			int wmID = LOWORD(wParam);

			switch (wmID)
			{
				case 1:
				{
					ClearDrawing(pThis->hDrawingArea);
					break;
				}
				case 2:
				{
					if (pThis->runMode == 1)
					{
						RecogniseDrawing(pThis->hDrawingArea);
					}
					break;
				}
				case 3:
				{
					if (pThis->runMode == 2)
					{
						ConfirmRecording(pThis->hDrawingArea, hwnd);
					}
					break;
				}
				default:
					break;
			}
		}

		return 0;

	}
	return DefWindowProc(hwnd, uMsg, wParam, lParam);
}

LRESULT CALLBACK Win32Window::DrawingAreaProc(HWND hwnd, UINT uMsg, WPARAM wParam, LPARAM lParam)
{
	switch (uMsg)
	{
		case WM_SETCURSOR:
		{
			SetCursor(LoadCursor(nullptr, IDC_CROSS));
			return true;
		}

		case WM_ERASEBKGND:
		{
			return 1;
		}

		case WM_CREATE:
		{
			DrawingAreaData* pDrawingAreaData = new DrawingAreaData();
			Position* pPrevPosition = new Position(0, 0);
			pDrawingAreaData->pPrevPosition = pPrevPosition;
			SetWindowLongPtr(hwnd, GWLP_USERDATA, (LONG_PTR)pDrawingAreaData);
			return 0;
		}

		case WM_DESTROY:
		{
			DrawingAreaData* pDrawingAreaData = (DrawingAreaData*)GetWindowLongPtr(hwnd, GWLP_USERDATA);
			delete pDrawingAreaData->pPrevPosition;
			delete pDrawingAreaData;
			return 0;
		}

		case WM_LBUTTONDOWN:
		{
			SetCapture(hwnd);

			DrawingAreaData* pDrawingAreaData = (DrawingAreaData*)GetWindowLongPtr(hwnd, GWLP_USERDATA);
			if (pDrawingAreaData && pDrawingAreaData->pPrevPosition)
			{
				pDrawingAreaData->pPrevPosition->x = LOWORD(lParam);
				pDrawingAreaData->pPrevPosition->y = HIWORD(lParam);
				pDrawingAreaData->pPrevPosition->valid = true;
				SetWindowLongPtr(hwnd, GWLP_USERDATA, (LONG_PTR)pDrawingAreaData);
			}

			Win32Window::MouseDraw(hwnd, LOWORD(lParam), HIWORD(lParam));
			return 0;
		}

		case WM_MOUSEMOVE:
		{
			int x = LOWORD(lParam);
			int y = HIWORD(lParam);

			RECT rect;
			GetClientRect(hwnd, &rect);
			DrawingAreaData* pDrawingAreaData = (DrawingAreaData*)GetWindowLongPtr(hwnd, GWLP_USERDATA);
			if (pDrawingAreaData && pDrawingAreaData->pPrevPosition)
			{
				if (x < 0 || x > rect.right || y > rect.bottom)
				{
					pDrawingAreaData->pPrevPosition->valid = false;
					SetWindowLongPtr(hwnd, GWLP_USERDATA, (LONG_PTR)pDrawingAreaData);
					return 0;
				}
			}

			if (GetCapture() == hwnd)
			{
				Win32Window::MouseDraw(hwnd, x, y);
			}
			return 0;
		}

		case WM_LBUTTONUP:
		{
			ReleaseCapture();

			DrawingAreaData* pDrawingAreaData = (DrawingAreaData*)GetWindowLongPtr(hwnd, GWLP_USERDATA);
			if (pDrawingAreaData && pDrawingAreaData->pPrevPosition)
			{
				pDrawingAreaData->pPrevPosition->valid = false;
			}

			return 0;
		}

		case WM_PAINT:
		{
			PAINTSTRUCT ps;
			HDC hdc = BeginPaint(hwnd, &ps);

			HBITMAP hBitmap = ((DrawingAreaData*)GetWindowLongPtr(hwnd, GWLP_USERDATA))->hBitmap;
			if (hBitmap)
			{
				HDC hdcMem = CreateCompatibleDC(nullptr);
				SelectObject(hdcMem, hBitmap);

				BITMAP bm;
				GetObject(hBitmap, sizeof(BITMAP), &bm);
				BitBlt(hdc, 0, 0, bm.bmWidth, bm.bmHeight, hdcMem, 0, 0, SRCCOPY);
				DeleteDC(hdcMem);
			}

			EndPaint(hwnd, &ps);
			return 0;
		}

		case WM_SIZE:
		{
			RECT rect;
			GetClientRect(hwnd, &rect);

			HDC hdc = GetDC(hwnd);

			DrawingAreaData* pDrawingAreaData = (DrawingAreaData*)GetWindowLongPtr(hwnd, GWLP_USERDATA);
			if (!pDrawingAreaData) return 0;
			HBITMAP hBitmap = pDrawingAreaData->hBitmap;
			if (hBitmap) DeleteObject(hBitmap);
			hBitmap = CreateCompatibleBitmap(hdc, rect.right - rect.left, rect.bottom - rect.top);

			ReleaseDC(hwnd, hdc);
			pDrawingAreaData->hBitmap = hBitmap;
			SetWindowLongPtr(hwnd, GWLP_USERDATA, (LONG_PTR)pDrawingAreaData);

			HDC hdcMem = CreateCompatibleDC(nullptr);
			SelectObject(hdcMem, hBitmap);

			RECT fillRect = { 0, 0, rect.right - rect.left, rect.bottom - rect.top };
			HBRUSH BlackBrush = CreateSolidBrush(RGB(0, 0, 0));
			FillRect(hdcMem, &fillRect, BlackBrush);

			DeleteObject(BlackBrush);
			DeleteDC(hdcMem);

			InvalidateRect(hwnd, nullptr, true);

			break;
		}

		default:
			return DefWindowProc(hwnd, uMsg, wParam, lParam);
	}
	return 0;
}

LRESULT CALLBACK Win32Window::LabelPopupProc(HWND hwnd, UINT uMsg, WPARAM wParam, LPARAM lParam)
{
	LabelPopupData* pData = reinterpret_cast<LabelPopupData*>(GetWindowLongPtr(hwnd, GWLP_USERDATA));

	if (uMsg == WM_NCCREATE)
	{
		CREATESTRUCT* pCreate = reinterpret_cast<CREATESTRUCT*>(lParam);
		pData = reinterpret_cast<LabelPopupData*>(pCreate->lpCreateParams);
		SetWindowLongPtr(hwnd, GWLP_USERDATA, (LONG_PTR)pData);
		return DefWindowProc(hwnd, uMsg, wParam, lParam);
	}

	if (!pData)
	{
		return DefWindowProc(hwnd, uMsg, wParam, lParam);
	}

	switch (uMsg)
	{
		case WM_CREATE:
		{
			CreateWindow(
				"Static",
				"Enter digit label (0-9):",
				WS_CHILD | WS_VISIBLE,
				15, 
				15, 
				200, 
				20,
				hwnd, 
				nullptr, 
				nullptr, 
				nullptr
			);

			HWND hEdit = CreateWindow(
				"Edit",
				"",
				WS_CHILD | WS_VISIBLE | WS_BORDER | ES_NUMBER,
				15, 
				45, 
				200, 
				25,
				hwnd, 
				(HMENU)100, 
				nullptr, 
				nullptr
			);

			LabelPopupData* pDataCreate = reinterpret_cast<LabelPopupData*>(GetWindowLongPtr(hwnd, GWLP_USERDATA));
			if (pDataCreate) pDataCreate->hEdit = hEdit;

			SetFocus(hEdit);

			CreateWindow(
				"Button",
				"OK",
				WS_CHILD | WS_VISIBLE | BS_PUSHBUTTON,
				70, 
				85, 
				80, 
				28,
				hwnd, 
				(HMENU)1, 
				nullptr, 
				nullptr
			);

			return 0;
		}

		case WM_CLOSE:
		{
			EnableWindow(pData->hParent, TRUE);
			SetForegroundWindow(pData->hParent);
			DestroyWindow(hwnd);
			return 0;
		}

		case WM_DESTROY:
		{
			delete pData;
			return 0;
		}

		case WM_COMMAND:
		{
			if (LOWORD(wParam) == 1)  
			{
				HWND hEdit = pData->hEdit;
				if (!hEdit) return 0;

				char buf[16] = { 0 };
				GetWindowText(hEdit, buf, sizeof(buf));

				if (buf[0] >= '0' && buf[0] <= '9' && buf[1] == '\0')
				{
					int label = buf[0] - '0';

					float imageData[CNN_IMAGE_WIDTH * CNN_IMAGE_HEIGHT];
					Win32Window::GetDrawingImageData(pData->hDrawingArea, imageData);

					std::vector<float> imgVec(imageData, imageData + CNN_IMAGE_WIDTH * CNN_IMAGE_HEIGHT);
					sRecordedImages.push_back(imgVec);
					sRecordedLabels.push_back(label);

					DataSetAdjuster augmenter;
					for (int t = 0; t < 9; t++)
					{
						int augType = rand() % AUG_TYPE_COUNT;
						void (DataSetAdjuster::*augFunc)(const float*, float*, int, int) = augmenter.ApplyTransformation(augType);

						if (augFunc)
						{
							std::vector<float> augImg(CNN_IMAGE_WIDTH * CNN_IMAGE_HEIGHT);
							(augmenter.*augFunc)(imageData, augImg.data(), CNN_IMAGE_WIDTH, CNN_IMAGE_HEIGHT);
							sRecordedImages.push_back(augImg);
							sRecordedLabels.push_back(label);
						}
					}

					int total = (int)sRecordedImages.size();
					printf("Recorded digit %d (total: %d images)\n", label, total);

					EnableWindow(pData->hParent, TRUE);
					SetForegroundWindow(pData->hParent);
					DestroyWindow(hwnd);

					ClearDrawing(pData->hDrawingArea);
				}
				else
				{
					// Invalid input
					MessageBox(hwnd, "Invalid input! Please enter a single digit (0-9).", "Input Error", MB_OK | MB_ICONWARNING);
					SetWindowText(hEdit, "");
					SetFocus(hEdit);
				}
			}
			return 0;
		}
	}
	return DefWindowProc(hwnd, uMsg, wParam, lParam);
}

void Win32Window::ClearDrawing(HWND hDrawingArea)
{
	RECT rect;
	GetClientRect(hDrawingArea, &rect);

	HDC hdc = GetDC(hDrawingArea);

	DrawingAreaData* pDrawingAreaData = (DrawingAreaData*)GetWindowLongPtr(hDrawingArea, GWLP_USERDATA);
	if (!pDrawingAreaData) return;
	HBITMAP hBitmap = pDrawingAreaData->hBitmap;
	if (hBitmap) DeleteObject(hBitmap);
	hBitmap = CreateCompatibleBitmap(hdc, rect.right - rect.left, rect.bottom - rect.top);

	ReleaseDC(hDrawingArea, hdc);
	pDrawingAreaData->hBitmap = hBitmap;
	SetWindowLongPtr(hDrawingArea, GWLP_USERDATA, (LONG_PTR)pDrawingAreaData);

	HDC hdcMem = CreateCompatibleDC(nullptr);
	SelectObject(hdcMem, hBitmap);

	RECT fillRect = { 0, 0, rect.right - rect.left, rect.bottom - rect.top };
	HBRUSH BlackBrush = CreateSolidBrush(RGB(0, 0, 0));
	FillRect(hdcMem, &fillRect, BlackBrush);

	DeleteObject(BlackBrush);
	DeleteDC(hdcMem);

	InvalidateRect(hDrawingArea, nullptr, true);
}

void Win32Window::RecogniseDrawing(HWND hDrawingArea)
{
	float imageData[CNN_IMAGE_WIDTH * CNN_IMAGE_HEIGHT];
	Win32Window::GetDrawingImageData(hDrawingArea, imageData);

	int num = -1;
	CNN cnn;
	char filepath[] = PROJECT_ROOT "bin//model.bin";
	if (cnn.LoadWeights(filepath)) num = cnn.predict(imageData);

	char msg[64];
	sprintf(msg, "recognition result: %d", num);
	MessageBox(hDrawingArea, msg, "Recognition result", MB_OK);
}

void Win32Window::ConfirmRecording(HWND hDrawingArea, HWND hParent)
{
	LabelPopupData* pData = new LabelPopupData();
	pData->hDrawingArea = hDrawingArea;
	pData->hParent = hParent;

	EnableWindow(hParent, FALSE);

	HWND hPopup = CreateWindow(
		lpszLabelPopupClass,
		"Input Label",
		WS_POPUP | WS_CAPTION | WS_VISIBLE | WS_SYSMENU,
		CW_USEDEFAULT, 
		CW_USEDEFAULT,
		250, 
		160,
		hParent,
		nullptr,
		GetModuleHandle(NULL),
		pData
	); //std::vector<int> tmp(5); tmp.

	if (!hPopup)
	{
		delete pData;
		EnableWindow(hParent, TRUE);
	}
}

void Win32Window::MouseDraw(HWND hDrawingArea, int x, int y)
{
	DrawingAreaData* pDrawingAreaData = (DrawingAreaData*)GetWindowLongPtr(hDrawingArea, GWLP_USERDATA);
	if (!pDrawingAreaData) return;
	HBITMAP hBitmap = pDrawingAreaData->hBitmap;
	if (!hBitmap) return;

	Position* pPrevPosition = pDrawingAreaData->pPrevPosition;
	if (!pPrevPosition)
	{
		pPrevPosition = new Position(x, y);
		pPrevPosition->valid = true;
		pDrawingAreaData->pPrevPosition = pPrevPosition;
		SetWindowLongPtr(hDrawingArea, GWLP_USERDATA, (LONG_PTR)pDrawingAreaData);
		return;
	}

	if (!pPrevPosition->valid)
	{
		pPrevPosition->x = x;
		pPrevPosition->y = y;
		pPrevPosition->valid = true;
		return;
	}

	HDC hdc = GetDC(hDrawingArea);
	HDC hdcMem = CreateCompatibleDC(hdc);
	SelectObject(hdcMem, hBitmap);

	BITMAP bm;
	GetObject(hBitmap, sizeof(bm), &bm);
	int width = bm.bmWidth;
	int height = bm.bmHeight;
	int radius = utils::intmax(1, utils::intmin(width, height) / 45);

	LOGBRUSH logBrush = { BS_SOLID, RGB(255, 255, 255), 0 };
	HPEN hPen = ExtCreatePen(
		PS_SOLID | PS_GEOMETRIC | PS_ENDCAP_ROUND | PS_JOIN_ROUND,
		2 * radius,
		&logBrush,
		0,
		nullptr
	);

	SelectObject(hdcMem, hPen);
	MoveToEx(hdcMem, pPrevPosition->x, pPrevPosition->y, nullptr);
	LineTo(hdcMem, x, y);

	pPrevPosition->x = x;
	pPrevPosition->y = y;
	pPrevPosition->valid = true;
	pDrawingAreaData->pPrevPosition = pPrevPosition;
	SetWindowLongPtr(hDrawingArea, GWLP_USERDATA, (LONG_PTR)(pDrawingAreaData));

	DeleteObject(hPen);
	DeleteDC(hdcMem);
	ReleaseDC(hDrawingArea, hdc);

	InvalidateRect(hDrawingArea, nullptr, false);
}

void Win32Window::GetDrawingImageData(HWND hDrawingArea, float* outData)
{
	DrawingAreaData* pDrawingAreaData = (DrawingAreaData*)GetWindowLongPtr(hDrawingArea, GWLP_USERDATA);
	if (!pDrawingAreaData) return;
	HBITMAP hBitmap = pDrawingAreaData->hBitmap;
	if (!hBitmap) return;

	BITMAP bm;
	GetObject(hBitmap, sizeof(BITMAP), &bm);
	int srcWidth = bm.bmWidth;
	int srcHeight = bm.bmHeight;

	HDC hdc = GetDC(hDrawingArea);
	HDC hdcMem = CreateCompatibleDC(hdc);
	SelectObject(hdcMem, hBitmap);

	HDC hdcScaled = CreateCompatibleDC(hdc);
	HBITMAP hScaledBitmap = CreateCompatibleBitmap(hdc, CNN_IMAGE_WIDTH, CNN_IMAGE_HEIGHT);
	SelectObject(hdcScaled, hScaledBitmap);

	SetStretchBltMode(hdcScaled, HALFTONE);
	StretchBlt(
		hdcScaled,
		0,
		0,
		CNN_IMAGE_WIDTH,
		CNN_IMAGE_HEIGHT,
		hdcMem,
		0,
		0,
		srcWidth,
		srcHeight,
		SRCCOPY
	);

	BITMAPINFO bmi = { 0 };
	bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
	bmi.bmiHeader.biWidth = CNN_IMAGE_WIDTH;
	bmi.bmiHeader.biHeight = CNN_IMAGE_HEIGHT;
	bmi.bmiHeader.biPlanes = 1;
	bmi.bmiHeader.biBitCount = 32;
	bmi.bmiHeader.biCompression = BI_RGB;

	uint32* pixels = new uint32[CNN_IMAGE_WIDTH * CNN_IMAGE_HEIGHT];
	GetDIBits(
		hdcScaled,
		hScaledBitmap,
		0,
		CNN_IMAGE_HEIGHT,
		pixels,
		&bmi,
		DIB_RGB_COLORS
	);

	for (int i = 0; i < CNN_IMAGE_WIDTH * CNN_IMAGE_HEIGHT; i++)
	{
		uint32 pixel = pixels[i];
		int r = UINT32_PIXEL_GET_RED_VALUE(pixel);
		int g = UINT32_PIXEL_GET_GREEN_VALUE(pixel);
		int b = UINT32_PIXEL_GET_BLUE_VALUE(pixel);
		float gray = (0.299f * r + 0.587f * g + 0.114f * b) / 255.0f;
		outData[i] = gray;
	}

	delete[] pixels;
	DeleteObject(hScaledBitmap);
	DeleteDC(hdcScaled);
	DeleteDC(hdcMem);
	ReleaseDC(hDrawingArea, hdc);
}
