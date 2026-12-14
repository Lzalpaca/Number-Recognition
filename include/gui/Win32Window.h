#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <windows.h>
#include <vector>

#ifndef _WIN32WINDOW_H
#define _WIN32WINDOW_H

class Win32Window {
public:
	Win32Window(HINSTANCE hinstance, int runmode);
	~Win32Window();

	void run();

	static void ClearRecordedData();
	static void GetRecordedData(std::vector<std::vector<float>>& outImages, std::vector<int>& outLabels);

	static LRESULT CALLBACK MainWindowProc(HWND hwnd, UINT uMsg, WPARAM wParam, LPARAM lParam);
	static LRESULT CALLBACK DrawingAreaProc(HWND hwnd, UINT uMsg, WPARAM wParam, LPARAM lParam);
	static LRESULT CALLBACK LabelPopupProc(HWND hwnd, UINT uMsg, WPARAM wParam, LPARAM lParam);

private:
	static const char lpszMainWindowClass[];
	static const char lpszDrawingAreaClass[];
	static const char lpszLabelPopupClass[];
	HINSTANCE hInstance;
	HWND      hMainWindow;
	HWND      hDrawingArea;
	HWND      hClearButton;
	HWND      hRecogniseButton;   
	HWND      hConfirmButton;     
	HWND      hLabelPopup;        
	HWND      hLabelEdit;         
	int       runMode;            

	static std::vector<std::vector<float>> sRecordedImages;
	static std::vector<int> sRecordedLabels;

	static void ClearDrawing(HWND hDrawingArea);
	static void RecogniseDrawing(HWND hDrawingArea);
	static void MouseDraw(HWND hDrawingArea, int x, int y);
	static void GetDrawingImageData(HWND hDrawingArea, float* outData);
	static void ConfirmRecording(HWND hDrawingArea, HWND hParent);
};

struct Position
{
	int x;
	int y;
	bool valid;
	Position(int x, int y) : x(x), y(y), valid(false) {}
};

struct DrawingAreaData
{
	HBITMAP hBitmap;
	Position* pPrevPosition;
	inline DrawingAreaData() {}
};

struct LabelPopupData
{
	HWND hDrawingArea;
	HWND hParent;
	HWND hEdit;
};

#endif
