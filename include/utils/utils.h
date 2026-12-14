#pragma once

#include "define.h"
#include "type.h"

#ifndef _UTILS_H
#define _UTILS_H

#define SWAP16(x) ( (uint16) ( \
	(((uint16)(x) & 0x00ff) >> 8) | \
	(((uint16)(x) & 0xff00) << 8) ))

#define SWAP32(x) ( (uint32) ( \
	(((uint32)(x) & 0x000000ff) << 24) | \
	(((uint32)(x) & 0x0000ff00) << 8)  | \
	(((uint32)(x) & 0x00ff0000) >> 8)  | \
	(((uint32)(x) & 0xff000000) >> 24) ))

#define UINT32_PIXEL_RED_VALID   0x00ff0000
#define UINT32_PIXEL_GREEN_VALID 0x0000ff00
#define UINT32_PIXEL_BLUE_VALID  0x000000ff

#define UINT32_PIXEL_GET_RED_VALUE(ui)   (ui & UINT32_PIXEL_RED_VALID) >> 16
#define UINT32_PIXEL_GET_GREEN_VALUE(ui) (ui & UINT32_PIXEL_GREEN_VALID) >> 8
#define UINT32_PIXEL_GET_BLUE_VALUE(ui)  (ui & UINT32_PIXEL_BLUE_VALID) 


class utils
{
public:
	static int intmin(int a, int b);
	static int intmax(int a, int b);
};

#endif