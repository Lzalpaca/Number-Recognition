#pragma once

#include <memory>

#ifndef _TYPE_H
#define _TYPE_H

typedef unsigned char  uint8;
typedef	unsigned short uint16;
typedef unsigned int   uint32;
typedef unsigned long  uint64;

typedef char  int8;
typedef short int16;
typedef int   int32;
typedef long  int64;

template<typename T>
using up = typename std::unique_ptr<T>;

template<typename T>
using sp = typename std::shared_ptr<T>;

template<typename T>
using wp = typename std::weak_ptr<T>;

#endif 
