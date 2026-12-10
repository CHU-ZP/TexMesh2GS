#pragma once
#ifdef _WIN32
#define M2G_API extern "C" __declspec(dllexport)
#else
#define M2G_API extern "C"
#endif
