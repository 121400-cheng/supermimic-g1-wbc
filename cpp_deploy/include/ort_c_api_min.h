#pragma once

// Minimal ONNX Runtime C API prefix through ReleaseModelMetadata.
// If the full system <onnxruntime_c_api.h> is available in the include path, use it directly.
#if __has_include(<onnxruntime_c_api.h>)
#include <onnxruntime_c_api.h>
#else

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ORT_API_VERSION 17

typedef enum ONNXTensorElementDataType {
  ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED = 0,
  ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT = 1,
} ONNXTensorElementDataType;

typedef enum OrtLoggingLevel {
  ORT_LOGGING_LEVEL_VERBOSE = 0,
  ORT_LOGGING_LEVEL_INFO = 1,
  ORT_LOGGING_LEVEL_WARNING = 2,
  ORT_LOGGING_LEVEL_ERROR = 3,
  ORT_LOGGING_LEVEL_FATAL = 4,
} OrtLoggingLevel;

typedef enum OrtErrorCode {
  ORT_OK = 0,
} OrtErrorCode;

typedef enum GraphOptimizationLevel {
  ORT_DISABLE_ALL = 0,
  ORT_ENABLE_BASIC = 1,
  ORT_ENABLE_EXTENDED = 2,
  ORT_ENABLE_ALL = 99,
} GraphOptimizationLevel;

typedef enum OrtAllocatorType {
  OrtInvalidAllocator = -1,
  OrtDeviceAllocator = 0,
  OrtArenaAllocator = 1,
} OrtAllocatorType;

typedef enum OrtMemType {
  OrtMemTypeCPUInput = -2,
  OrtMemTypeCPUOutput = -1,
  OrtMemTypeCPU = OrtMemTypeCPUOutput,
  OrtMemTypeDefault = 0,
} OrtMemType;

typedef struct OrtEnv OrtEnv;
typedef struct OrtStatus OrtStatus;
typedef struct OrtMemoryInfo OrtMemoryInfo;
typedef struct OrtIoBinding OrtIoBinding;
typedef struct OrtSession OrtSession;
typedef struct OrtValue OrtValue;
typedef struct OrtRunOptions OrtRunOptions;
typedef struct OrtTypeInfo OrtTypeInfo;
typedef struct OrtTensorTypeAndShapeInfo OrtTensorTypeAndShapeInfo;
typedef struct OrtSessionOptions OrtSessionOptions;
typedef struct OrtCustomOpDomain OrtCustomOpDomain;
typedef struct OrtMapTypeInfo OrtMapTypeInfo;
typedef struct OrtSequenceTypeInfo OrtSequenceTypeInfo;
typedef struct OrtModelMetadata OrtModelMetadata;
typedef struct OrtThreadPoolParams OrtThreadPoolParams;
typedef struct OrtThreadingOptions OrtThreadingOptions;
typedef struct OrtArenaCfg OrtArenaCfg;
typedef struct OrtPrepackedWeightsContainer OrtPrepackedWeightsContainer;
typedef struct OrtTensorRTProviderOptionsV2 OrtTensorRTProviderOptionsV2;
typedef struct OrtCUDAProviderOptionsV2 OrtCUDAProviderOptionsV2;
typedef struct OrtCANNProviderOptions OrtCANNProviderOptions;
typedef struct OrtDnnlProviderOptions OrtDnnlProviderOptions;
typedef struct OrtOp OrtOp;
typedef struct OrtOpAttr OrtOpAttr;
typedef struct OrtLogger OrtLogger;
typedef struct OrtAllocator OrtAllocator;

typedef OrtStatus* OrtStatusPtr;
typedef void (*OrtLoggingFunction)(void* param, OrtLoggingLevel severity, const char* category,
                                   const char* logid, const char* code_location, const char* message);

// Slots 0..118 follow the OrtApi table in Microsoft ONNX Runtime v1.17.0.
// https://github.com/microsoft/onnxruntime/blob/v1.17.0/include/onnxruntime/core/session/onnxruntime_c_api.h
struct OrtApi {
  OrtStatus* (*CreateStatus)(OrtErrorCode code, const char* msg);                                         // 0
  OrtErrorCode (*GetErrorCode)(const OrtStatus* status);                                                  // 1
  const char* (*GetErrorMessage)(const OrtStatus* status);                                                // 2
  OrtStatusPtr (*CreateEnv)(OrtLoggingLevel log_severity_level, const char* logid, OrtEnv** out);         // 3
  OrtStatusPtr (*CreateEnvWithCustomLogger)(OrtLoggingFunction, void*, OrtLoggingLevel, const char*, OrtEnv**); // 4
  OrtStatusPtr (*EnableTelemetryEvents)(const OrtEnv* env);                                               // 5
  OrtStatusPtr (*DisableTelemetryEvents)(const OrtEnv* env);                                              // 6
  OrtStatusPtr (*CreateSession)(const OrtEnv* env, const char* model_path,
                                const OrtSessionOptions* options, OrtSession** out);                      // 7
  OrtStatusPtr (*CreateSessionFromArray)(const OrtEnv* env, const void* model_data,
                                         size_t model_data_length, const OrtSessionOptions* options,
                                         OrtSession** out);                                               // 8
  OrtStatusPtr (*Run)(OrtSession* session, const OrtRunOptions* run_options,
                      const char* const* input_names, const OrtValue* const* inputs, size_t input_len,
                      const char* const* output_names, size_t output_names_len, OrtValue** outputs);      // 9
  OrtStatusPtr (*CreateSessionOptions)(OrtSessionOptions** options);                                      // 10
  OrtStatusPtr (*SetOptimizedModelFilePath)(OrtSessionOptions* options, const char* path);                // 11
  OrtStatusPtr (*CloneSessionOptions)(const OrtSessionOptions* in_options, OrtSessionOptions** out);      // 12
  OrtStatusPtr (*SetSessionExecutionMode)(OrtSessionOptions* options, int execution_mode);                // 13
  OrtStatusPtr (*EnableProfiling)(OrtSessionOptions* options, const char* profile_file_prefix);           // 14
  OrtStatusPtr (*DisableProfiling)(OrtSessionOptions* options);                                           // 15
  OrtStatusPtr (*EnableMemPattern)(OrtSessionOptions* options);                                           // 16
  OrtStatusPtr (*DisableMemPattern)(OrtSessionOptions* options);                                          // 17
  OrtStatusPtr (*EnableCpuMemArena)(OrtSessionOptions* options);                                          // 18
  OrtStatusPtr (*DisableCpuMemArena)(OrtSessionOptions* options);                                         // 19
  OrtStatusPtr (*SetSessionLogId)(OrtSessionOptions* options, const char* logid);                         // 20
  OrtStatusPtr (*SetSessionLogVerbosityLevel)(OrtSessionOptions* options, int level);                     // 21
  OrtStatusPtr (*SetSessionLogSeverityLevel)(OrtSessionOptions* options, int level);                      // 22
  OrtStatusPtr (*SetSessionGraphOptimizationLevel)(OrtSessionOptions* options,
                                                   GraphOptimizationLevel level);                         // 23
  OrtStatusPtr (*SetIntraOpNumThreads)(OrtSessionOptions* options, int intra_op_num_threads);             // 24
  OrtStatusPtr (*SetInterOpNumThreads)(OrtSessionOptions* options, int inter_op_num_threads);             // 25
  OrtStatusPtr (*CreateCustomOpDomain)(const char* domain, OrtCustomOpDomain** out);                      // 26
  OrtStatusPtr (*CustomOpDomain_Add)(OrtCustomOpDomain* domain, const void* op);                          // 27
  OrtStatusPtr (*AddCustomOpDomain)(OrtSessionOptions* options, OrtCustomOpDomain* domain);               // 28
  OrtStatusPtr (*RegisterCustomOpsLibrary)(OrtSessionOptions* options, const char* path, void** handle);  // 29
  OrtStatusPtr (*SessionGetInputCount)(const OrtSession* session, size_t* out);                           // 30
  OrtStatusPtr (*SessionGetOutputCount)(const OrtSession* session, size_t* out);                          // 31
  OrtStatusPtr (*SessionGetOverridableInitializerCount)(const OrtSession* session, size_t* out);          // 32
  OrtStatusPtr (*SessionGetInputTypeInfo)(const OrtSession* session, size_t index, OrtTypeInfo** out);    // 33
  OrtStatusPtr (*SessionGetOutputTypeInfo)(const OrtSession* session, size_t index, OrtTypeInfo** out);   // 34
  OrtStatusPtr (*SessionGetOverridableInitializerTypeInfo)(const OrtSession*, size_t, OrtTypeInfo**);     // 35
  OrtStatusPtr (*SessionGetInputName)(const OrtSession* session, size_t index,
                                      OrtAllocator* allocator, char** value);                             // 36
  OrtStatusPtr (*SessionGetOutputName)(const OrtSession* session, size_t index,
                                       OrtAllocator* allocator, char** value);                            // 37
  OrtStatusPtr (*SessionGetOverridableInitializerName)(const OrtSession*, size_t, OrtAllocator*, char**); // 38
  OrtStatusPtr (*CreateRunOptions)(OrtRunOptions** out);                                                  // 39
  OrtStatusPtr (*RunOptionsSetRunLogVerbosityLevel)(OrtRunOptions* options, int value);                   // 40
  OrtStatusPtr (*RunOptionsSetRunLogSeverityLevel)(OrtRunOptions* options, int value);                    // 41
  OrtStatusPtr (*RunOptionsSetRunTag)(OrtRunOptions* options, const char* run_tag);                       // 42
  OrtStatusPtr (*RunOptionsGetRunLogVerbosityLevel)(const OrtRunOptions* options, int* out);              // 43
  OrtStatusPtr (*RunOptionsGetRunLogSeverityLevel)(const OrtRunOptions* options, int* out);               // 44
  OrtStatusPtr (*RunOptionsGetRunTag)(const OrtRunOptions* options, const char** out);                    // 45
  OrtStatusPtr (*RunOptionsSetTerminate)(OrtRunOptions* options);                                         // 46
  OrtStatusPtr (*RunOptionsUnsetTerminate)(OrtRunOptions* options);                                       // 47
  OrtStatusPtr (*CreateTensorAsOrtValue)(OrtAllocator* allocator, const int64_t* shape,
                                         size_t shape_len, ONNXTensorElementDataType type,
                                         OrtValue** out);                                                 // 48
  OrtStatusPtr (*CreateTensorWithDataAsOrtValue)(const OrtMemoryInfo* info, void* p_data,
                                                 size_t p_data_len, const int64_t* shape,
                                                 size_t shape_len, ONNXTensorElementDataType type,
                                                 OrtValue** out);                                         // 49
  OrtStatusPtr (*IsTensor)(const OrtValue* value, int* out);                                              // 50
  OrtStatusPtr (*GetTensorMutableData)(OrtValue* value, void** out);                                      // 51
  OrtStatusPtr (*FillStringTensor)(OrtValue* value, const char* const* s, size_t s_len);                  // 52
  OrtStatusPtr (*GetStringTensorDataLength)(const OrtValue* value, size_t* len);                          // 53
  OrtStatusPtr (*GetStringTensorContent)(const OrtValue* value, void* s, size_t s_len,
                                         size_t* offsets, size_t offsets_len);                            // 54
  OrtStatusPtr (*CastTypeInfoToTensorInfo)(const OrtTypeInfo* type_info,
                                           const OrtTensorTypeAndShapeInfo** out);                        // 55
  OrtStatusPtr (*GetOnnxTypeFromTypeInfo)(const OrtTypeInfo* type_info, int* out);                        // 56
  OrtStatusPtr (*CreateTensorTypeAndShapeInfo)(OrtTensorTypeAndShapeInfo** out);                          // 57
  OrtStatusPtr (*SetTensorElementType)(OrtTensorTypeAndShapeInfo* info, ONNXTensorElementDataType type);  // 58
  OrtStatusPtr (*SetDimensions)(OrtTensorTypeAndShapeInfo* info, const int64_t* dim_values, size_t len);  // 59
  OrtStatusPtr (*GetTensorElementType)(const OrtTensorTypeAndShapeInfo* info,
                                       ONNXTensorElementDataType* out);                                   // 60
  OrtStatusPtr (*GetDimensionsCount)(const OrtTensorTypeAndShapeInfo* info, size_t* out);                 // 61
  OrtStatusPtr (*GetDimensions)(const OrtTensorTypeAndShapeInfo* info, int64_t* dim_values, size_t len);  // 62
  OrtStatusPtr (*GetSymbolicDimensions)(const OrtTensorTypeAndShapeInfo*, const char**, size_t);          // 63
  OrtStatusPtr (*GetTensorShapeElementCount)(const OrtTensorTypeAndShapeInfo* info, size_t* out);         // 64
  OrtStatusPtr (*GetTensorTypeAndShape)(const OrtValue* value, OrtTensorTypeAndShapeInfo** out);          // 65
  OrtStatusPtr (*GetTypeInfo)(const OrtValue* value, OrtTypeInfo** out);                                  // 66
  OrtStatusPtr (*GetValueType)(const OrtValue* value, int* out);                                          // 67
  OrtStatusPtr (*CreateMemoryInfo)(const char* name, OrtAllocatorType type, int id,
                                   OrtMemType mem_type, OrtMemoryInfo** out);                             // 68
  OrtStatusPtr (*CreateCpuMemoryInfo)(OrtAllocatorType type, OrtMemType mem_type, OrtMemoryInfo** out);   // 69
  OrtStatusPtr (*CompareMemoryInfo)(const OrtMemoryInfo* info1, const OrtMemoryInfo* info2, int* out);    // 70
  OrtStatusPtr (*MemoryInfoGetName)(const OrtMemoryInfo* ptr, const char** out);                          // 71
  OrtStatusPtr (*MemoryInfoGetId)(const OrtMemoryInfo* ptr, int* out);                                    // 72
  OrtStatusPtr (*MemoryInfoGetMemType)(const OrtMemoryInfo* ptr, OrtMemType* out);                        // 73
  OrtStatusPtr (*MemoryInfoGetType)(const OrtMemoryInfo* ptr, OrtAllocatorType* out);                     // 74
  OrtStatusPtr (*AllocatorAlloc)(OrtAllocator* ort_allocator, size_t size, void** out);                   // 75
  OrtStatusPtr (*AllocatorFree)(OrtAllocator* ort_allocator, void* p);                                    // 76
  OrtStatusPtr (*AllocatorGetInfo)(const OrtAllocator* ort_allocator, const OrtMemoryInfo** out);         // 77
  OrtStatusPtr (*GetAllocatorWithDefaultOptions)(OrtAllocator** out);                                     // 78
  OrtStatusPtr (*AddFreeDimensionOverride)(OrtSessionOptions*, const char*, int64_t);                     // 79
  OrtStatusPtr (*GetValue)(const OrtValue*, int, OrtAllocator*, OrtValue**);                              // 80
  OrtStatusPtr (*GetValueCount)(const OrtValue*, size_t*);                                                // 81
  OrtStatusPtr (*CreateValue)(const OrtValue* const*, size_t, int, OrtValue**);                           // 82
  OrtStatusPtr (*CreateOpaqueValue)(const char*, const char*, const void*, size_t, OrtValue**);           // 83
  OrtStatusPtr (*GetOpaqueValue)(const char*, const char*, const OrtValue*, void*, size_t);               // 84
  OrtStatusPtr (*KernelInfoGetAttribute_float)(const void*, const char*, float*);                         // 85
  OrtStatusPtr (*KernelInfoGetAttribute_int64)(const void*, const char*, int64_t*);                       // 86
  OrtStatusPtr (*KernelInfoGetAttribute_string)(const void*, const char*, char*, size_t*);                // 87
  OrtStatusPtr (*KernelContext_GetInputCount)(const void*, size_t*);                                      // 88
  OrtStatusPtr (*KernelContext_GetOutputCount)(const void*, size_t*);                                     // 89
  OrtStatusPtr (*KernelContext_GetInput)(const void*, size_t, const OrtValue**);                          // 90
  OrtStatusPtr (*KernelContext_GetOutput)(void*, size_t, const int64_t*, size_t, OrtValue**);             // 91
  void (*ReleaseEnv)(OrtEnv* input);                                                                      // 92
  void (*ReleaseStatus)(OrtStatus* input);                                                                // 93
  void (*ReleaseMemoryInfo)(OrtMemoryInfo* input);                                                        // 94
  void (*ReleaseSession)(OrtSession* input);                                                              // 95
  void (*ReleaseValue)(OrtValue* input);                                                                  // 96
  void (*ReleaseRunOptions)(OrtRunOptions* input);                                                        // 97
  void (*ReleaseTypeInfo)(OrtTypeInfo* input);                                                            // 98
  void (*ReleaseTensorTypeAndShapeInfo)(OrtTensorTypeAndShapeInfo* input);                                // 99
  void (*ReleaseSessionOptions)(OrtSessionOptions* input);                                                // 100
  void (*ReleaseCustomOpDomain)(OrtCustomOpDomain*);                                                     // 101
  OrtStatusPtr (*GetDenotationFromTypeInfo)(const OrtTypeInfo*, const char**, size_t*);                 // 102
  OrtStatusPtr (*CastTypeInfoToMapTypeInfo)(const OrtTypeInfo*, const OrtMapTypeInfo**);                // 103
  OrtStatusPtr (*CastTypeInfoToSequenceTypeInfo)(const OrtTypeInfo*, const OrtSequenceTypeInfo**);      // 104
  OrtStatusPtr (*GetMapKeyType)(const OrtMapTypeInfo*, ONNXTensorElementDataType*);                      // 105
  OrtStatusPtr (*GetMapValueType)(const OrtMapTypeInfo*, OrtTypeInfo**);                                 // 106
  OrtStatusPtr (*GetSequenceElementType)(const OrtSequenceTypeInfo*, OrtTypeInfo**);                     // 107
  void (*ReleaseMapTypeInfo)(OrtMapTypeInfo*);                                                          // 108
  void (*ReleaseSequenceTypeInfo)(OrtSequenceTypeInfo*);                                                // 109
  OrtStatusPtr (*SessionEndProfiling)(OrtSession*, OrtAllocator*, char**);                              // 110
  OrtStatusPtr (*SessionGetModelMetadata)(const OrtSession*, OrtModelMetadata**);                        // 111
  OrtStatusPtr (*ModelMetadataGetProducerName)(const OrtModelMetadata*, OrtAllocator*, char**);           // 112
  OrtStatusPtr (*ModelMetadataGetGraphName)(const OrtModelMetadata*, OrtAllocator*, char**);              // 113
  OrtStatusPtr (*ModelMetadataGetDomain)(const OrtModelMetadata*, OrtAllocator*, char**);                 // 114
  OrtStatusPtr (*ModelMetadataGetDescription)(const OrtModelMetadata*, OrtAllocator*, char**);            // 115
  OrtStatusPtr (*ModelMetadataLookupCustomMetadataMap)(const OrtModelMetadata*, OrtAllocator*,
                                                        const char*, char**);                           // 116
  OrtStatusPtr (*ModelMetadataGetVersion)(const OrtModelMetadata*, int64_t*);                           // 117
  void (*ReleaseModelMetadata)(OrtModelMetadata*);                                                      // 118
};

struct OrtApiBase {
  const struct OrtApi* (*GetApi)(uint32_t version);
  const char* (*GetVersionString)(void);
};

const struct OrtApiBase* OrtGetApiBase(void);

#ifdef __cplusplus
}
#endif

#endif  // __has_include(<onnxruntime_c_api.h>)
