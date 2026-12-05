#include <jni.h>

#include <dlfcn.h>

#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "absl/types/span.h"
#include "torch/script.h"
#include "litert/cc/litert_common.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_environment_options.h"
#include "litert/cc/litert_options.h"
#include "litert/cc/options/litert_cpu_options.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "tflite/c/c_api.h"

namespace {

// Shape constants are only used by the legacy pre-manifest JNI entry point.
constexpr int kLegacyT2sLayers = 24;
constexpr int kLegacyT2sCompactLength = 342;
constexpr int kLegacyT2sHidden = 512;
constexpr int kLegacyTextCapacity = 48;
constexpr int kLegacyReferRows = 1025;
constexpr int kLegacyReferFrames = 392;
constexpr int kLegacySvDim = 20480;
constexpr int kLegacySemanticCapacity = 80;
constexpr int kLegacyAudioSamples = 102400;

struct VitsRunner {
  VitsRunner(litert::Environment env, litert::CompiledModel model,
             std::vector<litert::TensorBuffer> inputs,
             std::vector<litert::TensorBuffer> outputs, int text_capacity,
             int refer_rows, int refer_frames, int sv_dim,
             int semantic_capacity, int audio_samples)
      : env(std::move(env)), model(std::move(model)), inputs(std::move(inputs)),
        outputs(std::move(outputs)), text_capacity(text_capacity),
        refer_rows(refer_rows), refer_frames(refer_frames), sv_dim(sv_dim),
        semantic_capacity(semantic_capacity), audio_samples(audio_samples) {}

  litert::Environment env;
  litert::CompiledModel model;
  std::vector<litert::TensorBuffer> inputs;
  std::vector<litert::TensorBuffer> outputs;
  int text_capacity;
  int refer_rows;
  int refer_frames;
  int sv_dim;
  int semantic_capacity;
  int audio_samples;
};

struct TfLiteRunner {
  TfLiteRunner(TfLiteInterpreter* interpreter, int text_capacity,
               int refer_rows, int refer_frames, int sv_dim,
               int semantic_capacity, int audio_samples)
      : interpreter(interpreter), text_capacity(text_capacity),
        refer_rows(refer_rows), refer_frames(refer_frames), sv_dim(sv_dim),
        semantic_capacity(semantic_capacity), audio_samples(audio_samples) {}

  TfLiteInterpreter* interpreter;
  int text_capacity;
  int refer_rows;
  int refer_frames;
  int sv_dim;
  int semantic_capacity;
  int audio_samples;
};

struct T2sRunner {
  T2sRunner(torch::jit::Module module, int layers, int compact_length, int hidden)
      : module(std::move(module)), layers(layers), compact_length(compact_length),
        hidden(hidden) {}

  torch::jit::Module module;
  int layers;
  int compact_length;
  int hidden;
};

struct T2sStepRunner {
  T2sStepRunner(litert::Environment env, litert::CompiledModel model,
                std::vector<litert::TensorBuffer> inputs,
                std::vector<litert::TensorBuffer> outputs, int layers,
                int compact_length, int cache_length, int hidden)
      : env(std::move(env)), model(std::move(model)), inputs(std::move(inputs)),
        outputs(std::move(outputs)), layers(layers),
        compact_length(compact_length), cache_length(cache_length),
        hidden(hidden) {}

  litert::Environment env;
  litert::CompiledModel model;
  std::vector<litert::TensorBuffer> inputs;
  std::vector<litert::TensorBuffer> outputs;
  int layers;
  int compact_length;
  int cache_length;
  int hidden;
};

void Throw(JNIEnv* env, const char* message) {
  jclass cls = env->FindClass("java/lang/RuntimeException");
  if (cls != nullptr) env->ThrowNew(cls, message);
}

template <typename T>
void ThrowIfError(JNIEnv* env, const litert::Expected<T>& expected) {
  if (!expected.HasValue()) Throw(env, expected.Error().Message().c_str());
}

void ThrowIfError(JNIEnv* env, const litert::Expected<void>& expected) {
  if (!expected.HasValue()) Throw(env, expected.Error().Message().c_str());
}

std::string JString(JNIEnv* env, jstring value) {
  const char* chars = env->GetStringUTFChars(value, nullptr);
  std::string result(chars == nullptr ? "" : chars);
  if (chars != nullptr) env->ReleaseStringUTFChars(value, chars);
  return result;
}

VitsRunner* AsRunner(jlong handle) {
  return reinterpret_cast<VitsRunner*>(handle);
}

T2sRunner* AsT2sRunner(jlong handle) {
  return reinterpret_cast<T2sRunner*>(handle);
}

T2sStepRunner* AsT2sStepRunner(jlong handle) {
  return reinterpret_cast<T2sStepRunner*>(handle);
}

TfLiteRunner* AsTfLiteRunner(jlong handle) {
  return reinterpret_cast<TfLiteRunner*>(handle);
}

c10::List<at::Tensor> MakeTensorList(JNIEnv* env, jfloatArray values,
                                      int layers, int compact_length,
                                      int hidden) {
  const jsize length = env->GetArrayLength(values);
  const int64_t layer_size = static_cast<int64_t>(compact_length) * hidden;
  if (length != layer_size * layers) {
    Throw(env, "invalid T2S cache size");
    return c10::List<at::Tensor>();
  }
  std::vector<float> flat(length);
  env->GetFloatArrayRegion(values, 0, length, flat.data());
  c10::List<at::Tensor> result;
  for (int layer = 0; layer < layers; ++layer) {
    result.push_back(torch::from_blob(flat.data() + layer * layer_size,
                                      {1, compact_length, hidden},
                                      torch::kFloat32)
                         .clone());
  }
  return result;
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL Java_ai_gsv_mobile_GsvVitsNative_nativeCreateWithSpec(
    JNIEnv* env, jobject, jstring model_path, jstring library_dir,
    jint text_capacity, jint refer_rows, jint refer_frames, jint sv_dim,
    jint semantic_capacity, jint audio_samples) {
  if (text_capacity <= 0 || refer_rows <= 0 || refer_frames <= 0 ||
      sv_dim <= 0 || semantic_capacity <= 0 || audio_samples <= 0) {
    Throw(env, "invalid VITS shape from manifest");
    return 0;
  }
  const std::string model = JString(env, model_path);
  std::string dir = JString(env, library_dir);
  Dl_info self_info{};
  if (dladdr(reinterpret_cast<void*>(
                 &Java_ai_gsv_mobile_GsvVitsNative_nativeCreateWithSpec),
             &self_info) != 0 &&
      self_info.dli_fname != nullptr) {
    const std::string self_path(self_info.dli_fname);
    const auto slash = self_path.rfind('/');
    if (slash != std::string::npos) dir = self_path.substr(0, slash);
  }

  std::vector<litert::EnvironmentOptions::Option> env_options = {
      {litert::EnvironmentOptions::Tag::kDispatchLibraryDir, dir.c_str()},
      {litert::EnvironmentOptions::Tag::kCompilerPluginLibraryDir, dir.c_str()},
      {litert::EnvironmentOptions::Tag::kRuntimeLibraryDir, dir.c_str()},
  };
  auto created_env = litert::Environment::Create(
      litert::EnvironmentOptions(absl::MakeConstSpan(env_options)));
  ThrowIfError(env, created_env);
  if (env->ExceptionCheck()) return 0;

  auto options = litert::Options::Create();
  ThrowIfError(env, options);
  if (env->ExceptionCheck()) return 0;
  auto status = options->SetHardwareAccelerators(
      litert::HwAccelerators::kNpu | litert::HwAccelerators::kCpu);
  ThrowIfError(env, status);
  if (env->ExceptionCheck()) return 0;

  auto compiler_options = options->GetCompilerOptions();
  ThrowIfError(env, compiler_options);
  if (env->ExceptionCheck()) return 0;
  const int32_t semantic_shape[] = {1, 1, semantic_capacity};
  const int32_t text_shape[] = {1, text_capacity};
  const int32_t refer_shape[] = {1, refer_rows, refer_frames};
  const int32_t sv_shape[] = {1, sv_dim};
  const int32_t mask_shape[] = {1, 1, refer_frames};
  ThrowIfError(env,
               compiler_options->AddPositionalInputShape(
                   absl::MakeConstSpan(semantic_shape)));
  ThrowIfError(env, compiler_options->AddPositionalInputShape(
                        absl::MakeConstSpan(text_shape)));
  ThrowIfError(env, compiler_options->AddPositionalInputShape(
                        absl::MakeConstSpan(refer_shape)));
  ThrowIfError(env, compiler_options->AddPositionalInputShape(
                        absl::MakeConstSpan(sv_shape)));
  ThrowIfError(env, compiler_options->AddPositionalInputShape(
                        absl::MakeConstSpan(mask_shape)));
  if (env->ExceptionCheck()) return 0;

  auto compiled = litert::CompiledModel::Create(*created_env, model, *options);
  ThrowIfError(env, compiled);
  if (env->ExceptionCheck()) return 0;

  auto inputs = compiled->CreateInputBuffers();
  ThrowIfError(env, inputs);
  if (env->ExceptionCheck()) return 0;
  auto outputs = compiled->CreateOutputBuffers();
  ThrowIfError(env, outputs);
  if (env->ExceptionCheck()) return 0;
  // 5 inputs = baseline (no semantic mask); 6 inputs = with semantic padding mask.
  if ((inputs->size() != 5 && inputs->size() != 6) || outputs->size() != 1) {
    Throw(env, "unexpected VITS signature");
    return 0;
  }

  return reinterpret_cast<jlong>(new VitsRunner(
      std::move(*created_env), std::move(*compiled), std::move(*inputs),
      std::move(*outputs), static_cast<int>(text_capacity),
      static_cast<int>(refer_rows), static_cast<int>(refer_frames),
      static_cast<int>(sv_dim), static_cast<int>(semantic_capacity),
      static_cast<int>(audio_samples)));
}

JNIEXPORT jlong JNICALL Java_ai_gsv_mobile_GsvVitsNative_nativeCreateWithSpecEx(
    JNIEnv* env, jobject, jstring model_path, jstring library_dir,
    jint text_capacity, jint refer_rows, jint refer_frames, jint sv_dim,
    jint semantic_capacity, jint audio_samples, jint mode) {
  if (text_capacity <= 0 || refer_rows <= 0 || refer_frames <= 0 ||
      sv_dim <= 0 || semantic_capacity <= 0 || audio_samples <= 0) {
    Throw(env, "invalid VITS shape from manifest");
    return 0;
  }
  const std::string model = JString(env, model_path);
  std::string dir = JString(env, library_dir);
  Dl_info self_info{};
  if (dladdr(reinterpret_cast<void*>(
                 &Java_ai_gsv_mobile_GsvVitsNative_nativeCreateWithSpecEx),
             &self_info) != 0 &&
      self_info.dli_fname != nullptr) {
    const std::string self_path(self_info.dli_fname);
    const auto slash = self_path.rfind('/');
    if (slash != std::string::npos) dir = self_path.substr(0, slash);
  }

  std::vector<litert::EnvironmentOptions::Option> env_options = {
      {litert::EnvironmentOptions::Tag::kDispatchLibraryDir, dir.c_str()},
      {litert::EnvironmentOptions::Tag::kCompilerPluginLibraryDir, dir.c_str()},
      {litert::EnvironmentOptions::Tag::kRuntimeLibraryDir, dir.c_str()},
  };
  auto created_env = litert::Environment::Create(
      litert::EnvironmentOptions(absl::MakeConstSpan(env_options)));
  ThrowIfError(env, created_env);
  if (env->ExceptionCheck()) return 0;

  auto options = litert::Options::Create();
  ThrowIfError(env, options);
  if (env->ExceptionCheck()) return 0;
  auto jni_cpu_options = options->GetCpuOptions();
  ThrowIfError(env, jni_cpu_options);
  ThrowIfError(env, jni_cpu_options->SetNumThreads(4));
  if (env->ExceptionCheck()) return 0;
  litert::HwAcceleratorSet accelerators =
      (mode == 0 || mode == 10)
          ? (litert::HwAccelerators::kNpu | litert::HwAccelerators::kCpu)
          : ((mode == 7 || mode == 8 || mode == 9)
                 ? (litert::HwAccelerators::kGpu | litert::HwAccelerators::kCpu)
                 : litert::HwAcceleratorSet(litert::HwAccelerators::kCpu));
  auto status = options->SetHardwareAccelerators(accelerators);
  ThrowIfError(env, status);
  if (env->ExceptionCheck()) return 0;

  if (mode == 1 || mode == 2 || mode == 4 || mode == 5) {
    auto cpu_options = options->GetCpuOptions();
    ThrowIfError(env, cpu_options);
    auto kernel_status = cpu_options->SetKernelMode(
        (mode == 1 || mode == 4) ? kLiteRtCpuKernelModeBuiltin
                                 : kLiteRtCpuKernelModeReference);
    ThrowIfError(env, kernel_status);
    if (env->ExceptionCheck()) return 0;
  }

  if (mode >= 3 && mode != 7 && mode != 8) {
    auto compiled_no_shape = litert::CompiledModel::Create(*created_env, model, *options);
    ThrowIfError(env, compiled_no_shape);
    if (env->ExceptionCheck()) return 0;
    auto inputs = compiled_no_shape->CreateInputBuffers();
    ThrowIfError(env, inputs);
    if (env->ExceptionCheck()) return 0;
    auto outputs = compiled_no_shape->CreateOutputBuffers();
    ThrowIfError(env, outputs);
    if (env->ExceptionCheck()) return 0;
    if ((inputs->size() != 5 && inputs->size() != 6) || outputs->size() != 1) {
      Throw(env, "unexpected VITS signature");
      return 0;
    }
    return reinterpret_cast<jlong>(new VitsRunner(
        std::move(*created_env), std::move(*compiled_no_shape),
        std::move(*inputs), std::move(*outputs), static_cast<int>(text_capacity),
        static_cast<int>(refer_rows), static_cast<int>(refer_frames),
        static_cast<int>(sv_dim), static_cast<int>(semantic_capacity),
        static_cast<int>(audio_samples)));
  }

  auto compiler_options = options->GetCompilerOptions();
  ThrowIfError(env, compiler_options);
  if (env->ExceptionCheck()) return 0;
  const int32_t semantic_shape[] = {1, 1, semantic_capacity};
  const int32_t text_shape[] = {1, text_capacity};
  const int32_t refer_shape[] = {1, refer_rows, refer_frames};
  const int32_t sv_shape[] = {1, sv_dim};
  const int32_t mask_shape[] = {1, 1, refer_frames};
  ThrowIfError(env,
               compiler_options->AddPositionalInputShape(
                   absl::MakeConstSpan(semantic_shape)));
  ThrowIfError(env, compiler_options->AddPositionalInputShape(
                        absl::MakeConstSpan(text_shape)));
  ThrowIfError(env, compiler_options->AddPositionalInputShape(
                        absl::MakeConstSpan(refer_shape)));
  ThrowIfError(env, compiler_options->AddPositionalInputShape(
                        absl::MakeConstSpan(sv_shape)));
  ThrowIfError(env, compiler_options->AddPositionalInputShape(
                        absl::MakeConstSpan(mask_shape)));
  if (env->ExceptionCheck()) return 0;

  auto compiled = litert::CompiledModel::Create(*created_env, model, *options);
  ThrowIfError(env, compiled);
  if (env->ExceptionCheck()) return 0;

  auto inputs = compiled->CreateInputBuffers();
  ThrowIfError(env, inputs);
  if (env->ExceptionCheck()) return 0;
  auto outputs = compiled->CreateOutputBuffers();
  ThrowIfError(env, outputs);
  if (env->ExceptionCheck()) return 0;
  if ((inputs->size() != 5 && inputs->size() != 6) || outputs->size() != 1) {
    Throw(env, "unexpected VITS signature");
    return 0;
  }

  return reinterpret_cast<jlong>(new VitsRunner(
      std::move(*created_env), std::move(*compiled), std::move(*inputs),
      std::move(*outputs), static_cast<int>(text_capacity),
      static_cast<int>(refer_rows), static_cast<int>(refer_frames),
      static_cast<int>(sv_dim), static_cast<int>(semantic_capacity),
      static_cast<int>(audio_samples)));
}

JNIEXPORT jlong JNICALL Java_ai_gsv_mobile_GsvVitsNative_nativeCreateTfLite(
    JNIEnv* env, jobject, jstring model_path, jint text_capacity,
    jint refer_rows, jint refer_frames, jint sv_dim, jint semantic_capacity,
    jint audio_samples) {
  const std::string model = JString(env, model_path);
  TfLiteModel* tflite_model = TfLiteModelCreateFromFile(model.c_str());
  if (tflite_model == nullptr) {
    Throw(env, "failed to load TFLite model");
    return 0;
  }
  TfLiteInterpreterOptions* options = TfLiteInterpreterOptionsCreate();
  TfLiteInterpreterOptionsSetNumThreads(options, 4);
  TfLiteInterpreter* interpreter = TfLiteInterpreterCreate(tflite_model, options);
  TfLiteInterpreterOptionsDelete(options);
  TfLiteModelDelete(tflite_model);
  if (interpreter == nullptr) {
    Throw(env, "failed to create TFLite interpreter");
    return 0;
  }
  if (TfLiteInterpreterAllocateTensors(interpreter) != kTfLiteOk) {
    TfLiteInterpreterDelete(interpreter);
    Throw(env, "failed to allocate TFLite tensors");
    return 0;
  }
  return reinterpret_cast<jlong>(
      new TfLiteRunner(interpreter, static_cast<int>(text_capacity),
                       static_cast<int>(refer_rows), static_cast<int>(refer_frames),
                       static_cast<int>(sv_dim), static_cast<int>(semantic_capacity),
                       static_cast<int>(audio_samples)));
}

JNIEXPORT void JNICALL Java_ai_gsv_mobile_GsvVitsNative_nativeRunTfLite(
    JNIEnv* env, jobject, jlong handle, jint semantic_length, jintArray semantic,
    jintArray text, jfloatArray refer, jfloatArray sv, jfloatArray mask,
    jfloatArray output) {
  auto* runner = AsTfLiteRunner(handle);
  if (runner == nullptr) {
    Throw(env, "null TFLite runner");
    return;
  }
  if (semantic_length < 1 || semantic_length > runner->semantic_capacity ||
      env->GetArrayLength(semantic) != semantic_length ||
      env->GetArrayLength(text) != runner->text_capacity ||
      env->GetArrayLength(refer) != runner->refer_rows * runner->refer_frames ||
      env->GetArrayLength(sv) != runner->sv_dim ||
      env->GetArrayLength(mask) != runner->refer_frames) {
    Throw(env, "invalid VITS buffer size");
    return;
  }
  const int input_dims[3] = {1, 1, semantic_length};
  if (TfLiteInterpreterResizeInputTensor(runner->interpreter, 0, input_dims, 3) != kTfLiteOk ||
      TfLiteInterpreterAllocateTensors(runner->interpreter) != kTfLiteOk) {
    Throw(env, "failed to resize TFLite semantic input");
    return;
  }
  std::vector<int32_t> sem(semantic_length), txt(runner->text_capacity);
  env->GetIntArrayRegion(semantic, 0, sem.size(), sem.data());
  env->GetIntArrayRegion(text, 0, txt.size(), txt.data());
  std::vector<float> ref(runner->refer_rows * runner->refer_frames),
      emb(runner->sv_dim), msk(runner->refer_frames);
  env->GetFloatArrayRegion(refer, 0, ref.size(), ref.data());
  env->GetFloatArrayRegion(sv, 0, emb.size(), emb.data());
  env->GetFloatArrayRegion(mask, 0, msk.size(), msk.data());
  if (TfLiteTensorCopyFromBuffer(TfLiteInterpreterGetInputTensor(runner->interpreter, 0),
                                 sem.data(), sem.size() * sizeof(int32_t)) != kTfLiteOk ||
      TfLiteTensorCopyFromBuffer(TfLiteInterpreterGetInputTensor(runner->interpreter, 1),
                                 txt.data(), txt.size() * sizeof(int32_t)) != kTfLiteOk ||
      TfLiteTensorCopyFromBuffer(TfLiteInterpreterGetInputTensor(runner->interpreter, 2),
                                 ref.data(), ref.size() * sizeof(float)) != kTfLiteOk ||
      TfLiteTensorCopyFromBuffer(TfLiteInterpreterGetInputTensor(runner->interpreter, 3),
                                 emb.data(), emb.size() * sizeof(float)) != kTfLiteOk ||
      TfLiteTensorCopyFromBuffer(TfLiteInterpreterGetInputTensor(runner->interpreter, 4),
                                 msk.data(), msk.size() * sizeof(float)) != kTfLiteOk) {
    Throw(env, "failed to copy VITS inputs");
    return;
  }
  if (TfLiteInterpreterInvoke(runner->interpreter) != kTfLiteOk) {
    Throw(env, "TFLite interpreter invoke failed");
    return;
  }
  const TfLiteTensor* out = TfLiteInterpreterGetOutputTensor(runner->interpreter, 0);
  const size_t out_bytes = out == nullptr ? 0 : TfLiteTensorByteSize(out);
  const size_t output_capacity_bytes =
      static_cast<size_t>(env->GetArrayLength(output)) * sizeof(float);
  if (out == nullptr || out_bytes > output_capacity_bytes) {
    char message[160];
    snprintf(message, sizeof(message),
             "unexpected VITS output size: runtime=%zu buffer=%zu", out_bytes,
             output_capacity_bytes);
    Throw(env, message);
    return;
  }
  std::vector<float> result(out_bytes / sizeof(float));
  if (TfLiteTensorCopyToBuffer(out, result.data(), out_bytes) != kTfLiteOk) {
    Throw(env, "failed to copy VITS output");
    return;
  }
  env->SetFloatArrayRegion(output, 0, static_cast<jsize>(result.size()), result.data());
}

JNIEXPORT void JNICALL Java_ai_gsv_mobile_GsvVitsNative_nativeDestroyTfLite(
    JNIEnv*, jobject, jlong handle) {
  auto* runner = AsTfLiteRunner(handle);
  if (runner != nullptr) {
    TfLiteInterpreterDelete(runner->interpreter);
    delete runner;
  }
}

JNIEXPORT jlong JNICALL Java_ai_gsv_mobile_GsvVitsNative_nativeCreate(
    JNIEnv* env, jobject self, jstring model_path, jstring library_dir) {
  return Java_ai_gsv_mobile_GsvVitsNative_nativeCreateWithSpec(
      env, self, model_path, library_dir, kLegacyTextCapacity, kLegacyReferRows,
      kLegacyReferFrames, kLegacySvDim, kLegacySemanticCapacity,
      kLegacyAudioSamples);
}

JNIEXPORT void JNICALL Java_ai_gsv_mobile_GsvVitsNative_nativeRun(
    JNIEnv* env, jobject, jlong handle, jintArray semantic, jintArray text,
    jfloatArray refer, jfloatArray sv, jfloatArray mask, jfloatArray semantic_mask,
    jfloatArray output) {
  auto* runner = AsRunner(handle);
  if (runner == nullptr) {
    Throw(env, "null native handle");
    return;
  }

  const jsize sem_len = env->GetArrayLength(semantic);
  if (sem_len < 1 || sem_len > runner->semantic_capacity ||
      env->GetArrayLength(text) != runner->text_capacity ||
      env->GetArrayLength(refer) != runner->refer_rows * runner->refer_frames ||
      env->GetArrayLength(sv) != runner->sv_dim ||
      env->GetArrayLength(mask) != runner->refer_frames ||
      env->GetArrayLength(output) != runner->audio_samples) {
    Throw(env, "invalid VITS buffer size for manifest shape");
    return;
  }
  std::vector<int32_t> sem(sem_len), txt(runner->text_capacity);
  env->GetIntArrayRegion(semantic, 0, sem_len, sem.data());
  env->GetIntArrayRegion(text, 0, txt.size(), txt.data());
  std::vector<float> ref(runner->refer_rows * runner->refer_frames),
      emb(runner->sv_dim), msk(runner->refer_frames);
  env->GetFloatArrayRegion(refer, 0, ref.size(), ref.data());
  env->GetFloatArrayRegion(sv, 0, emb.size(), emb.data());
  env->GetFloatArrayRegion(mask, 0, msk.size(), msk.data());

  ThrowIfError(env, runner->inputs[0].Write(absl::MakeConstSpan(sem)));
  ThrowIfError(env, runner->inputs[1].Write(absl::MakeConstSpan(txt)));
  ThrowIfError(env, runner->inputs[2].Write(absl::MakeConstSpan(ref)));
  ThrowIfError(env, runner->inputs[3].Write(absl::MakeConstSpan(emb)));
  ThrowIfError(env, runner->inputs[4].Write(absl::MakeConstSpan(msk)));
  if (runner->inputs.size() > 5 && semantic_mask != nullptr) {
    if (env->GetArrayLength(semantic_mask) != runner->semantic_capacity) {
      Throw(env, "invalid VITS semantic mask size");
      return;
    }
    std::vector<float> sem_msk(runner->semantic_capacity);
    env->GetFloatArrayRegion(semantic_mask, 0, sem_msk.size(), sem_msk.data());
    ThrowIfError(env, runner->inputs[5].Write(absl::MakeConstSpan(sem_msk)));
  }
  if (env->ExceptionCheck()) return;

  ThrowIfError(env, runner->model.Run(absl::MakeConstSpan(runner->inputs),
                                      absl::MakeConstSpan(runner->outputs)));
  if (env->ExceptionCheck()) return;

  std::vector<float> audio(runner->audio_samples);
  ThrowIfError(env, runner->outputs[0].Read(absl::MakeSpan(audio)));
  if (env->ExceptionCheck()) return;
  env->SetFloatArrayRegion(output, 0, runner->audio_samples, audio.data());
}

JNIEXPORT jlong JNICALL Java_ai_gsv_mobile_GsvVitsNative_nativeBenchmark(
    JNIEnv* env, jobject, jlong handle, jint runs, jintArray semantic,
    jintArray text, jfloatArray refer, jfloatArray sv, jfloatArray mask) {
  auto* runner = AsRunner(handle);
  if (runner == nullptr) {
    Throw(env, "null native handle");
    return 0;
  }

  const jsize sem_len = env->GetArrayLength(semantic);
  if (sem_len < 1 || sem_len > runner->semantic_capacity ||
      env->GetArrayLength(text) != runner->text_capacity ||
      env->GetArrayLength(refer) != runner->refer_rows * runner->refer_frames ||
      env->GetArrayLength(sv) != runner->sv_dim ||
      env->GetArrayLength(mask) != runner->refer_frames) {
    Throw(env, "invalid VITS buffer size for manifest shape");
    return 0;
  }
  std::vector<int32_t> sem(sem_len), txt(runner->text_capacity);
  env->GetIntArrayRegion(semantic, 0, sem_len, sem.data());
  env->GetIntArrayRegion(text, 0, txt.size(), txt.data());
  std::vector<float> ref(runner->refer_rows * runner->refer_frames),
      emb(runner->sv_dim), msk(runner->refer_frames);
  env->GetFloatArrayRegion(refer, 0, ref.size(), ref.data());
  env->GetFloatArrayRegion(sv, 0, emb.size(), emb.data());
  env->GetFloatArrayRegion(mask, 0, msk.size(), msk.data());

  ThrowIfError(env, runner->inputs[0].Write(absl::MakeConstSpan(sem)));
  ThrowIfError(env, runner->inputs[1].Write(absl::MakeConstSpan(txt)));
  ThrowIfError(env, runner->inputs[2].Write(absl::MakeConstSpan(ref)));
  ThrowIfError(env, runner->inputs[3].Write(absl::MakeConstSpan(emb)));
  ThrowIfError(env, runner->inputs[4].Write(absl::MakeConstSpan(msk)));
  if (env->ExceptionCheck()) return 0;

  std::vector<float> audio(runner->audio_samples);
  const int count = runs < 1 ? 1 : (runs > 20 ? 20 : runs);
  for (int i = 0; i < count; ++i) {
    ThrowIfError(env, runner->model.Run(absl::MakeConstSpan(runner->inputs),
                                        absl::MakeConstSpan(runner->outputs)));
    if (env->ExceptionCheck()) return 0;
    ThrowIfError(env, runner->outputs[0].Read(absl::MakeSpan(audio)));
    if (env->ExceptionCheck()) return 0;
  }
  return count;
}

JNIEXPORT jlong JNICALL Java_ai_gsv_mobile_GsvVitsNative_nativeCreateT2sStep(
    JNIEnv* env, jobject, jstring model_path, jint layers,
    jint compact_length, jint cache_length, jint hidden, jint num_threads,
    jint kernel_mode) {
  if (layers <= 0 || compact_length <= 0 || cache_length <= compact_length ||
      hidden <= 0 || num_threads <= 0) {
    Throw(env, "invalid T2S step shape");
    return 0;
  }
  auto created_env = litert::Environment::Create(
      litert::EnvironmentOptions(absl::MakeConstSpan(
          std::vector<litert::EnvironmentOptions::Option>{})));
  ThrowIfError(env, created_env);
  if (env->ExceptionCheck()) return 0;
  auto options = litert::Options::Create();
  ThrowIfError(env, options);
  if (env->ExceptionCheck()) return 0;
  ThrowIfError(env, options->SetHardwareAccelerators(litert::HwAccelerators::kCpu));
  auto cpu_options = options->GetCpuOptions();
  ThrowIfError(env, cpu_options);
  ThrowIfError(env, cpu_options->SetNumThreads(num_threads));
  ThrowIfError(env, cpu_options->SetKernelMode(
                        static_cast<LiteRtCpuKernelMode>(kernel_mode)));
  if (env->ExceptionCheck()) return 0;

  auto compiled = litert::CompiledModel::Create(
      *created_env, JString(env, model_path), *options);
  ThrowIfError(env, compiled);
  if (env->ExceptionCheck()) return 0;
  auto inputs = compiled->CreateInputBuffers();
  auto outputs = compiled->CreateOutputBuffers();
  ThrowIfError(env, inputs);
  ThrowIfError(env, outputs);
  if (inputs->size() != 6 || outputs->size() != 3) {
    Throw(env, "unexpected T2S step signature");
    return 0;
  }
  return reinterpret_cast<jlong>(new T2sStepRunner(
      std::move(*created_env), std::move(*compiled), std::move(*inputs),
      std::move(*outputs), layers, compact_length, cache_length, hidden));
}

JNIEXPORT jlong JNICALL Java_ai_gsv_mobile_GsvVitsNative_nativeCreateT2sWithSpec(
    JNIEnv* env, jobject, jstring module_path, jint layers,
    jint compact_length, jint hidden) {
  if (layers <= 0 || compact_length <= 0 || hidden <= 0) {
    Throw(env, "invalid T2S shape from manifest");
    return 0;
  }
  try {
    auto module = torch::jit::load(JString(env, module_path));
    module.eval();
    return reinterpret_cast<jlong>(new T2sRunner(
        std::move(module), static_cast<int>(layers),
        static_cast<int>(compact_length), static_cast<int>(hidden)));
  } catch (const std::exception& error) {
    Throw(env, error.what());
    return 0;
  }
}

JNIEXPORT jlong JNICALL Java_ai_gsv_mobile_GsvVitsNative_nativeCreateT2s(
    JNIEnv* env, jobject self, jstring module_path) {
  return Java_ai_gsv_mobile_GsvVitsNative_nativeCreateT2sWithSpec(
      env, self, module_path, kLegacyT2sLayers, kLegacyT2sCompactLength,
      kLegacyT2sHidden);
}

namespace {

std::vector<float> ApplyRepetitionPenalty(
    const std::vector<float>& logits, const std::vector<int64_t>& previous,
    float repetition_penalty) {
  std::vector<float> values = logits;
  std::vector<bool> visited(logits.size(), false);
  for (int64_t token : previous) {
    const size_t i = static_cast<size_t>(token);
    if (i < values.size() && !visited[i]) {
      visited[i] = true;
      values[i] = values[i] < 0 ? values[i] * repetition_penalty
                                : values[i] / repetition_penalty;
    }
  }
  return values;
}

int SampleToken(const std::vector<float>& logits, size_t vocab_limit,
                const std::vector<int64_t>& previous, int top_k,
                float temperature, float top_p, float repetition_penalty,
                int eos, std::mt19937* rng) {
  std::vector<float> values =
      ApplyRepetitionPenalty(logits, previous, repetition_penalty);
  values.resize(vocab_limit);
  std::vector<int> order(values.size());
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    return values[a] > values[b];
  });
  size_t keep = values.size();
  if (top_p < 1.0f) {
    const float max_logit = values[order[0]];
    float sum = 0.0f;
    for (size_t i = 0; i < values.size(); ++i) {
      sum += std::exp(values[order[i]] - max_logit);
    }
    float cumulative = 0.0f;
    keep = values.size();
    for (size_t i = 0; i < values.size(); ++i) {
      cumulative += std::exp(values[order[i]] - max_logit) / sum;
      if (cumulative > top_p) {
        keep = std::max<size_t>(1, i);
        break;
      }
    }
  }
  if (top_k > 0) keep = std::min(keep, static_cast<size_t>(top_k));
  const float max_logit = values[order[0]];
  std::exponential_distribution<float> exponential(1.0f);
  float best_score = -std::numeric_limits<float>::infinity();
  int best = order[0];
  for (size_t i = 0; i < keep; ++i) {
    const int index = order[i];
    const float probability =
        std::exp((values[index] - max_logit) / std::max(temperature, 1e-5f));
    const float score = probability / std::max(exponential(*rng), 1e-8f);
    if (score > best_score) {
      best_score = score;
      best = index;
    }
  }
  return best;
}

}  // namespace

JNIEXPORT jint JNICALL Java_ai_gsv_mobile_GsvVitsNative_nativeRunT2sStep(
    JNIEnv* env, jobject, jlong handle, jlongArray y_values_array,
    jfloatArray key_flat, jfloatArray value_flat, jint top_k,
    jfloat temperature, jfloat top_p, jfloat repetition_penalty,
    jint max_steps, jint eos, jint seed, jintArray generated) {
  auto* runner = AsT2sStepRunner(handle);
  if (runner == nullptr) {
    Throw(env, "null T2S step runner");
    return 0;
  }
  const jsize y_len = env->GetArrayLength(y_values_array) - 1;
  if (y_len < 0) {
    Throw(env, "invalid T2S y sequence");
    return 0;
  }
  const size_t per_layer = static_cast<size_t>(runner->compact_length) *
                           static_cast<size_t>(runner->hidden);
  const size_t cache_floats = static_cast<size_t>(runner->layers) *
                              static_cast<size_t>(runner->cache_length) *
                              static_cast<size_t>(runner->hidden);
  if (env->GetArrayLength(key_flat) != per_layer * runner->layers ||
      env->GetArrayLength(value_flat) != per_layer * runner->layers) {
    Throw(env, "invalid T2S cache size");
    return 0;
  }
  std::vector<int64_t> y_values(y_len + 1);
  env->GetLongArrayRegion(y_values_array, 0, y_len + 1, y_values.data());

  const size_t layer_floats = cache_floats / runner->layers;
  std::vector<float> initial(per_layer * runner->layers);

  {
    env->GetFloatArrayRegion(key_flat, 0, initial.size(), initial.data());
    auto k_init = litert::TensorBufferScopedLock::Create<float>(
        runner->inputs[2], litert::TensorBuffer::LockMode::kWrite);
    ThrowIfError(env, k_init);
    if (env->ExceptionCheck()) return 0;
    float* k_dst = k_init->second;
    std::fill(k_dst, k_dst + cache_floats, 0.0f);
    for (int layer = 0; layer < runner->layers; ++layer) {
      std::memcpy(k_dst + static_cast<size_t>(layer) * layer_floats,
                  initial.data() + static_cast<size_t>(layer) * per_layer,
                  per_layer * sizeof(float));
    }

    env->GetFloatArrayRegion(value_flat, 0, initial.size(), initial.data());
    auto v_init = litert::TensorBufferScopedLock::Create<float>(
        runner->inputs[3], litert::TensorBuffer::LockMode::kWrite);
    ThrowIfError(env, v_init);
    if (env->ExceptionCheck()) return 0;
    float* v_dst = v_init->second;
    std::fill(v_dst, v_dst + cache_floats, 0.0f);
    for (int layer = 0; layer < runner->layers; ++layer) {
      std::memcpy(v_dst + static_cast<size_t>(layer) * layer_floats,
                  initial.data() + static_cast<size_t>(layer) * per_layer,
                  per_layer * sizeof(float));
    }
  }

  std::vector<float> write_mask(runner->cache_length, 0.0f);
  std::vector<float> attention_bias(runner->cache_length, -10000.0f);
  std::vector<float> logits(1025);
  std::vector<float> new_keys(static_cast<size_t>(runner->layers) *
                              runner->hidden);
  std::vector<float> new_values(new_keys.size());
  std::vector<int32_t> tokens;
  std::mt19937 rng(static_cast<uint32_t>(seed));
  const int steps = std::min(max_steps, runner->cache_length - runner->compact_length);

  for (int idx = 1; idx <= steps; ++idx) {
    const int position = runner->compact_length + idx - 1;
    std::fill(write_mask.begin(), write_mask.end(), 0.0f);
    write_mask[position] = 1.0f;
    for (int i = 0; i <= position; ++i) attention_bias[i] = 0.0f;
    for (int i = position + 1; i < runner->cache_length; ++i) {
      attention_bias[i] = -10000.0f;
    }

    const int32_t last_token = static_cast<int32_t>(y_values.back());
    const int32_t position_index = static_cast<int32_t>(y_len + idx - 1);
    ThrowIfError(env, runner->inputs[0].Write(absl::MakeConstSpan(&last_token, 1)));
    ThrowIfError(env, runner->inputs[1].Write(absl::MakeConstSpan(&position_index, 1)));
    ThrowIfError(env, runner->inputs[4].Write(absl::MakeConstSpan(write_mask.data(), write_mask.size())));
    ThrowIfError(env, runner->inputs[5].Write(absl::MakeConstSpan(attention_bias.data(), attention_bias.size())));
    if (env->ExceptionCheck()) return 0;
    ThrowIfError(env, runner->model.Run(runner->inputs, runner->outputs));
    if (env->ExceptionCheck()) return 0;
    ThrowIfError(env, runner->outputs[0].Read(absl::MakeSpan(logits.data(), logits.size())));
    ThrowIfError(env, runner->outputs[1].Read(absl::MakeSpan(new_keys.data(), new_keys.size())));
    ThrowIfError(env, runner->outputs[2].Read(absl::MakeSpan(new_values.data(), new_values.size())));
    if (env->ExceptionCheck()) return 0;

    {
      auto k_lock = litert::TensorBufferScopedLock::Create<float>(
          runner->inputs[2], litert::TensorBuffer::LockMode::kWrite);
      auto v_lock = litert::TensorBufferScopedLock::Create<float>(
          runner->inputs[3], litert::TensorBuffer::LockMode::kWrite);
      ThrowIfError(env, k_lock);
      ThrowIfError(env, v_lock);
      if (env->ExceptionCheck()) return 0;
      float* k_dst = k_lock->second;
      float* v_dst = v_lock->second;
      for (int layer = 0; layer < runner->layers; ++layer) {
        const size_t offset = static_cast<size_t>(layer) * layer_floats +
                              static_cast<size_t>(position) * runner->hidden;
        const size_t token_offset = static_cast<size_t>(layer) * runner->hidden;
        std::memcpy(k_dst + offset, new_keys.data() + token_offset,
                    runner->hidden * sizeof(float));
        std::memcpy(v_dst + offset, new_values.data() + token_offset,
                    runner->hidden * sizeof(float));
      }
    }

    const size_t vocab_limit = idx < 11 ? logits.size() - 1 : logits.size();
    const std::vector<float> penalized_logits = ApplyRepetitionPenalty(
        logits, y_values, repetition_penalty);
    const int argmax_token = static_cast<int>(
        std::max_element(penalized_logits.begin(),
                         penalized_logits.begin() + vocab_limit) -
        penalized_logits.begin());
    if (argmax_token == eos) break;
    const int token = SampleToken(logits, vocab_limit, y_values, top_k,
                                  temperature, top_p, repetition_penalty, eos,
                                  &rng);
    if (token == eos) break;
    tokens.push_back(static_cast<int32_t>(token));
    y_values.push_back(token);
  }

  const jsize capacity = env->GetArrayLength(generated);
  const jsize count = static_cast<jsize>(
      tokens.size() < static_cast<size_t>(capacity) ? tokens.size() : capacity);
  if (count > 0) env->SetIntArrayRegion(generated, 0, count, tokens.data());
  return count;
}

JNIEXPORT jint JNICALL Java_ai_gsv_mobile_GsvVitsNative_nativeRunT2s(
    JNIEnv* env, jobject, jlong handle, jlongArray y_values_array,
    jfloatArray key_flat, jfloatArray value_flat, jint top_k,
    jfloat temperature, jfloat top_p, jfloat repetition_penalty,
    jint max_steps, jint eos, jintArray generated) {
  auto* runner = AsT2sRunner(handle);
  if (runner == nullptr) {
    Throw(env, "null T2S native handle");
    return 0;
  }
  try {
    const jsize y_len = env->GetArrayLength(y_values_array);
    if (y_len < 2) {
      Throw(env, "invalid T2S y sequence");
      return 0;
    }
    const jsize flat_len = runner->layers * runner->compact_length * runner->hidden;
    if (env->GetArrayLength(key_flat) != flat_len ||
        env->GetArrayLength(value_flat) != flat_len) {
      Throw(env, "invalid T2S cache size");
      return 0;
    }

    std::vector<int64_t> y_values(y_len);
    env->GetLongArrayRegion(y_values_array, 0, y_len, y_values.data());
    const int64_t prompt_len = y_len - 1;
    auto y = torch::from_blob(y_values.data(), {1, y_len}, torch::kInt64).clone();
    auto xy_pos = runner->module
                      .run_method("token_position", y_values.back(), prompt_len)
                      .toTensor();
    auto key_list = MakeTensorList(
        env, key_flat, runner->layers, runner->compact_length, runner->hidden);
    if (env->ExceptionCheck()) return 0;
    auto value_list = MakeTensorList(
        env, value_flat, runner->layers, runner->compact_length, runner->hidden);
    if (env->ExceptionCheck()) return 0;

    std::vector<int32_t> tokens;
    const int steps = max_steps < 1 ? 0 : max_steps;
    for (int idx = 1; idx <= steps; ++idx) {
      auto tuple = runner->module
                       .run_method("forward", static_cast<int64_t>(idx),
                                   static_cast<int64_t>(top_k),
                                   static_cast<double>(temperature),
                                   static_cast<double>(top_p),
                                   static_cast<double>(repetition_penalty),
                                   prompt_len, y, xy_pos, key_list, value_list)
                       .toTuple();
      y = tuple->elements()[0].toTensor();
      xy_pos = tuple->elements()[1].toTensor();
      const int64_t last = tuple->elements()[2].toInt();
      key_list = tuple->elements()[3].toTensorList();
      value_list = tuple->elements()[4].toTensorList();
      if (last == eos) break;
      tokens.push_back(static_cast<int32_t>(last));
    }

    const jsize capacity = env->GetArrayLength(generated);
    const jsize count = static_cast<jsize>(
        tokens.size() < static_cast<size_t>(capacity) ? tokens.size() : capacity);
    if (count > 0) {
      env->SetIntArrayRegion(generated, 0, count, tokens.data());
    }
    return count;
  } catch (const std::exception& error) {
    Throw(env, error.what());
    return 0;
  }
}

JNIEXPORT jstring JNICALL Java_ai_gsv_mobile_GsvVitsNative_nativeLibraryPath(
    JNIEnv* env, jobject) {
  Dl_info self_info{};
  if (dladdr(reinterpret_cast<void*>(
                 &Java_ai_gsv_mobile_GsvVitsNative_nativeLibraryPath),
             &self_info) == 0 ||
      self_info.dli_fname == nullptr) {
    Throw(env, "could not locate the loaded JNI library");
    return nullptr;
  }
  return env->NewStringUTF(self_info.dli_fname);
}

JNIEXPORT void JNICALL Java_ai_gsv_mobile_GsvVitsNative_nativeDestroyT2s(
    JNIEnv*, jobject, jlong handle) {
  delete AsT2sRunner(handle);
}

JNIEXPORT void JNICALL Java_ai_gsv_mobile_GsvVitsNative_nativeDestroyT2sStep(
    JNIEnv*, jobject, jlong handle) {
  delete AsT2sStepRunner(handle);
}

JNIEXPORT void JNICALL Java_ai_gsv_mobile_GsvVitsNative_nativeDestroy(
    JNIEnv*, jobject, jlong handle) {
  delete AsRunner(handle);
}

}  // extern "C"
