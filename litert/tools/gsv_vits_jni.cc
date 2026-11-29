#include <jni.h>

#include <dlfcn.h>

#include <cstdint>
#include <exception>
#include <memory>
#include <string>
#include <vector>

#include "absl/types/span.h"
#include "torch/script.h"
#include "litert/cc/litert_common.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_environment_options.h"
#include "litert/cc/litert_options.h"
#include "litert/cc/litert_tensor_buffer.h"

namespace {

constexpr int kT2sLayers = 24;
constexpr int kT2sCompactLength = 406;
constexpr int kT2sHidden = 512;

struct VitsRunner {
  VitsRunner(litert::Environment env, litert::CompiledModel model,
             std::vector<litert::TensorBuffer> inputs,
             std::vector<litert::TensorBuffer> outputs)
      : env(std::move(env)), model(std::move(model)), inputs(std::move(inputs)),
        outputs(std::move(outputs)) {}

  litert::Environment env;
  litert::CompiledModel model;
  std::vector<litert::TensorBuffer> inputs;
  std::vector<litert::TensorBuffer> outputs;
};

struct T2sRunner {
  explicit T2sRunner(torch::jit::Module module) : module(std::move(module)) {}

  torch::jit::Module module;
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

c10::List<at::Tensor> MakeTensorList(JNIEnv* env, jfloatArray values) {
  const jsize length = env->GetArrayLength(values);
  std::vector<float> flat(length);
  env->GetFloatArrayRegion(values, 0, length, flat.data());
  c10::List<at::Tensor> result;
  const int layer_size = kT2sCompactLength * kT2sHidden;
  for (int layer = 0; layer < kT2sLayers; ++layer) {
    result.push_back(torch::from_blob(flat.data() + layer * layer_size,
                                      {1, kT2sCompactLength, kT2sHidden},
                                      torch::kFloat32)
                         .clone());
  }
  return result;
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL Java_ai_gsv_mobile_GsvVitsNative_nativeCreate(
    JNIEnv* env, jobject, jstring model_path, jstring library_dir) {
  const std::string model = JString(env, model_path);
  std::string dir = JString(env, library_dir);
  Dl_info self_info{};
  if (dladdr(reinterpret_cast<void*>(&Java_ai_gsv_mobile_GsvVitsNative_nativeCreate),
             &self_info) != 0 &&
      self_info.dli_fname != nullptr) {
    const std::string self_path(self_info.dli_fname);
    const auto slash = self_path.rfind('/');
    if (slash != std::string::npos) dir = self_path.substr(0, slash);
  }

  std::vector<litert::EnvironmentOptions::Option> env_options = {
      {litert::EnvironmentOptions::Tag::kDispatchLibraryDir, dir.c_str()},
      {litert::EnvironmentOptions::Tag::kCompilerPluginLibraryDir, dir.c_str()},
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

  return reinterpret_cast<jlong>(
      new VitsRunner(std::move(*created_env), std::move(*compiled),
                     std::move(*inputs), std::move(*outputs)));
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

  std::vector<int32_t> sem(80), txt(48);
  env->GetIntArrayRegion(semantic, 0, sem.size(), sem.data());
  env->GetIntArrayRegion(text, 0, txt.size(), txt.data());
  std::vector<float> ref(1025 * 392), emb(20480), msk(392);
  env->GetFloatArrayRegion(refer, 0, ref.size(), ref.data());
  env->GetFloatArrayRegion(sv, 0, emb.size(), emb.data());
  env->GetFloatArrayRegion(mask, 0, msk.size(), msk.data());

  ThrowIfError(env, runner->inputs[0].Write(absl::MakeConstSpan(sem)));
  ThrowIfError(env, runner->inputs[1].Write(absl::MakeConstSpan(txt)));
  ThrowIfError(env, runner->inputs[2].Write(absl::MakeConstSpan(ref)));
  ThrowIfError(env, runner->inputs[3].Write(absl::MakeConstSpan(emb)));
  ThrowIfError(env, runner->inputs[4].Write(absl::MakeConstSpan(msk)));
  if (runner->inputs.size() > 5 && semantic_mask != nullptr) {
    std::vector<float> sem_msk(80);
    env->GetFloatArrayRegion(semantic_mask, 0, sem_msk.size(), sem_msk.data());
    ThrowIfError(env, runner->inputs[5].Write(absl::MakeConstSpan(sem_msk)));
  }
  if (env->ExceptionCheck()) return;

  ThrowIfError(env, runner->model.Run(absl::MakeConstSpan(runner->inputs),
                                      absl::MakeConstSpan(runner->outputs)));
  if (env->ExceptionCheck()) return;

  const jsize out_len = env->GetArrayLength(output);
  std::vector<float> audio(out_len);
  ThrowIfError(env, runner->outputs[0].Read(absl::MakeSpan(audio)));
  if (env->ExceptionCheck()) return;
  env->SetFloatArrayRegion(output, 0, out_len, audio.data());
}

JNIEXPORT jlong JNICALL Java_ai_gsv_mobile_GsvVitsNative_nativeBenchmark(
    JNIEnv* env, jobject, jlong handle, jint runs, jintArray semantic,
    jintArray text, jfloatArray refer, jfloatArray sv, jfloatArray mask) {
  auto* runner = AsRunner(handle);
  if (runner == nullptr) {
    Throw(env, "null native handle");
    return 0;
  }

  std::vector<int32_t> sem(80), txt(48);
  env->GetIntArrayRegion(semantic, 0, sem.size(), sem.data());
  env->GetIntArrayRegion(text, 0, txt.size(), txt.data());
  std::vector<float> ref(1025 * 392), emb(20480), msk(392);
  env->GetFloatArrayRegion(refer, 0, ref.size(), ref.data());
  env->GetFloatArrayRegion(sv, 0, emb.size(), emb.data());
  env->GetFloatArrayRegion(mask, 0, msk.size(), msk.data());

  ThrowIfError(env, runner->inputs[0].Write(absl::MakeConstSpan(sem)));
  ThrowIfError(env, runner->inputs[1].Write(absl::MakeConstSpan(txt)));
  ThrowIfError(env, runner->inputs[2].Write(absl::MakeConstSpan(ref)));
  ThrowIfError(env, runner->inputs[3].Write(absl::MakeConstSpan(emb)));
  ThrowIfError(env, runner->inputs[4].Write(absl::MakeConstSpan(msk)));
  if (env->ExceptionCheck()) return 0;

  std::vector<float> audio(102400);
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

JNIEXPORT jlong JNICALL Java_ai_gsv_mobile_GsvVitsNative_nativeCreateT2s(
    JNIEnv* env, jobject, jstring module_path) {
  try {
    auto module = torch::jit::load(JString(env, module_path));
    module.eval();
    return reinterpret_cast<jlong>(new T2sRunner(std::move(module)));
  } catch (const std::exception& error) {
    Throw(env, error.what());
    return 0;
  }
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
    const jsize flat_len =
        kT2sLayers * kT2sCompactLength * kT2sHidden;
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
    auto key_list = MakeTensorList(env, key_flat);
    auto value_list = MakeTensorList(env, value_flat);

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

JNIEXPORT void JNICALL Java_ai_gsv_mobile_GsvVitsNative_nativeDestroyT2s(
    JNIEnv*, jobject, jlong handle) {
  delete AsT2sRunner(handle);
}

JNIEXPORT void JNICALL Java_ai_gsv_mobile_GsvVitsNative_nativeDestroy(
    JNIEnv*, jobject, jlong handle) {
  delete AsRunner(handle);
}

}  // extern "C"
