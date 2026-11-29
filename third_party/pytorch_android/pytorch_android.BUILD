cc_library(
    name = "headers",
    visibility = ["//visibility:public"],
    hdrs = glob([
        "headers/**/*.h",
        "headers/**/*.hpp",
    ]),
    includes = [
        "headers",
        "headers/torch/csrc/api/include",
        "headers/TH",
        "headers/THC",
    ],
)

cc_import(
    name = "pytorch_jni",
    visibility = ["//visibility:public"],
    shared_library = select({
        "@platforms//os:android": "jni/arm64-v8a/libpytorch_jni.so",
        "//conditions:default": "jni/arm64-v8a/libpytorch_jni.so",
    }),
)

cc_library(
    name = "libtorch_cpp",
    visibility = ["//visibility:public"],
    # The Android app already loads libpytorch_jni.so through org.pytorch; the
    # JNI library resolves these symbols at load time instead of linking the
    # AAR shared object, whose symbol table is rejected by lld.
    deps = [":headers"],
)
