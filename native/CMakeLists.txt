cmake_minimum_required(VERSION 3.28)

# Pick a host compiler new enough for C++20 on Linux when none is given, so `cmake --workflow --preset dev` is
# one command on a machine whose default g++ is older (the 3090's is 11); nvcc is taken from PATH, CUDACXX or /usr/local/cuda.
if(UNIX AND NOT DEFINED CMAKE_CXX_COMPILER AND NOT DEFINED ENV{CXX})
  find_program(H3_CXX NAMES g++-15 g++-14 g++-13 g++)
  if(H3_CXX)
    set(CMAKE_CXX_COMPILER ${H3_CXX})
    set(CMAKE_CUDA_HOST_COMPILER ${H3_CXX})
  endif()
endif()
if(UNIX AND NOT DEFINED CMAKE_CUDA_COMPILER AND NOT DEFINED ENV{CUDACXX} AND EXISTS /usr/local/cuda/bin/nvcc)
  set(CMAKE_CUDA_COMPILER /usr/local/cuda/bin/nvcc)
endif()

project(h3 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)  # the static targets end up in libh3.so
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 86 89 120)
endif()
option(H3_TESTS "Build the tests" ON)

if(MSVC)
  add_compile_options(
    "$<$<COMPILE_LANGUAGE:CXX>:/W4;/utf-8;/Zc:preprocessor;/Zc:__cplusplus;/bigobj;/wd4100;/wd4244;/wd4267;/wd4324>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8,/Zc:__cplusplus,/bigobj>"
  )
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
else()
  add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wno-missing-field-initializers;-Wno-dangling-reference>")
endif()

find_package(CUDAToolkit REQUIRED)

# One static library per folder, sources by glob so adding a file never edits the build; each links the folders
# below it in the dependency graph. A source that needs an architecture-specific feature, in any folder, is named
# *_120a.cu: it builds only when 120 is among the architectures (the dev and sm120 presets: a compile-only gate, as no
# test runs it without the card), in an object library of its folder's target for that architecture alone.
list(FIND CMAKE_CUDA_ARCHITECTURES 120 h3_has_120)
function(h3_library name)
  file(GLOB_RECURSE sources CONFIGURE_DEPENDS ${ARGN})
  # w4a4_c.cu is compiled exclusively into the standalone tela_w4a4 shared library with TELA_W4A4_BUILDING_SHARED.
  list(FILTER sources EXCLUDE REGEX "(^|/)w4a4_c\\.cu$")
  set(arch_sources ${sources})
  list(FILTER sources EXCLUDE REGEX "_120a\\.cu$")
  list(FILTER arch_sources INCLUDE REGEX "_120a\\.cu$")
  add_library(${name} STATIC ${sources})
  if(arch_sources AND h3_has_120 GREATER -1)
    add_library(${name}_120a OBJECT ${arch_sources})
    set_target_properties(${name}_120a PROPERTIES CUDA_ARCHITECTURES 120a)
    target_include_directories(${name}_120a PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
    target_sources(${name} PRIVATE $<TARGET_OBJECTS:${name}_120a>)
  endif()
endfunction()

h3_library(h3_core src/core/*.cpp src/core/*.cu)
target_include_directories(h3_core PUBLIC src include)
target_include_directories(h3_core SYSTEM PRIVATE third_party)  # nlohmann/json, for safetensors.cpp
target_link_libraries(h3_core PUBLIC CUDA::cudart)
if(UNIX AND NOT APPLE)
  target_link_libraries(h3_core PRIVATE ${CMAKE_DL_LIBS})
endif()

h3_library(h3_kernels src/kernels/*.cpp src/kernels/*.cu)
target_link_libraries(h3_kernels PUBLIC h3_core CUDA::cublasLt)
target_include_directories(h3_kernels SYSTEM PRIVATE third_party/cutlass/include)  # the INT8 GEMM (CUTLASS, headers only)

# Spark's kernels give comfy-kitchen's bits only when built the way it builds them, with --use_fast_math (the
# division, exp2, log2 and reciprocal it lowers differ without it); the rest of the engine keeps the default flags.
file(GLOB h3_spark_sources CONFIGURE_DEPENDS src/kernels/attn/spark/*.cu)
list(FILTER h3_spark_sources EXCLUDE REGEX "reblock\\.cu$")  # the planner is ours, not Spark's kernel: default flags
set_source_files_properties(${h3_spark_sources} PROPERTIES COMPILE_OPTIONS --use_fast_math)

h3_library(h3_layout src/layout/*.cpp)
target_link_libraries(h3_layout PUBLIC h3_core)

h3_library(h3_gpu src/gpu/*.cpp)
target_link_libraries(h3_gpu PUBLIC h3_kernels)

h3_library(h3_plan src/plan/*.cpp src/plan/*.cu)
target_link_libraries(h3_plan PUBLIC h3_kernels h3_layout)

h3_library(h3_lora src/lora/*.cpp src/lora/*.cu)
target_link_libraries(h3_lora PUBLIC h3_kernels)
target_include_directories(h3_lora SYSTEM PRIVATE third_party)  # nlohmann/json, for ref_branch safetensors metadata

h3_library(h3_model src/models/dit/*.cpp src/models/dit/*.cu)
target_link_libraries(h3_model PUBLIC h3_gpu h3_plan h3_lora)
target_include_directories(h3_model SYSTEM PRIVATE third_party)  # nlohmann/json, for PDD config metadata

h3_library(h3_engine src/engine/*.cpp)
target_link_libraries(h3_engine PUBLIC h3_model)
# PUBLIC on static h3_engine so c_api.cpp exports H3_API for h3.dll while static CLI/test targets resolve
# h3_* directly without dllimport; external consumers linking shared `h3` do not inherit H3_BUILDING_SHARED.
target_compile_definitions(h3_engine PUBLIC H3_BUILDING_SHARED)
target_compile_definitions(h3_kernels PRIVATE H3_ASSETS_DIR="${PROJECT_SOURCE_DIR}/assets")
target_compile_definitions(h3_engine PRIVATE H3_ASSETS_DIR="${PROJECT_SOURCE_DIR}/assets")

# Patched static FFmpeg 5.1 (H.264 decoder + MOV demuxer only, LGPL-2.1) for native C++ CodecOPSD token pruning.
set(H3_CODEC_GAZER_ROOT "" CACHE PATH "Prefix of patched static FFmpeg 5.1 (codec_gazer) libs")
foreach(_cg_cand "${H3_CODEC_GAZER_ROOT}" "$ENV{H3_CODEC_GAZER_ROOT}" "$ENV{H3_DATA}/tools/codec_gazer")
  if(_cg_cand AND EXISTS "${_cg_cand}/lib/libavformat.a" AND EXISTS "${_cg_cand}/lib/libavcodec.a" AND EXISTS "${_cg_cand}/lib/libavutil.a")
    set(_h3_cg_dir "${_cg_cand}")
    break()
  endif()
endforeach()
if(_h3_cg_dir)
  target_include_directories(h3_engine SYSTEM PRIVATE "${_h3_cg_dir}/include")
  target_compile_definitions(h3_engine PRIVATE H3_HAVE_CODEC_GAZER=1)
  target_link_libraries(h3_engine PUBLIC "${_h3_cg_dir}/lib/libavformat.a" "${_h3_cg_dir}/lib/libavcodec.a" "${_h3_cg_dir}/lib/libavutil.a")
  if(UNIX)
    target_link_libraries(h3_engine PUBLIC m pthread)
  endif()
endif()

# The encoder and decoder models, each one library at the model level that only engine/codecs.cpp calls.
# Each spec maps target suffix -> folder under src/models/ so test auto-discovery stays unchanged.
foreach(spec "text_encoder:models/text" "vae:models/vae/video" "audio_vae:models/vae/audio" "audio_codec:models/audio_codec" "acestep:models/acestep" "music3:models/music3" "yue2:models/yue2" "acemusic_decoder:models/acemusic" "qwen35:models/qwen35" "acemusic_dit:models/acemusic_dit" "acemusic_lm:models/acemusic_lm" "qwen21_vae:models/vae/qwen21" "qwen21_dit:models/qwen21" "longcat_vae:models/vae/longcat" "longcat_dit:models/longcat" "qwen3_tts:models/qwen3_tts" "diffrhythm2:models/diffrhythm2" "soulxsinger:models/soulxsinger" "songgen:models/songgen")
  string(REPLACE ":" ";" pair ${spec})
  list(GET pair 0 target)
  list(GET pair 1 folder)
  if(EXISTS ${PROJECT_SOURCE_DIR}/src/${folder})
    h3_library(h3_${target} src/${folder}/*.cpp src/${folder}/*.cu)
    target_link_libraries(h3_${target} PUBLIC h3_gpu)
    target_include_directories(h3_${target} SYSTEM PRIVATE third_party)  # nlohmann/json (the tokenizer's vocab and merges)
    target_link_libraries(h3_engine PUBLIC h3_${target})
  endif()
endforeach()
if(TARGET h3_qwen3_tts AND TARGET h3_text_encoder)
  target_link_libraries(h3_qwen3_tts PUBLIC h3_text_encoder)
endif()
if(TARGET h3_acestep AND TARGET h3_text_encoder AND TARGET h3_audio_codec)
  target_link_libraries(h3_acestep PUBLIC h3_text_encoder h3_audio_codec)
endif()
if(TARGET h3_music3 AND TARGET h3_acestep AND TARGET h3_audio_codec AND TARGET h3_text_encoder)
  target_link_libraries(h3_music3 PUBLIC h3_acestep h3_audio_codec h3_text_encoder)
endif()
if(TARGET h3_yue2 AND TARGET h3_acestep AND TARGET h3_audio_codec AND TARGET h3_text_encoder)
  target_link_libraries(h3_yue2 PUBLIC h3_acestep h3_audio_codec h3_text_encoder)
endif()
if(TARGET h3_acemusic_decoder AND TARGET h3_audio_codec)
  target_link_libraries(h3_acemusic_decoder PUBLIC h3_audio_codec)  # write_wav reuses audio_codec::write_audio
endif()
if(TARGET h3_acemusic_dit AND TARGET h3_qwen35)
  target_link_libraries(h3_acemusic_dit PUBLIC h3_qwen35)  # the text and flow towers run qwen35 layers
endif()
if(TARGET h3_soulxsinger AND TARGET h3_qwen35)
  target_link_libraries(h3_soulxsinger PUBLIC h3_qwen35)  # RMSNorm, RoPE, softmax and SwiGLU kernels of the DiT
endif()
if(TARGET h3_acemusic_lm AND TARGET h3_qwen35 AND TARGET h3_text_encoder)
  target_link_libraries(h3_acemusic_lm PUBLIC h3_qwen35 h3_text_encoder)  # looped qwen35 layers, the BPE tokenizer
endif()
if(TARGET h3_diffrhythm2 AND TARGET h3_qwen35 AND TARGET h3_audio_codec)
  target_link_libraries(h3_diffrhythm2 PUBLIC h3_qwen35 h3_audio_codec)  # qwen35 norm/rope/softmax ops, write_audio
endif()
if(TARGET h3_songgen AND TARGET h3_audio_codec AND TARGET h3_text_encoder)
  target_link_libraries(h3_songgen PUBLIC h3_audio_codec h3_text_encoder)  # Stable Audio VAE + Qwen2 BPE tokenizer
  target_compile_definitions(h3_songgen PRIVATE H3_ASSETS_DIR="${PROJECT_SOURCE_DIR}/assets")
endif()

add_library(h3 SHARED $<TARGET_OBJECTS:h3_engine>)  # the C API for servers and other languages
target_include_directories(h3 PUBLIC $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>)
target_link_libraries(h3 PRIVATE h3_model)
if(_h3_cg_dir)
  target_link_libraries(h3 PRIVATE "${_h3_cg_dir}/lib/libavformat.a" "${_h3_cg_dir}/lib/libavcodec.a" "${_h3_cg_dir}/lib/libavutil.a")
  if(UNIX)
    target_link_libraries(h3 PRIVATE m pthread)
  endif()
endif()
foreach(target text_encoder vae audio_vae audio_codec acestep music3 yue2 acemusic_decoder qwen35 acemusic_dit acemusic_lm qwen21_vae qwen21_dit longcat_vae longcat_dit qwen3_tts diffrhythm2 soulxsinger songgen)
  if(TARGET h3_${target})
    target_link_libraries(h3 PRIVATE h3_${target})
  endif()
endforeach()
if(UNIX AND NOT APPLE)
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/h3.map" "{\n  global: h3_*;\n  local: *;\n};\n")
  target_link_options(h3 PRIVATE "-Wl,--version-script=${CMAKE_CURRENT_BINARY_DIR}/h3.map")
  set_target_properties(h3 PROPERTIES BUILD_RPATH "$ORIGIN" INSTALL_RPATH "$ORIGIN")
endif()

# Standalone pure-CUDA W4A4 shared library (ComfyUI-Tela): static cudart, zero libtorch, zero Python.
add_library(tela_w4a4 SHARED
  src/kernels/linear/int4_quant.cu
  src/kernels/linear/int4_gemm.cu
  src/kernels/linear/w4a8_quant.cu
  src/kernels/linear/w4a8_gemm.cu
  src/kernels/linear/blas.cpp
  src/kernels/linear/w4a4_c.cu
)
target_compile_definitions(tela_w4a4 PRIVATE TELA_W4A4_BUILDING_SHARED)
target_include_directories(tela_w4a4
  PUBLIC $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>
  PRIVATE src ${CUDAToolkit_INCLUDE_DIRS}
)
target_link_libraries(tela_w4a4 PRIVATE CUDA::cublasLt)
set_target_properties(tela_w4a4 PROPERTIES
  CUDA_RUNTIME_LIBRARY Static
  CXX_VISIBILITY_PRESET hidden
  CUDA_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
)
if(UNIX AND NOT APPLE)
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/tela_w4a4.map" "{\n  global: tela_w4a4_*; tela_w4a8_*;\n  local: *;\n};\n")
  target_link_options(tela_w4a4 PRIVATE "-Wl,--version-script=${CMAKE_CURRENT_BINARY_DIR}/tela_w4a4.map")
  set_target_properties(tela_w4a4 PROPERTIES BUILD_RPATH "$ORIGIN" INSTALL_RPATH "$ORIGIN")
endif()

add_executable(h3-cli apps/h3/main.cpp apps/h3/serve.cpp apps/h3/preview.cpp apps/h3/qwen21_serve.cpp apps/h3/longcat_cli.cpp apps/h3/longcat_serve.cpp apps/h3/qwen3_tts_cli.cpp apps/h3/qwen3_tts_serve.cpp apps/h3/acestep_cli.cpp apps/h3/acestep_serve.cpp apps/h3/music3_cli.cpp apps/h3/music3_serve.cpp apps/h3/acemusic_serve.cpp apps/h3/diffrhythm2_serve.cpp apps/h3/soulxsinger_serve.cpp apps/h3/songgen_serve.cpp apps/h3/yue2_cli.cpp apps/h3/yue2_serve.cpp)
set_target_properties(h3-cli PROPERTIES OUTPUT_NAME h3)
target_include_directories(h3-cli PRIVATE apps/h3)
target_include_directories(h3-cli SYSTEM PRIVATE third_party)
if(WIN32)
  target_link_libraries(h3-cli PRIVATE ws2_32)
endif()
add_executable(h3-validate apps/validate/main.cpp)
add_executable(h3-bench apps/bench/main.cpp)
# ACE Music v1 Flash end to end (lm -> DiT -> decoder -> WAV) with structured timings for comparisons.
if(TARGET h3_acemusic_lm AND TARGET h3_acemusic_dit AND TARGET h3_acemusic_decoder)
  add_executable(acemusic_generate apps/acemusic_generate/main.cpp)
  target_link_libraries(acemusic_generate PRIVATE h3_acemusic_lm h3_acemusic_dit h3_acemusic_decoder)
  target_include_directories(acemusic_generate SYSTEM PRIVATE third_party)  # nlohmann/json, the metrics file
  if(UNIX AND NOT APPLE)
    set_target_properties(acemusic_generate PROPERTIES BUILD_RPATH "$ORIGIN" INSTALL_RPATH "$ORIGIN/../lib;$ORIGIN")
  endif()
endif()
foreach(app h3-cli h3-validate h3-bench)
  target_link_libraries(${app} PRIVATE h3_engine)
  if(UNIX AND NOT APPLE)
    set_target_properties(${app} PROPERTIES BUILD_RPATH "$ORIGIN" INSTALL_RPATH "$ORIGIN/../lib;$ORIGIN")
  endif()
endforeach()

# h3-bench --coverage prints the vendored kernel sources: every source file under third_party/ except the libraries that
# hold no kernels. The list is written at configure time (CONFIGURE_DEPENDS re-runs it when the tree changes).
if(TARGET CUDA::nvml)
  target_link_libraries(h3-bench PRIVATE CUDA::nvml)
endif()
file(GLOB_RECURSE h3_vendored CONFIGURE_DEPENDS RELATIVE ${PROJECT_SOURCE_DIR}
  third_party/*.cu third_party/*.cuh third_party/*.cpp third_party/*.cc third_party/*.h third_party/*.hpp third_party/*.inl)
list(FILTER h3_vendored EXCLUDE REGEX "^third_party/(nlohmann|stb|cutlass)/")
list(APPEND h3_vendored "third_party/cutlass/ (CUTLASS headers: the INT8 GEMM)")  # one entry for the whole header library
set(h3_vendored_lines "")
foreach(path ${h3_vendored})
  string(APPEND h3_vendored_lines "\"${path}\",\n")
endforeach()
file(CONFIGURE OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/vendored.inc CONTENT "${h3_vendored_lines}" @ONLY)
target_include_directories(h3-bench PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

# ---- Portable install layout (`cmake --install`) --------------------------------------------------------------------
install(TARGETS h3-cli RUNTIME DESTINATION bin)
install(TARGETS h3 tela_w4a4
  RUNTIME DESTINATION bin
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib
)
install(DIRECTORY include/h3 DESTINATION include)
install(DIRECTORY assets/ DESTINATION assets)
install(DIRECTORY presets/ DESTINATION presets)

if(UNIX)
  install(CODE "
    file(CREATE_LINK h3 \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/bin/tela\" SYMBOLIC)
    file(CREATE_LINK libh3${CMAKE_SHARED_LIBRARY_SUFFIX} \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/lib/libtela${CMAKE_SHARED_LIBRARY_SUFFIX}\" SYMBOLIC)
  ")
elseif(WIN32)
  install(CODE "
    file(COPY_FILE \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/bin/h3.exe\" \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/bin/tela.exe\")
    file(COPY_FILE \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/bin/h3.dll\" \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/bin/tela.dll\")
  ")
endif()

# Tests by rule, not by list: tests/<label>/<target>_<name>.cpp (or .cu, when the test needs a kernel of its own) is one test, labelled <label> (cpu, l0, l1), where
# <target> is the folder of the code it exercises. It links h3_<target>, h3_gpu (for gpu::supported, the one skip rule)
# and h3_engine (engine::read_request on captured requests).
if(H3_TESTS)
  enable_testing()
  file(GLOB h3_tests CONFIGURE_DEPENDS tests/*/*.cpp tests/*/*.cu)
  foreach(file ${h3_tests})
    get_filename_component(name ${file} NAME_WE)
    get_filename_component(dir ${file} DIRECTORY)
    get_filename_component(label ${dir} NAME)
    # The target is the folder the name starts with; a two-word folder (audio_vae, text_encoder) wins over its first word.
    string(REGEX MATCH "^[a-z0-9]+_[a-z0-9]+" target ${name})
    if(NOT TARGET h3_${target})
      string(REGEX MATCH "^[a-z0-9]+" target ${name})
    endif()
    if(target STREQUAL "crispvae")
      set(target vae)  # CrispVAE lives in models/vae/video (h3_vae)
    endif()
    add_executable(test_${name} ${file})
    target_link_libraries(test_${name} PRIVATE h3_${target} h3_gpu h3_engine)  # h3_engine: engine::read_request on captures
    target_include_directories(test_${name} PRIVATE tests apps/h3)
    target_include_directories(test_${name} SYSTEM PRIVATE third_party)  # nlohmann/json, to read bar files
    add_test(NAME ${name} COMMAND test_${name})
    set_tests_properties(${name} PROPERTIES LABELS ${label} SKIP_RETURN_CODE 77)
  endforeach()
endif()

if(TARGET test_kernels_w4a4_c)
  target_link_libraries(test_kernels_w4a4_c PRIVATE tela_w4a4)
endif()
if(TARGET test_acemusic_dit_parity AND TARGET h3_acemusic_decoder)
  target_link_libraries(test_acemusic_dit_parity PRIVATE h3_acemusic_decoder)  # --out-wav decodes the sampled latent
endif()
if(TARGET test_engine_options)
  add_dependencies(test_engine_options h3-cli)
endif()
