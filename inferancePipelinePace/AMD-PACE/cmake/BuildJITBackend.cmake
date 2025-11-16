# ******************************************************************************
# Copyright (c) 2025 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

include(ExternalProject)

set(JIT_BACKEND_PROJECT jit_backend)

if("$ENV{JIT_BACKEND}" STREQUAL "zendnn")

  message(FATAL_ERROR "ZenDNN is not supported with PACE. Please use oneDNN instead.")

else()

  set(JIT_BACKEND_LIB "onednn")
  # Use locally provided external dependency to avoid network clone
  set(JIT_BACKEND_DIR ${CMAKE_SOURCE_DIR}/external_deps/JITBackend/onednn)
  set(ONEDNN_PROJ_DIR
    ${CMAKE_CURRENT_BINARY_DIR}/${JIT_BACKEND_LIB}/build)
  set(ONEDNN_PROJ_BUILD_DIR
    ${CMAKE_CURRENT_BINARY_DIR}/${JIT_BACKEND_LIB}/install)

  # Download, build and install oneDNN library
  ExternalProject_Add(
    ${JIT_BACKEND_PROJECT}
    PREFIX ${JIT_BACKEND_LIB}
    SOURCE_DIR ${JIT_BACKEND_DIR}
    BINARY_DIR ${ONEDNN_PROJ_DIR}
    DOWNLOAD_COMMAND ""
    CONFIGURE_COMMAND
    cmake -S ${JIT_BACKEND_DIR} -B ${ONEDNN_PROJ_DIR}
      -DONEDNN_LIBRARY_TYPE=STATIC
      -DONEDNN_BUILD_DOC=OFF
      -DONEDNN_BUILD_EXAMPLES=OFF
      -DONEDNN_BUILD_TESTS=OFF
      -DONEDNN_BUILD_GRAPH=OFF
      -DONEDNN_VERBOSE=ON
      -DONEDNN_ENABLE_WORKLOAD=INFERENCE
      -DCMAKE_INSTALL_PREFIX=${ONEDNN_PROJ_BUILD_DIR}
    BUILD_COMMAND make -C ${ONEDNN_PROJ_DIR} -j
    INSTALL_COMMAND make -C ${ONEDNN_PROJ_DIR} install
    UPDATE_COMMAND "")

  set(JIT_BACKEND_INCLUDE_DIR ${ONEDNN_PROJ_BUILD_DIR}/include/)
  set(JIT_BACKEND_STATIC_LIB ${ONEDNN_PROJ_BUILD_DIR}/lib/libdnnl.a)

endif()
