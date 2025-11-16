# ******************************************************************************
# Copyright (c) 2024 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

include(ExternalProject)

set(FBGEMM_PROJECT fbgemm)
set(FBGEMM_VERSION v1.2.0)

set(FBGEMM_SRC_DIR ${CMAKE_SOURCE_DIR}/external_deps/FBGEMM)

set(FBGEMM_PROJ_DIR
    ${CMAKE_CURRENT_BINARY_DIR}/${FBGEMM_PROJECT}/build)
set(FBGEMM_PROJ_BUILD_DIR
    ${CMAKE_CURRENT_BINARY_DIR}/${FBGEMM_PROJECT}/install)

# Download, build and install FBGEMM library
ExternalProject_Add(
  ${FBGEMM_PROJECT}
  PREFIX ${FBGEMM_PROJECT}
  SOURCE_DIR ${FBGEMM_SRC_DIR}
  BINARY_DIR ${FBGEMM_PROJ_DIR}
  DOWNLOAD_COMMAND ""
  UPDATE_COMMAND ""
  CONFIGURE_COMMAND
    cmake -S ${FBGEMM_SRC_DIR}
    -B ${FBGEMM_PROJ_DIR}
    -DFBGEMM_LIBRARY_TYPE=static
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON
    -DCMAKE_INSTALL_PREFIX=${FBGEMM_PROJ_BUILD_DIR}
    -DFBGEMM_BUILD_TESTS=OFF
    -DFBGEMM_BUILD_BENCHMARKS=OFF
  BUILD_COMMAND make -C ${FBGEMM_PROJ_DIR} -j
  INSTALL_COMMAND make -C ${FBGEMM_PROJ_DIR} install
  UPDATE_COMMAND "")

set(FBGEMM_INCLUDE_DIR ${FBGEMM_PROJ_BUILD_DIR}/include)
set(FBGEMM_STATIC_LIB ${FBGEMM_PROJ_BUILD_DIR}/lib/libfbgemm.a
                      ${FBGEMM_PROJ_BUILD_DIR}/lib/libasmjit.a)
