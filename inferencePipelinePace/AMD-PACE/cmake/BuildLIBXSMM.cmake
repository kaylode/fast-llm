# ******************************************************************************
# Copyright (c) 2025 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************
set(LIBXSMM_PROJECT libxsmm)
set(LIBXSMM_VERSION c38c752f2d6dba92ffcbecc5f40d2bd652684d00) #TODO: Use the latest verison of TPP and add libxsmm_dependency during build
set(LIBXSMM_SRC_DIR ${CMAKE_SOURCE_DIR}/external_deps/LIBXSMM)
include(ExternalProject)
set(LIBXSMM_PROJ_DIR
    ${LIBXSMM_SRC_DIR})
set(LIBXSMM_PROJ_BUILD_DIR
    ${CMAKE_CURRENT_BINARY_DIR}/${LIBXSMM_PROJECT}/install)
ExternalProject_Add(
  ${LIBXSMM_PROJECT}
  PREFIX ${LIBXSMM_PROJECT}
  SOURCE_DIR ${LIBXSMM_SRC_DIR}
  BINARY_DIR ${LIBXSMM_PROJ_DIR}
  DOWNLOAD_COMMAND ""
  UPDATE_COMMAND ""
  CONFIGURE_COMMAND ""
  BUILD_COMMAND make -C ${LIBXSMM_PROJ_DIR} NO_BLAS=1 -j
  INSTALL_COMMAND make -C ${LIBXSMM_PROJ_DIR} install PREFIX=${LIBXSMM_PROJ_BUILD_DIR} STATIC=1 NO_BLAS=1)
set(LIBXSMM_INCLUDE_DIR ${LIBXSMM_PROJ_BUILD_DIR}/include ${LIBXSMM_PROJ_BUILD_DIR}/include/utils)
set(LIBXSMM_STATIC_LIB
${LIBXSMM_PROJ_BUILD_DIR}/lib/libxsmm.a
)
