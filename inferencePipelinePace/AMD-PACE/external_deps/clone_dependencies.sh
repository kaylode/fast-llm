
# ### 1. FBGEMM
# - **Repository:** https://github.com/pytorch/FBGEMM.git
# - **Version/Tag:** v1.2.0
# - **Commit Hash:** 625f9ce745b26119975c18f4ff185615a3b98f67
# - **Commit Date:** 2025-04-09 20:57:38 -0700
# - **Commit Message:** Reduce OSS build sizes for non-GenAI FBGEMM_GPU (#3948)
# - **Build Location:** `build/fbgemm/src/fbgemm`
# - **CMake Config:** `cmake/BuildFBGEMM.cmake`

# ### 2. oneDNN (Intel oneAPI Deep Neural Network Library)
# - **Repository:** https://github.com/oneapi-src/oneDNN.git
# - **Version/Tag:** v3.8
# - **Commit Hash:** a22ae9490dd40294e2c0181e278153d59082f549
# - **Commit Date:** 2025-05-09 17:20:43 -0700
# - **Commit Message:** meta: updated citation file
# - **Build Location:** `build/onednn/src/onednn`
# - **CMake Config:** `cmake/BuildJITBackend.cmake`
# - **Note:** No submodules

# ### 3. libxsmm (Library for Small Matrix Multiplications)
# - **Repository:** https://github.com/libxsmm/libxsmm.git
# - **Version/Tag:** 1.old_kernelapi_rip-1439-gc38c752f2
# - **Commit Hash:** c38c752f2d6dba92ffcbecc5f40d2bd652684d00
# - **Commit Date:** 2023-08-10 22:07:18 -0700
# - **Commit Message:** fixed out-of-tree build
# - **Build Location:** `build/libxsmm/src/libxsmm`
# - **CMake Config:** `cmake/BuildLIBXSMM.cmake`
# - **Note:** No submodules


git clone --depth 1 --branch v1.2.0 --recurse-submodules  https://github.com/pytorch/FBGEMM.git FBGEMM
mkdir JITBackend/
git clone --depth 1 --branch v3.8 --recurse-submodules https://github.com/oneapi-src/oneDNN.git JITBackend/onednn/
# git clone --depth 1 --branch 1.old_kernelapi_rip-1439-gc38c752f2 --recurse-submodules https://github.com/libxsmm/libxsmm.git libxsmm
git clone https://github.com/libxsmm/libxsmm.git LIBXSMM --no-checkout
cd LIBXSMM
git fetch --depth 1 origin c38c752f2d6dba92ffcbecc5f40d2bd652684d00
git checkout c38c752f2d6dba92ffcbecc5f40d2bd652684d00

# remove all git history
find . -name ".git" -exec rm -rf {} +


