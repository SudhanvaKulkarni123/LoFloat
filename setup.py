from setuptools import setup, find_packages
import os
import subprocess
import torch

TORCH_LIB = os.path.join(os.path.dirname(torch.__file__), 'lib')

# --- Build-configuration flags ---
# Env var, -D define and source macro all share one LOFLOAT_* name (see
# src/platform_macros.h). The pre-rename spellings are still accepted as env
# vars so existing build lines keep working.
def _env_flag(*names):
    for n in names:
        v = os.environ.get(n)
        if v is not None:
            return v == '1'
    return False

# --- CUDA home detection ---
use_cuda = _env_flag('LOFLOAT_USE_CUDA', 'USE_CUDA')
use_openmp = _env_flag('LOFLOAT_USE_OPENMP', '_LOFOPENMP')

# --- Exception handling (LOFLOAT_ENABLE_EXCEPT) ---
# The global exception environment (f_env) is unsynchronized and host-only, so it
# is only safe with a single-threaded CPU build. Disable it whenever CUDA or
# OpenMP is active.
want_except = _env_flag('LOFLOAT_ENABLE_EXCEPT', 'LOFLOAT_EXCEPTIONS')
enable_except = want_except and not use_cuda and not use_openmp
if want_except and not enable_except:
    forced_off = [n for n, on in (('LOFLOAT_USE_CUDA', use_cuda), ('LOFLOAT_USE_OPENMP', use_openmp)) if on]
    print(f"LOFLOAT_ENABLE_EXCEPT=1 ignored: exceptions disabled because {', '.join(forced_off)} is set.")

# --- HW inexact flag (LOFLOAT_USE_FENV_INEXACT) ---
# Reads the hardware FE_INEXACT flag; used mainly for RoundToOdd. Host-only like
# f_env, so disable it whenever CUDA or OpenMP is active.
want_fenv_inexact = _env_flag('LOFLOAT_USE_FENV_INEXACT', 'USE_FENV_INEXACT')
use_fenv_inexact = want_fenv_inexact and not use_cuda and not use_openmp
if want_fenv_inexact and not use_fenv_inexact:
    forced_off = [n for n, on in (('LOFLOAT_USE_CUDA', use_cuda), ('LOFLOAT_USE_OPENMP', use_openmp)) if on]
    print(f"LOFLOAT_USE_FENV_INEXACT=1 ignored: disabled because {', '.join(forced_off)} is set.")
if use_cuda and not os.environ.get('CUDA_HOME'):
    nvcc = subprocess.run(['which', 'nvcc'], capture_output=True, text=True).stdout.strip()
    if nvcc:
        print("found nvcc at:", nvcc)
        os.environ['CUDA_HOME'] = os.path.dirname(os.path.dirname(nvcc))
    else:
        print("nvcc not found in PATH. Checking common CUDA installation directories...")
        candidates = ['/usr/local/cuda', '/usr/cuda', '/opt/cuda']
        for path in candidates:
            if os.path.isdir(path):
                os.environ['CUDA_HOME'] = path
                break
        else:
            raise EnvironmentError("Could not find CUDA. Please set CUDA_HOME manually.")

# --- Extension ---
if use_cuda:
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension

    cuda_home = os.environ.get('CUDA_HOME', '/usr/local/cuda')
    cxx_args = ['-std=c++20', '-O3', '-fPIC', '-DLOFLOAT_USE_CUDA=1']
    nvcc_args = ['-std=c++20', '-O3', '-DLOFLOAT_USE_CUDA=1']
    link_args = ['-fopenmp'] if use_openmp else []
    if use_openmp:
        cxx_args.append('-fopenmp')
    # never passed to nvcc — f_env is host-only. (enable_except is always False
    # in this branch since use_cuda is True, but kept for symmetry.)
    if enable_except:
        cxx_args.append('-DLOFLOAT_ENABLE_EXCEPT=1')
    # host-only — never passed to nvcc (use_fenv_inexact is always False here).
    if use_fenv_inexact:
        cxx_args.append('-DLOFLOAT_USE_FENV_INEXACT=1')


    # --- Paths and flags ---
    script_dir = os.path.dirname(os.path.abspath(__file__))
    cutlass_path = os.path.join(script_dir, 'third_party/cutlass')
    include_dirs = [
        os.path.join(script_dir, 'src/'),
        os.path.join(script_dir, 'third_party/xsimd/include'),
        os.path.join(cuda_home, 'include'),
        os.path.join(cuda_home, 'include/cccl'),
        os.path.join(cutlass_path, 'include'),
        os.path.join(cutlass_path, 'tools/util/include'),
    ]

    ext = CUDAExtension(
        name='LoFloat.LoFloat',
        sources=[
            os.path.join(script_dir, 'src/LoPy_bind.cpp'),
            os.path.join(script_dir, 'src/Lof_kernel.cu'),
        ],
        include_dirs=include_dirs,
        extra_compile_args={'cxx': cxx_args, 'nvcc': nvcc_args},
        extra_link_args=link_args,
        runtime_library_dirs=[TORCH_LIB],
    )
else:
    from torch.utils.cpp_extension import BuildExtension, CppExtension

    # --- Paths and flags ---
    script_dir = os.path.dirname(os.path.abspath(__file__))
    xsimd_include = os.environ.get('XSIMD_INCLUDE_PATH', 'third_party/xsimd/include')
    link_args = ['-fopenmp'] if use_openmp else []
    include_dirs = [
        xsimd_include,
        os.path.join(script_dir, 'src/'),
        os.path.join(script_dir, 'third_party/xsimd/include'),
    ]
    cxx_args = ['-std=c++20', '-O3', '-fPIC']
    if use_openmp:
        cxx_args.append('-fopenmp')
    if enable_except:
        cxx_args.append('-DLOFLOAT_ENABLE_EXCEPT=1')
    if use_fenv_inexact:
        cxx_args.append('-DLOFLOAT_USE_FENV_INEXACT=1')

    ext = CppExtension(
        name='LoFloat.LoFloat',
        sources=[
            os.path.join(script_dir, 'src/LoPy_bind.cpp'),
        ],
        include_dirs=include_dirs,
        extra_compile_args={'cxx': cxx_args},
        extra_link_args=link_args,
        runtime_library_dirs=[TORCH_LIB],
    )

# --- Setup ---
setup(
    name='LoFloat',
    version='0.1.0',
    packages=find_packages(),
    ext_modules=[ext],
    cmdclass={'build_ext': BuildExtension},
    # safetensors is used by utils.save_lofloat_checkpoint / load_lofloat_checkpoint
    # for packed-weight storage (imported lazily; only required when weights are saved).
    install_requires=['safetensors'],
)