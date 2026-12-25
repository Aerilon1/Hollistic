Licences of the AI parts in this Hollistic folder
=================================================

Hollistic itself is under the MIT or Apache-2.0 licence (LICENSE-MIT, LICENSE-APACHE, NOTICE in
the main folder). The AI parts below are other people's work, shipped under their own licences.
Only the folders for the parts this package includes are present.

onnxruntime\     ONNX Runtime 1.28.0 (runtime\ort\*.dll), Microsoft, MIT licence.
                 LICENSE.txt and ThirdPartyNotices.txt from the onnxruntime-gpu 1.28.0 wheel
                 (https://pypi.org/project/onnxruntime-gpu/1.28.0/).
nvidia-cuda\     NVIDIA CUDA 13 libraries (runtime\cuda\bin: cuBLAS, cuBLASLt, NVBLAS, CUDA Runtime,
                 cuFFT, cuFFTW, cuRAND, NVRTC, nvJitLink), NVIDIA CUDA Toolkit End User Licence
                 Agreement: License.txt from the nvidia-cublas 13.4.0.1 wheel on PyPI (the other
                 CUDA wheels ship the same text). The DLLs are unmodified and are redistributed
                 inside Hollistic under section 2.2 "Distribution" and Attachment A of the
                 agreement (CUDA Runtime, CUDA FFT Library, CUDA BLAS Library, NVIDIA "Drop-in"
                 BLAS Library, CUDA Random Number Generation Library, NVIDIA Runtime Compilation
                 Library). The JIT linker (nvJitLink_130_0.dll) is listed as "NVIDIA JIT Linking
                 Library" in Attachment A of the current agreement, CUDA Toolkit 13.5:
                 https://docs.nvidia.com/cuda/eula/index.html
nvidia-cudnn\    NVIDIA cuDNN 9.24 (runtime\cuda\bin\cudnn*64_9.dll), NVIDIA cuDNN Software
                 Licence Agreement: License.txt from the nvidia-cudnn-cu13 9.24.0.43 wheel on PyPI.
                 Distributed under section 1.1 (iii) and the cuDNN Supplement's "2. Distribution"
                 clause, which in the current agreement reads "the runtime files .so and .dll":
                 https://docs.nvidia.com/deeplearning/cudnn/backend/latest/reference/eula.html
rife\            RIFE 4.25 frame interpolation model (models\frame-weights\rife4.25), MIT licence,
                 Practical-RIFE by hzwer (https://github.com/hzwer/Practical-RIFE).
deepfilternet\   DeepFilterNet3 voice isolation models (models\audio\dfn3), MIT OR Apache-2.0,
                 Hendrik Schroeter (https://github.com/Rikorose/DeepFilterNet, commit 84d57ec2).
mediapipe\       MediaPipe Face Landmarker model (models\roto\face_landmarker.task), Apache-2.0,
                 Google (https://github.com/google-ai-edge/mediapipe).
yunet\           YuNet face detector (models\roto\face_detection_yunet_2023mar.onnx), MIT,
                 Shiqi Yu (https://github.com/opencv/opencv_zoo, commit f12e1279).
kokoro-82m\      Kokoro-82M English voice (models\kokoro-82m: model, config and voices), Apache-2.0,
                 hexgrad (https://huggingface.co/hexgrad/Kokoro-82M, commit f3ff3571).
cmudict\         The CMU Pronouncing Dictionary (models\kokoro-82m\cmudict.dict), BSD-style
                 licence, Carnegie Mellon University (https://github.com/cmusphinx/cmudict,
                 commit 74790861).
sam2\            SAM 2.1 Tiny, the Remove Background model (models\frame-weights\sam2: image encoder,
                 decoder, memory encoder and memory attention, exported to ONNX), Apache-2.0,
                 Meta Platforms, Inc. and affiliates (https://github.com/facebookresearch/sam2).
mobilesam\       MobileSAM Roto Brush model (models\roto\mobile_sam.pt), Apache-2.0,
                 Chaoning Zhang et al. (https://github.com/ChaoningZhang/MobileSAM).

See MODELS.txt in the main folder for what is included and what downloads later.
