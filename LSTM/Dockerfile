# Stage 1: Builder — Use a pinned older tag that works
FROM public.ecr.aws/lambda/python:3.11.2024.10.18.14 AS builder   # or try 3.11.2025.01.01 if available

RUN yum install -y gcc gcc-c++ make openssl-devel bzip2-devel \
                   libffi-devel zlib-devel wget tar xz && \
    yum clean all && \
    pip install --upgrade pip setuptools wheel

COPY requirements.txt .

RUN pip install --no-cache-dir \
    --no-build-isolation \
    -r requirements.txt --target /install

# Stage 2: Final runtime — Use the SAME pinned tag for consistency
FROM public.ecr.aws/lambda/python:3.11.2024.10.18.14

COPY --from=builder /install ${LAMBDA_TASK_ROOT}

COPY models/model_c/model_c_final.keras ${LAMBDA_TASK_ROOT}/model_c_final.keras
COPY models/model_c/threshold.json ${LAMBDA_TASK_ROOT}/threshold.json
COPY lstm_inference_lambda.py ${LAMBDA_TASK_ROOT}/lambda_function.py

ENV TF_CPP_MIN_LOG_LEVEL=2 \
    TF_NUM_INTEROP_THREADS=1 \
    TF_NUM_INTRAOP_THREADS=1

CMD ["lambda_function.lambda_handler"]