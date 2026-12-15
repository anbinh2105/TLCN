# Independent ML runtime. The existing Airflow/Spark images and Compose stay intact.
# Build ONLY via docker/ml/build.ps1: it authenticates this local base alias by ID.
# Pinned base: sha256:5a30ba61edc78b9955e7d131afc6c21403ad9a0c5329b372408701379c2a92a9
FROM tlcn-ml-base:sha256-5a30ba61edc78b9955e7d131afc6c21403ad9a0c5329b372408701379c2a92a9

USER root
RUN python -m venv /opt/ml-venv && chown -R airflow:0 /opt/ml-venv
COPY --chown=airflow:0 requirements-core.txt requirements-xgboost-cpu.txt /opt/ml-dependencies/

USER airflow
ENV VIRTUAL_ENV=/opt/ml-venv
ENV PATH="/opt/ml-venv/bin:${PATH}"
ENV PYSPARK_PYTHON=/opt/ml-venv/bin/python
ENV PYSPARK_DRIVER_PYTHON=/opt/ml-venv/bin/python
ENV PYTHONDONTWRITEBYTECODE=1
ENV CUDA_VISIBLE_DEVICES=""
ENV OMP_NUM_THREADS=2
ENV SPARK_LOCAL_IP=127.0.0.1

# Frozen versions reproduce the current ML stack in a clean venv. No Airflow
# providers are installed into this venv; no packages in the base are upgraded.
RUN python -m pip install --disable-pip-version-check --no-cache-dir --no-deps --only-binary=:all: \
        --index-url https://pypi.org/simple -r /opt/ml-dependencies/requirements-core.txt && \
    python -m pip install --disable-pip-version-check --no-cache-dir --no-deps --only-binary=:all: \
        --require-hashes --index-url https://pypi.org/simple -r /opt/ml-dependencies/requirements-xgboost-cpu.txt && \
    python -m pip check && \
    python -c "import platform,importlib.metadata as m,pyspark,xgboost; assert platform.python_version()=='3.12.12'; assert pyspark.__version__=='4.1.1'; assert m.version('scikit-learn')=='1.8.0'; assert m.version('numpy')=='2.5.4'; assert m.version('scipy')=='1.16.3'; assert m.version('xgboost-cpu')==xgboost.__version__=='3.4.1'; assert not xgboost.build_info()['USE_CUDA']; assert all(d.metadata['Name'].lower()!='xgboost' for d in m.distributions())"

WORKDIR /opt/project
ENTRYPOINT ["/opt/ml-venv/bin/python"]
CMD ["--version"]
