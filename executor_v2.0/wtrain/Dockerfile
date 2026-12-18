
FROM wisrovi/agents:gpu-slim-yolo

RUN apt-get update && apt-get upgrade -y && \
    apt-get install -y \
    net-tools \
    git \
    iputils-ping \
    libgl1-mesa-glx \
    ffmpeg \
    libsm6 \
    libxext6 \
    make \
    cifs-utils \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Crear directorios de montaje
RUN mkdir -p /wyolo/control_server//config_versions \
    && mkdir -p /wyolo/control_server/datasets \
    && ln -sf /wyolo/control_server/datasets /datasets

RUN chmod 755 /wyolo/control_server/config_versions \
    && chmod 755 /wyolo/control_server/datasets    


# Limpiar caché y archivos temporales
RUN rm -rf /tmp/*
RUN apt-get clean


# Configurar el entorno de trabajo
WORKDIR /requirements

COPY docker/requirements.txt .
RUN pip install --no-cache-dir --timeout 300 --retries 3 -r requirements.txt
RUN pip install --no-cache-dir --upgrade "wyolo==2.3.3"
COPY docker/wyoloservice_data_prep-0.6.0-py3-none-any.whl .
RUN pip install --no-cache-dir --no-deps wyoloservice_data_prep-0.6.0-py3-none-any.whl

# Instalar OpenCode para el análisis LLM post-entrenamiento
RUN curl -fsSL https://opencode.ai/install | bash

# -------------------------------------

WORKDIR /examples
COPY examples .

WORKDIR /usr/local/bin/
COPY docker/mount-cifs.sh .
RUN chmod +x /usr/local/bin/mount-cifs.sh
RUN apt-get update && apt-get install -y --no-install-recommends cifs-utils libreoffice-writer poppler-utils fonts-dejavu-core && apt-get clean && rm -rf /var/lib/apt/lists/*

WORKDIR /app/
RUN python3 -c "from ultralytics import YOLO; [YOLO(w) for w in ['yolo26n.pt', 'yolo26n-cls.pt', 'yolo26n-seg.pt', 'yolov8n.pt', 'yolov8n-cls.pt', 'yolov8n-seg.pt']]"
COPY ./app .


RUN echo "figlet wyolo" >> ~/.zshrc
RUN echo "figlet wyolo" >> ~/.bashrc
RUN echo "sh -c /usr/local/bin/mount-cifs.sh" >> ~/.zshrc
RUN echo "sh -c /usr/local/bin/mount-cifs.sh" >> ~/.bashrc
RUN echo "alias train_service='python'" >> ~/.zshrc
RUN echo "alias train_service='python'" >> ~/.bashrc
# Create the train_service script
RUN echo '#!/bin/sh\nexec python "$@"' > /usr/local/bin/train_service && chmod +x /usr/local/bin/train_service


# CMD ["sh", "-c", "/usr/local/bin/mount-cifs.sh && train_service worker.py"]
CMD ["sh", "-c", "/usr/local/bin/mount-cifs.sh && tail -f /dev/null"]

ENV ULTRALYTICS_AUTOINSTALL=False

# Override the inherited healthcheck (base image checks for 'opencode', which is
# not present in this executor, leaving the container permanently unhealthy).
HEALTHCHECK NONE