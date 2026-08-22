# Flotsam Mission Console — 一键部署镜像 (W19)
#
# 设计: 无网络可跑通完整闭环. 镜像构建时生成小体量合成样例流场
# (flotsam_pipeline.sample_data), 运行时 FLOTSAM_OFFLINE=1 让控制台
# "新运行" 走离线强迫 (合成流场 + 气候态风, 不拉 HYCOM/ERA5/Open-Meteo).
# 生产运行可改回在线模式 (去掉 FLOTSAM_OFFLINE) 并挂载真实流场缓存.
FROM python:3.11-slim

WORKDIR /app

# 运行依赖 (不含上游 ADVECTOR OpenCL 重依赖 — numpy 内核零额外依赖)
COPY requirements-console.txt .
RUN pip install --no-cache-dir -r requirements-console.txt

# 源码: 管线 + 控制台 + numpy 平流内核/风场实现 (web_demo)
COPY flotsam_pipeline/ ./flotsam_pipeline/
COPY web_console/ ./web_console/
COPY web_demo/ ./web_demo/

# 构建时生成合成样例流场 (离线模式的强迫数据)
RUN python -m flotsam_pipeline.sample_data

# 离线模式: 控制台 "新运行" 用合成流场 + 气候态风, 不触网
ENV FLOTSAM_OFFLINE=1 \
    FLOTSAM_ECCO_NC=/app/simulation_output/sample_currents.nc \
    PYTHONUNBUFFERED=1

EXPOSE 8300

CMD ["python", "-m", "web_console.app"]
