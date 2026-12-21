# The recipe for the box. Build: docker build -t rami .     Play: docker run --rm -p 8000:8000 rami

# Part 1: a temporary box with Node, only to build the web page
FROM node:26-slim AS page
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

# Part 2: the real box, with Python, the game and the AI (no Node, no PyTorch)
FROM python:3.14-slim
WORKDIR /app
# The packages come before the code: when only the code changes, Docker reuses this slow step.
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt
COPY rami/ rami/
COPY --from=page /web/dist web/dist
COPY runs/run9/model_0350.onnx model.onnx
EXPOSE 8000
CMD ["python", "-m", "rami.server", "--model", "model.onnx", "--host", "0.0.0.0"]
