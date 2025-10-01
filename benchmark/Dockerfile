# Use slim Python base
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Copy benchmark code into the container
COPY benchmark.py .

# Install dependencies
RUN pip install --no-cache-dir boto3 pandas scikit-learn joblib

# Run the benchmark script
CMD ["python", "benchmark.py"]
