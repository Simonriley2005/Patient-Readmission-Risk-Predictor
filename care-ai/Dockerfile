FROM python:3.11-slim

WORKDIR /app

# Install dependencies first (layer cached unless requirements.txt changes)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY app/ ./app/

# Copy pre-trained model artifacts (built by running data/train_model.py
# and data/train_survival_model.py before building this image)
COPY models/ ./models/

# GROQ_API_KEY must be supplied at runtime — never baked into the image.
# Example: docker run -e GROQ_API_KEY=gsk_... care-ai
ENV GROQ_API_KEY=""

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
